import io
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from carlabev_lab.algorithms.off_policy import (
    OffPolicy,
    OffPolicyParams,
    bootstrap_target,
    unpack_observations,
)
from carlabev_lab.core.algorithm import REPLAY_STATE_KEY, TrainContext
from carlabev_lab.training.callbacks import Checkpoint

ROOT = Path(__file__).resolve().parents[2]
K, C = 2, 2  # frames per observation, channels per frame


class Protocol:
    """Seeds per slot and episode, like the library protocols."""

    def __init__(self, num_envs):
        self.counts = [0] * num_envs

    def reset_args(self, mask):
        seeds = [100 * slot + count for slot, count in enumerate(self.counts)]
        for slot, resetting in enumerate(mask):
            self.counts[slot] += int(resetting)
        return seeds, {"reset_mask": np.asarray(mask, bool).copy()}

    def update(self, mean_return):
        pass

    def state_dict(self):
        return {"counts": list(self.counts)}

    def load_state_dict(self, state):
        self.counts = list(state["counts"])


class VecEnv:
    """Deterministic frame stacks, as the simulator builds them: oldest frame
    first, padded with the reset frame. Episodes of seed ``s`` last ``3 + s % 4``
    steps and end by termination (even seeds) or a time limit (odd seeds).
    Records what each step showed, keyed by (vector step, slot)."""

    def __init__(self, num_envs=3):
        self.num_envs = num_envs
        self.single_observation_space = gym.spaces.Box(
            0.0, 1.0, (K * C, 3, 3), np.float32
        )
        self.single_action_space = gym.spaces.Discrete(3)
        self.seeds = [0] * num_envs
        self.t = [0] * num_envs
        self.stacks = [None] * num_envs
        self.steps = 0
        self.truth = {}

    @staticmethod
    def frame(seed, t):
        rng = np.random.default_rng([seed, t])
        return rng.integers(0, 2, (C, 3, 3)).astype(np.float32)

    def obs(self):
        return np.stack([np.concatenate(stack) for stack in self.stacks])

    def reset(self, seed=None, options=None):
        for slot, resetting in enumerate(options["reset_mask"]):
            if resetting:
                self.seeds[slot], self.t[slot] = seed[slot], 0
                self.stacks[slot] = [self.frame(seed[slot], 0)] * K
        return self.obs(), {}

    def step(self, actions):
        before = self.obs()
        terminated = np.zeros(self.num_envs, bool)
        truncated = np.zeros(self.num_envs, bool)
        for slot in range(self.num_envs):
            self.t[slot] += 1
            seed, t = self.seeds[slot], self.t[slot]
            self.stacks[slot] = [*self.stacks[slot][1:], self.frame(seed, t)]
            if t == 3 + seed % 4:
                terminated[slot] = seed % 2 == 0
                truncated[slot] = seed % 2 == 1
        reward = 0.5 * np.asarray(actions, float) + 0.25  # up to 1.25: clipped
        after = self.obs()
        for slot in range(self.num_envs):
            self.truth[(self.steps, slot)] = {
                "obs": before[slot],
                "actions": actions[slot],
                "terminated": terminated[slot],
                "truncated": truncated[slot],
                "next_obs": after[slot],
            }
        self.steps += 1
        episode = {
            "return": np.asarray(self.t, float),
            "length": np.asarray(self.t),
            "termination": np.where(terminated, "collision", "max_actions").astype(
                object
            ),
        }
        return after, reward, terminated, truncated, {"episode_info": episode}


class Probe(OffPolicy):
    """Acts from the observation and fits one number to bootstrapped targets."""

    def build(self):
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.optimizer = torch.optim.SGD([self.weight], lr=0.1)
        self.acted = 0
        self.batches = []

    def act(self, obs):
        self.acted += len(obs)
        return (obs.flatten(1).sum(1).long() % 3).cpu().numpy()

    def update(self, batch):
        self.batches.append(batch)
        next_values = batch["next_obs"].float().flatten(1).mean(1)
        target = bootstrap_target(
            batch["rewards"], next_values, batch["terminated"], self.params.gamma
        )
        loss = ((self.weight - target) ** 2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return {"loss/probe": loss.item()}

    def policy(self):
        return None

    def learner_state(self):
        return {
            "weight": self.weight.detach().clone(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_learner_state(self, state):
        with torch.no_grad():
            self.weight.copy_(state["weight"])
        self.optimizer.load_state_dict(state["optimizer"])


def probe(num_envs=3, frame_stack=K, seed=0, **params):
    defaults = dict(
        total_timesteps=num_envs * 40,
        buffer_frames=num_envs * 200,
        batch_size=8,
        learning_starts=num_envs * 3,
        train_every_env_steps=2,
        steps_per_iteration=5,
    )
    envs = VecEnv(num_envs)
    context = TrainContext(
        np.random.default_rng(seed),
        "cpu",
        envs=envs,
        protocol=Protocol(num_envs),
        frame_stack=frame_stack,
    )
    return Probe(OffPolicyParams(**{**defaults, **params}), context), envs


def stored(replay):
    rows = np.repeat(np.arange(replay.written), replay.num_envs)
    slots = np.tile(np.arange(replay.num_envs), replay.written)
    keep = replay.valid(rows, slots)
    return rows[keep], slots[keep]


@pytest.mark.unit
def test_each_vector_step_counts_num_envs_environment_steps():
    learner, envs = probe(total_timesteps=3 * 12, steps_per_iteration=5)
    seen = []
    while not learner.finished:
        learner.step()
        seen.append(learner.global_step)
    # num_envs per vector step; the last iteration stops at the budget.
    assert seen == [15, 30, 36]
    assert envs.steps == 12


class NeverEnding:
    """Vector env for PPO's CNN: episodes never end."""

    single_observation_space = gym.spaces.Box(0.0, 1.0, (4, 36, 36), np.float32)
    single_action_space = gym.spaces.Discrete(3)

    def __init__(self, num_envs):
        self.num_envs = num_envs

    def reset(self, seed=None, options=None):
        return np.zeros((self.num_envs, 4, 36, 36), np.float32), {}

    def step(self, actions):
        stop = np.zeros(self.num_envs, bool)
        obs = np.zeros((self.num_envs, 4, 36, 36), np.float32)
        return obs, np.zeros(self.num_envs), stop, stop, {"episode_info": {}}


def ppo_steps(total, num_envs, num_steps):
    from carlabev_lab.algorithms.ppo import PPO

    params = PPO.Params(
        total_timesteps=total, num_steps=num_steps, channels=[8, 8, 8], fc_size=8
    )
    context = TrainContext(
        np.random.default_rng(0),
        "cpu",
        envs=NeverEnding(num_envs),
        protocol=Protocol(num_envs),
    )
    ppo = PPO(params, context)
    while not ppo.finished:
        ppo.step()
    return ppo.global_step, PPO.budget_unit(params, num_envs)


@pytest.mark.unit
def test_ppo_and_off_policy_train_exactly_the_same_valid_budget():
    """Both learners run for real: a budget that is a multiple of PPO's rollout
    (num_envs x num_steps) is where both stop; another one is not."""
    from carlabev_lab.cli.train import check_budget
    from carlabev_lab.algorithms.ppo import PPO

    ppo, unit = ppo_steps(total=3 * 16, num_envs=2, num_steps=8)
    learner, _ = probe(num_envs=2, total_timesteps=3 * 16, learning_starts=10**9)
    while not learner.finished:
        learner.step()
    assert ppo == learner.global_step == 48 and unit == 16

    # 50 would stop PPO at 48 and the off-policy loop at 50: refused for PPO.
    assert ppo_steps(total=50, num_envs=2, num_steps=8)[0] == 48
    with pytest.raises(SystemExit, match="Use 48 or 64"):
        check_budget(PPO, PPO.Params(total_timesteps=50, num_steps=8), num_envs=2)
    check_budget(Probe, OffPolicyParams(total_timesteps=50), num_envs=2)


@pytest.mark.unit
@pytest.mark.parametrize("num_envs", [1, 2, 7, 14])
def test_default_and_study_budgets_are_exact_for_every_learner(num_envs):
    from carlabev_lab.algorithms import ALGORITHMS
    from carlabev_lab.algorithms.ppo import PPO
    from carlabev_lab.cli.train import check_budget
    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.core.algorithm import FROM_DATASET

    check_budget(PPO, PPO.Params(), num_envs)
    check_budget(Probe, OffPolicyParams(), num_envs)
    assert PPO.Params().total_timesteps == OffPolicyParams().total_timesteps
    for experiments in load_studies(ROOT / "configs" / "studies").values():
        for spec in experiments.values():
            learner = ALGORITHMS.get(spec.algorithm.name)
            if learner.learns_from == FROM_DATASET:  # gradient steps: none to share
                continue
            check_budget(
                PPO, PPO.Params.model_validate(spec.algorithm.params), num_envs
            )


@pytest.mark.unit
def test_warm_up_acts_randomly_then_updates_at_the_exact_ratio():
    # 3 envs, learning from 9 env steps, 1 update per 2 env steps.
    learner, envs = probe(total_timesteps=3 * 10, learning_starts=9)
    while not learner.finished:
        learner.step()
    # Vector steps 1-3 act randomly (0, 3, 6 < 9 env steps before acting).
    assert learner.acted == 3 * (10 - 3)
    # Updates begin once 9 env steps are done: 8 vector steps x 3 env steps / 2.
    assert learner.updates == 8 * 3 // 2 == len(learner.batches)
    assert learner.update_credit == 0


@pytest.mark.unit
def test_replay_holds_what_the_envs_showed_with_final_observations_before_resets():
    learner, envs = probe()
    while not learner.finished:
        learner.step()
    rows, slots = stored(learner.replay)
    batch = learner.replay.get(rows, slots)
    ends = 0
    for i, (row, slot) in enumerate(zip(rows, slots, strict=True)):
        expected = envs.truth[(int(row), int(slot))]
        ends += int(expected["terminated"] or expected["truncated"])
        for name, value in expected.items():
            assert np.array_equal(batch[name][i], value), (name, row, slot)
    assert ends >= 10  # many episode ends, both kinds


@pytest.mark.unit
def test_batches_are_decoded_on_the_device_and_equal_the_replay():
    learner, _ = probe()
    while not learner.finished:
        learner.step()
    rows, slots = stored(learner.replay)
    packed = learner.replay.get(rows, slots, packed=True)
    decoded = learner.replay.get(rows, slots)
    for key in ("obs", "next_obs"):
        unpacked = unpack_observations(torch.as_tensor(packed[key]), learner.replay)
        assert unpacked.dtype == torch.uint8
        assert np.array_equal(unpacked.numpy(), decoded[key])

    batch = learner.batches[-1]
    assert batch["obs"].shape == (8, K * C, 3, 3) and batch["obs"].dtype == torch.uint8
    assert batch["rewards"].max() <= 1.0  # clipped when sampled
    assert learner.replay.rewards.max() == 1.25  # the replay keeps raw rewards


@pytest.mark.unit
def test_targets_bootstrap_through_truncations_but_not_terminations():
    target = bootstrap_target(
        torch.tensor([1.0, 1.0]),
        torch.tensor([10.0, 10.0]),
        torch.tensor([True, False]),
        gamma=0.5,
    )
    assert target.tolist() == [1.0, 6.0]

    learner, _ = probe()
    while not learner.finished:
        learner.step()
    replay = learner.replay
    rows, slots = stored(replay)
    batch = replay.get(rows, slots)
    # Time limits are stored as not terminated, so their targets bootstrap.
    assert batch["truncated"].any()
    assert not (batch["truncated"] & batch["terminated"]).any()


def save_and_load(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@pytest.mark.unit
def test_a_resumed_learner_continues_exactly_like_an_uninterrupted_one():
    first, _ = probe(seed=1)
    for _ in range(3):
        first.step()
    state = save_and_load(
        first.snapshot()
    )  # restarts the episodes, as a checkpoint does
    first.pop_episodes()
    for _ in range(3):
        first.step()

    second, _ = probe(seed=99)
    second.restore(state)
    for _ in range(3):
        second.step()

    assert second.global_step == first.global_step
    assert second.updates == first.updates
    assert second.weight.item() == first.weight.item()
    assert second.pop_episodes() == first.pop_episodes()
    for name in (
        "frames",
        "actions",
        "rewards",
        "terminated",
        "boundary",
        "episode_start",
    ):
        assert np.array_equal(getattr(second.replay, name), getattr(first.replay, name))
    assert second.replay.finals.keys() == first.replay.finals.keys()


@pytest.mark.unit
def test_the_final_checkpoint_skips_the_replay_and_cannot_be_resumed(tmp_path):
    learner, _ = probe()
    learner.step()
    Checkpoint(tmp_path, every=10**9).on_end(learner)

    last = torch.load(tmp_path / "last.pt", weights_only=False)
    final = torch.load(tmp_path / "final.pt", weights_only=False)
    assert REPLAY_STATE_KEY in last and REPLAY_STATE_KEY not in final
    assert final.keys() == last.keys() - {REPLAY_STATE_KEY}
    assert torch.equal(final["weight"], last["weight"])
    with pytest.raises(ValueError, match="resume from last.pt"):
        probe()[0].restore(final)


@pytest.mark.unit
def test_continuous_warm_up_actions_stay_in_bounds():
    learner, envs = probe()
    learner.action_space = gym.spaces.Box(
        np.array([-1.0, 0.0], np.float32), np.array([1.0, 0.5], np.float32)
    )
    actions = np.concatenate([learner.random_actions() for _ in range(200)])
    assert actions.shape == (600, 2) and actions.dtype == np.float32
    assert (actions >= [-1.0, 0.0]).all() and (actions <= [1.0, 0.5]).all()


@pytest.mark.unit
def test_replay_frame_stack_follows_the_temporal_fusion_mode():
    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.factory import replay_frame_stack

    spec = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    assert replay_frame_stack(spec.env) == spec.env.frame_stack == 4
    fused = spec.env.model_copy(update={"temporal_fusion_mode": "vehicle_temporal"})
    assert replay_frame_stack(fused) == 1


@pytest.fixture
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


@pytest.mark.integration
@pytest.mark.envdep
def test_the_loop_runs_checkpoints_and_resumes_on_the_simulator(headless):
    from contextlib import closing

    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.factory import build_vector_env, replay_frame_stack
    from carlabev_lab.envs.protocols import build_protocol

    spec = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    env = spec.env.model_copy(update={"max_episode_duration_s": 1.0, "vector": "sync"})
    params = OffPolicyParams(
        total_timesteps=2 * 60,
        buffer_frames=2 * 100,
        batch_size=4,
        learning_starts=2 * 10,
        train_every_env_steps=2,
        steps_per_iteration=20,
    )

    def build(seed):
        envs = build_vector_env(env, num_envs=2, seed=0)
        context = TrainContext(
            np.random.default_rng(seed),
            "cpu",
            envs=envs,
            protocol=build_protocol(spec.train, seed=0, key="t", num_envs=2),
            frame_stack=replay_frame_stack(env),
        )
        return Probe(params, context), envs

    first, envs = build(0)
    with closing(envs):
        first.step()
        state = save_and_load(first.snapshot())
        first.pop_episodes()
        while not first.finished:
            first.step()
    second, envs = build(1)
    with closing(envs):
        second.restore(state)
        while not second.finished:
            second.step()

    assert first.replay.boundary.sum() >= 4  # episodes ended and were cut
    assert first.batches[-1]["obs"].shape == (4, 28, 128, 128)
    assert first.replay.frame_bytes == 7 * 128 * 128 // 8
    assert second.weight.item() == first.weight.item()
    assert second.pop_episodes() == first.pop_episodes()
    assert np.array_equal(second.replay.frames, first.replay.frames)
