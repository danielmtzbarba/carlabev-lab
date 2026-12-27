import io
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from carlabev_lab.algorithms.dqn import DQN, td_targets
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.policies.greedy import GreedyPolicy

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def one_torch_thread():
    """As the cluster launchers do (OMP_NUM_THREADS=1): with many threads, the
    tiny test networks spend far more time coordinating threads than computing."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class Protocol:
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


class Bandit:
    """One-step episodes: the left or right half of the image is lit (by the
    reset seed's parity) and only the matching action (0 or 1) pays 1; action
    2 never pays. The true action values are therefore known exactly."""

    def __init__(self, num_envs=4, actions=None):
        self.num_envs = num_envs
        self.single_observation_space = gym.spaces.Box(
            0.0, 1.0, (1, 36, 36), np.float32
        )
        self.single_action_space = actions or gym.spaces.Discrete(3)
        self.context = np.zeros(num_envs, int)

    @staticmethod
    def image(context):
        obs = np.zeros((1, 36, 36), np.float32)
        obs[:, :, 18 * context : 18 * (context + 1)] = 1.0
        return obs

    def obs(self):
        return np.stack([self.image(c) for c in self.context])

    def reset(self, seed=None, options=None):
        for slot, resetting in enumerate(options["reset_mask"]):
            if resetting:
                self.context[slot] = seed[slot] % 2
        return self.obs(), {}

    def step(self, actions):
        reward = (np.asarray(actions) == self.context).astype(float)
        done = np.ones(self.num_envs, bool)
        episode = {
            "return": reward,
            "length": np.ones(self.num_envs, int),
            "termination": np.where(reward > 0, "success", "collision").astype(object),
        }
        return self.obs(), reward, done, ~done, {"episode_info": episode}


def dqn(seed=0, envs=None, **params):
    defaults = dict(
        total_timesteps=4 * 600,
        buffer_frames=4 * 500,
        batch_size=32,
        learning_starts=200,
        train_every_env_steps=1,
        steps_per_iteration=50,
        learning_rate=1e-3,
        channels=[4, 8, 8],
        fc_size=16,
        target_update_every=200,
        eps_fraction=0.3,
    )
    envs = envs or Bandit()
    torch.manual_seed(seed)
    context = TrainContext(
        np.random.default_rng(seed), "cpu", envs=envs, protocol=Protocol(envs.num_envs)
    )
    return DQN(DQN.Params(**{**defaults, **params}), context)


@pytest.mark.unit
def test_double_dqn_target_matches_a_hand_computed_example():
    rewards = torch.tensor([1.0, 1.0])
    terminated = torch.tensor([0.0, 0.0])
    next_online = torch.tensor([[5.0, 1.0], [2.0, 3.0]])
    next_target = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    # Double: the online values choose actions 0 and 1; the target scores them 10 and 40.
    double = td_targets(rewards, terminated, next_target, 0.5, next_online=next_online)
    assert double.tolist() == [1.0 + 0.5 * 10.0, 1.0 + 0.5 * 40.0]
    # Plain DQN takes the target's maximum: 20 and 40.
    plain = td_targets(rewards, terminated, next_target, 0.5)
    assert plain.tolist() == [1.0 + 0.5 * 20.0, 1.0 + 0.5 * 40.0]


@pytest.mark.unit
def test_terminations_stop_the_bootstrap_and_truncations_keep_it():
    next_target = torch.tensor([[4.0, 2.0], [4.0, 2.0]])
    targets = td_targets(
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 0.0]),  # the second transition was truncated, not terminated
        next_target,
        0.5,
        next_online=next_target,
    )
    assert targets.tolist() == [1.0, 3.0]


@pytest.mark.unit
def test_dqn_refuses_continuous_actions():
    box = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    with pytest.raises(ValueError, match="discrete action space"):
        dqn(envs=Bandit(actions=box))


@pytest.mark.unit
def test_epsilon_decays_linearly_over_environment_steps():
    learner = dqn(total_timesteps=1000, eps_fraction=0.5, eps_start=1.0, eps_end=0.1)
    for step, expected in [(0, 1.0), (250, 0.55), (500, 0.1), (900, 0.1)]:
        learner.global_step = step
        assert learner.epsilon() == pytest.approx(expected)
    with pytest.raises(ValueError, match="eps_end"):
        DQN.Params(eps_start=0.1, eps_end=0.5)


@pytest.mark.unit
def test_exploration_is_greedy_at_zero_and_uniform_at_one():
    learner = dqn(eps_start=0.0, eps_end=0.0)
    obs = torch.as_tensor(learner.envs.obs())
    greedy = learner.online(obs).argmax(1).numpy()
    assert all(np.array_equal(learner.act(obs), greedy) for _ in range(20))

    learner = dqn(eps_start=1.0, eps_end=1.0)
    taken = np.concatenate([learner.act(obs) for _ in range(300)])
    assert set(np.unique(taken)) == {0, 1, 2}
    assert np.bincount(taken).min() > 300 * 4 / 3 * 0.8


def fake_update(learner, step):
    learner.global_step = step
    batch = {
        "obs": torch.as_tensor(learner.envs.obs()),
        "next_obs": torch.as_tensor(learner.envs.obs()),
        "actions": torch.zeros(4, dtype=torch.long),
        "rewards": torch.ones(4),
        "terminated": torch.ones(4),
    }
    return learner.update(batch)


def same(a, b):
    return all(
        torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True)
    )


@pytest.mark.unit
def test_hard_target_copies_happen_every_n_environment_steps():
    learner = dqn(target_update_every=100)
    fake_update(learner, step=50)
    assert not same(learner.target, learner.online)  # online moved, no copy yet
    fake_update(learner, step=100)
    assert same(learner.target, learner.online) and learner.next_target_update == 200
    fake_update(learner, step=150)
    assert not same(learner.target, learner.online)


@pytest.mark.unit
def test_polyak_targets_move_by_tau_per_update():
    learner = dqn(target_update="polyak", tau=0.25)
    before = [p.clone() for p in learner.target.parameters()]
    fake_update(learner, step=10)
    for old, target, online in zip(
        before, learner.target.parameters(), learner.online.parameters(), strict=True
    ):
        assert torch.allclose(target, 0.75 * old + 0.25 * online)


@pytest.mark.unit
def test_dqn_learns_the_exact_action_values_of_a_contextual_bandit():
    learner = dqn()
    while not learner.finished:
        metrics = learner.step()
    assert metrics["schedule/epsilon"] == pytest.approx(0.05)
    images = torch.as_tensor(np.stack([Bandit.image(0), Bandit.image(1)]))
    with torch.no_grad():
        values = learner.online(images)
    expected = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert torch.allclose(values, expected, atol=0.15), values
    policy = learner.policy()
    assert isinstance(policy, GreedyPolicy) and policy.mode == "deterministic"
    assert policy.act(images.numpy(), {}).tolist() == [0, 1]


def save_and_load(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location="cpu", weights_only=False)


@pytest.mark.unit
def test_a_resumed_dqn_continues_exactly_like_an_uninterrupted_one():
    first = dqn(seed=3)
    for _ in range(5):  # past learning_starts and one target copy
        first.step()
    state = save_and_load(first.snapshot())
    assert state["algorithm"] == "dqn" and "target_model" in state
    while not first.finished:
        first.step()

    second = dqn(seed=42)
    second.restore(state)
    while not second.finished:
        second.step()

    assert second.global_step == first.global_step and second.updates == first.updates
    assert same(second.online, first.online) and same(second.target, first.target)
    assert second.next_target_update == first.next_target_update


@pytest.fixture
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


@pytest.mark.integration
@pytest.mark.envdep
def test_dqn_trains_on_the_simulator_and_its_policy_drives(headless):
    from contextlib import closing

    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.factory import build_vector_env, replay_frame_stack
    from carlabev_lab.envs.protocols import build_protocol

    spec = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    env = spec.env.model_copy(update={"max_episode_duration_s": 1.0, "vector": "sync"})
    envs = build_vector_env(env, num_envs=2, seed=0)
    with closing(envs):
        context = TrainContext(
            np.random.default_rng(0),
            "cpu",
            envs=envs,
            protocol=build_protocol(spec.train, seed=0, key="t", num_envs=2),
            frame_stack=replay_frame_stack(env),
        )
        learner = DQN(
            DQN.Params(
                total_timesteps=2 * 40,
                buffer_frames=2 * 100,
                batch_size=4,
                learning_starts=2 * 10,
                train_every_env_steps=2,
                steps_per_iteration=20,
                channels=[8, 16, 16],
                fc_size=32,
            ),
            context,
        )
        while not learner.finished:
            metrics = learner.step()
        obs, _ = envs.reset(
            seed=[0, 1], options={"reset_mask": np.ones(2, bool), "per_slot": [{}, {}]}
        )
        actions = learner.policy().act(obs, {})

    assert learner.online.config["actions"] == envs.single_action_space.n == 30
    # Updates start in the vector step that reaches learning_starts (the 10th).
    assert learner.updates == (80 - 20) // 2 + 1 and np.isfinite(metrics["loss/td"])
    assert actions.shape == (2,) and np.all((actions >= 0) & (actions < 30))
