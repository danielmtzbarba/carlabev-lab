import io
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import AffineTransform, TanhTransform

from carlabev_lab.algorithms.sac import SAC, soft_targets
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.models.sac import SquashedGaussianActor
from carlabev_lab.policies.squashed import SquashedGaussianPolicy

ROOT = Path(__file__).resolve().parents[2]
BEST = np.array([[0.5, -0.5], [-0.5, 0.5]], np.float32)  # best action per context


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


class ContinuousBandit:
    """One-step episodes: the lit half of the image (reset seed's parity) picks
    the best 2-D action; the reward exp(-|a - best|^2 / 0.25) is in (0, 1]."""

    def __init__(self, num_envs=4, actions=None):
        self.num_envs = num_envs
        self.single_observation_space = gym.spaces.Box(
            0.0, 1.0, (1, 36, 36), np.float32
        )
        self.single_action_space = actions or gym.spaces.Box(
            -1.0, 1.0, (2,), np.float32
        )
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
        distance = ((np.asarray(actions) - BEST[self.context]) ** 2).sum(-1)
        reward = np.exp(-distance / 0.25)
        done = np.ones(self.num_envs, bool)
        episode = {
            "return": reward,
            "length": np.ones(self.num_envs, int),
            "termination": np.full(self.num_envs, "success", dtype=object),
        }
        return self.obs(), reward, done, ~done, {"episode_info": episode}


def sac(seed=0, envs=None, **params):
    defaults = dict(
        # Every one of 5 seeds is within 0.062 of the best action at this budget.
        total_timesteps=4 * 400,
        buffer_frames=4 * 400,
        batch_size=64,
        learning_starts=400,
        train_every_env_steps=1,
        steps_per_iteration=50,
        actor_lr=1e-3,
        critic_lr=1e-3,
        alpha_lr=1e-3,
        channels=[4, 8, 8],
        fc_size=16,
        hidden=32,
    )
    envs = envs or ContinuousBandit()
    torch.manual_seed(seed)
    context = TrainContext(
        np.random.default_rng(seed), "cpu", envs=envs, protocol=Protocol(envs.num_envs)
    )
    return SAC(SAC.Params(**{**defaults, **params}), context)


def actor(low, high):
    torch.manual_seed(0)
    return SquashedGaussianActor(4, low, high)


@pytest.mark.unit
def test_log_probabilities_equal_the_transformed_distribution():
    net = actor([-1.0, 0.0], [1.0, 0.5])
    features = torch.randn(64, 4)
    mean, log_std = net(features)
    mean, log_std = mean * 30, log_std + 0.5  # spread the means, widen the noise
    u = mean + log_std.exp() * torch.randn_like(mean)
    reference = TransformedDistribution(
        Normal(mean, log_std.exp()),
        [TanhTransform(), AffineTransform(net.centre, net.half_span)],
    )
    action = net.squash(u)
    # The reference inverts tanh from the action: keep samples it inverts exactly.
    inside = (torch.tanh(u).abs() < 0.999).all(-1)
    assert inside.sum() > 16
    expected = reference.log_prob(action).sum(-1)
    assert torch.allclose(
        net.log_prob(u, mean, log_std)[inside], expected[inside], atol=1e-4
    )


@pytest.mark.unit
def test_log_probabilities_match_a_monte_carlo_density():
    """The density, integrated over each histogram bin, predicts how many of
    400k samples land there (within 4 standard deviations of sampling error)."""
    net = actor([0.2], [0.8])
    mean, log_std = torch.tensor([[0.4]]), torch.tensor([[-0.3]])
    noise = torch.randn(400_000, 1, generator=torch.Generator().manual_seed(1))
    samples = net.squash(mean + log_std.exp() * noise).numpy()
    counts, edges = np.histogram(samples, bins=40, range=(0.2, 0.8))

    def density(a):
        # Just inside the bounds, where atanh is finite (the density is ~0 there).
        a = np.clip(a, 0.2 + 1e-5, 0.8 - 1e-5)
        u = torch.atanh((torch.as_tensor(a) - 0.5) / 0.3).float().unsqueeze(1)
        n = len(a)
        return net.log_prob(u, mean.expand(n, 1), log_std.expand(n, 1)).exp().numpy()

    expected = np.array(
        [
            np.trapezoid(density(grid), grid)
            for grid in (
                np.linspace(lo, hi, 201) for lo, hi in zip(edges[:-1], edges[1:])
            )
        ]
    ) * len(samples)
    assert expected.sum() == pytest.approx(len(samples), rel=0.01)
    assert (np.abs(counts - expected) < 4 * np.sqrt(expected)).all()


@pytest.mark.unit
def test_actions_stay_in_bounds_with_finite_log_probabilities_at_the_edges():
    net = actor([-1.0, 0.0], [1.0, 0.5])
    features = torch.randn(256, 4)
    with torch.no_grad():
        net.head.bias[:2] = torch.tensor([60.0, -60.0])  # means far past both edges
    for deterministic in (False, True):
        action, log_prob = net.sample(features, deterministic=deterministic)
        assert (action >= torch.tensor([-1.0, 0.0])).all()
        assert (action <= torch.tensor([1.0, 0.5])).all()
        assert torch.isfinite(log_prob).all()


@pytest.mark.unit
def test_soft_targets_match_a_hand_computed_example():
    targets = soft_targets(
        rewards=torch.tensor([1.0, 1.0, 1.0]),
        terminated=torch.tensor([0.0, 0.0, 1.0]),
        next_q1=torch.tensor([4.0, 9.0, 4.0]),
        next_q2=torch.tensor([6.0, 3.0, 6.0]),
        next_log_prob=torch.tensor([-2.0, 1.0, -2.0]),
        alpha=0.5,
        gamma=0.5,
    )
    # min(4, 6) + 1 = 5 and min(9, 3) - 0.5 = 2.5, halved and added to r = 1;
    # the terminated transition keeps only its reward.
    assert targets.tolist() == [1.0 + 0.5 * 5.0, 1.0 + 0.5 * 2.5, 1.0]


@pytest.mark.unit
def test_the_policy_objective_uses_the_smaller_critic():
    net = sac().net
    with torch.no_grad():
        for critic, value in ((net.q1, 2.0), (net.q2, -3.0)):
            critic.net[-1].weight.zero_()
            critic.net[-1].bias.fill_(value)
    features, action = torch.randn(5, 16), torch.zeros(5, 2)
    assert net.min_q(features, action).tolist() == [-3.0] * 5


@pytest.mark.unit
def test_sac_refuses_discrete_actions():
    with pytest.raises(ValueError, match="sac_discrete"):
        sac(envs=ContinuousBandit(actions=gym.spaces.Discrete(3)))


@pytest.mark.unit
def test_target_entropy_defaults_to_minus_the_action_dimension():
    assert sac().target_entropy == -2.0
    assert sac(target_entropy=-0.5).target_entropy == -0.5


@pytest.mark.unit
def test_alpha_rises_below_the_target_entropy_and_falls_above_it():
    learner = sac(init_alpha=0.1, alpha_lr=0.1)
    start = learner.alpha.item()
    learner.alpha_step(torch.full((32,), 5.0))  # entropy -5 < target -2
    raised = learner.alpha.item()
    learner.alpha_step(torch.full((32,), -5.0))  # entropy 5 > target -2
    assert raised > start and learner.alpha.item() < raised

    fixed = sac(autotune=False, init_alpha=0.3)
    fixed.alpha_step(torch.full((32,), 5.0))
    assert fixed.alpha.item() == pytest.approx(0.3)


def batch_for(learner):
    obs = torch.as_tensor(learner.envs.obs())
    return {
        "obs": obs,
        "next_obs": obs,
        "actions": torch.zeros(4, 2),
        "rewards": torch.ones(4),
        "terminated": torch.ones(4),
    }


def snapshot(module):
    return [p.detach().clone() for p in module.parameters()]


def unchanged(before, module):
    return all(
        torch.equal(a, b) for a, b in zip(before, module.parameters(), strict=True)
    )


@pytest.mark.unit
def test_only_the_critic_loss_trains_the_encoder():
    learner = sac()
    net = learner.net
    encoder, critics = snapshot(net.encoder), snapshot(net.q1)
    actor_params = snapshot(net.actor)
    features, _ = learner.critic_step(batch_for(learner))
    assert not unchanged(encoder, net.encoder) and not unchanged(critics, net.q1)
    assert unchanged(actor_params, net.actor)

    encoder, critics = snapshot(net.encoder), snapshot(net.q1)
    learner.actor_step(features)
    assert unchanged(encoder, net.encoder) and unchanged(critics, net.q1)
    assert not unchanged(actor_params, net.actor)


@pytest.mark.unit
def test_the_target_network_follows_by_polyak_averaging():
    learner = sac(tau=0.25)
    before = snapshot(learner.target)
    learner.update(batch_for(learner))
    for old, target, online in zip(
        before, learner.target.parameters(), learner.net.parameters(), strict=True
    ):
        assert torch.allclose(target, 0.75 * old + 0.25 * online)


@pytest.mark.unit
def test_sac_learns_the_best_action_of_a_continuous_bandit():
    learner = sac()
    while not learner.finished:
        metrics = learner.step()
    images = np.stack([ContinuousBandit.image(0), ContinuousBandit.image(1)])
    policy = learner.policy()
    assert isinstance(policy, SquashedGaussianPolicy) and policy.mode == "deterministic"
    best = policy.act(images, {})
    assert np.abs(best - BEST).max() < 0.1, best
    assert np.array_equal(best, policy.act(images, {}))  # deterministic
    assert np.isfinite(metrics["policy/alpha"]) and metrics["policy/alpha"] > 0


def save_and_load(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location="cpu", weights_only=False)


@pytest.mark.unit
def test_a_resumed_sac_continues_exactly_like_an_uninterrupted_one():
    short = dict(total_timesteps=4 * 300, learning_starts=200)
    first = sac(seed=3, **short)
    for _ in range(3):  # past learning_starts
        first.step()
    state = save_and_load(first.snapshot())
    assert state["algorithm"] == "sac" and "log_alpha" in state
    while not first.finished:
        first.step()

    second = sac(seed=42, **short)
    second.restore(state)
    while not second.finished:
        second.step()

    assert second.global_step == first.global_step and second.updates == first.updates
    assert unchanged(snapshot(first.net), second.net)
    assert unchanged(snapshot(first.target), second.target)
    assert second.alpha.item() == first.alpha.item()


@pytest.fixture
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


@pytest.mark.integration
@pytest.mark.envdep
def test_sac_trains_on_the_simulator_with_two_dimensional_actions(headless):
    from contextlib import closing

    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.config.spec import WrapperRef
    from carlabev_lab.envs.factory import build_vector_env, replay_frame_stack
    from carlabev_lab.envs.protocols import build_protocol

    spec = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    env = spec.env.model_copy(
        update={
            "max_episode_duration_s": 1.0,
            "vector": "sync",
            "action_profile_id": "continuous_gsb_v1",
            "wrappers": [WrapperRef(target="carlabev_lab.envs.actions:Continuous2D")],
        }
    )
    envs = build_vector_env(env, num_envs=2, seed=0)
    with closing(envs):
        context = TrainContext(
            np.random.default_rng(0),
            "cpu",
            envs=envs,
            protocol=build_protocol(spec.train, seed=0, key="t", num_envs=2),
            frame_stack=replay_frame_stack(env),
        )
        learner = SAC(
            SAC.Params(
                total_timesteps=2 * 40,
                buffer_frames=2 * 100,
                batch_size=4,
                learning_starts=2 * 10,
                train_every_env_steps=2,
                steps_per_iteration=20,
                channels=[8, 16, 16],
                fc_size=32,
                hidden=32,
            ),
            context,
        )
        while not learner.finished:
            metrics = learner.step()
        obs, _ = envs.reset(
            seed=[0, 1], options={"reset_mask": np.ones(2, bool), "per_slot": [{}, {}]}
        )
        actions = learner.policy().act(obs, {})

    assert learner.net.config["actions"] == 2 and learner.target_entropy == -2.0
    assert learner.updates == (80 - 20) // 2 + 1
    assert np.isfinite(metrics["loss/critic"]) and np.isfinite(metrics["loss/actor"])
    assert actions.shape == (2, 2) and np.all(np.abs(actions) <= 1.0)
