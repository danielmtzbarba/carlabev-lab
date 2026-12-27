import io
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from carlabev_lab.algorithms.sac_discrete import SACDiscrete, discrete_soft_targets
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.policies.categorical import CategoricalPolicy
from test_dqn import Bandit, Protocol, one_torch_thread  # noqa: F401 (autouse fixture)

ROOT = Path(__file__).resolve().parents[2]


def learner(seed=0, envs=None, **params):
    defaults = dict(
        total_timesteps=4 * 600,
        buffer_frames=4 * 600,
        batch_size=64,
        learning_starts=200,
        train_every_env_steps=1,
        steps_per_iteration=50,
        actor_lr=1e-3,
        critic_lr=1e-3,
        alpha_lr=1e-3,
        channels=[4, 8, 8],
        fc_size=16,
        hidden=32,
    )
    envs = envs or Bandit()
    torch.manual_seed(seed)
    context = TrainContext(
        np.random.default_rng(seed), "cpu", envs=envs, protocol=Protocol(envs.num_envs)
    )
    return SACDiscrete(SACDiscrete.Params(**{**defaults, **params}), context)


@pytest.mark.unit
def test_discrete_soft_targets_match_a_hand_computed_example():
    probs = torch.tensor([[0.5, 0.5], [0.25, 0.75]])
    targets = discrete_soft_targets(
        rewards=torch.tensor([1.0, 1.0]),
        terminated=torch.tensor([0.0, 1.0]),
        next_probs=probs,
        next_log_probs=probs.log(),
        next_q1=torch.tensor([[4.0, 9.0], [2.0, 2.0]]),
        next_q2=torch.tensor([[6.0, 3.0], [8.0, 1.0]]),
        alpha=0.5,
        gamma=0.5,
    )
    # min Q = [4, 3]; soft value = sum_a pi(a) (min Q(a) - 0.5 log pi(a)).
    value = 0.5 * (4 - 0.5 * math.log(0.5)) + 0.5 * (3 - 0.5 * math.log(0.5))
    assert targets.tolist() == pytest.approx([1.0 + 0.5 * value, 1.0])


@pytest.mark.unit
def test_target_entropy_defaults_to_a_fraction_of_the_uniform_policy():
    assert learner().target_entropy == pytest.approx(0.98 * math.log(3))
    assert learner(target_entropy_ratio=0.5).target_entropy == pytest.approx(
        0.5 * math.log(3)
    )
    assert learner(target_entropy=0.2).target_entropy == 0.2


@pytest.mark.unit
def test_sac_discrete_refuses_continuous_actions():
    box = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    with pytest.raises(ValueError, match="use sac for continuous"):
        learner(envs=Bandit(actions=box))


def batch_for(algo):
    obs = torch.as_tensor(algo.envs.obs())
    return {
        "obs": obs,
        "next_obs": obs,
        "actions": torch.zeros(4, dtype=torch.long),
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
    algo = learner()
    net = algo.net
    encoder, critic, actor = (
        snapshot(net.encoder),
        snapshot(net.q1),
        snapshot(net.actor),
    )
    features, _ = algo.critic_step(batch_for(algo))
    assert not unchanged(encoder, net.encoder) and not unchanged(critic, net.q1)
    assert unchanged(actor, net.actor)

    encoder, critic = snapshot(net.encoder), snapshot(net.q1)
    algo.actor_step(features)
    assert unchanged(encoder, net.encoder) and unchanged(critic, net.q1)
    assert not unchanged(actor, net.actor)


@pytest.mark.unit
def test_the_actor_moves_towards_the_action_the_smaller_critic_values_most():
    algo = learner(init_alpha=0.01, actor_lr=0.05)
    net = algo.net
    with torch.no_grad():  # q1 prefers action 2, q2 (the smaller) prefers action 1
        for critic, values in ((net.q1, [0.0, 5.0, 9.0]), (net.q2, [0.0, 5.0, -9.0])):
            critic.net[-1].weight.zero_()
            critic.net[-1].bias.copy_(torch.tensor(values))
    features = net.encoder(torch.as_tensor(algo.envs.obs())).detach()
    before = net.policy(features)[0][:, 1].mean().item()
    for _ in range(50):
        algo.actor_step(features)
    probs = net.policy(features)[0]
    assert probs[:, 1].mean().item() > max(before, 0.9)


@pytest.mark.unit
def test_alpha_is_given_the_policy_entropy_exactly():
    """The actor step hands the alpha step the expected log-probability under
    the policy, i.e. minus its entropy, computed before the actor moves."""
    algo = learner()
    features = algo.net.encoder(torch.as_tensor(algo.envs.obs())).detach()
    with torch.no_grad():
        probs, log_probs = algo.net.policy(features)
        expected = (probs * log_probs).sum(-1)
    given, metrics = algo.actor_step(features)
    assert torch.allclose(given, expected)
    assert metrics["policy/entropy"] == pytest.approx(-expected.mean().item())


@pytest.mark.unit
def test_sac_discrete_learns_the_action_values_of_a_contextual_bandit():
    algo = learner()
    while not algo.finished:
        metrics = algo.step()
    images = torch.as_tensor(np.stack([Bandit.image(0), Bandit.image(1)]))
    with torch.no_grad():
        features = algo.net.encoder(images)
        values = algo.net.min_q(features)
    # One-step episodes: Q(s, a) is the reward, with no entropy term.
    expected = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert torch.allclose(values, expected, atol=0.15), values
    policy = algo.policy()
    assert isinstance(policy, CategoricalPolicy) and policy.mode == "deterministic"
    assert policy.act(images.numpy(), {}).tolist() == [0, 1]
    assert np.isfinite(metrics["policy/alpha"]) and metrics["policy/entropy"] > 0


def save_and_load(state):
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    return torch.load(buffer, map_location="cpu", weights_only=False)


@pytest.mark.unit
def test_a_resumed_sac_discrete_continues_exactly_like_an_uninterrupted_one():
    short = dict(total_timesteps=4 * 300, learning_starts=200)
    first = learner(seed=3, **short)
    for _ in range(3):
        first.step()
    state = save_and_load(first.snapshot())
    assert (
        state["algorithm"] == "sac_discrete"
        and state["model_config"]["kind"] == "sac_discrete"
    )
    while not first.finished:
        first.step()

    second = learner(seed=42, **short)
    second.restore(state)
    while not second.finished:
        second.step()

    assert second.global_step == first.global_step and second.updates == first.updates
    assert unchanged(snapshot(first.net), second.net)
    assert unchanged(snapshot(first.target), second.target)
    assert second.alpha.item() == first.alpha.item()


@pytest.mark.unit
def test_the_policy_is_argmax_when_deterministic_and_samples_otherwise():
    algo = learner()
    images = np.stack([Bandit.image(0)] * 200)
    deterministic = CategoricalPolicy(algo.net, "p")
    assert len(set(deterministic.act(images, {}).tolist())) == 1
    stochastic = CategoricalPolicy(algo.net, "p", deterministic=False)
    assert stochastic.mode == "stochastic"
    assert set(stochastic.act(images, {}).tolist()) == {0, 1, 2}  # untrained: ~uniform


@pytest.fixture
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


@pytest.mark.integration
@pytest.mark.envdep
def test_sac_discrete_trains_on_the_simulator_with_thirty_actions(headless):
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
        algo = SACDiscrete(
            SACDiscrete.Params(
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
        while not algo.finished:
            metrics = algo.step()
        obs, _ = envs.reset(
            seed=[0, 1], options={"reset_mask": np.ones(2, bool), "per_slot": [{}, {}]}
        )
        actions = algo.policy().act(obs, {})

    assert algo.net.config["actions"] == 30
    assert algo.target_entropy == pytest.approx(0.98 * math.log(30))
    assert algo.updates == (80 - 20) // 2 + 1
    assert np.isfinite(metrics["loss/critic"]) and np.isfinite(metrics["loss/actor"])
    assert actions.shape == (2,) and np.all((actions >= 0) & (actions < 30))
