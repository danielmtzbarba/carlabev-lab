import gymnasium as gym
import numpy as np
import pytest
import torch

from carlabev_lab.models.actor_critic import build_actor_critic, model_config


@pytest.mark.unit
@pytest.mark.parametrize(
    ("obs_shape", "high", "dtype"),
    [
        ((24, 64, 64), 1.0, np.float32),
        ((24, 96, 96), 1.0, np.float32),
        ((24, 128, 128), 1.0, np.float32),
        ((4, 96, 96), 255, np.uint8),
        ((8, 64, 64), 1.0, np.float32),
    ],
)
@pytest.mark.parametrize(
    "action_space",
    [
        gym.spaces.Discrete(9),
        gym.spaces.Discrete(30),
        gym.spaces.Box(
            low=np.array([0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        ),
    ],
    ids=["discrete9", "discrete30", "continuous3"],
)
def test_actor_critic_forward_and_backward_across_shapes(
    obs_shape, high, dtype, action_space
):
    obs_space = gym.spaces.Box(0, high, obs_shape, dtype=dtype)
    cfg = model_config(obs_space, action_space, channels=[8, 16, 16], features=32)
    model = build_actor_critic(cfg)

    batch = torch.zeros((2, *obs_shape), dtype=torch.float32)
    raw, env_action, log_prob, entropy, value = model.act(batch)
    assert log_prob.shape == (2,)
    assert entropy.shape == (2,)
    assert value.shape == (2,)
    if hasattr(action_space, "n"):
        assert env_action.shape == (2,)
    else:
        assert env_action.shape == (2, 3)
        assert (env_action[:, 0] >= 0).all() and (env_action[:, 0] <= 1).all()
        assert (env_action[:, 1] >= -1).all() and (env_action[:, 1] <= 1).all()
        assert (env_action[:, 2] >= 0).all() and (env_action[:, 2] <= 1).all()

    _, det_action, _, _, _ = model.act(batch, deterministic=True)
    assert det_action.shape == env_action.shape

    loss = -(log_prob.mean() + entropy.mean()) + value.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.unit
def test_input_scaling_is_fixed_by_observation_space_not_batch():
    rgb_space = gym.spaces.Box(0, 255, (4, 96, 96), dtype=np.uint8)
    mask_space = gym.spaces.Box(0.0, 1.0, (24, 96, 96), dtype=np.float32)
    action_space = gym.spaces.Discrete(9)

    rgb_cfg = model_config(rgb_space, action_space, channels=[8, 16, 16], features=32)
    mask_cfg = model_config(mask_space, action_space, channels=[8, 16, 16], features=32)
    assert rgb_cfg["scale"] == pytest.approx(1.0 / 255.0)
    assert mask_cfg["scale"] == 1.0

    torch.manual_seed(0)
    model = build_actor_critic(rgb_cfg)
    dark = torch.full((1, 4, 96, 96), 1.0, dtype=torch.float32)
    bright = torch.full((1, 4, 96, 96), 255.0, dtype=torch.float32)

    with torch.no_grad():
        val_alone = model.value(dark)
        val_mixed = model.value(torch.cat([dark, bright], dim=0))[:1]
        act_alone = model.act(dark, deterministic=True)[1]
        act_mixed = model.act(torch.cat([dark, bright], dim=0), deterministic=True)[1][
            :1
        ]

    assert torch.allclose(val_alone, val_mixed, atol=1e-6)
    assert torch.equal(act_alone, act_mixed)


def beta_model(low=(-1.0, -1.0), high=(1.0, 1.0)):
    space = gym.spaces.Box(np.array(low, np.float32), np.array(high, np.float32))
    obs_space = gym.spaces.Box(0.0, 1.0, (4, 64, 64), np.float32)
    cfg = model_config(
        obs_space, space, channels=[8, 16, 16], features=32, continuous_head="beta"
    )
    return build_actor_critic(cfg), cfg


@pytest.mark.unit
def test_beta_head_log_prob_entropy_and_bounds():
    torch.manual_seed(0)
    model, cfg = beta_model(low=(-1.0, 0.0), high=(1.0, 2.0))
    assert cfg["kind"] == "beta" and cfg["actions"] == 2
    obs = torch.rand(16, 4, 64, 64)
    raw, action, log_prob, entropy, _ = model.act(obs)

    low, span = torch.tensor([-1.0, 0.0]), torch.tensor([2.0, 2.0])
    assert ((raw > 0) & (raw < 1)).all()
    torch.testing.assert_close(action, low + span * raw)
    dist = model.distribution(model.encoder(obs))
    torch.testing.assert_close(log_prob, dist.log_prob(raw).sum(-1) - span.log().sum())
    torch.testing.assert_close(entropy, dist.entropy().sum(-1) + span.log().sum())

    # Re-evaluating a stored action gives the same log-probability (PPO ratio 1).
    _, _, again, _, _ = model.act(obs, raw_action=raw)
    torch.testing.assert_close(again, log_prob)


@pytest.mark.unit
def test_beta_head_deterministic_action_is_the_mode():
    torch.manual_seed(1)
    model, _ = beta_model()
    obs = torch.rand(8, 4, 64, 64)
    raw, action, _, _, _ = model.act(obs, deterministic=True)
    dist = model.distribution(model.encoder(obs))
    alpha, beta = dist.concentration1, dist.concentration0
    assert (alpha > 1).all() and (beta > 1).all()  # softplus + 1
    torch.testing.assert_close(raw, (alpha - 1) / (alpha + beta - 2))
    torch.testing.assert_close(action, 2 * raw - 1)
    # Freshly initialised, the policy is centred: no steering, no acceleration.
    assert action.abs().max() < 0.05


@pytest.mark.unit
def test_beta_head_stays_finite_at_the_bounds_and_has_gradients():
    model, _ = beta_model()
    obs = torch.rand(4, 4, 64, 64)
    edges = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    _, action, log_prob, entropy, value = model.act(obs, raw_action=edges)
    assert torch.isfinite(log_prob).all()
    loss = -(log_prob.mean() + entropy.mean()) + value.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


@pytest.mark.unit
def test_heads_are_paired_with_matching_action_spaces():
    obs_space = gym.spaces.Box(0.0, 1.0, (4, 64, 64), np.float32)
    with pytest.raises(ValueError, match="needs a continuous action space"):
        model_config(
            obs_space,
            gym.spaces.Discrete(30),
            channels=[8],
            features=8,
            continuous_head="beta",
        )
    two_d = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    with pytest.raises(ValueError, match="for \\(gas, steer, brake\\)"):
        model_config(obs_space, two_d, channels=[8], features=8)


@pytest.mark.unit
def test_checkpoints_from_before_the_beta_head_still_load():
    obs_space = gym.spaces.Box(0.0, 1.0, (4, 64, 64), np.float32)
    gsb = gym.spaces.Box(
        np.array([0.0, -1.0, 0.0], np.float32), np.array([1.0, 1.0, 1.0], np.float32)
    )
    cfg = model_config(obs_space, gsb, channels=[8, 16, 16], features=32)
    assert cfg["kind"] == "squashed_gaussian"
    old = dict(cfg, kind="continuous")  # the name older checkpoints carry
    assert type(build_actor_critic(old)) is type(build_actor_critic(cfg))
