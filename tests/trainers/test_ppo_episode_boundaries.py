from types import SimpleNamespace

import numpy as np
import pytest
import torch

import src.trainers.ppo as ppo


class ValueFromObservation(torch.nn.Module):
    is_continuous = False
    backbone = SimpleNamespace(in_channels=3)

    def __init__(self):
        super().__init__()
        self.logprob = torch.nn.Parameter(torch.zeros(()))

    def get_value(self, obs):
        return obs.flatten(start_dim=1)[:, :1]

    def get_action_and_value(self, obs, action=None):
        if action is None:
            action = torch.zeros(len(obs), dtype=torch.long, device=obs.device)
        return (
            action,
            self.logprob.expand(len(obs)),
            obs.new_zeros(len(obs)),
            self.get_value(obs),
        )


@pytest.mark.integration
@pytest.mark.parametrize("time_limit", [False, True], ids=["termination", "truncation"])
def test_ppo_episode_boundary_learning_target(
    time_limit,
    monkeypatch,
    tiny_cfg,
    discrete_env,
    dummy_logger,
    fixed_eval_payload,
    tmp_workdir,
    protocol_sampler,
):
    tiny_cfg.ppo.num_steps = 2
    tiny_cfg.ppo.total_timesteps = 4
    tiny_cfg.ppo.gamma = 0.5
    tiny_cfg.ppo.gae_lambda = 1.0
    tiny_cfg.ppo.norm_adv = False

    original_reset, original_step = discrete_env.reset, discrete_env.step
    steps = 0

    def reset(seed=None, options=None):
        obs, info = original_reset(seed=seed, options=options)
        return np.full_like(obs, 8 if steps else 2), info

    def step(actions):
        nonlocal steps
        obs, reward, terminated, truncated, info = original_step(actions)
        steps += 1
        if steps == 1 and time_limit:
            terminated, truncated = truncated, terminated
            info["episode_info"]["termination"][:] = "timeout"
        return np.full_like(obs, 4), reward, terminated, truncated, info

    monkeypatch.setattr(discrete_env, "reset", reset)
    monkeypatch.setattr(discrete_env, "step", step)
    monkeypatch.setattr(
        ppo, "build_train_protocol_sampler", lambda _cfg: protocol_sampler
    )
    monkeypatch.setattr(ppo, "evaluate_ppo", lambda *args, **kwargs: fixed_eval_payload)
    monkeypatch.setattr(ppo.RewardNormalizer, "normalize", lambda self, reward: reward)

    agent = ValueFromObservation()
    optimizer = torch.optim.SGD(agent.parameters(), lr=0.0)
    monkeypatch.setattr(
        ppo,
        "build_agent",
        lambda *args: SimpleNamespace(agent=agent, optimizer=optimizer),
    )
    gradients = []
    agent.logprob.register_hook(lambda grad: gradients.append(grad.item()))

    ppo.train_ppo(tiny_cfg, discrete_env, dummy_logger, device="cpu")

    # At ratio 1 the policy gradient is the negative mean advantage.
    # Step 1 must use the final value 4 only for truncation and must never
    # carry the second episode's advantage back across the reset.
    first_advantage = 1 + (0.5 * 4 if time_limit else 0) - 2
    second_advantage = 1 - 8
    assert gradients == pytest.approx([-(first_advantage + second_advantage) / 2])
