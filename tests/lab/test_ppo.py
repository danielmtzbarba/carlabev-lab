import numpy as np
import pytest
import torch

import carlabev_lab.algorithms.ppo as ppo
from carlabev_lab.core.algorithm import TrainContext


class ValueFromObservation(torch.nn.Module):
    config: dict = {}

    def __init__(self):
        super().__init__()
        self.logprob = torch.nn.Parameter(torch.zeros(()))

    def value(self, obs):
        return obs.flatten(start_dim=1)[:, 0]

    def act(self, obs, raw_action=None, deterministic=False):
        action = torch.zeros(len(obs), dtype=torch.long)
        logprob = self.logprob.expand(len(obs))
        return action, action, logprob, obs.new_zeros(len(obs)), self.value(obs)


class Env:
    """Observations 2, then 4 at the end of the first episode, then 8 after reset."""

    num_envs = 1

    def __init__(self, time_limit):
        import gymnasium as gym

        self.single_observation_space = gym.spaces.Box(0, 8, (1,), np.float32)
        self.single_action_space = gym.spaces.Discrete(2)
        self.time_limit = time_limit
        self.steps = self.resets = 0

    def reset(self, seed=None, options=None):
        self.resets += 1
        return np.full((1, 1), 2 if self.resets == 1 else 8, np.float32), {}

    def step(self, actions):
        self.steps += 1
        first = np.array([self.steps == 1])
        terminated = first & (not self.time_limit)
        truncated = first & self.time_limit
        episode = {"return": [0.0], "length": [1], "termination": ["x"]}
        obs = np.full((1, 1), 4, np.float32)
        info = {"episode_info": episode}
        return obs, np.ones(1), terminated, truncated, info


class Protocol:
    def reset_args(self, mask):
        return [0], {}

    def update(self, mean_return):
        pass


@pytest.mark.parametrize("time_limit", [False, True], ids=["termination", "truncation"])
def test_episode_boundary_learning_target(time_limit, monkeypatch):
    monkeypatch.setattr(ppo, "build_actor_critic", lambda _: ValueFromObservation())
    monkeypatch.setattr(ppo, "model_config", lambda *a, **k: {})
    params = ppo.PPO.Params(
        total_timesteps=2,
        num_steps=2,
        num_minibatches=1,
        update_epochs=1,
        learning_rate=0.0,
        gamma=0.5,
        gae_lambda=1.0,
        norm_adv=False,
    )
    context = TrainContext(
        np.random.default_rng(0), "cpu", envs=Env(time_limit), protocol=Protocol()
    )
    algorithm = ppo.PPO(params, context)
    gradients = []
    algorithm.model.logprob.register_hook(lambda g: gradients.append(g.item()))

    algorithm.step()

    # At ratio 1 the policy gradient is the negative mean advantage. Step 1 uses the
    # final value 4 only on truncation, and never takes anything from step 2.
    first = 1 + (0.5 * 4 if time_limit else 0) - 2
    second = 1 + 0.5 * 4 - 8
    assert gradients == pytest.approx([-(first + second) / 2])
