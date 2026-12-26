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


@pytest.mark.unit
def test_ppo_reward_modes_clip_vs_normalize():
    import gymnasium as gym

    class DummyEnv:
        num_envs = 2
        single_observation_space = gym.spaces.Box(0.0, 1.0, (4, 64, 64), np.float32)
        single_action_space = gym.spaces.Discrete(4)

    base = dict(total_timesteps=16, num_steps=4, channels=[8, 16, 16], fc_size=16)
    clip_algo = ppo.PPO(
        ppo.PPO.Params(**base, reward="clip"),
        TrainContext(
            np.random.default_rng(0), "cpu", envs=DummyEnv(), protocol=Protocol()
        ),
    )
    norm_algo = ppo.PPO(
        ppo.PPO.Params(**base, reward="normalize"),
        TrainContext(
            np.random.default_rng(0), "cpu", envs=DummyEnv(), protocol=Protocol()
        ),
    )

    raw = np.array([5.0, -3.0], dtype=np.float32)
    done = np.array([False, True])
    np.testing.assert_allclose(clip_algo._reward(raw, done), [1.0, -1.0])
    assert clip_algo.return_stats.count == 0

    scaled = norm_algo._reward(raw, done)
    assert norm_algo.return_stats.count == 2
    assert norm_algo.discounted[1] == 0.0
    assert np.isfinite(scaled).all() and (np.abs(scaled) <= 10.0).all()


@pytest.mark.unit
@pytest.mark.parametrize("normalize_returns", [False, True])
def test_ppo_value_scaling_is_consistent_in_update(normalize_returns, monkeypatch):
    monkeypatch.setattr(ppo, "build_actor_critic", lambda _: ValueFromObservation())
    monkeypatch.setattr(ppo, "model_config", lambda *a, **k: {})
    params = ppo.PPO.Params(
        total_timesteps=4,
        num_steps=2,
        num_minibatches=1,
        update_epochs=1,
        learning_rate=0.0,
        gamma=0.5,
        gae_lambda=1.0,
        norm_adv=False,
        normalize_returns=normalize_returns,
    )
    algorithm = ppo.PPO(
        params,
        TrainContext(
            np.random.default_rng(0), "cpu", envs=Env(False), protocol=Protocol()
        ),
    )

    metrics = algorithm.step()
    assert np.isfinite(metrics["loss/value"])
    assert np.isfinite(metrics["loss/policy"])
    if normalize_returns:
        assert algorithm.value_stats.count == 2
    else:
        assert algorithm.value_stats.count == 0


class Bandit:
    """One-step episodes; reward is highest at action TARGET (2D, in [-1, 1])."""

    TARGET = np.array([0.6, -0.4], np.float32)

    def __init__(self, num_envs=8):
        import gymnasium as gym

        self.num_envs = num_envs
        self.single_observation_space = gym.spaces.Box(
            0.0, 1.0, (4, 64, 64), np.float32
        )
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.obs = np.full((num_envs, 4, 64, 64), 0.5, np.float32)

    def reset(self, seed=None, options=None):
        return self.obs, {}

    def step(self, actions):
        reward = 1.0 - np.abs(np.asarray(actions) - self.TARGET).sum(axis=1)
        done = np.ones(self.num_envs, dtype=bool)
        episode = {
            "return": reward.tolist(),
            "length": [1] * self.num_envs,
            "termination": ["success"] * self.num_envs,
        }
        info = {"episode_info": episode}
        return self.obs, reward, done, np.zeros(self.num_envs, bool), info


@pytest.mark.unit
def test_ppo_with_beta_head_moves_towards_the_rewarded_action():
    torch.manual_seed(0)
    envs = Bandit()
    algo = ppo.PPO(
        ppo.PPO.Params(
            total_timesteps=8 * 64 * 25,
            num_steps=64,
            num_minibatches=2,
            update_epochs=4,
            learning_rate=3e-3,
            channels=[8, 16, 16],
            fc_size=32,
            continuous_head="beta",
            reward="clip",
            target_kl=None,
        ),
        TrainContext(np.random.default_rng(0), "cpu", envs=envs, protocol=Protocol()),
    )
    obs = torch.as_tensor(envs.obs[:1])
    start = algo.model.act(obs, deterministic=True)[1][0].detach().numpy()
    while not algo.finished:
        algo.step()
    end = algo.model.act(obs, deterministic=True)[1][0].detach().numpy()

    distance = np.abs(start - Bandit.TARGET).sum()
    assert np.abs(end - Bandit.TARGET).sum() < 0.5 * distance
