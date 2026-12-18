"""Same seed and same transitions must give the same weights as the legacy PPO."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import src.trainers.ppo as legacy
from carlabev_lab.algorithms.ppo import PPO
from carlabev_lab.core.algorithm import TrainContext

STEPS = 16


class Env:
    """Deterministic in the actions, with both kinds of episode end."""

    num_envs = 2

    def __init__(self, action_space):
        import gymnasium as gym

        self.single_observation_space = gym.spaces.Box(0, 1, (3, 96, 96), np.float32)
        self.single_action_space = action_space
        self.observation_space = self.single_observation_space
        self.t = 0

    def _obs(self, bonus=0.0):
        level = (0.05 * self.t + 0.1 * bonus) % 1.0
        obs = np.full((2, 3, 96, 96), level, dtype=np.float32)
        obs[1] *= 0.5
        return obs

    def reset(self, seed=None, options=None):
        return self._obs(), {}

    def step(self, actions):
        self.t += 1
        bonus = np.asarray(actions, dtype=np.float32).reshape(2, -1).mean(1)
        terminated = np.array([self.t % 5 == 0, False])
        truncated = np.array([False, self.t % 7 == 0])
        episode = {
            "return": np.ones(2),
            "length": np.ones(2, int),
            "termination": np.array(["success", "max_actions"]),
        }
        reward = 0.3 * bonus + np.array([0.1, -0.2])
        return (
            self._obs(bonus[0]),
            reward,
            terminated,
            truncated,
            {"episode_info": episode},
        )

    def close(self):
        pass


class Protocol:
    def reset_args(self, mask):
        return [0, 1], {}

    def update(self, mean_return):
        pass


def spaces():
    import gymnasium as gym

    return {
        "discrete": gym.spaces.Discrete(5),
        "continuous": gym.spaces.Box(
            np.array([0.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.0]), dtype=np.float32
        ),
    }


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["discrete", "continuous"])
def test_weights_match_legacy_ppo(
    kind, monkeypatch, tiny_cfg, dummy_logger, fixed_eval_payload, tmp_workdir
):
    settings = dict(
        total_timesteps=STEPS * 2 * 3,
        num_steps=STEPS,
        num_minibatches=1,
        update_epochs=2,
        channels=[8, 16, 16],
        fc_size=32,
        learning_rate=0.05,
    )
    for name, value in settings.items():
        setattr(tiny_cfg.ppo, name, value)
    sampler = SimpleNamespace(
        initial_options=lambda n: {},
        initial_reset_seeds=lambda n: [0] * n,
        next_options=lambda **k: {},
        next_reset_seeds=lambda mask: [0] * len(mask),
    )
    # Adam hides gradient magnitudes; with SGD the weights are linear in them.
    sgd = torch.optim.SGD
    monkeypatch.setattr(torch.optim, "Adam", lambda p, lr, eps: sgd(p, lr))
    monkeypatch.setattr(legacy, "build_train_protocol_sampler", lambda cfg: sampler)
    monkeypatch.setattr(legacy, "evaluate_ppo", lambda *a, **k: fixed_eval_payload)
    built = {}
    original = legacy.build_agent

    def build(*args):
        built["artifacts"] = original(*args)
        return built["artifacts"]

    monkeypatch.setattr(legacy, "build_agent", build)
    torch.manual_seed(0)
    np.random.seed(0)
    legacy.train_ppo(tiny_cfg, Env(spaces()[kind]), dummy_logger, device="cpu")
    old = dict(built["artifacts"].agent.named_parameters())

    torch.manual_seed(0)
    context = TrainContext(
        rng=np.random.default_rng(0),
        device="cpu",
        envs=Env(spaces()[kind]),
        protocol=Protocol(),
    )
    ppo = PPO(PPO.Params(**settings), context)
    while not ppo.finished:
        ppo.step()

    names = {"backbone": "encoder", "actor_mean": "actor", "actor_logstd": "log_std"}
    new = dict(ppo.model.named_parameters())
    assert len(new) == len(old)
    for name, weights in old.items():
        head, _, rest = name.partition(".")
        target = ".".join(filter(None, [names.get(head, head), rest]))
        torch.testing.assert_close(new[target], weights, atol=1e-5, rtol=1e-4)
