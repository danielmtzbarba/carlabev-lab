"""CarlaBEV 0.9.0 vector env with `info` that Gymnasium can aggregate.

Keys such as the collision actor id are an int in one env and None in another,
which fails when the vector env merges them.
"""

import gymnasium as gym
from CarlaBEV.config import validate_run_config
from CarlaBEV.envs import make_carlabev_env


def _without_none(value):
    if not isinstance(value, dict):
        return value
    return {k: _without_none(v) for k, v in value.items() if v is not None}


class DropNoneInfo(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, _without_none(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, _without_none(info)


def _wrapped(thunk):
    return lambda: DropNoneInfo(thunk())


def make_env(cfg, eval: bool = False) -> gym.vector.VectorEnv:
    validate_run_config(cfg)
    return gym.vector.SyncVectorEnv(
        [_wrapped(make_carlabev_env(i, cfg, eval)) for i in range(cfg.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )
