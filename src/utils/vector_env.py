"""Vector env for the legacy trainer and evaluator."""

import gymnasium as gym
from CarlaBEV.config import validate_run_config
from CarlaBEV.envs import make_carlabev_env

from carlabev_lab.envs.info import DropNoneInfo


def _wrapped(thunk):
    return lambda: DropNoneInfo(thunk())


def make_env(cfg, eval: bool = False) -> gym.vector.VectorEnv:
    validate_run_config(cfg)
    return gym.vector.SyncVectorEnv(
        [_wrapped(make_carlabev_env(i, cfg, eval)) for i in range(cfg.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )
