import gymnasium as gym
import numpy as np
import pytest

from src.utils.vector_env import DropNoneInfo


class CollisionEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, (1,))
    action_space = gym.spaces.Discrete(2)

    def __init__(self, actor_id):
        self.actor_id = actor_id

    def reset(self, *, seed=None, options=None):
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        info = {"collision": {"actor_id": self.actor_id}}
        return np.zeros(1, dtype=np.float32), 0.0, False, False, info


@pytest.mark.unit
def test_vector_env_merges_info_that_is_none_in_only_some_envs():
    envs = gym.vector.SyncVectorEnv(
        [lambda i=i: DropNoneInfo(CollisionEnv(i)) for i in (5, None)]
    )
    envs.reset()

    info = envs.step(np.array([0, 0]))[-1]

    assert info["collision"]["_actor_id"].tolist() == [True, False]
