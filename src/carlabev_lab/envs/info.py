"""CarlaBEV 0.9.0 reports keys that are None in some envs only, which Gymnasium cannot merge.

Remove once danielmtzbarba/carlabev-env#13 is released.
"""

import gymnasium as gym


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
