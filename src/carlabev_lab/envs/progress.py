"""Route completion as distance travelled along the route.

CarlaBEV 0.9.0 derives its `final_progress` from the straight-line distance to the
goal, which is well above zero at the start of a curved route.
"""

import gymnasium as gym
from CarlaBEV.src.deeprl.carl_reward_fn import (
    compute_route_progress,
    cumulative_lengths,
)


class RouteProgress(gym.Wrapper):
    """Adds `info["route_progress"]` in [0, 1], which never decreases in an episode."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        scene = self.env.unwrapped.map
        self._mpp = self.env.unwrapped.units.metric.meters_per_pixel
        self._route = [(x * self._mpp, y * self._mpp) for x, y in zip(*scene.route)]
        self._lengths = cumulative_lengths(self._route)
        self._best = 0.0
        return obs, self._with_progress(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self._with_progress(info)

    def _with_progress(self, info):
        x, y = self.env.unwrapped.map.hero.state_m[:2]
        travelled = compute_route_progress(x, y, self._route, self._lengths)
        total = self._lengths[-1]
        progress = float(travelled / total) if total > 0 else 0.0
        self._best = max(self._best, min(progress, 1.0))
        return {**info, "route_progress": self._best}
