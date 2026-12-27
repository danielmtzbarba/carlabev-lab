"""Environment-side bookkeeping shared by the online learners.

Masked resets through the train protocol, the scene key and cache hit of each
slot, rolling training-episode statistics and the rows behind `pop_episodes`.
"""

from collections import deque

import numpy as np

WINDOW = 50
"""Number of recent training episodes behind the rolling `episode/*` metrics."""

_ROLLING = (
    "returns",
    "lengths",
    "successes",
    "collisions",
    "timeouts",
    "route_completions",
)


def slot_value(mapping: dict | None, key: str, slot: int, default=None):
    """Entry of a vector info dict, where `_key` marks the slots that reported it."""
    if not mapping or key not in mapping:
        return default
    mask = mapping.get(f"_{key}")
    if mask is not None and not mask[slot]:
        return default
    return mapping[key][slot]


class EpisodeTracker:
    """Resets slots and records the training episodes they finish."""

    def __init__(self, num_envs: int):
        for name in _ROLLING:
            setattr(self, name, deque(maxlen=WINDOW))
        self.episodes: list[dict] = []
        self.slot_scene_keys: list[str | None] = [None] * num_envs
        self.slot_cache_hits: list[bool | None] = [None] * num_envs
        self.begin_iteration()

    def begin_iteration(self) -> None:
        """Start the per-iteration reset and cache counters."""
        self.resets = 0
        self.cache_observed = 0
        self.cache_hits = 0

    def reset(self, envs, protocol, mask: np.ndarray):
        """Reset the masked slots with the protocol's seeds and options."""
        mask = np.asarray(mask, dtype=bool)
        seeds, options = protocol.reset_args(mask)
        obs, reset_info = envs.reset(seed=seeds, options=options)
        info = reset_info if isinstance(reset_info, dict) else {}
        cache = info.get("scene_cache")
        descriptor = info.get("scene_descriptor")
        for slot in np.flatnonzero(mask):
            self.resets += 1
            hit = slot_value(cache, "hit", slot)
            if hit is not None:
                hit_bool = bool(hit)
                self.slot_cache_hits[slot] = hit_bool
                self.cache_observed += 1
                self.cache_hits += int(hit_bool)
            else:
                self.slot_cache_hits[slot] = None
            key = slot_value(descriptor, "scene_key", slot) or slot_value(
                cache, "scene_key", slot
            )
            self.slot_scene_keys[slot] = str(key) if key else None
        return obs

    def record(
        self,
        info: dict,
        done: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        step: int,
    ) -> None:
        """Add one row per finished slot, as the simulator reported the episode."""
        episode = info["episode_info"]
        for slot in np.flatnonzero(done):
            ret = float(episode["return"][slot])
            length = int(episode["length"][slot])
            termination = str(episode["termination"][slot])
            raw_progress = slot_value(episode, "final_progress", slot)
            route_completion = (
                float(np.clip(float(raw_progress), 0.0, 1.0))
                if raw_progress is not None
                else None
            )
            self.returns.append(ret)
            self.lengths.append(length)
            self.successes.append(float(termination == "success"))
            self.collisions.append(float(termination == "collision"))
            self.timeouts.append(float(termination == "max_actions"))
            if route_completion is not None:
                self.route_completions.append(route_completion)
            row = {
                "step": step,
                "return": ret,
                "length": length,
                "termination": termination,
                "terminated": bool(terminated[slot]),
                "truncated": bool(truncated[slot]),
            }
            if route_completion is not None:
                row["route_completion"] = route_completion
            if self.slot_scene_keys[slot] is not None:
                row["scene_key"] = self.slot_scene_keys[slot]
            if self.slot_cache_hits[slot] is not None:
                row["cache_hit"] = self.slot_cache_hits[slot]
            self.episodes.append(row)

    def mean_return(self) -> float:
        return sum(self.returns) / len(self.returns)

    def pop(self) -> list[dict]:
        episodes, self.episodes = self.episodes, []
        return episodes

    def metrics(self) -> dict[str, float]:
        """Cache counters of this iteration and the rolling episode statistics."""
        metrics: dict[str, float] = {}
        if self.resets > 0:
            metrics["cache/resets"] = float(self.resets)
        if self.cache_observed > 0:
            metrics["cache/hit_rate"] = self.cache_hits / self.cache_observed
        if self.returns:
            metrics["episode/return"] = self.mean_return()
            metrics["episode/length"] = sum(self.lengths) / len(self.lengths)
            metrics["episode/success_rate"] = sum(self.successes) / len(self.successes)
            metrics["episode/collision_rate"] = sum(self.collisions) / len(
                self.collisions
            )
            metrics["episode/timeout_rate"] = sum(self.timeouts) / len(self.timeouts)
        if self.route_completions:
            metrics["episode/route_completion"] = sum(self.route_completions) / len(
                self.route_completions
            )
        return metrics

    def state_dict(self) -> dict[str, list]:
        """The rolling windows, under the keys checkpoints have always used."""
        return {name: list(getattr(self, name)) for name in _ROLLING}

    def load_state_dict(self, state: dict) -> None:
        # Checkpoints written before some windows existed only have `returns`.
        for name in _ROLLING:
            setattr(self, name, deque(state.get(name, []), maxlen=WINDOW))
