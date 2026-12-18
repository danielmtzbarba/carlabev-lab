from collections import deque
from collections.abc import Iterator, Sequence

import numpy as np

from carlabev_lab.core.policy import Policy
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.evaluation.episodes import Episode

COMFORT = (
    "mean_abs_accel_long",
    "mean_abs_accel_lat",
    "mean_abs_jerk_long",
    "mean_abs_jerk_lat",
    "mean_abs_yaw_rate",
    "mean_abs_yaw_acc",
    "comfort_violation_rate",
    "harsh_brake_rate",
)
MOVING_ACTORS = ("vehicle", "pedestrian")


def _value(info: dict, key: str, slot: int, default=None):
    """Entry of a vector info dict, where `_key` marks the slots that reported it."""
    if key not in info or not info.get(f"_{key}", np.ones(slot + 1, bool))[slot]:
        return default
    return info[key][slot]


def _infractions(info: dict, episode: dict, slot: int) -> dict[str, int]:
    found = {}
    termination = str(episode["termination"][slot])
    if termination == "collision":
        actor = _value(info.get("collision", {}), "collided", slot)
        kind = actor if actor in MOVING_ACTORS else "static"
        found[f"collision_{kind}"] = 1
    if termination == "max_actions":
        found["timeout"] = 1
    if termination in ("off_road", "out_of_bounds"):
        found[termination] = 1
    red = int(_value(episode, "red_light_violations", slot, 0))
    if red:
        found["red_light"] = red
    return found


def evaluate(
    policy: Policy,
    envs,
    episodes: Sequence[Episode],
    *,
    run_id: str,
    seed: int,
    checkpoint_step: int,
) -> Iterator[EpisodeRecord]:
    """Play every listed episode exactly once, independent of the number of envs."""
    pending = deque(episodes)
    num_envs = envs.num_envs
    playing: list[Episode | None] = [None] * num_envs
    assigned: list[Episode] = [episodes[0]] * num_envs
    scenes: list[str] = [""] * num_envs
    obs, info = None, {}

    def refill(mask):
        nonlocal obs
        for slot in np.flatnonzero(mask):
            playing[slot] = pending.popleft() if pending else None
            # An idle slot still has to be reset before it can be stepped again.
            assigned[slot] = playing[slot] or assigned[slot]
        options = [e.options if mask[i] else {} for i, e in enumerate(assigned)]
        obs, reset_info = envs.reset(
            seed=[e.seed for e in assigned],
            options={"reset_mask": mask.copy(), "per_slot": options},
        )
        for slot in np.flatnonzero(mask):
            descriptor = reset_info.get("scene_descriptor", {})
            scenes[slot] = str(_value(descriptor, "scene_key", slot, ""))
        policy.reset(mask)

    refill(np.ones(num_envs, dtype=bool))
    while any(playing):
        obs, _, terminated, truncated, info = envs.step(policy.act(obs, info))
        done = np.asarray(terminated) | np.asarray(truncated)
        if not done.any():
            continue
        summary = info["episode_info"]
        for slot in np.flatnonzero(done):
            item = playing[slot]
            if item is None:
                continue
            yield EpisodeRecord(
                run_id=run_id,
                episode=item.index,
                seed=seed,
                checkpoint_step=checkpoint_step,
                policy_id=policy.policy_id,
                policy_mode=policy.mode,
                suite=item.suite,
                scenario=item.scenario,
                variant="",
                split="evaluation",
                scene_key=scenes[slot],
                termination=str(summary["termination"][slot]),
                terminated=bool(terminated[slot]),
                truncated=bool(truncated[slot]),
                episode_return=float(summary["return"][slot]),
                length=int(summary["length"][slot]),
                route_length_m=float(_value(summary, "len_ego_route", slot, 0.0)),
                route_completion=1.0
                if summary["termination"][slot] == "success"
                else float(_value(info, "route_progress", slot, 0.0)),
                infractions=_infractions(info, summary, slot),
                comfort={k: float(_value(summary, k, slot, 0.0)) for k in COMFORT},
            )
        refill(done)
