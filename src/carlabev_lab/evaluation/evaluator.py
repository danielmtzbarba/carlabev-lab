from collections import Counter, deque
from collections.abc import Callable, Iterator, Sequence

import numpy as np

from carlabev_lab.core.policy import Policy
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.core.vector_info import replace_slots
from carlabev_lab.evaluation.episodes import Episode

Observer = Callable[[Sequence[Episode | None], np.ndarray, dict, np.ndarray], None]
"""``observer(playing, obs, info, actions)``: one call per vector step."""

METRICS_SCHEMA_VERSION = 1
SEED_KEYS = ("scene_seed", "route_seed", "traffic_seed", "variation_seed")


def _value(info: dict, key: str, slot: int, default=None):
    """Entry of a vector info dict, where `_key` marks the slots that reported it."""
    if key not in info or not info.get(f"_{key}", np.ones(slot + 1, bool))[slot]:
        return default
    return info[key][slot]


def _section(info: dict, key: str, slot: int) -> dict:
    """One slot of a nested vector info dict, keeping only the keys it reported."""
    if key not in info or not info.get(f"_{key}", np.ones(slot + 1, bool))[slot]:
        return {}
    nested = info[key]
    out = {}
    for name, values in nested.items():
        if name.startswith("_"):
            continue
        if isinstance(values, dict):
            out[name] = _section(nested, name, slot)
        elif nested.get(f"_{name}", np.ones(slot + 1, bool))[slot]:
            out[name] = values[slot]
    return out


def _metrics(info: dict) -> dict:
    metrics = info.get("metrics") or {}
    version = metrics.get("metrics_schema_version")
    if version is not None:
        version = int(version)
    if version != METRICS_SCHEMA_VERSION:
        raise ValueError(
            f"episode_info['metrics'] schema {version}, expected "
            f"{METRICS_SCHEMA_VERSION}: the installed carlabev does not report "
            "the structured episode metrics this evaluator reads"
        )
    return metrics


def _infraction_counts(events) -> dict[str, int]:
    return dict(Counter(str(event["type"]) for event in events))


def _optional_float(value) -> float | None:
    return None if value is None else float(value)


def _ttc(ttc: dict) -> dict[str, float | None]:
    out = {
        name: _optional_float(ttc.get(name)) for name in ("min_ttc_s", "min_ttc_t_s")
    }
    for threshold, seconds in ttc.get("time_below_ttc_s", {}).items():
        out[f"time_below_{threshold}s"] = float(seconds)
    return out


def _hazard(hazard: dict) -> dict[str, str | bool | float | None]:
    if not hazard:
        return {}
    return {
        "npc_id": str(hazard["npc_id"]),
        "trigger_mode": str(hazard["trigger_mode"]),
        "fired": bool(hazard["fired"]),
        "trigger_t_s": _optional_float(hazard.get("trigger_t_s")),
    }


def _seeds(descriptor: dict) -> dict[str, int | None]:
    return {
        key: None if descriptor.get(key) is None else int(descriptor[key])
        for key in SEED_KEYS
    }


def _invalid_reason(progress: dict) -> str:
    """Why an episode cannot be measured; empty when it can."""
    if float(progress["route_length_m"]) <= 0.0:
        return "zero_length_route"
    return ""


def _variant(requested: str, descriptor: dict, hazard: dict) -> str:
    """The trigger mode the simulator ran, checked against the one requested."""
    reported = str(descriptor.get("trigger_mode") or hazard.get("trigger_mode") or "")
    if requested and reported and requested != reported:
        raise ValueError(
            f"Episode requested variant {requested!r} but the simulator ran {reported!r}"
        )
    return reported or requested


def episode_record(info: dict, *, variant: str = "", **identity) -> EpisodeRecord:
    """Record of one finished episode from its own (not vectorised) ``episode_info``.

    ``identity`` holds what only the caller knows (run, seed, checkpoint, policy,
    suite, scenario, split, episode index, terminated/truncated); everything
    else is copied from the simulator's report. ``variant`` is the one the episode
    list requested, if any.
    """
    metrics = _metrics(info)
    outcome, progress = metrics["outcome"], metrics["progress"]
    descriptor = info.get("scene_descriptor") or {}
    hazard = _hazard(info.get("hazard") or {})
    identity.setdefault("scene_key", str(descriptor.get("scene_key", "")))
    return EpisodeRecord(
        **identity,
        family=str(descriptor.get("scene", "")),
        profile=str(
            descriptor.get("scene_profile_id")
            or descriptor.get("difficulty_preset_id")
            or ""
        ),
        variant=_variant(variant, descriptor, hazard),
        termination=str(outcome["termination"]),
        episode_return=float(info["return"]),
        length=int(info["length"]),
        route_length_m=float(progress["route_length_m"]),
        route_completion=float(progress["route_completion"]),
        route_progress_m=float(progress["route_progress_m"]),
        distance_driven_m=float(progress["distance_driven_m"]),
        distance_offroad_m=float(progress["distance_offroad_m"]),
        duration_s=float(outcome["duration_s"]),
        metrics_schema_version=int(metrics["metrics_schema_version"]),
        infractions=_infraction_counts(metrics["infractions"]),
        comfort={name: float(value) for name, value in metrics["comfort"].items()},
        ttc=_ttc(metrics["ttc"]),
        hazard=hazard,
        seeds=_seeds(descriptor),
        invalid_reason=_invalid_reason(progress),
    )


def evaluate(
    policy: Policy,
    envs,
    episodes: Sequence[Episode],
    *,
    run_id: str,
    seed: int,
    checkpoint_step: int,
    observer: Observer | None = None,
) -> Iterator[EpisodeRecord]:
    """Play every listed episode exactly once, independent of the number of envs.

    ``observer`` sees every decision before it is executed: the episode each
    slot plays (None for an idle slot, whose data means nothing), what the
    policy was given and what it chose. It must not modify them. An episode's
    record is yielded after its last decision was observed.
    """
    pending = deque(episodes)
    num_envs = envs.num_envs
    playing: list[Episode | None] = [None] * num_envs
    assigned: list[Episode] = [episodes[0]] * num_envs
    scenes: list[str] = [""] * num_envs
    obs, info = None, {}

    def refill(mask):
        nonlocal obs, info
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
        # The reset slots' info replaces that of the episodes they finished.
        info = replace_slots(info, reset_info, mask)
        policy.reset(mask)

    refill(np.ones(num_envs, dtype=bool))
    while any(playing):
        actions = policy.act(obs, info)
        if observer is not None:
            observer(tuple(playing), obs, info, actions)
        obs, _, terminated, truncated, info = envs.step(actions)
        done = np.asarray(terminated) | np.asarray(truncated)
        if not done.any():
            continue
        for slot in np.flatnonzero(done):
            item = playing[slot]
            if item is None:
                continue
            yield episode_record(
                _section(info, "episode_info", slot),
                variant=item.variant,
                episode=item.index,
                suite=item.suite,
                scenario=item.scenario,
                split=item.split,
                run_id=run_id,
                seed=seed,
                checkpoint_step=checkpoint_step,
                policy_id=policy.policy_id,
                policy_mode=policy.mode,
                scene_key=scenes[slot],
                terminated=bool(terminated[slot]),
                truncated=bool(truncated[slot]),
            )
        refill(done)
