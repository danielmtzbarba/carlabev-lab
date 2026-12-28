"""What a demonstration dataset contains and how well its expert drove.

Success is the evaluation's: the route completed with no infraction. Invalid
episodes are left out of every figure and counted.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from carlabev_lab.metrics.aggregate import TASK_KEY, episode_scores, invalid_mask
from carlabev_lab.metrics.single_run import Estimate, Task, rate_interval, wilson

SELECTIONS = ("all", "successful")
CONSTRAINTS = (
    "free",
    "curve",
    "visibility",
    "lead",
    "signal",
    "yield",
    "conflict",
    "pedestrian",
    "emergency",
)
"""The autopilot's constraints, listed even where a dataset has none of one."""
PAIRED_KEY = ("family", "profile", "variant")
"""Strata to compare two files on; `suite` only numbers a study's protocols."""
TOTAL = "total"


def valid_scores(episodes: pd.DataFrame) -> pd.DataFrame:
    """The valid episodes, scored."""
    valid = episodes[~invalid_mask(episodes)]
    if valid.empty:
        raise ValueError("no valid episode")
    return episode_scores(valid)


def select_episodes(episodes: pd.DataFrame, select: str) -> list[int]:
    """Positions of the episodes to learn from: every valid one (``all``) or
    those the expert completed without an infraction (``successful``)."""
    if select not in SELECTIONS:
        raise ValueError(f"select must be one of {SELECTIONS}, not {select!r}")
    scored = valid_scores(episodes)
    if select == "successful":
        scored = scored[scored["success"] == 1.0]
    return sorted(int(position) for position in scored["episode"])


def _row(rows: pd.DataFrame) -> dict:
    n, success = len(rows), rows["success"].mean()
    low, high = wilson(success, n)
    succeeded = rows[rows["success"] == 1.0]
    return {
        "episodes": n,
        "scenes": rows["scene_key"].nunique(),
        "transitions": int(rows["length"].sum()),
        "hours": rows["duration_s"].sum() / 3600.0,
        "km": rows["distance_driven_m"].sum() / 1000.0,
        "success": success,
        "success_ci_low": low,
        "success_ci_high": high,
        "collision": rows["collision"].mean(),
        "timeout": rows["timeout"].mean(),
        "successful_episodes": len(succeeded),
        "successful_transitions": int(succeeded["length"].sum()),
    }


def coverage(episodes: pd.DataFrame) -> pd.DataFrame:
    """One row per suite, family, profile and variant, and the total.

    The success interval is Wilson's over episodes, which takes them to be
    independent: read it with care when scenes repeat (``scenes < episodes``).
    """
    scored = valid_scores(episodes)
    for column in TASK_KEY:
        scored[column] = scored[column].fillna("").astype(str)
    rows = [
        dict(zip(TASK_KEY, key, strict=True)) | _row(group)
        for key, group in scored.groupby(list(TASK_KEY))
    ]
    rows.append(dict.fromkeys(TASK_KEY, "") | {"suite": TOTAL} | _row(scored))
    return pd.DataFrame(rows)


def _share(chosen: np.ndarray, within: np.ndarray) -> float:
    total = within.sum()
    return float((chosen & within).sum() / total) if total else float("nan")


def constraint_shares(
    constraints: np.ndarray, braking: np.ndarray, successful: np.ndarray
) -> pd.DataFrame:
    """Per constraint: its share of decisions, and the share in which it was
    active and the expert's action brakes. An active constraint often only
    limits the speed, so the two differ a lot.

    ``successful`` marks the decisions of successful episodes, for the same
    shares within those alone.
    """
    others = sorted(set(constraints.tolist()) - set(CONSTRAINTS))
    everything = np.ones(len(constraints), bool)
    rows = []
    for name in (*CONSTRAINTS, *others):
        active = constraints == name
        rows.append(
            {
                "constraint": name,
                "decisions": int(active.sum()),
                "share": _share(active, everything),
                "braking_share": _share(active & braking, everything),
                "share_successful": _share(active, successful),
                "braking_share_successful": _share(active & braking, successful),
            }
        )
    return pd.DataFrame(rows)


def action_shares(
    actions: np.ndarray, table: np.ndarray, successful: np.ndarray
) -> pd.DataFrame:
    """Per discrete action, with its (gas, steer, brake) from ``table``."""
    if len(actions) and not 0 <= actions.min() <= actions.max() < len(table):
        raise ValueError(f"actions outside 0..{len(table) - 1}")
    everything = np.ones(len(actions), bool)
    rows = []
    for index, (gas, steer, brake) in enumerate(table):
        played = actions == index
        rows.append(
            {
                "action": index,
                "gas": gas,
                "steer": steer,
                "brake": brake,
                "decisions": int(played.sum()),
                "share": _share(played, everything),
                "share_successful": _share(played, successful),
            }
        )
    return pd.DataFrame(rows)


def action_bins(
    actions: np.ndarray,
    components: Sequence[tuple[str, float, float]],
    successful: np.ndarray,
    bins: int = 10,
) -> pd.DataFrame:
    """Histogram of each component ``(name, low, high)`` of continuous actions."""
    everything = np.ones(len(actions), bool)
    rows = []
    for column, (name, low, high) in enumerate(components):
        edges = np.linspace(low, high, bins + 1)
        # The inner edges only, so the ends take in anything on or beyond them.
        which = np.searchsorted(edges[1:-1], actions[:, column], side="right")
        for index in range(bins):
            inside = which == index
            rows.append(
                {
                    "component": name,
                    "low": edges[index],
                    "high": edges[index + 1],
                    "decisions": int(inside.sum()),
                    "share": _share(inside, everything),
                    "share_successful": _share(inside, successful),
                }
            )
    return pd.DataFrame(rows)


def success_difference(
    episodes: pd.DataFrame, reference: pd.DataFrame
) -> tuple[Estimate, float, float]:
    """Expert success on the dataset minus on ``reference`` (the same expert's
    evaluation, e.g. on the tuning split), with both values.

    Each is a mean over family, profile and variant, so different mixtures of
    profiles compare fairly; the interval is Newcombe's, unpaired.
    """
    if set(reference.get("policy_mode", [])) != {"rule_based"}:
        raise ValueError("the reference is not an evaluation of a rule-based policy")
    sides = []
    for frame in (episodes, reference):
        scored = valid_scores(frame)
        keys = [scored[name].fillna("").astype(str) for name in PAIRED_KEY]
        sides.append(
            {key: rows["success"].to_numpy(float) for key, rows in scored.groupby(keys)}
        )
    ours, theirs = sides
    if set(ours) != set(theirs):
        raise ValueError(
            "the dataset and the reference cover different profiles: "
            f"{sorted(set(ours) ^ set(theirs))}"
        )
    tasks = [
        Task(sign / len(side), [(side[key], np.ones(len(side[key])))])
        for sign, side in ((1.0, ours), (-1.0, theirs))
        for key in sorted(side)
    ]
    means = [float(np.mean([v.mean() for v in side.values()])) for side in sides]
    return rate_interval(tasks), means[0], means[1]
