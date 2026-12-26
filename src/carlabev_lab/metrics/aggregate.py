"""Episode metrics, per run values, then statistics across seeds (rliable).

Metric set (ADR 0004, ADR 0014):

- ``success``: Bench2Drive success (ADR 0014), the route is completed with zero
  infractions. It is the overlap of the next two rates:
- ``route_completed``: the episode ends with ``termination == "success"``.
- ``infraction_free``: the episode has no infraction event of any type, whether
  or not it completed the route.
- Other termination rates: ``collision``, ``timeout`` (``max_actions``),
  ``off_road``, ``out_of_bounds``.
- ``route_completion`` (the simulator's value) and ``driving_score``.
- ``comfortable``: every nuPlan comfort check passes.
- Collisions per km, total and by type: collisions over distance driven, summed
  over a run's episodes (a ratio of sums, so short episodes do not dominate).
  Undefined (NaN) for a run that drove no distance.

Invalid episodes (``invalid_reason`` set by the evaluator) are left out of every
metric and counted.
"""

import warnings
from collections.abc import Sequence
from contextlib import contextmanager

import numpy as np
import pandas as pd
from rliable import library, metrics

from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1, ComfortTable
from carlabev_lab.metrics.driving_score import (
    PENALTIES_V1,
    InfractionTable,
    score_record,
)

TERMINATIONS = {
    "route_completed": "success",
    "collision": "collision",
    "timeout": "max_actions",
    "off_road": "off_road",
    "out_of_bounds": "out_of_bounds",
}
RATES = (
    "success",
    "infraction_free",
    *TERMINATIONS,
    "route_completion",
    "driving_score",
    "comfortable",
)
COLLISIONS = ("collision_pedestrian", "collision_vehicle", "collision_layout")
PER_KM = {
    "collisions_per_km": COLLISIONS,
    **{f"{name}_per_km": (name,) for name in COLLISIONS},
}
METRICS = (*RATES, *PER_KM)
REQUIRED_COLUMNS = (
    "termination",
    "route_length_m",
    "route_progress_m",
    "route_completion",
    "distance_driven_m",
    "distance_offroad_m",
)


@contextmanager
def _global_numpy_seed(seed: int):
    """Seed NumPy's global RNG for the block, then restore the caller's state."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def _interval_estimates(score_dict, func, *, reps: int, seed: int):
    # rliable 1.2.0's StratifiedBootstrap draws its resampling indices from
    # NumPy's global RNG and ignores `random_state`, so the global RNG is seeded
    # here to make intervals deterministic. `random_state` is still passed for
    # the parts that use it; arch warns that it is deprecated.
    with _global_numpy_seed(seed), warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"random_state is deprecated",
            category=FutureWarning,
            module=r"arch\.bootstrap",
        )
        return library.get_interval_estimates(
            score_dict,
            func,
            reps=reps,
            random_state=np.random.RandomState(seed),
        )


def summarize_eval_records(
    records: Sequence[EpisodeRecord], comfort: ComfortTable = NUPLAN_COMFORT_V1
) -> dict[str, float]:
    """Flat scalar summary of one evaluation batch for logging sinks.

    Invalid episodes are counted in ``eval/invalid`` and left out of the rates,
    which are NaN when no valid episode is left.
    """
    if not records:
        return {}
    valid = [r for r in records if not r.invalid_reason]
    n = len(valid)

    def mean(values) -> float:
        return sum(values) / n if n else float("nan")

    stats = {
        "eval/invalid": float(len(records) - n),
        "eval/success": mean(
            r.termination == "success" and not any(r.infractions.values())
            for r in valid
        ),
        "eval/infraction_free": mean(not any(r.infractions.values()) for r in valid),
    }
    for name, termination in TERMINATIONS.items():
        stats[f"eval/{name}"] = mean(r.termination == termination for r in valid)
    km = sum(r.distance_driven_m for r in valid) / 1000.0
    collisions = sum(r.infractions.get(c, 0) for r in valid for c in COLLISIONS)
    stats |= {
        "eval/route_completion": mean(r.route_completion for r in valid),
        "eval/driving_score": mean(score_record(r).score for r in valid),
        "eval/comfortable": mean(
            all(comfort.evaluate(r.comfort).values()) for r in valid
        ),
        "eval/collisions_per_km": collisions / km if km > 0 else float("nan"),
        "eval/return": mean(r.episode_return for r in valid),
        "eval/length": mean(r.length for r in valid),
    }
    return stats


def invalid_mask(episodes: pd.DataFrame) -> pd.Series:
    """Episodes the evaluator marked invalid (files from other writers may lack the column)."""
    if "invalid_reason" not in episodes.columns:
        return pd.Series(False, index=episodes.index)
    return episodes["invalid_reason"].fillna("").astype(str) != ""


def _infraction_counts(episodes: pd.DataFrame, table: InfractionTable) -> pd.DataFrame:
    """One column per infraction the table knows; types never reported count 0."""
    present = {
        column.removeprefix("infraction/"): column
        for column in episodes.columns
        if column.startswith("infraction/")
    }
    counts = episodes[list(present.values())].fillna(0).astype("int64")
    counts.columns = list(present)
    unmapped = {name for name in present if counts[name].any()} - table.names
    if unmapped:
        raise ValueError(
            f"Unmapped infractions for {table.version}: {sorted(unmapped)}"
        )
    return counts.reindex(columns=sorted(table.names), fill_value=0)


def episode_scores(
    episodes: pd.DataFrame,
    table: InfractionTable = PENALTIES_V1,
    comfort: ComfortTable = NUPLAN_COMFORT_V1,
) -> pd.DataFrame:
    """Per-episode metric columns; the same definitions as ``score_record``."""
    missing = [c for c in REQUIRED_COLUMNS if c not in episodes.columns]
    missing += [
        f"comfort/{name}"
        for name in comfort.extrema
        if f"comfort/{name}" not in episodes.columns
    ]
    if missing:
        raise ValueError(
            f"Episodes lack {missing}: they were written before the evaluator "
            "read the simulator's schema v1 metrics; evaluate again"
        )
    if (episodes["route_length_m"] <= 0).any():
        raise ValueError("Zero-length routes: leave invalid episodes out first")

    scored = episodes.copy()
    counts = _infraction_counts(episodes, table)
    for name in counts.columns:
        scored[f"infraction/{name}"] = counts[name]
    termination = episodes["termination"]
    clean = counts.sum(axis=1) == 0
    scored["infraction_free"] = clean.astype(float)
    scored["success"] = ((termination == "success") & clean).astype(float)
    for name, cause in TERMINATIONS.items():
        scored[name] = (termination == cause).astype(float)

    progress = episodes["route_progress_m"] - episodes["distance_offroad_m"]
    rc = (progress / episodes["route_length_m"]).clip(lower=0.0)
    penalty = pd.Series(1.0, index=episodes.index)
    for name, coefficient in table.penalties.items():
        penalty *= coefficient ** counts[name]
    scored["driving_score_rc"] = rc
    scored["driving_score_penalty"] = penalty
    scored["driving_score"] = rc * penalty

    checks = []
    for check in comfort.checks:
        column = f"comfort_ok/{check.name}"
        value = episodes[f"comfort/{check.extremum}"]
        scored[column] = value.between(check.low, check.high).astype(float)
        checks.append(column)
    scored["comfortable"] = scored[checks].min(axis=1)
    return scored


def per_run(episodes: pd.DataFrame) -> pd.DataFrame:
    """Metric values per group, seed and task (suite/scenario)."""
    scored = episode_scores(episodes[~invalid_mask(episodes)])
    scored["task"] = scored["suite"] + "/" + scored["scenario"]
    grouped = scored.groupby(["group", "seed", "task"])
    runs = grouped[list(RATES)].mean()
    km = grouped["distance_driven_m"].sum() / 1000.0
    for name, columns in PER_KM.items():
        collisions = grouped[[f"infraction/{c}" for c in columns]].sum().sum(axis=1)
        runs[name] = (collisions / km).where(km > 0)
    return runs.reset_index()


def _matrix(runs: pd.DataFrame, metric: str) -> np.ndarray:
    """Seeds by tasks, which is what rliable stratifies over."""
    matrix = runs.set_index(["seed", "task"])[metric].unstack("task")
    present = runs.groupby(["seed", "task"]).size().unstack("task")
    if present.isna().any().any():
        raise ValueError("Every seed needs results for every task")
    return matrix.to_numpy(dtype=float)


def summarise(episodes: pd.DataFrame, *, reps: int = 2000, seed: int = 0):
    """Per group and metric: mean ± std over seeds, IQM with a bootstrap CI.

    A metric that is undefined for some run (collisions per km with no distance
    driven) gets NaN statistics instead of an interval.
    """
    rows = []
    invalid = invalid_mask(episodes).groupby(episodes["group"]).sum()
    for group, runs in per_run(episodes).groupby("group"):
        for metric in METRICS:
            matrix = _matrix(runs, metric)
            per_seed = matrix.mean(axis=1)
            iqm = low = high = float("nan")
            if not np.isnan(matrix).any():
                points, intervals = _interval_estimates(
                    {group: matrix},
                    lambda x: np.array([metrics.aggregate_iqm(x)]),
                    reps=reps,
                    seed=seed,
                )
                iqm, low, high = (
                    points[group][0],
                    intervals[group][0, 0],
                    intervals[group][1, 0],
                )
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "seeds": len(per_seed),
                    "mean": per_seed.mean(),
                    "std": per_seed.std(ddof=1) if len(per_seed) > 1 else 0.0,
                    "iqm": iqm,
                    "ci_low": low,
                    "ci_high": high,
                    "invalid_episodes": int(invalid.get(group, 0)),
                    "driving_score_table": PENALTIES_V1.version,
                    "comfort_table": NUPLAN_COMFORT_V1.version,
                }
            )
    return pd.DataFrame(rows)


def probability_of_improvement(
    episodes: pd.DataFrame,
    a: str,
    b: str,
    metric: str = "success",
    *,
    reps: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    runs = per_run(episodes)
    pair = tuple(_matrix(runs[runs["group"] == g], metric) for g in (a, b))
    points, intervals = _interval_estimates(
        {"pair": pair},
        metrics.probability_of_improvement,
        reps=reps,
        seed=seed,
    )
    low, high = np.asarray(intervals["pair"]).ravel()
    return float(points["pair"]), float(low), float(high)
