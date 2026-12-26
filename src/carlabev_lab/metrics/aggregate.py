"""Per run means, then statistics across seeds (rliable)."""

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from rliable import library, metrics

from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.metrics.driving_score import (
    PENALTIES_V1,
    InfractionTable,
    driving_score,
    score_record,
)

RATES = ("success", "collision", "timeout", "route_completion", "driving_score")


def _interval_estimates(score_dict, func, *, reps: int, seed: int):
    # rliable 1.2.0 forwards `random_state` to arch's bootstrap, which emits a
    # deprecation FutureWarning on newer arch releases.
    with warnings.catch_warnings():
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


def summarize_eval_records(records: Sequence[EpisodeRecord]) -> dict[str, float]:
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

    return {
        "eval/invalid": float(len(records) - n),
        "eval/success": mean(r.termination == "success" for r in valid),
        "eval/collision": mean(r.termination == "collision" for r in valid),
        "eval/timeout": mean(r.termination == "max_actions" for r in valid),
        "eval/route_completion": mean(r.route_completion for r in valid),
        "eval/driving_score": mean(score_record(r).score for r in valid),
        "eval/return": mean(r.episode_return for r in valid),
        "eval/length": mean(r.length for r in valid),
    }


DS_COLUMNS = ("route_length_m", "route_progress_m", "distance_offroad_m")


def invalid_mask(episodes: pd.DataFrame) -> pd.Series:
    """Episodes the evaluator marked invalid (files from other writers may lack the column)."""
    if "invalid_reason" not in episodes.columns:
        return pd.Series(False, index=episodes.index)
    return episodes["invalid_reason"].fillna("").astype(str) != ""


def episode_scores(
    episodes: pd.DataFrame, table: InfractionTable = PENALTIES_V1
) -> pd.DataFrame:
    missing = [c for c in DS_COLUMNS if c not in episodes.columns]
    if missing:
        raise ValueError(
            f"Episodes lack {missing}: they were written before the evaluator "
            "read the simulator's schema v1 metrics; evaluate again"
        )
    infractions = episodes.filter(like="infraction/").fillna(0)
    scored = episodes.copy()
    scored["success"] = (episodes["termination"] == "success").astype(float)
    scored["collision"] = (episodes["termination"] == "collision").astype(float)
    scored["timeout"] = (episodes["termination"] == "max_actions").astype(float)
    results = [
        driving_score(
            route_length_m=float(row["route_length_m"]),
            route_progress_m=float(row["route_progress_m"]),
            distance_offroad_m=float(row["distance_offroad_m"]),
            infractions={
                column.removeprefix("infraction/"): int(value)
                for column, value in counts.items()
                if value
            },
            table=table,
        )
        for (_, row), (_, counts) in zip(
            episodes.iterrows(), infractions.iterrows(), strict=True
        )
    ]
    scored["driving_score"] = [r.score for r in results]
    scored["driving_score_rc"] = [r.route_completion for r in results]
    scored["driving_score_penalty"] = [r.penalty for r in results]
    return scored


def _matrix(runs: pd.DataFrame, metric: str) -> np.ndarray:
    """Seeds by tasks, which is what rliable stratifies over."""
    matrix = runs.pivot_table(index="seed", columns="task", values=metric)
    if matrix.isna().any().any():
        raise ValueError("Every seed needs results for every task")
    return matrix.to_numpy()


def per_run(episodes: pd.DataFrame) -> pd.DataFrame:
    scored = episode_scores(episodes[~invalid_mask(episodes)])
    scored["task"] = scored["suite"] + "/" + scored["scenario"]
    keys = ["group", "seed", "task"]
    return scored.groupby(keys, as_index=False)[list(RATES)].mean()


def summarise(episodes: pd.DataFrame, *, reps: int = 2000, seed: int = 0):
    """Per group and metric: mean ± std over seeds, IQM with a bootstrap CI."""
    rows = []
    invalid = invalid_mask(episodes).groupby(episodes["group"]).sum()
    for group, runs in per_run(episodes).groupby("group"):
        for metric in RATES:
            matrix = _matrix(runs, metric)
            per_seed = matrix.mean(axis=1)
            points, intervals = _interval_estimates(
                {group: matrix},
                lambda x: np.array([metrics.aggregate_iqm(x)]),
                reps=reps,
                seed=seed,
            )
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "seeds": len(per_seed),
                    "mean": per_seed.mean(),
                    "std": per_seed.std(ddof=1) if len(per_seed) > 1 else 0.0,
                    "iqm": points[group][0],
                    "ci_low": intervals[group][0, 0],
                    "ci_high": intervals[group][1, 0],
                    "invalid_episodes": int(invalid.get(group, 0)),
                    "driving_score_table": PENALTIES_V1.version,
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
