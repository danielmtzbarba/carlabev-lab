"""Episode metrics, per run values, then statistics across seeds.

Statistics follow rliable (Agarwal et al., 2021): IQM with stratified bootstrap
percentile intervals and probability of improvement. They are computed here
with vectorised NumPy and a seeded generator; tests check them against
``rliable==1.2.0``.

Metric set:

- ``success``: Bench2Drive success, the route is completed with zero
  infractions. It is the overlap of the next two rates:
- ``route_completed``: the episode ends with ``termination == "success"``.
- ``infraction_free``: the episode has no infraction event of any type, whether
  or not it completed the route.
- Other termination rates: ``collision``, ``timeout`` (``max_actions``),
  ``off_road``, ``out_of_bounds``.
- ``route_completion`` (the simulator's value) and ``driving_score``.
- ``comfortable``: every nuPlan comfort check passes.
- Collisions per km, total and by type: within each cell (suite, family, profile,
  variant) of a run, collisions over distance driven (a ratio of sums, so short
  episodes do not dominate), then the mean over cells, so that a profile with
  long routes does not outweigh the others. Coarser rows average their cells.
  Undefined (NaN) if a cell drove no distance. The same in every report and in
  the training and tuning summary.

Invalid episodes (``invalid_reason`` set by the evaluator) are left out of every
metric and counted.

One seed of a learner says nothing about the spread over seeds: it gets its
estimates without a std or an interval (``interval`` is ``none``), and so does
a probability of improvement that rests on one.

A group that is one run of a rule-based policy has no seeds to resample: its
estimate is the mean and its interval is over episodes (`metrics.single_run`).
Every table says which in its ``uncertainty`` and ``interval`` columns.
"""

from collections.abc import Collection, Sequence
from functools import reduce

import numpy as np
import pandas as pd

from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1, ComfortTable
from carlabev_lab.metrics.driving_score import (
    DEFAULT_PENALTIES,
    InfractionTable,
    score_record,
)
from carlabev_lab.metrics.single_run import Task, bootstrap_interval, rate_interval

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
# The rates that are 0 or 1 in each episode, so a share of episodes.
BINARY = frozenset(RATES) - {"route_completion", "driving_score"}
OVER_SEEDS, OVER_EPISODES = "seeds", "episodes"
COLLISIONS = ("collision_pedestrian", "collision_vehicle", "collision_layout")
PER_KM = {
    "collisions_per_km": COLLISIONS,
    **{f"{name}_per_km": (name,) for name in COLLISIONS},
}
METRICS = (*RATES, *PER_KM)
TASK_KEY = ("suite", "family", "profile", "variant")
REQUIRED_COLUMNS = (
    "termination",
    "route_length_m",
    "route_progress_m",
    "route_completion",
    "distance_driven_m",
    "distance_offroad_m",
)


def _resample(matrix: np.ndarray, reps: int, rng: np.random.Generator):
    """Bootstrap draws of ``matrix`` (runs x strata), runs resampled per stratum.

    The scheme of rliable's stratified bootstrap; yields chunks of draws with
    shape (count, runs, strata).
    """
    for start in range(0, reps, 1000):
        count = min(1000, reps - start)
        index = rng.integers(matrix.shape[0], size=(count, *matrix.shape))
        yield np.take_along_axis(np.broadcast_to(matrix, index.shape), index, axis=1)


def _iqm(scores: np.ndarray) -> np.ndarray:
    """Interquartile mean over the last two axes (rliable's aggregate_iqm).

    Same as ``scipy.stats.trim_mean(flat, 0.25)``: drop ``int(0.25 n)`` values
    at each end of the sorted scores and average the rest.
    """
    flat = np.sort(scores.reshape(*scores.shape[:-2], -1), axis=-1)
    cut = int(0.25 * flat.shape[-1])
    return flat[..., cut : flat.shape[-1] - cut].mean(axis=-1)


def _mean(scores: np.ndarray) -> np.ndarray:
    return scores.mean(axis=(-2, -1))


AGGREGATES = {"iqm": _iqm, "mean": _mean}


def _percentile_interval(draws: np.ndarray, size: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - size) / 2 * 100
    low, high = np.percentile(draws, [tail, 100 - tail])
    return float(low), float(high)


class RunningSummary:
    """The flat evaluation summary, updated one record at a time in O(1).

    Invalid episodes are counted in ``eval/invalid`` and left out of the rates,
    which are NaN while no valid episode has been added.
    """

    RATE_KEYS = (
        "success",
        "infraction_free",
        *TERMINATIONS,
        "route_completion",
        "driving_score",
        "comfortable",
        "return",
        "length",
    )

    def __init__(self, comfort: ComfortTable = NUPLAN_COMFORT_V1):
        self.comfort = comfort
        self.invalid = 0
        self.valid = 0
        self.sums = dict.fromkeys(self.RATE_KEYS, 0.0)
        # (collisions, km) per cell
        self.driven: dict[tuple[str, ...], tuple[int, float]] = {}

    def add(self, record: EpisodeRecord) -> None:
        if record.invalid_reason:
            self.invalid += 1
            return
        self.valid += 1
        clean = not any(record.infractions.values())
        values = {
            "success": record.termination == "success" and clean,
            "infraction_free": clean,
            **{
                name: record.termination == cause
                for name, cause in TERMINATIONS.items()
            },
            "route_completion": record.route_completion,
            "driving_score": score_record(record).score,
            "comfortable": all(self.comfort.evaluate(record.comfort).values()),
            "return": record.episode_return,
            "length": record.length,
        }
        for key, number in values.items():
            self.sums[key] += float(number)
        cell = tuple(str(getattr(record, column) or "") for column in TASK_KEY)
        collisions, km = self.driven.get(cell, (0, 0.0))
        self.driven[cell] = (
            collisions + sum(record.infractions.get(c, 0) for c in COLLISIONS),
            km + record.distance_driven_m / 1000.0,
        )

    def stats(self) -> dict[str, float]:
        if not self.valid + self.invalid:
            return {}
        nan = float("nan")
        stats = {"eval/invalid": float(self.invalid)}
        for key in self.RATE_KEYS:
            stats[f"eval/{key}"] = self.sums[key] / self.valid if self.valid else nan
        rates = [n / km if km > 0 else nan for n, km in self.driven.values()]
        stats["eval/collisions_per_km"] = sum(rates) / len(rates) if rates else nan
        return stats


def summarize_eval_records(
    records: Sequence[EpisodeRecord], comfort: ComfortTable = NUPLAN_COMFORT_V1
) -> dict[str, float]:
    """Flat scalar summary of one evaluation batch for logging sinks."""
    running = RunningSummary(comfort)
    for record in records:
        running.add(record)
    return running.stats()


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
    table: InfractionTable = DEFAULT_PENALTIES,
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


LOWER_IS_BETTER = frozenset(
    {"collision", "timeout", "off_road", "out_of_bounds", *PER_KM}
)


def tuning_objectives() -> tuple[str, ...]:
    """Metrics a tuning study may optimise: reported by the periodic evaluation
    (``eval/<name>``) and with a known direction."""
    reported = (*RunningSummary.RATE_KEYS, "collisions_per_km")
    return tuple(name for name in reported if name in METRICS)


def higher_is_better(metric: str) -> bool:
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; known: {list(METRICS)}")
    return metric not in LOWER_IS_BETTER


def _scored_tasks(episodes: pd.DataFrame, task_key: Sequence[str]) -> pd.DataFrame:
    """Scores of the valid episodes, each labelled with its task."""
    missing = [column for column in task_key if column not in episodes.columns]
    if missing:
        raise ValueError(f"Episodes lack task key columns {missing}; evaluate again")
    scored = episode_scores(episodes[~invalid_mask(episodes)])
    keys = [scored[column].fillna("").astype(str) for column in task_key]
    # Joined column by column so an empty frame (every episode invalid) works.
    scored["task"] = reduce(lambda left, right: left + "/" + right, keys)
    return scored


def _cells(scored: pd.DataFrame) -> pd.Series:
    """Each episode's cell within its task, however coarse the table's tasks are."""
    keys = [scored[c].fillna("").astype(str) for c in TASK_KEY if c in scored]
    return reduce(lambda left, right: left + "/" + right, keys, scored["task"])


def per_run(episodes: pd.DataFrame, task_key: Sequence[str] = TASK_KEY) -> pd.DataFrame:
    """Metric values per group, seed and task; a task joins the ``task_key`` columns."""
    scored = _scored_tasks(episodes, task_key)
    grouped = scored.groupby(["group", "seed", "task"])
    runs = grouped[list(RATES)].mean()
    scored["cell"] = _cells(scored)
    cells = scored.groupby(["group", "seed", "task", "cell"])
    km = cells["distance_driven_m"].sum() / 1000.0
    levels = ["group", "seed", "task"]
    undefined = (km <= 0).groupby(level=levels).any()
    for name, columns in PER_KM.items():
        collisions = cells[[f"infraction/{c}" for c in columns]].sum().sum(axis=1)
        ratio = (collisions / km).groupby(level=levels).mean()
        runs[name] = ratio.where(~undefined)
    return runs.reset_index()


def single_run_episodes(
    episodes: pd.DataFrame, task_key: Sequence[str] = TASK_KEY
) -> dict[str, pd.DataFrame]:
    """Scored episodes of each group that is one run of a rule-based policy.

    Only such groups get intervals over episodes. A learner with one seed does
    not: episodes cannot stand in for the training seeds it lacks.
    """
    if "policy_mode" not in episodes.columns:
        return {}
    valid = episodes[~invalid_mask(episodes)]
    found = {}
    for group, rows in valid.groupby("group"):
        if rows["seed"].nunique() != 1 or set(rows["policy_mode"]) != {"rule_based"}:
            continue
        scored = _scored_tasks(rows, task_key)
        # Resampled within these, however coarse the table's tasks are.
        scored["stratum"] = _cells(scored)
        found[group] = scored
    return found


def _over_episodes(
    scored: pd.DataFrame,
    metric: str,
    weights: dict[str, float],
    *,
    reps: int,
    seed: int,
) -> dict:
    """Statistics of a weighted combination of one run's tasks."""
    if metric in PER_KM:
        columns = [f"infraction/{name}" for name in PER_KM[metric]]
        top = scored[columns].sum(axis=1).to_numpy(float)
        bottom = scored["distance_driven_m"].to_numpy(float) / 1000.0
    else:
        top = scored[metric].to_numpy(float)
        bottom = np.ones(len(scored))
    task_of, stratum_of = scored["task"].to_numpy(), scored["stratum"].to_numpy()
    tasks = []
    for label, weight in weights.items():
        in_task = task_of == label
        strata = [
            (top[chosen], bottom[chosen])
            for name in sorted(set(stratum_of[in_task]))
            for chosen in [in_task & (stratum_of == name)]
        ]
        if metric in PER_KM:  # a mean of the cells' ratios, as in `per_run`
            tasks += [Task(weight / len(strata), [stratum]) for stratum in strata]
        else:
            tasks.append(Task(weight, strata))
    if metric in BINARY:
        estimate = rate_interval(tasks)
    else:
        estimate = bootstrap_interval(tasks, reps=reps, seed=seed)
    return {
        "seeds": 1,
        "mean": estimate.point,
        "std": float("nan"),
        "iqm": float("nan"),
        "ci_low": estimate.low,
        "ci_high": estimate.high,
        "uncertainty": OVER_EPISODES,
        "interval": estimate.method,
    }


def _matrix(runs: pd.DataFrame, metric: str) -> np.ndarray:
    """Seeds by tasks, which is what rliable stratifies over."""
    matrix = runs.set_index(["seed", "task"])[metric].unstack("task")
    present = runs.groupby(["seed", "task"]).size().unstack("task")
    if present.isna().any().any():
        raise ValueError("Every seed needs results for every task")
    return matrix.to_numpy(dtype=float)


def _stats(matrix: np.ndarray, *, reps: int, seed: int, aggregate: str = "iqm") -> dict:
    """Mean ± std of per-seed means, and a stratified bootstrap estimate with CI.

    ``aggregate`` is ``"iqm"`` (default) or ``"mean"``; the interval is the 95%
    percentile interval of the aggregate over ``reps`` stratified bootstrap
    draws from a generator seeded with ``seed``. One seed gets no std and no
    interval. NaN anywhere gives NaN statistics.
    """
    function = AGGREGATES[aggregate]
    how = {"uncertainty": OVER_SEEDS, "interval": "bootstrap"}
    if matrix.shape[0] == 0:
        nan = float("nan")
        none = dict(seeds=0, mean=nan, std=nan, iqm=nan, ci_low=nan, ci_high=nan)
        return none | how
    per_seed = matrix.mean(axis=1)
    point = low = high = float("nan")
    several = len(per_seed) > 1
    if not several:
        how["interval"] = "none"
    if not np.isnan(matrix).any():
        point = float(function(matrix))
        if several:
            rng = np.random.default_rng(seed)
            draws = np.concatenate([function(d) for d in _resample(matrix, reps, rng)])
            low, high = _percentile_interval(draws)
    return {
        "seeds": len(per_seed),
        "mean": per_seed.mean(),
        "std": per_seed.std(ddof=1) if several else float("nan"),
        "iqm": point,
        "ci_low": low,
        "ci_high": high,
        **how,
    }


def _versions(metric: str) -> dict:
    return {
        "higher_is_better": higher_is_better(metric),
        "driving_score_table": DEFAULT_PENALTIES.version,
        "comfort_table": NUPLAN_COMFORT_V1.version,
    }


def summarise(
    episodes: pd.DataFrame,
    *,
    task_key: Sequence[str] = TASK_KEY,
    metric_names: Sequence[str] = METRICS,
    reps: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Per group and metric: mean ± std over seeds, IQM with a stratified bootstrap CI.

    A metric that is undefined for some run (collisions per km with no distance
    driven) gets NaN statistics instead of an interval. A single rule-based run
    gets its mean with an interval over episodes.
    """
    return summarise_runs(
        per_run(episodes, task_key),
        invalid=invalid_counts(episodes),
        single=single_run_episodes(episodes, task_key),
        metric_names=metric_names,
        reps=reps,
        seed=seed,
    )


def invalid_counts(episodes: pd.DataFrame) -> pd.Series:
    """Invalid episodes per group, with every group present (0 when none)."""
    return invalid_mask(episodes).groupby(episodes["group"]).sum().astype(int)


def summarise_runs(
    runs: pd.DataFrame,
    *,
    invalid: pd.Series,
    single: dict[str, pd.DataFrame] | None = None,
    metric_names: Sequence[str] = METRICS,
    reps: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """``summarise`` on a precomputed ``per_run`` table.

    ``invalid`` (from ``invalid_counts``) lists every group, so a group whose
    episodes are all invalid still gets rows. ``single`` comes from
    ``single_run_episodes``.
    """
    single = single or {}
    rows = []
    for group in sorted(invalid.index):
        group_runs = runs[runs["group"] == group]
        for metric in metric_names:
            if group_runs.empty:  # every episode of the group is invalid
                stats = _stats(np.full((0, 1), np.nan), reps=reps, seed=seed)
            elif group in single:
                tasks = sorted(group_runs["task"].unique())
                weights = dict.fromkeys(tasks, 1.0 / len(tasks))
                stats = _over_episodes(
                    single[group], metric, weights, reps=reps, seed=seed
                )
            else:
                stats = _stats(_matrix(group_runs, metric), reps=reps, seed=seed)
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "tasks": group_runs["task"].nunique(),
                    **stats,
                    "invalid_episodes": int(invalid[group]),
                    **_versions(metric),
                }
            )
    return pd.DataFrame(rows)


FAMILY_MEAN = "mean"


def family_table(
    episodes: pd.DataFrame,
    *,
    by: Sequence[str] = ("family", "variant"),
    metric_names: Sequence[str] = METRICS,
    reps: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per group, ``by`` value and metric, plus the unweighted family mean.

    Per-row statistics are across seeds. The mean row weighs every value of the
    first ``by`` column (the family) the same: per seed, the rows of each family
    (e.g. its variants) are averaged first, then the families; its IQM is
    stratified over the families. A family with two variants therefore counts
    as much as one with a single row. A single rule-based run gets intervals
    over episodes, with the same weights.
    """
    single = single_run_episodes(episodes, by)
    rows = []
    for group, runs in per_run(episodes, by).groupby("group"):
        tasks = sorted(runs["task"].unique())
        families = [task.split("/", 1)[0] for task in tasks]
        if group in single:
            share = {
                task: 1.0 / (len(set(families)) * families.count(family))
                for task, family in zip(tasks, families, strict=True)
            }
            wanted = [(task, {task: 1.0}) for task in tasks] + [(FAMILY_MEAN, share)]
            for metric in metric_names:
                for task, weights in wanted:
                    stats = _over_episodes(
                        single[group], metric, weights, reps=reps, seed=seed
                    )
                    rows.append(
                        {"group": group, "task": task, "metric": metric}
                        | stats
                        | _versions(metric)
                    )
            continue
        for metric in metric_names:
            matrix = _matrix(runs, metric)
            for index, task in enumerate(tasks):
                stats = _stats(matrix[:, [index]], reps=reps, seed=seed)
                rows.append(
                    {"group": group, "task": task, "metric": metric}
                    | stats
                    | _versions(metric)
                )
            per_family = np.column_stack(
                [
                    matrix[:, [f == family for f in families]].mean(axis=1)
                    for family in sorted(set(families))
                ]
            )
            stats = _stats(per_family, reps=reps, seed=seed)
            rows.append(
                {"group": group, "task": FAMILY_MEAN, "metric": metric}
                | stats
                | _versions(metric)
            )
    return pd.DataFrame(rows)


def _episode_difference(
    scored: pd.DataFrame,
    metric: str,
    families: Sequence[str],
    a: str,
    b: str,
    *,
    reps: int,
    seed: int,
) -> dict:
    """Variant ``a`` minus ``b`` of one run, averaged over ``families``."""
    weights = {}
    for family in families:
        weights[f"{family}/{a}"] = 1.0 / len(families)
        weights[f"{family}/{b}"] = -1.0 / len(families)
    stats = _over_episodes(scored, metric, weights, reps=reps, seed=seed)
    return stats | {"iqm": stats["mean"]}  # the table's `estimate`


def variant_differences(
    episodes: pd.DataFrame,
    *,
    a: str = "reactive",
    b: str = "non_reactive",
    metric_names: Sequence[str] = METRICS,
    reps: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Per group, family and metric: variant ``a`` minus variant ``b``, paired by seed.

    Every seed that has one variant of a family needs the other. The interval is
    a bootstrap over seeds of the mean difference. The mean row averages the
    families' differences per seed. A single rule-based run has no seeds to pair:
    its two variants are two independent samples of episodes.
    """
    single = single_run_episodes(episodes, ("family", "variant"))
    runs = per_run(episodes, ("family", "variant"))
    runs[["family", "variant"]] = runs["task"].str.split("/", n=1, expand=True)
    runs = runs[runs["variant"].isin([a, b])]
    if runs.empty:
        raise ValueError(f"No episodes with variant {a!r} or {b!r}")
    rows = []
    for group, group_runs in runs.groupby("group"):
        for metric in metric_names:
            table = group_runs.pivot_table(
                index="seed", columns=["family", "variant"], values=metric, dropna=False
            )
            families = sorted(group_runs["family"].unique())
            seeds = set(group_runs["seed"])
            differences = []
            for family in families:
                pair = [(family, variant) for variant in (a, b)]
                if any(column not in table.columns for column in pair):
                    raise ValueError(f"{group}/{family}: needs both {a!r} and {b!r}")
                of_family = group_runs[group_runs["family"] == family]
                for variant in (a, b):
                    have = set(of_family.loc[of_family["variant"] == variant, "seed"])
                    if missing := sorted(seeds - have):
                        raise ValueError(
                            f"{group}/{family}: every seed needs both {a!r} and "
                            f"{b!r}; seeds {missing} have no {variant!r} episodes"
                        )
                difference = (table[pair[0]] - table[pair[1]]).to_numpy()[:, None]
                differences.append(difference)
                if group in single:
                    stats = _episode_difference(
                        single[group], metric, [family], a, b, reps=reps, seed=seed
                    )
                else:
                    stats = _stats(difference, reps=reps, seed=seed, aggregate="mean")
                rows.append(
                    {"group": group, "family": family, "metric": metric}
                    | stats
                    | {"difference": f"{a} - {b}"}
                    | _versions(metric)
                )
            if group in single:
                stats = _episode_difference(
                    single[group], metric, families, a, b, reps=reps, seed=seed
                )
            else:
                all_families = np.hstack(differences)
                stats = _stats(all_families, reps=reps, seed=seed, aggregate="mean")
            rows.append(
                {"group": group, "family": FAMILY_MEAN, "metric": metric}
                | stats
                | {"difference": f"{a} - {b}"}
                | _versions(metric)
            )
    table = pd.DataFrame(rows).rename(columns={"iqm": "estimate"})
    return table


def _improvement(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """P(X > Y) + 0.5 P(X = Y) over all run pairs, averaged over strata.

    ``x`` is (..., runs_x, tasks) and ``y`` is (..., runs_y, tasks). This is
    rliable's probability of improvement (Mann-Whitney U / (m n) per task).
    """
    left, right = x[..., :, None, :], y[..., None, :, :]
    pairs = (left > right) + 0.5 * (left == right)
    return pairs.mean(axis=(-3, -2)).mean(axis=-1)


def _improvement_interval(
    x: np.ndarray, y: np.ndarray, *, reps: int, seed: int
) -> tuple[float, float]:
    """Percentile CI, resampling X's and Y's runs independently per stratum.

    The scheme of rliable's StratifiedIndependentBootstrap.
    """
    rng = np.random.default_rng(seed)
    draws = [
        _improvement(xs, ys)
        for xs, ys in zip(_resample(x, reps, rng), _resample(y, reps, rng), strict=True)
    ]
    return _percentile_interval(np.concatenate(draws))


def probability_of_improvement(
    episodes: pd.DataFrame,
    a: str,
    b: str,
    metric: str = "success",
    *,
    task_key: Sequence[str] = TASK_KEY,
    reps: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """P(group ``a`` is better than group ``b``) on ``metric``, with a CI.

    For metrics where lower is better (collision rates, collisions per km) the
    scores are negated first, so the result always reads as "``a`` is better".
    """
    return improvement_from_runs(
        per_run(episodes, task_key),
        a,
        b,
        metric,
        single=single_run_episodes(episodes, task_key),
        reps=reps,
        seed=seed,
    )


def improvement_from_runs(
    runs: pd.DataFrame,
    a: str,
    b: str,
    metric: str,
    *,
    single: Collection[str] = (),
    reps: int,
    seed: int,
) -> tuple[float, float, float]:
    """``probability_of_improvement`` on a precomputed ``per_run`` table.

    No interval if either group is one seed of a learner, or neither has seeds
    to resample. ``single`` names the groups that are one rule-based run.
    """
    sign = 1.0 if higher_is_better(metric) else -1.0
    pair = [runs[runs["group"] == group] for group in (a, b)]
    for group, group_runs in zip((a, b), pair, strict=True):
        if group_runs.empty:
            raise ValueError(f"No valid episodes for group {group!r}")
    strata = [set(group_runs["task"]) for group_runs in pair]
    if strata[0] != strata[1]:
        only_a, only_b = sorted(strata[0] - strata[1]), sorted(strata[1] - strata[0])
        raise ValueError(
            f"{a!r} and {b!r} need results on the same strata; "
            f"only in {a!r}: {only_a}, only in {b!r}: {only_b}"
        )
    # Same strata, so the columns (sorted by label) line up.
    x, y = (sign * _matrix(group_runs, metric) for group_runs in pair)
    if np.isnan(x).any() or np.isnan(y).any():
        return float("nan"), float("nan"), float("nan")
    lone = [len(x) < 2, len(y) < 2]
    learner = [group not in single for group in (a, b)]
    if all(lone) or (lone[0] and learner[0]) or (lone[1] and learner[1]):
        return float(_improvement(x, y)), float("nan"), float("nan")
    low, high = _improvement_interval(x, y, reps=reps, seed=seed)
    return float(_improvement(x, y)), low, high
