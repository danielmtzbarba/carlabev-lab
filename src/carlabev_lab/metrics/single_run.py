"""Intervals for a policy with one deterministic run, over its episodes.

A rule-based policy has no training seeds, so its uncertainty is that of the
episodes it played. Each interval is for a weighted combination of tasks
(e.g. the mean over profiles, or a reactive minus a non-reactive task):

- Rates get Wilson score intervals, and differences of rates Newcombe's
  hybrid score interval (1998, method 10). Unlike a bootstrap, both stay
  honest when every episode has the same outcome (0 collisions in 30 episodes
  is [0, 0.114], not [0, 0]). Several tasks enter as their weighted rate with
  the effective sample size ``W^2 / sum(w^2 / n)``, which is the plain Wilson
  interval when they have equally many episodes.
- Other metrics get a percentile bootstrap that resamples episodes within
  their strata. When no resample changes the value there is no information
  about its spread, and the interval is NaN instead of having zero width.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

Z95 = 1.959963984540054
CHUNK = 1000


class Task(NamedTuple):
    weight: float
    """Positive, or negative for the subtracted side of a difference."""
    strata: list[tuple[np.ndarray, np.ndarray]]
    """(numerators, denominators) per episode, one pair per stratum. The task's
    value is the sum of the numerators over that of the denominators."""


class Estimate(NamedTuple):
    point: float
    low: float
    high: float
    method: str


def wilson(rate: float, n: float) -> tuple[float, float]:
    """95% score interval of a rate over ``n`` episodes."""
    z2 = Z95**2
    centre = rate + z2 / (2 * n)
    spread = Z95 * np.sqrt(max(rate * (1 - rate), 0.0) / n + z2 / (4 * n * n))
    scale = 1 + z2 / n
    low, high = (centre - spread) / scale, (centre + spread) / scale
    return float(max(low, 0.0)), float(min(high, 1.0))


def _side(tasks: Sequence[Task]) -> tuple[float, float, float]:
    """Weighted rate of one side and its Wilson interval."""
    weights = np.array([abs(task.weight) for task in tasks])
    hits = np.array([sum(num.sum() for num, _ in task.strata) for task in tasks])
    sizes = np.array([sum(len(num) for num, _ in task.strata) for task in tasks])
    rate = float((weights * hits / sizes).sum() / weights.sum())
    effective = float(weights.sum() ** 2 / (weights**2 / sizes).sum())
    return rate, *wilson(rate, effective)


def rate_interval(tasks: Sequence[Task]) -> Estimate:
    """Of a rate, or of a difference of rates; each side's weights sum to 1."""
    added = [task for task in tasks if task.weight > 0]
    subtracted = [task for task in tasks if task.weight < 0]
    p, p_low, p_high = _side(added)
    if not subtracted:
        return Estimate(p, p_low, p_high, "wilson")
    q, q_low, q_high = _side(subtracted)
    below = np.hypot(p - p_low, q_high - q)
    above = np.hypot(p_high - p, q - q_low)
    return Estimate(p - q, float(p - q - below), float(p - q + above), "newcombe")


def bootstrap_interval(tasks: Sequence[Task], *, reps: int, seed: int) -> Estimate:
    """Of a mean or a ratio of sums, resampling episodes within strata."""
    rng = np.random.default_rng(seed)
    nan = float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        point = 0.0
        for task in tasks:
            top = np.float64(sum(num.sum() for num, _ in task.strata))
            bottom = np.float64(sum(den.sum() for _, den in task.strata))
            point += task.weight * (top / bottom if bottom > 0 else nan)
        if not np.isfinite(point):
            return Estimate(nan, nan, nan, "bootstrap")
        draws = []
        for start in range(0, reps, CHUNK):
            count = min(CHUNK, reps - start)
            value = np.zeros(count)
            for task in tasks:
                tops, bottoms = np.zeros(count), np.zeros(count)
                for num, den in task.strata:
                    picked = rng.integers(len(num), size=(count, len(num)))
                    tops += num[picked].sum(axis=1)
                    bottoms += den[picked].sum(axis=1)
                value += task.weight * tops / bottoms
            draws.append(value)
    low, high = np.percentile(np.concatenate(draws), [2.5, 97.5])
    if not high - low > 1e-12:  # no variation, or an undefined resample
        low = high = nan
    return Estimate(float(point), float(low), float(high), "bootstrap")
