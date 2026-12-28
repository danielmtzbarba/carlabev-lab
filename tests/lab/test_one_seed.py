"""One seed of a learner gets no spread over seeds."""

import math

import pandas as pd
import pytest

from carlabev_lab.cli import style
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.evaluation.storage import episodes_frame
from carlabev_lab.metrics.aggregate import (
    family_table,
    probability_of_improvement,
    summarise,
    variant_differences,
)
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1

pytestmark = pytest.mark.unit


def group(name, seeds, successes, mode="deterministic", variant=""):
    records = [
        EpisodeRecord(
            run_id=name,
            episode=episode,
            seed=seed,
            checkpoint_step=1,
            policy_id="p",
            policy_mode=mode,
            suite="0:library",
            scenario="rdm",
            variant=variant,
            split="tuning",
            scene_key=str(episode),
            termination="success" if episode < successes else "collision",
            terminated=True,
            truncated=False,
            episode_return=0.0,
            length=10,
            route_length_m=100.0,
            route_completion=1.0,
            route_progress_m=100.0,
            distance_driven_m=100.0 + episode,
            comfort=dict.fromkeys(NUPLAN_COMFORT_V1.extrema, 0.0),
            family="rdm",
            profile="easy",
        )
        for seed in seeds
        for episode in range(10)
    ]
    return episodes_frame(records).assign(group=name)


def no_spread(rows):
    assert rows[["std", "ci_low", "ci_high"]].isna().all().all()
    assert set(rows["interval"]) == {"none"}
    assert set(rows["uncertainty"]) == {"seeds"}


def test_one_seed_keeps_its_estimates_without_a_spread():
    frame = group("g", [0], 8)
    summary = summarise(frame, metric_names=["success"], reps=50)
    no_spread(summary)
    assert summary["mean"].item() == summary["iqm"].item() == pytest.approx(0.8)
    no_spread(family_table(frame, metric_names=["success"], reps=50))

    both = pd.concat(
        [
            group("g", [0], 8, variant="reactive"),
            group("g", [0], 5, variant="non_reactive"),
        ]
    )
    rows = variant_differences(both, metric_names=["success"], reps=50)
    no_spread(rows)
    assert rows["mean"].tolist() == pytest.approx([0.3, 0.3])


def test_two_seeds_still_get_an_interval():
    row = summarise(group("g", [0, 1], 8), metric_names=["success"], reps=50).iloc[0]
    assert row["interval"] == "bootstrap"
    assert not math.isnan(row["ci_low"]) and row["std"] == 0.0


@pytest.mark.parametrize(
    ("a", "b", "has_interval"),
    [
        (("deterministic", [0]), ("deterministic", [0]), False),
        (("deterministic", [0]), ("deterministic", [0, 1, 2]), False),
        (("rule_based", [0]), ("deterministic", [0]), False),
        (("rule_based", [0]), ("rule_based", [0]), False),
        (("rule_based", [0]), ("deterministic", [0, 1, 2]), True),
        (("deterministic", [0, 1]), ("deterministic", [0, 1]), True),
    ],
)
def test_an_improvement_resting_on_one_seed_has_no_interval(a, b, has_interval):
    frame = pd.concat([group("a", a[1], 9, a[0]), group("b", b[1], 4, b[0])])
    point, low, high = probability_of_improvement(frame, "a", "b", reps=50)
    assert point == 1.0
    assert (not math.isnan(low) and not math.isnan(high)) is has_interval


def test_the_reports_show_the_estimate_without_an_interval():
    nan = float("nan")
    shown = style.interval("success", 0.385, nan, nan)
    assert "38.5%" in shown and "no interval" in shown
