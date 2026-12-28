"""Collisions per km has one definition wherever it is reported."""

import math

import pytest

from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.evaluation.storage import episodes_frame
from carlabev_lab.metrics.aggregate import (
    family_table,
    per_run,
    summarise,
    summarize_eval_records,
    variant_differences,
)
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1

pytestmark = pytest.mark.unit

PER_KM = "collisions_per_km"
# Short routes with many collisions, long routes with few.
SHORT, LONG = ("short", 250.0, 2), ("long", 2000.0, 2)


def records(*cells, variant="", mode="deterministic", seed=0):
    return [
        EpisodeRecord(
            run_id="r",
            episode=episode,
            seed=seed,
            checkpoint_step=1,
            policy_id="p",
            policy_mode=mode,
            suite="0:library",
            scenario=profile,
            variant=variant,
            split="tuning",
            scene_key=f"{profile}{episode}",
            termination="collision",
            terminated=True,
            truncated=False,
            episode_return=0.0,
            length=10,
            route_length_m=100.0,
            route_completion=0.5,
            distance_driven_m=metres,
            infractions={"collision_vehicle": int(episode < collisions)},
            comfort=dict.fromkeys(NUPLAN_COMFORT_V1.extrema, 0.0),
            family="rdm",
            profile=profile,
        )
        for profile, metres, collisions in cells
        for episode in range(4)
    ]


def table(episodes):
    return episodes_frame(episodes).assign(group="g")


def per_km(rows, where=None):
    rows = rows[rows["metric"] == PER_KM]
    if where is not None:
        rows = rows[rows["task"] == where]
    return rows["mean"].item()


@pytest.mark.parametrize("mode", ["deterministic", "rule_based"])
def test_profiles_weigh_the_same_in_every_report(mode):
    episodes = records(SHORT, LONG, mode=mode)
    # short: 2 in 1 km, long: 2 in 8 km. Pooled over both it would be 4 / 9.
    expected = (2 / 1 + 2 / 8) / 2
    frame = table(episodes)
    options = {"metric_names": [PER_KM], "reps": 200}

    assert per_km(summarise(frame, **options)) == pytest.approx(expected)
    assert per_km(summarise(frame, task_key=("family",), **options)) == pytest.approx(
        expected
    )
    families = family_table(frame, **options)
    assert per_km(families, "rdm/") == pytest.approx(expected)
    assert per_km(families, "mean") == pytest.approx(expected)
    by_profile = family_table(frame, by=("profile",), **options)
    assert per_km(by_profile, "long") == pytest.approx(2 / 8)
    assert summarize_eval_records(episodes)[f"eval/{PER_KM}"] == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["deterministic", "rule_based"])
def test_variant_differences_use_the_same_definition(mode):
    episodes = records(SHORT, LONG, variant="reactive", mode=mode)
    episodes += records(
        ("short", 250.0, 1),
        ("long", 2000.0, 0),
        variant="non_reactive",
        mode=mode,
    )
    rows = variant_differences(table(episodes), metric_names=[PER_KM], reps=200)
    found = rows[rows["family"] == "rdm"]["mean"].item()
    assert found == pytest.approx((2 + 0.25) / 2 - (1 + 0) / 2)


def test_a_profile_without_distance_makes_it_undefined_everywhere():
    episodes = records(SHORT, ("parked", 0.0, 0))
    frame = table(episodes)
    assert math.isnan(per_run(frame, ("family",))[PER_KM].item())
    assert math.isnan(per_km(summarise(frame, metric_names=[PER_KM], reps=10)))
    assert math.isnan(summarize_eval_records(episodes)[f"eval/{PER_KM}"])
