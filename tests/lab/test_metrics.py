import numpy as np
import pandas as pd
import pytest

from carlabev_lab.metrics.aggregate import probability_of_improvement, summarise
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.metrics.driving_score import (
    PENALTIES_V1,
    driving_score,
    route_completion,
    score_record,
)


def score(infractions=None, *, length=100.0, progress=80.0, offroad=0.0, reported=0.8):
    return driving_score(
        route_length_m=length,
        route_progress_m=progress,
        distance_offroad_m=offroad,
        reported_completion=reported,
        infractions=infractions or {},
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("infractions", "penalty"),
    [
        ({}, 1.0),
        ({"collision_pedestrian": 1}, 0.5),
        ({"red_light": 1, "collision_vehicle": 1}, 0.7 * 0.6),
        ({"collision_layout": 1}, 0.65),
        ({"red_light": 2}, 0.7**2),
        ({"offroad_termination": 1, "route_deviation": 1}, 1.0),
    ],
)
def test_leaderboard_penalties(infractions, penalty):
    result = score(infractions)
    assert result.route_completion == pytest.approx(0.8)
    assert result.penalty == pytest.approx(penalty)
    assert result.score == pytest.approx(0.8 * penalty)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("length", "progress", "offroad", "reported", "expected"),
    [
        (100.0, 100.0, 0.0, 1.0, 1.0),  # success on the road
        (100.0, 100.0, 20.0, 1.0, 0.8),  # success with 20 m off the road
        (100.0, 40.0, 10.0, 0.4, 0.3),
        (100.0, 5.0, 30.0, 0.05, 0.0),  # never below zero
        (0.0, 0.0, 3.0, 1.0, 1.0),  # zero-length route: the simulator's value
    ],
)
def test_offroad_distance_is_deducted_from_route_completion(
    length, progress, offroad, reported, expected
):
    kwargs = dict(route_length_m=length, route_progress_m=progress)
    rc = route_completion(**kwargs, distance_offroad_m=offroad, reported=reported)
    assert rc == pytest.approx(expected)


@pytest.mark.unit
def test_unknown_infraction_is_an_error():
    with pytest.raises(ValueError, match="Unmapped infractions for penalties_v1"):
        score({"blocked": 1})


@pytest.mark.unit
def test_record_is_scored_from_its_own_fields():
    record = EpisodeRecord(
        run_id="r",
        episode=0,
        seed=0,
        checkpoint_step=0,
        policy_id="p",
        policy_mode="deterministic",
        suite="s",
        scenario="a",
        variant="",
        split="eval",
        scene_key="k",
        termination="collision",
        terminated=True,
        truncated=False,
        episode_return=0.0,
        length=10,
        route_length_m=200.0,
        route_completion=0.5,
        route_progress_m=100.0,
        distance_offroad_m=10.0,
        infractions={"collision_pedestrian": 1},
    )
    result = score_record(record)
    assert result.route_completion == pytest.approx(0.45)
    assert result.score == pytest.approx(0.45 * 0.5)
    assert PENALTIES_V1.version == "penalties_v1"


def episodes(group, successes):
    return [
        {
            "group": group,
            "seed": seed,
            "suite": "s",
            "scenario": "a",
            "termination": "success" if episode < wins else "collision",
            "route_completion": 1.0,
            "route_length_m": 100.0,
            "route_progress_m": 100.0,
            "distance_offroad_m": 0.0,
            "infraction/collision_vehicle": float(episode >= wins),
        }
        for seed, wins in enumerate(successes)
        for episode in range(10)
    ]


@pytest.mark.unit
def test_summary_across_seeds():
    frame = pd.DataFrame(episodes("a", [8, 9, 10]) + episodes("b", [1, 2, 3]))

    table = summarise(frame, reps=200).set_index(["group", "metric"])
    success = table.loc[("a", "success")]

    assert success["mean"] == pytest.approx(0.9)
    assert success["std"] == pytest.approx(np.std([0.8, 0.9, 1.0], ddof=1))
    assert success["ci_low"] <= success["iqm"] <= success["ci_high"]
    assert table.loc[("b", "driving_score")]["mean"] == pytest.approx(0.2 + 0.8 * 0.6)
    assert probability_of_improvement(frame, "a", "b", reps=200)[0] == 1.0
    assert set(table["driving_score_table"]) == {"penalties_v1"}


@pytest.mark.unit
def test_episodes_without_progress_columns_are_rejected():
    frame = pd.DataFrame(episodes("a", [5])).drop(columns="distance_offroad_m")
    with pytest.raises(ValueError, match="distance_offroad_m"):
        summarise(frame, reps=10)
