import numpy as np
import pandas as pd
import pytest

from carlabev_lab.metrics.aggregate import probability_of_improvement, summarise
from carlabev_lab.metrics.driving_score import driving_score


@pytest.mark.unit
@pytest.mark.parametrize(
    ("infractions", "expected"),
    [
        ({}, 0.8),
        ({"collision_pedestrian": 1}, 0.8 * 0.5),
        ({"red_light": 1, "collision_vehicle": 1}, 0.8 * 0.7 * 0.6),
        ({"collision_layout": 1}, 0.8 * 0.65),
        ({"offroad_termination": 1}, 0.8),
    ],
)
def test_driving_score(infractions, expected):
    assert driving_score(0.8, infractions) == pytest.approx(expected)


@pytest.mark.unit
def test_unknown_infraction_is_an_error():
    with pytest.raises(ValueError, match="Unmapped"):
        driving_score(1.0, {"blocked": 1})


def episodes(group, successes):
    return [
        {
            "group": group,
            "seed": seed,
            "suite": "s",
            "scenario": "a",
            "termination": "success" if episode < wins else "collision",
            "route_completion": 1.0,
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
