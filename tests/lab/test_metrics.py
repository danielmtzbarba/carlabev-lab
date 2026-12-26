import numpy as np
import pandas as pd
import pytest

from rliable import metrics as rliable_metrics

from carlabev_lab.metrics.aggregate import (
    episode_scores,
    family_table,
    per_run,
    probability_of_improvement,
    summarise,
    summarize_eval_records,
    variant_differences,
)
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1
from carlabev_lab.metrics.driving_score import (
    PENALTIES_V1,
    PENALTIES_V2,
    driving_score,
    route_completion,
    score_record,
)


def score(infractions=None, *, length=100.0, progress=80.0, offroad=0.0):
    return driving_score(
        route_length_m=length,
        route_progress_m=progress,
        distance_offroad_m=offroad,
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
        ({"offroad_termination": 1, "route_deviation": 1}, 0.7 * 0.7),
        ({"route_deviation": 3}, 0.7**3),  # counted per event
    ],
)
def test_leaderboard_penalties(infractions, penalty):
    result = score(infractions)
    assert result.route_completion == pytest.approx(0.8)
    assert result.penalty == pytest.approx(penalty)
    assert result.score == pytest.approx(0.8 * penalty)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("progress", "offroad", "expected"),
    [
        (100.0, 0.0, 1.0),  # perfect episode: the only way to reach 1
        (100.0, 20.0, 0.8),  # success with 20 m off the road
        (40.0, 10.0, 0.3),
        (5.0, 30.0, 0.0),  # never below zero
    ],
)
def test_offroad_distance_is_deducted_from_route_completion(
    progress, offroad, expected
):
    rc = route_completion(
        route_length_m=100.0, route_progress_m=progress, distance_offroad_m=offroad
    )
    assert rc == pytest.approx(expected)


@pytest.mark.unit
def test_zero_length_route_cannot_be_scored():
    with pytest.raises(ValueError, match="Zero-length route"):
        score(length=0.0, progress=0.0)


@pytest.mark.unit
def test_unknown_infraction_is_an_error():
    with pytest.raises(ValueError, match="Unmapped infractions for penalties_v2"):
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
    assert PENALTIES_V2.version == "penalties_v2"


# Comfort extrema well inside every nuPlan threshold.
SMOOTH = {
    "lon_accel_min": -1.0,
    "lon_accel_max": 1.0,
    "abs_lat_accel_max": 1.0,
    "abs_yaw_rate_max": 0.1,
    "abs_yaw_accel_max": 0.1,
    "abs_lon_jerk_max": 1.0,
    "abs_jerk_mag_max": 1.0,
}


def episodes(group, successes):
    return [
        {
            **{f"comfort/{name}": value for name, value in SMOOTH.items()},
            "distance_driven_m": 100.0,
            "group": group,
            "seed": seed,
            "suite": "s",
            "scenario": "a",
            "family": "a",
            "profile": "",
            "variant": "",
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
    assert set(table["driving_score_table"]) == {"penalties_v2"}


@pytest.mark.unit
def test_invalid_episodes_are_left_out_and_counted():
    rows = episodes("a", [8, 9, 10])
    rows[0] |= {"invalid_reason": "zero_length_route", "route_length_m": 0.0}
    rows[0]["termination"] = "collision"  # would lower seed 0 if it were counted
    for row in rows[1:]:
        row["invalid_reason"] = ""
    table = summarise(pd.DataFrame(rows), reps=50).set_index("metric")

    assert table.loc["success", "mean"] == pytest.approx(np.mean([7 / 9, 0.9, 1.0]))
    assert set(table["invalid_episodes"]) == {1}


@pytest.mark.unit
def test_live_summary_counts_invalid_and_survives_an_all_invalid_batch():
    base = dict(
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
        termination="success",
        terminated=True,
        truncated=False,
        episode_return=1.0,
        length=5,
        route_length_m=100.0,
        route_completion=1.0,
        route_progress_m=100.0,
        comfort=SMOOTH,
    )
    bad = EpisodeRecord(
        **base | {"route_length_m": 0.0, "invalid_reason": "zero_length_route"}
    )
    red = EpisodeRecord(**base | {"infractions": {"red_light": 1}})
    stats = summarize_eval_records([EpisodeRecord(**base), red, bad])
    assert stats["eval/invalid"] == 1.0
    assert stats["eval/route_completed"] == 1.0
    assert stats["eval/infraction_free"] == 0.5
    assert stats["eval/success"] == 0.5

    stats = summarize_eval_records([EpisodeRecord(**base), bad])
    assert stats["eval/success"] == 1.0 and stats["eval/driving_score"] == 1.0

    stats = summarize_eval_records([bad])
    assert stats["eval/invalid"] == 1.0
    assert np.isnan(stats["eval/success"]) and np.isnan(stats["eval/driving_score"])


@pytest.mark.unit
def test_episodes_without_progress_columns_are_rejected():
    frame = pd.DataFrame(episodes("a", [5])).drop(columns="distance_offroad_m")
    with pytest.raises(ValueError, match="distance_offroad_m"):
        summarise(frame, reps=10)


def frame(*rows):
    """Episodes of one group, seed and task, from partial rows over a clean success."""
    base = episodes("g", [1])[0] | {"invalid_reason": ""}
    return pd.DataFrame([base | row for row in rows])


@pytest.mark.unit
def test_success_is_route_completed_and_infraction_free():
    scored = episode_scores(
        frame(
            {"infraction/collision_vehicle": 0},
            {"infraction/collision_vehicle": 0, "infraction/red_light": 1},
            {"infraction/collision_vehicle": 0, "infraction/route_deviation": 1},
            {"termination": "max_actions", "infraction/collision_vehicle": 0},
            {"termination": "collision", "infraction/collision_vehicle": 1},
        )
    )
    assert scored["route_completed"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert scored["infraction_free"].tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert scored["success"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    overlap = scored["route_completed"] * scored["infraction_free"]
    assert scored["success"].tolist() == overlap.tolist()


@pytest.mark.unit
def test_termination_rates_cover_every_simulator_cause():
    causes = ["success", "collision", "max_actions", "off_road", "out_of_bounds"]
    rows = [{"termination": c, "infraction/collision_vehicle": 0} for c in causes]
    scored = episode_scores(frame(*rows))
    for name in (
        "route_completed",
        "collision",
        "timeout",
        "off_road",
        "out_of_bounds",
    ):
        assert scored[name].sum() == 1.0, name


@pytest.mark.unit
def test_collisions_per_km_is_a_ratio_of_sums_per_run():
    runs = per_run(
        frame(
            {"distance_driven_m": 100.0, "infraction/collision_vehicle": 0},
            {"distance_driven_m": 900.0, "infraction/collision_vehicle": 0},
            {
                "distance_driven_m": 1000.0,
                "infraction/collision_vehicle": 0,
                "infraction/collision_pedestrian": 1,
                "infraction/collision_layout": 2,
            },
        )
    ).iloc[0]
    # 3 collisions over 2 km, not a mean of per-episode rates.
    assert runs["collisions_per_km"] == pytest.approx(1.5)
    assert runs["collision_pedestrian_per_km"] == pytest.approx(0.5)
    assert runs["collision_layout_per_km"] == pytest.approx(1.0)
    assert runs["collision_vehicle_per_km"] == 0.0


@pytest.mark.unit
def test_per_km_is_undefined_without_distance_and_does_not_break_the_summary():
    rows = frame({"distance_driven_m": 0.0, "infraction/collision_vehicle": 0})
    table = summarise(rows, reps=10).set_index("metric")
    assert np.isnan(table.loc["collisions_per_km", "mean"])
    assert np.isnan(table.loc["collisions_per_km", "iqm"])
    assert table.loc["success", "mean"] == 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("extremum", "value", "check", "ok"),
    [
        ("lon_accel_min", -4.05, "lon_accel_min", True),  # bounds are inclusive
        ("lon_accel_min", -4.06, "lon_accel_min", False),
        ("lon_accel_max", 2.40, "lon_accel_max", True),
        ("lon_accel_max", 2.41, "lon_accel_max", False),
        ("abs_lat_accel_max", 4.90, "lat_accel", False),
        ("abs_yaw_rate_max", 0.96, "yaw_rate", False),
        ("abs_yaw_accel_max", 1.94, "yaw_accel", False),
        ("abs_lon_jerk_max", 4.14, "lon_jerk", False),
        ("abs_jerk_mag_max", 8.37, "jerk_magnitude", True),
        ("abs_jerk_mag_max", 8.38, "jerk_magnitude", False),
    ],
)
def test_nuplan_comfort_thresholds(extremum, value, check, ok):
    result = NUPLAN_COMFORT_V1.evaluate(SMOOTH | {extremum: value})
    assert result[check] is ok
    assert all(passed for name, passed in result.items() if name != check)

    scored = episode_scores(
        frame({f"comfort/{extremum}": value, "infraction/collision_vehicle": 0})
    )
    assert scored[f"comfort_ok/{check}"].item() == float(ok)
    assert scored["comfortable"].item() == float(ok)


@pytest.mark.unit
def test_missing_comfort_extremum_is_an_error():
    with pytest.raises(ValueError, match="abs_jerk_mag_max"):
        NUPLAN_COMFORT_V1.evaluate(
            {k: v for k, v in SMOOTH.items() if k != "abs_jerk_mag_max"}
        )
    with pytest.raises(ValueError, match="comfort/abs_jerk_mag_max"):
        episode_scores(frame({}).drop(columns="comfort/abs_jerk_mag_max"))


@pytest.mark.unit
def test_unmapped_infraction_column_is_an_error():
    with pytest.raises(ValueError, match="Unmapped infractions"):
        episode_scores(frame({"infraction/blocked": 1}))


@pytest.mark.unit
def test_frame_scores_match_record_scores():
    cases = [
        dict(route_progress_m=100.0, distance_offroad_m=0.0, infractions={}),
        dict(
            route_progress_m=100.0,
            distance_offroad_m=20.0,
            infractions={"red_light": 2},
        ),
        dict(
            route_progress_m=30.0,
            distance_offroad_m=5.0,
            infractions={"collision_pedestrian": 1, "collision_layout": 1},
        ),
    ]
    rows = [
        {
            "route_progress_m": c["route_progress_m"],
            "distance_offroad_m": c["distance_offroad_m"],
            "infraction/collision_vehicle": 0,
            **{f"infraction/{k}": v for k, v in c["infractions"].items()},
        }
        for c in cases
    ]
    scored = episode_scores(frame(*rows))
    for case, ds in zip(cases, scored["driving_score"], strict=True):
        expected = score(
            case["infractions"],
            progress=case["route_progress_m"],
            offroad=case["distance_offroad_m"],
        )
        assert ds == pytest.approx(expected.score)


def rliable_reference(score_dict, func, *, reps):
    """rliable's own estimates. Its stratified bootstrap draws from NumPy's global
    RNG and ignores random_state, so the global RNG is seeded for the call."""
    import warnings

    from rliable import library

    state = np.random.get_state()
    np.random.seed(0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return library.get_interval_estimates(
                score_dict, func, reps=reps, random_state=np.random.RandomState(0)
            )
    finally:
        np.random.set_state(state)


def runs_of(group, family, variant, wins_per_seed, *, collisions=None):
    """10 episodes per seed; `wins` succeed, the rest collide with a vehicle."""
    rows = []
    for seed, wins in enumerate(wins_per_seed):
        for episode in range(10):
            won = episode < wins
            rows.append(
                episodes(group, [10])[0]
                | {
                    "seed": seed,
                    "family": family,
                    "variant": variant,
                    "termination": "success" if won else "collision",
                    "infraction/collision_vehicle": 0 if won else 1,
                }
            )
    return rows


@pytest.mark.unit
def test_task_key_sets_the_strata():
    frame = pd.DataFrame(
        runs_of("g", "jaywalk", "reactive", [5, 6])
        + runs_of("g", "jaywalk", "non_reactive", [7, 8])
        + runs_of("g", "lead_brake", "non_reactive", [9, 9])
    )
    fine = summarise(frame, reps=10).set_index("metric")
    coarse = summarise(frame, task_key=("family",), reps=10).set_index("metric")
    assert fine.loc["success", "tasks"] == 3
    assert coarse.loc["success", "tasks"] == 2
    with pytest.raises(ValueError, match="task key columns"):
        summarise(frame.drop(columns="profile"), reps=10)


@pytest.mark.unit
def test_family_table_rows_and_unweighted_family_mean():
    frame = pd.DataFrame(
        runs_of("g", "jaywalk", "non_reactive", [2, 4, 6])
        + runs_of("g", "lead_brake", "non_reactive", [8, 8, 8])
    )
    table = family_table(frame, metric_names=["success"], reps=100)
    rows = table.set_index("task")

    assert rows.loc["jaywalk/non_reactive", "mean"] == pytest.approx(0.4)
    assert rows.loc["jaywalk/non_reactive", "std"] == pytest.approx(0.2)
    assert rows.loc["lead_brake/non_reactive", "mean"] == pytest.approx(0.8)
    assert rows.loc["mean", "mean"] == pytest.approx(0.6)
    assert rows.loc["mean", "seeds"] == 3
    for _, row in table.iterrows():
        assert row["ci_low"] <= row["iqm"] <= row["ci_high"]


@pytest.mark.unit
def test_variant_differences_are_paired_by_seed():
    frame = pd.DataFrame(
        runs_of("g", "jaywalk", "reactive", [3, 5, 7])
        + runs_of("g", "jaywalk", "non_reactive", [6, 6, 9])
        + runs_of("g", "lead_brake", "reactive", [8, 8, 8])
        + runs_of("g", "lead_brake", "non_reactive", [8, 9, 10])
    )
    table = variant_differences(frame, metric_names=["success"], reps=200)
    rows = table.set_index("family")

    # Jaywalk: -0.3, -0.1, -0.2 per seed.
    assert rows.loc["jaywalk", "mean"] == pytest.approx(-0.2)
    assert rows.loc["jaywalk", "estimate"] == pytest.approx(-0.2)
    assert rows.loc["jaywalk", "std"] == pytest.approx(0.1)
    assert rows.loc["jaywalk", "ci_low"] <= -0.2 <= rows.loc["jaywalk", "ci_high"]
    # Lead brake: 0.0, -0.1, -0.2; the mean row averages families per seed.
    assert rows.loc["lead_brake", "mean"] == pytest.approx(-0.1)
    assert rows.loc["mean", "mean"] == pytest.approx(-0.15)
    assert set(table["difference"]) == {"reactive - non_reactive"}


@pytest.mark.unit
def test_variant_differences_need_both_variants_for_every_seed():
    frame = pd.DataFrame(
        runs_of("g", "jaywalk", "reactive", [3, 5])
        + runs_of("g", "jaywalk", "non_reactive", [6])
    )
    with pytest.raises(ValueError, match="every seed needs both"):
        variant_differences(frame, metric_names=["success"], reps=10)
    only_one = pd.DataFrame(runs_of("g", "jaywalk", "reactive", [3, 5]))
    with pytest.raises(ValueError, match="needs both"):
        variant_differences(only_one, metric_names=["success"], reps=10)

    # Seed 2 played lead_brake but no jaywalk at all: named, not a silent NaN.
    gap = pd.DataFrame(
        runs_of("g", "jaywalk", "reactive", [3, 5])
        + runs_of("g", "jaywalk", "non_reactive", [6, 6])
        + runs_of("g", "lead_brake", "reactive", [3, 5, 7])
        + runs_of("g", "lead_brake", "non_reactive", [6, 6, 7])
    )
    with pytest.raises(ValueError, match=r"g/jaywalk.*seeds \[2\] have no 'reactive'"):
        variant_differences(gap, metric_names=["success"], reps=10)


@pytest.mark.unit
def test_probability_of_improvement_reads_as_a_is_better_for_every_metric():
    careful = runs_of("careful", "jaywalk", "", [8, 9, 9, 10])
    reckless = runs_of("reckless", "jaywalk", "", [1, 2, 2, 3])
    frame = pd.DataFrame(careful + reckless)
    for metric in ("success", "collision", "collisions_per_km"):
        point, low, high = probability_of_improvement(
            frame, "careful", "reckless", metric, reps=100
        )
        assert point == 1.0, metric
        assert low <= point <= high
    with pytest.raises(ValueError, match="Unknown metric"):
        probability_of_improvement(frame, "careful", "reckless", "speed", reps=10)


@pytest.mark.unit
def test_iqm_matches_rliable_and_is_deterministic():
    frame = pd.DataFrame(
        runs_of("g", "jaywalk", "", [2, 5, 6, 7, 9])
        + runs_of("g", "lead_brake", "", [4, 4, 8, 9, 10])
    )
    first = summarise(frame, metric_names=["success"], reps=500, seed=3)
    again = summarise(frame, metric_names=["success"], reps=500, seed=3)
    pd.testing.assert_frame_equal(first, again)

    matrix = np.array([[0.2, 0.4], [0.5, 0.4], [0.6, 0.8], [0.7, 0.9], [0.9, 1.0]])
    assert first["iqm"].item() == pytest.approx(rliable_metrics.aggregate_iqm(matrix))


@pytest.mark.unit
def test_aggregation_runtime_at_paper_scale():
    """10 seeds x 2 suites x ~1000 episodes, 50k bootstrap reps: well under a minute."""
    import time

    rng = np.random.default_rng(0)
    rows = []
    for seed in range(10):
        for suite, families in (
            ("nav", ["easy", "hard"]),
            ("risk", ["jaywalk", "lead_brake"]),
        ):
            for episode in range(1000):
                won = bool(rng.random() < 0.7)
                rows.append(
                    episodes("g", [10])[0]
                    | {
                        "seed": seed,
                        "suite": suite,
                        "family": families[episode % 2],
                        "termination": "success" if won else "collision",
                        "infraction/collision_vehicle": 0 if won else 1,
                        "distance_driven_m": float(rng.uniform(20, 300)),
                    }
                )
    frame = pd.DataFrame(rows)
    start = time.perf_counter()
    summarise(frame, metric_names=["success", "driving_score"], reps=50_000)
    assert time.perf_counter() - start < 60


@pytest.mark.unit
def test_intervals_depend_only_on_the_bootstrap_seed():
    frame = pd.DataFrame(episodes("a", [2, 5, 6, 7, 9]))
    first = summarise(frame, reps=500, seed=3)
    np.random.seed(99)  # other code using the global RNG must not matter
    pd.testing.assert_frame_equal(first, summarise(frame, reps=500, seed=3))

    np.random.seed(7)
    expected = np.random.random()
    np.random.seed(7)
    summarise(frame, reps=50, seed=3)
    assert np.random.random() == expected  # the caller's state is restored


@pytest.mark.unit
def test_probability_of_improvement_matches_rliable():
    from carlabev_lab.metrics.aggregate import _improvement, _improvement_interval

    rng = np.random.default_rng(1)
    x = rng.integers(0, 11, size=(5, 3)) / 10  # ties included
    y = rng.integers(0, 11, size=(4, 3)) / 10
    assert _improvement(x, y) == pytest.approx(
        rliable_metrics.probability_of_improvement(x, y)
    )
    identical = np.array([[0.1, 0.2], [0.3, 0.4]])
    assert _improvement(identical, identical) == 0.5

    ours = _improvement_interval(x, y, reps=5000, seed=0)
    _, reference = rliable_reference(
        {"p": (x, y)}, rliable_metrics.probability_of_improvement, reps=5000
    )
    assert ours == pytest.approx(tuple(np.ravel(reference["p"])), abs=0.03)
    assert ours == _improvement_interval(x, y, reps=5000, seed=0)


@pytest.mark.unit
def test_iqm_and_mean_intervals_match_rliable():
    from carlabev_lab.metrics.aggregate import _stats

    rng = np.random.default_rng(2)
    matrix = rng.uniform(size=(10, 6))
    ours = _stats(matrix, reps=5000, seed=0)
    points, intervals = rliable_reference(
        {"m": matrix}, lambda x: np.array([rliable_metrics.aggregate_iqm(x)]), reps=5000
    )
    assert ours["iqm"] == pytest.approx(points["m"][0])
    assert (ours["ci_low"], ours["ci_high"]) == pytest.approx(
        (intervals["m"][0, 0], intervals["m"][1, 0]), abs=0.02
    )

    column = matrix[:, [0]] - matrix[:, [1]]
    ours = _stats(column, reps=5000, seed=0, aggregate="mean")
    points, intervals = rliable_reference(
        {"m": column},
        lambda x: np.array([rliable_metrics.aggregate_mean(x)]),
        reps=5000,
    )
    assert ours["iqm"] == pytest.approx(points["m"][0])
    assert (ours["ci_low"], ours["ci_high"]) == pytest.approx(
        (intervals["m"][0, 0], intervals["m"][1, 0]), abs=0.03
    )


@pytest.mark.unit
def test_probability_of_improvement_needs_the_same_strata():
    frame = pd.DataFrame(
        runs_of("a", "jaywalk", "", [8, 9])
        + runs_of("a", "lead_brake", "", [8, 9])
        + runs_of("b", "jaywalk", "", [2, 3])
        + runs_of("b", "rdm", "", [2, 3])
    )
    with pytest.raises(ValueError, match=r"only in 'a': \['s/lead_brake//'\]"):
        probability_of_improvement(frame, "a", "b", reps=10)
    with pytest.raises(ValueError, match="No valid episodes for group 'c'"):
        probability_of_improvement(frame, "a", "c", reps=10)


@pytest.mark.unit
def test_rates_are_defined_for_a_policy_that_never_moves():
    """drl validate's rliable check relies on this (collisions per km is NaN)."""
    from carlabev_lab.metrics.aggregate import RATES

    still = pd.DataFrame(episodes("a", [0, 0])).assign(
        distance_driven_m=0.0, termination="max_actions"
    )
    still["infraction/collision_vehicle"] = 0
    table = summarise(still, metric_names=RATES, reps=50)
    assert table[["mean", "iqm", "ci_low", "ci_high"]].notna().all().all()


@pytest.mark.unit
def test_a_group_with_only_invalid_episodes_is_kept_and_counted():
    good = pd.DataFrame(episodes("a", [5, 6])).assign(invalid_reason="")
    bad = pd.DataFrame(episodes("b", [5])).assign(
        invalid_reason="zero_length_route", route_length_m=0.0
    )
    table = summarise(pd.concat([good, bad]), reps=20).set_index(["group", "metric"])
    row = table.loc[("b", "success")]
    assert row["seeds"] == 0 and row["invalid_episodes"] == 10
    assert np.isnan(row["mean"]) and np.isnan(row["iqm"])
    assert table.loc[("a", "success"), "seeds"] == 2


@pytest.mark.unit
def test_family_mean_weighs_each_family_once():
    # jaywalk has two variant rows (0.2 and 0.4 → 0.3), rdm one row (0.9).
    frame = pd.DataFrame(
        runs_of("g", "jaywalk", "reactive", [2, 2])
        + runs_of("g", "jaywalk", "non_reactive", [4, 4])
        + runs_of("g", "rdm", "", [9, 9])
    )
    rows = family_table(frame, metric_names=["success"], reps=50).set_index("task")
    assert rows.loc["mean", "mean"] == pytest.approx((0.3 + 0.9) / 2)  # not 0.5


@pytest.mark.unit
def test_running_summary_equals_the_batch_summary_at_every_step():
    from carlabev_lab.metrics.aggregate import RunningSummary

    base = dict(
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
        terminated=True,
        truncated=False,
        episode_return=1.0,
        length=5,
        route_length_m=100.0,
        comfort=SMOOTH,
    )
    records = [
        EpisodeRecord(
            **base,
            termination="success",
            route_completion=1.0,
            route_progress_m=100.0,
            distance_driven_m=100.0,
        ),
        EpisodeRecord(
            **base,
            termination="collision",
            route_completion=0.4,
            route_progress_m=40.0,
            distance_driven_m=45.0,
            infractions={"collision_vehicle": 1},
        ),
        EpisodeRecord(
            **base | {"route_length_m": 0.0},
            termination="success",
            route_completion=1.0,
            invalid_reason="zero_length_route",
        ),
        EpisodeRecord(
            **base,
            termination="max_actions",
            route_completion=0.2,
            route_progress_m=20.0,
            distance_driven_m=20.0,
            infractions={"red_light": 1},
        ),
    ]
    running = RunningSummary()
    for count, record in enumerate(records, start=1):
        running.add(record)
        expected = summarize_eval_records(records[:count])
        got = running.stats()
        assert got.keys() == expected.keys()
        for key, value in expected.items():
            assert got[key] == pytest.approx(value, nan_ok=True), key
    assert got["eval/invalid"] == 1.0
    assert got["eval/success"] == pytest.approx(1 / 3)
    assert got["eval/collisions_per_km"] == pytest.approx(1 / 0.165)


@pytest.mark.unit
def test_penalties_v1_stays_as_adr_0014_approved_it():
    infractions = {"offroad_termination": 1, "route_deviation": 1}
    assert PENALTIES_V1.penalty(infractions) == 1.0
    assert PENALTIES_V2.penalty(infractions) == pytest.approx(0.49)
    for name in ("collision_pedestrian", "collision_vehicle", "collision_layout"):
        assert PENALTIES_V1.penalties[name] == PENALTIES_V2.penalties[name]
    assert PENALTIES_V2.penalties["red_light"] == PENALTIES_V1.penalties["red_light"]


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(1, 1), (3, 1), (4, 1), (5, 3), (10, 6), (7, 2)])
def test_iqm_equals_rliable_for_any_size(shape):
    from carlabev_lab.metrics.aggregate import _iqm

    scores = np.random.default_rng(sum(shape)).uniform(size=shape)
    assert _iqm(scores) == pytest.approx(rliable_metrics.aggregate_iqm(scores))
    batch = np.stack([scores, scores[::-1]])
    assert _iqm(batch) == pytest.approx([rliable_metrics.aggregate_iqm(scores)] * 2)
