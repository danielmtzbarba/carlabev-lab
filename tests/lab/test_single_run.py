"""Intervals for one run of a rule-based policy."""

import math

import numpy as np
import pandas as pd
import pytest

from carlabev_lab.cli import report
from carlabev_lab.metrics.aggregate import (
    family_table,
    per_run,
    summarise,
    variant_differences,
)
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1
from carlabev_lab.metrics.single_run import (
    Task,
    bootstrap_interval,
    rate_interval,
    wilson,
)

pytestmark = pytest.mark.unit


def outcomes(hits, n):
    values = np.zeros(n)
    values[:hits] = 1.0
    return [(values, np.ones(n))]


# Published examples: Newcombe (1998), interval estimation for a single
# proportion (Table I, method 3) and for a difference (Table II, method 10).
@pytest.mark.parametrize(
    ("hits", "n", "low", "high"),
    [
        (81, 263, 0.2553, 0.3662),
        (15, 148, 0.0624, 0.1605),
        (0, 20, 0.0, 0.1611),
        (1, 29, 0.0061, 0.1718),
    ],
)
def test_wilson_matches_published_intervals(hits, n, low, high):
    assert wilson(hits / n, n) == pytest.approx((low, high), abs=5e-5)


@pytest.mark.parametrize(
    ("a", "m", "b", "n", "low", "high"),
    [
        (56, 70, 48, 80, 0.0524, 0.3339),
        (9, 10, 3, 10, 0.1705, 0.8090),
        (5, 56, 0, 29, -0.0381, 0.1926),
        (0, 10, 0, 10, -0.2775, 0.2775),
    ],
)
def test_newcombe_matches_published_intervals(a, m, b, n, low, high):
    got = rate_interval([Task(1.0, outcomes(a, m)), Task(-1.0, outcomes(b, n))])
    assert got.method == "newcombe"
    assert (got.low, got.high) == pytest.approx((low, high), abs=5e-5)


def test_no_collision_in_30_episodes_is_not_certainty():
    got = rate_interval([Task(1.0, outcomes(0, 30))])
    assert (got.point, got.low) == (0.0, 0.0)
    assert got.high == pytest.approx(0.1135, abs=5e-4)


def test_tasks_of_equal_size_give_the_plain_wilson_interval():
    tasks = [Task(0.25, outcomes(hits, 50)) for hits in (50, 50, 48, 42)]
    got = rate_interval(tasks)
    assert got.point == pytest.approx(0.95)
    assert (got.low, got.high) == pytest.approx(wilson(0.95, 200))


def test_tasks_of_unequal_size_use_the_effective_sample_size():
    got = rate_interval([Task(0.5, outcomes(9, 10)), Task(0.5, outcomes(50, 100))])
    effective = 1.0 / (0.25 / 10 + 0.25 / 100)
    assert got.point == pytest.approx(0.7)
    assert (got.low, got.high) == pytest.approx(wilson(0.7, effective))


def test_the_bootstrap_by_hand():
    # Two episodes, 0 and 1: resampled means are 0, 0.5, 1 w.p. 1/4, 1/2, 1/4.
    task = Task(1.0, [(np.array([0.0, 1.0]), np.ones(2))])
    got = bootstrap_interval([task], reps=4000, seed=0)
    assert (got.point, got.low, got.high) == (0.5, 0.0, 1.0)


def test_the_bootstrap_resamples_within_strata():
    # All the variation is between the strata: none within, so no interval.
    strata = [(np.zeros(10), np.ones(10)), (np.ones(10), np.ones(10))]
    got = bootstrap_interval([Task(1.0, strata)], reps=2000, seed=0)
    assert got.point == 0.5 and math.isnan(got.low) and math.isnan(got.high)


def test_the_bootstrap_agrees_with_the_normal_interval_of_a_mean():
    values = np.random.default_rng(1).normal(0.7, 0.1, 2000)
    task = Task(1.0, [(values, np.ones(len(values)))])
    got = bootstrap_interval([task], reps=20_000, seed=0)
    half = 1.959964 * values.std() / math.sqrt(len(values))
    expected = (values.mean() - half, values.mean() + half)
    assert (got.low, got.high) == pytest.approx(expected, abs=3e-4)


def test_the_bootstrap_is_seeded_and_handles_no_distance():
    task = Task(1.0, [(np.arange(20.0), np.ones(20))])
    once = bootstrap_interval([task], reps=1000, seed=3)
    assert once == bootstrap_interval([task], reps=1000, seed=3)
    parked = Task(1.0, [(np.zeros(3), np.zeros(3))])
    assert math.isnan(bootstrap_interval([parked], reps=100, seed=0).point)


def episodes(group="g", mode="rule_based", seeds=(0,), cells=None):
    """``cells``: (family, profile, variant, episodes, collisions)."""
    cells = cells or [
        ("jaywalk", "p", "non_reactive", 30, 0),
        ("jaywalk", "p", "reactive", 30, 6),
        ("runner", "p", "non_reactive", 20, 0),
        ("runner", "p", "reactive", 40, 4),
    ]
    rows = []
    for seed in seeds:
        for family, profile, variant, n, collisions in cells:
            for i in range(n):
                hit = i < collisions
                rows.append(
                    {
                        "group": group,
                        "seed": seed,
                        "policy_mode": mode,
                        "suite": "0:library",
                        "family": family,
                        "profile": profile,
                        "variant": variant,
                        "termination": "collision" if hit else "success",
                        "route_length_m": 100.0,
                        "route_progress_m": 40.0 if hit else 100.0,
                        "route_completion": 0.4 if hit else 1.0,
                        "distance_driven_m": 40.0 if hit else 100.0,
                        "distance_offroad_m": 0.0,
                        "infraction/collision_vehicle": int(hit),
                        **{
                            f"comfort/{name}": 0.0 for name in NUPLAN_COMFORT_V1.extrema
                        },
                    }
                )
    return pd.DataFrame(rows)


def test_the_summary_of_a_rule_based_run():
    table = summarise(episodes(), reps=2000).set_index("metric")
    collision = table.loc["collision"]
    assert collision["mean"] == pytest.approx(np.mean([0, 6 / 30, 0, 4 / 40]))
    assert (collision["uncertainty"], collision["interval"]) == ("episodes", "wilson")
    assert collision["ci_low"] < collision["mean"] < collision["ci_high"]
    assert collision["seeds"] == 1
    assert math.isnan(collision["std"]) and math.isnan(collision["iqm"])
    score = table.loc["driving_score"]
    assert score["interval"] == "bootstrap"
    assert score["ci_low"] < score["mean"] < score["ci_high"]


def test_point_estimates_are_the_per_run_means_for_every_metric():
    frame = episodes()
    runs, table = per_run(frame), summarise(frame, reps=500)
    for row in table.itertuples():
        expected = runs[row.metric].mean()
        assert row.mean == pytest.approx(expected, nan_ok=True), row.metric


def test_identical_episodes_give_wilson_for_rates_and_no_bootstrap_interval():
    frame = episodes(cells=[("nav", "easy", "", 30, 0)])
    table = summarise(frame, reps=500).set_index("metric")
    assert table.loc["collision", "ci_high"] == pytest.approx(0.1135, abs=5e-4)
    for metric in ("driving_score", "collisions_per_km"):
        assert math.isnan(table.loc[metric, "ci_low"]), metric
        assert not math.isnan(table.loc[metric, "mean"]), metric


@pytest.mark.parametrize(
    ("mode", "seeds"),
    [("deterministic", (0,)), ("stochastic", (0,)), ("rule_based", (0, 1))],
)
def test_everything_else_is_summarised_over_seeds(mode, seeds):
    table = summarise(episodes(mode=mode, seeds=seeds), reps=500)
    assert set(table["uncertainty"]) == {"seeds"}
    assert not table["iqm"].isna().all()


def test_a_learner_s_numbers_do_not_depend_on_the_autopilot_beside_it():
    learner = episodes("learner", "deterministic", (0, 1, 2))
    both = pd.concat([learner, episodes("autopilot")], ignore_index=True)
    alone = summarise(learner, reps=500)
    beside = summarise(both, reps=500)
    beside = beside[beside["group"] == "learner"].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, beside, check_dtype=False)


def test_episodes_without_a_policy_mode_are_summarised_over_seeds():
    table = summarise(episodes().drop(columns="policy_mode"), reps=200)
    assert set(table["uncertainty"]) == {"seeds"}


def test_invalid_episodes_are_left_out_of_the_intervals():
    frame = episodes(cells=[("nav", "easy", "", 30, 0)])
    frame["invalid_reason"] = [""] * 20 + ["zero_length_route"] * 10
    table = summarise(frame, reps=200).set_index("metric")
    assert table.loc["collision", "ci_high"] == pytest.approx(wilson(0.0, 20)[1])


def test_family_rows_and_their_mean():
    table = family_table(episodes(), metric_names=["collision"], reps=500)
    rows = table.set_index("task")
    reactive = rows.loc["jaywalk/reactive"]
    assert (reactive["ci_low"], reactive["ci_high"]) == pytest.approx(wilson(0.2, 30))
    families = [(0.0 + 0.2) / 2, (0.0 + 0.1) / 2]
    assert rows.loc["mean", "mean"] == pytest.approx(np.mean(families))
    assert set(table["uncertainty"]) == {"episodes"}


def test_variant_differences_over_episodes():
    table = variant_differences(
        episodes(), metric_names=["collision", "driving_score"], reps=2000
    ).set_index(["family", "metric"])
    row = table.loc[("jaywalk", "collision")]
    expected = rate_interval([Task(1.0, outcomes(6, 30)), Task(-1.0, outcomes(0, 30))])
    assert row["estimate"] == row["mean"] == pytest.approx(0.2)
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(expected[1:3])
    assert row["interval"] == "newcombe"
    overall = table.loc[("mean", "collision")]
    assert overall["mean"] == pytest.approx((0.2 + 0.1) / 2)
    score = table.loc[("jaywalk", "driving_score")]
    assert score["interval"] == "bootstrap"
    assert score["ci_low"] < score["mean"] < score["ci_high"] < 0


def test_both_report_commands_show_the_intervals(tmp_path, capsys):
    path = tmp_path / "runs/s/e-autopilot/seed_0/episodes/eval.parquet"
    path.parent.mkdir(parents=True)
    episodes().drop(columns="group").to_parquet(path, index=False)
    common = ["--runs", str(tmp_path / "runs"), "--reps", "500"]

    report.aggregate([*common, "--out", str(tmp_path / "summary.csv")])
    out = capsys.readouterr().out
    assert "1 run" in out and "Mean [95% CI]" in out and "IQM [95% CI]\n" not in out
    assert set(pd.read_csv(tmp_path / "summary.csv")["uncertainty"]) == {"episodes"}

    report.tables([*common, "--out", str(tmp_path / "tables")])
    out = capsys.readouterr().out
    assert "unpaired" in out and "over episodes" in out
    for name in ("families", "variants"):
        table = pd.read_csv(tmp_path / "tables" / f"{name}.csv")
        assert set(table["uncertainty"]) == {"episodes"}, name
