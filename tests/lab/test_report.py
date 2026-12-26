"""`drl report aggregate` and `drl report tables` end to end on synthetic files."""

import json

import numpy as np
import pandas as pd
import pytest

from carlabev_lab.cli import report

SMOOTH = {
    "lon_accel_min": -1.0,
    "lon_accel_max": 1.0,
    "abs_lat_accel_max": 1.0,
    "abs_yaw_rate_max": 0.1,
    "abs_yaw_accel_max": 0.1,
    "abs_lon_jerk_max": 1.0,
    "abs_jerk_mag_max": 1.0,
}


def episode_rows(skill, seed, variants, rng):
    for index, family in enumerate(["jaywalk", "lead_brake"] * 10):
        for variant in variants:
            won = rng.random() < skill - 0.2 * (variant == "reactive")
            yield {
                "run_id": "r",
                "episode": index,
                "seed": seed,
                "checkpoint_step": 1,
                "policy_id": "p",
                "policy_mode": "deterministic",
                "suite": "0:library",
                "scenario": f"{family}-{index}",
                "family": family,
                "profile": "",
                "variant": variant,
                "split": "eval",
                "scene_key": f"k{index}",
                "termination": "success" if won else "collision",
                "terminated": True,
                "truncated": False,
                "episode_return": 1.0,
                "length": 10,
                "route_length_m": 100.0,
                "route_completion": 1.0 if won else 0.5,
                "route_progress_m": 100.0 if won else 50.0,
                "distance_driven_m": 100.0 if won else 50.0,
                "distance_offroad_m": 0.0,
                "infraction/collision_vehicle": int(not won),
                "invalid_reason": "",
                **{f"comfort/{k}": v for k, v in SMOOTH.items()},
            }


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "110")
    rng = np.random.default_rng(0)

    def write(variants):
        for experiment, skill in (("good", 0.9), ("bad", 0.5)):
            for seed in range(3):
                folder = tmp_path / "runs" / "s" / experiment / f"seed_{seed}"
                (folder / "episodes").mkdir(parents=True, exist_ok=True)
                rows = list(episode_rows(skill, seed, variants, rng))
                pd.DataFrame(rows).to_parquet(folder / "episodes" / "eval.parquet")

    return write


def external_file(path):
    metrics = {
        "metrics_schema_version": 1,
        "outcome": {"termination": "success", "truncated": False, "duration_s": 9.0},
        "progress": {
            "route_length_m": 80.0,
            "route_progress_m": 80.0,
            "route_completion": 1.0,
            "distance_driven_m": 80.0,
            "distance_offroad_m": 0.0,
        },
        "infractions": [],
        "ttc": {"time_below_ttc_s": {"1.0": 0.0}},
        "comfort": SMOOTH,
    }
    with path.open("w") as handle:
        for seed in range(2):
            for episode in range(4):
                line = {
                    "source": "carla",
                    "run_id": "c",
                    "episode": episode,
                    "seed": seed,
                    "checkpoint_step": 1,
                    "policy_id": "p",
                    "policy_mode": "deterministic",
                    "suite": "0:library",
                    "scenario": "rdm",
                    "split": "eval",
                    "terminated": True,
                    "truncated": False,
                    "episode_info": {
                        "return": 1.0,
                        "length": 9,
                        "metrics": metrics,
                        "scene_descriptor": {
                            "scene": "rdm",
                            "scene_profile_id": "easy",
                        },
                    },
                }
                handle.write(json.dumps(line) + "\n")


@pytest.mark.unit
def test_aggregate_with_external_records_and_compare(runs, tmp_path, capsys):
    runs(["non_reactive"])
    external_file(tmp_path / "carla.jsonl")
    report.aggregate(
        ["--reps", "200", "--compare", "s/good", "s/bad"]
        + ["--external", "carla/p=carla.jsonl"]
    )
    out = capsys.readouterr().out

    summary = pd.read_csv(tmp_path / "results" / "summary.csv")
    assert set(summary["group"]) == {"s/good", "s/bad", "carla/p"}
    carla = summary[(summary["group"] == "carla/p") & (summary["metric"] == "success")]
    assert carla["mean"].item() == 1.0 and carla["seeds"].item() == 2
    compare = pd.read_csv(tmp_path / "results" / "summary_compare.csv")
    assert compare.set_index("metric").loc["success", "probability"] > 0.5
    for text in ("CarlaBEV Report · Aggregate", "s/good", "carla/p", "compare"):
        assert text in out


@pytest.mark.unit
def test_tables_write_families_and_paired_variants(runs, tmp_path, capsys):
    runs(["non_reactive", "reactive"])
    report.tables(["--reps", "200", "--metrics", "success,collision"])
    out = capsys.readouterr().out

    families = pd.read_csv(tmp_path / "results" / "tables" / "families.csv")
    assert {"jaywalk/reactive", "lead_brake/non_reactive", "mean"} <= set(
        families["task"]
    )
    variants = pd.read_csv(tmp_path / "results" / "tables" / "variants.csv")
    assert set(variants["family"]) == {"jaywalk", "lead_brake", "mean"}
    assert set(variants["metric"]) == {"success", "collision"}
    for text in ("CarlaBEV Report · Tables", "per family × variant", "paired by seed"):
        assert text in out


@pytest.mark.unit
def test_tables_without_both_variants_skip_differences(runs, tmp_path, capsys):
    runs(["non_reactive"])
    report.tables(["--reps", "50"])
    out = capsys.readouterr().out
    assert "variant differences skipped for s/bad: no family has both" in out
    assert not (tmp_path / "results" / "tables" / "variants.csv").exists()
    assert (tmp_path / "results" / "tables" / "families.csv").exists()


@pytest.mark.unit
def test_one_group_without_a_variant_does_not_stop_the_others(runs, tmp_path, capsys):
    runs(["non_reactive", "reactive"])
    lone = tmp_path / "runs" / "s" / "lone" / "seed_0" / "episodes"
    lone.mkdir(parents=True)
    rows = list(episode_rows(0.7, 0, ["reactive"], np.random.default_rng(1)))
    pd.DataFrame(rows).to_parquet(lone / "eval.parquet")
    report.tables(["--reps", "50", "--metrics", "success"])
    out = capsys.readouterr().out

    variants = pd.read_csv(tmp_path / "results" / "tables" / "variants.csv")
    assert set(variants["group"]) == {"s/good", "s/bad"}
    assert "variant differences skipped for s/lone: no family has both" in out
    families = pd.read_csv(tmp_path / "results" / "tables" / "families.csv")
    assert "s/lone" in set(families["group"])


@pytest.mark.unit
def test_bad_arguments_are_reported(runs):
    runs(["non_reactive"])
    with pytest.raises(ValueError, match="Unknown metric"):
        report.aggregate(["--metrics", "speed"])
    with pytest.raises(SystemExit, match="GROUP=PATH"):
        report.aggregate(["--external", "no-group.jsonl"])
    with pytest.raises(SystemExit, match="no such file"):
        report.aggregate(["--external", "g=missing.jsonl"])


@pytest.mark.unit
def test_external_accepts_absolute_glob_patterns(runs, tmp_path):
    runs(["non_reactive"])
    folder = tmp_path / "carla"
    folder.mkdir()
    external_file(folder / "a.jsonl")
    external_file(folder / "b.jsonl")
    frame = report.load_external([f"carla/p={folder}/*.jsonl"])
    assert len(frame) == 16 and set(frame["group"]) == {"carla/p"}
