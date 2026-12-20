import json
import stat
from pathlib import Path

import pytest

from carlabev_lab.cli import validate as validate_cli
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.evaluation.storage import read_episodes, write_episodes
from carlabev_lab.tracking.sinks import JsonLines, JsonLinesTable

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_jsonl_sinks_append_and_truncate_atomically(tmp_path):
    table = JsonLinesTable(tmp_path / "train.jsonl")
    table.append([{"step": 10, "return": 1.0, "extra": True}])
    table.append([{"step": 20, "return": 2.0, "scene_key": "k1"}])
    table.append([{"step": 30, "return": 3.0}])
    table.truncate(20)
    assert [row["step"] for row in table.rows()] == [10, 20]
    assert table.rows()[1]["scene_key"] == "k1"

    metrics = JsonLines(tmp_path / "metrics.jsonl")
    metrics.log({"loss/policy": 0.5}, 10)
    metrics.log({"loss/policy": 0.4}, 20)
    metrics.log({"loss/policy": 0.9}, 30)
    metrics.truncate(20)
    assert [row["step"] for row in metrics.rows()] == [10, 20]


@pytest.mark.unit
def test_write_and_read_episodes_parquet_and_csv(tmp_path):
    records = [
        EpisodeRecord(
            run_id="r",
            episode=0,
            seed=0,
            checkpoint_step=100,
            policy_id="ppo@100",
            policy_mode="deterministic",
            suite="0:library",
            scenario="easy",
            variant="",
            split="eval",
            scene_key="abc",
            termination="success",
            terminated=True,
            truncated=False,
            episode_return=10.5,
            length=42,
            route_length_m=120.0,
            route_completion=1.0,
            infractions={},
            comfort={"mean_abs_accel_long": 0.5},
        ),
        EpisodeRecord(
            run_id="r",
            episode=1,
            seed=0,
            checkpoint_step=100,
            policy_id="ppo@100",
            policy_mode="deterministic",
            suite="0:library",
            scenario="easy",
            variant="",
            split="eval",
            scene_key="def",
            termination="collision",
            terminated=True,
            truncated=False,
            episode_return=-5.0,
            length=15,
            route_length_m=120.0,
            route_completion=0.25,
            infractions={"collision_vehicle": 1},
            comfort={"mean_abs_accel_long": 1.2},
        ),
    ]
    pq = tmp_path / "eval.parquet"
    assert write_episodes(pq, records) == 2
    df = read_episodes(pq)
    assert len(df) == 2
    assert df["infraction/collision_vehicle"].tolist() == [0, 1]
    assert str(df["infraction/collision_vehicle"].dtype) == "int64"

    csv_path = tmp_path / "eval.csv"
    assert write_episodes(csv_path, records) == 2
    df_csv = read_episodes(csv_path)
    assert len(df_csv) == 2


@pytest.mark.integration
@pytest.mark.envdep
def test_drl_validate_cache_vector_resume_eval_and_algo_math(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    suite_file = tmp_path / "tiny_suite.yaml"
    suite_file.write_text(
        """
suite_id: tiny_val
version: "1"
env:
  map_name: Town01
  size: 128
  fps: 60
  traffic_enabled: true
splits:
  train:
    episodes_per_profile: 1
  tuning:
    episodes_per_profile: 1
  eval:
    episodes_per_profile: 1
profiles:
  - id: no_traffic
    family: navigation
    difficulty_preset_id: no_traffic
  - id: easy
    family: navigation
    difficulty_preset_id: easy
""".strip()
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "val_out"
    try:
        validate_cli.main(
            [
                "--checks",
                "cache",
                "vector",
                "resume",
                "eval",
                "algo",
                "--out",
                str(out_dir),
                "--suite",
                str(suite_file),
                "--studies",
                str(ROOT / "configs" / "studies"),
                "--scenes-per-profile",
                "1",
                "--shards",
                "2",
                "--num-envs",
                "2",
                "--eval-envs",
                "2",
                "--device",
                "cpu",
                "--vector-steps",
                "16",
                "--resume-steps",
                "512",
                "--steps",
                "0",
                "--math-steps",
                "16384",
                "--reward-modes",
                "clip",
                "normalize",
            ]
        )
        report = json.loads((out_dir / "validation_report.json").read_text())
        assert report["overall"] == "PASS"
        by_name = {r["name"]: r for r in report["results"]}
        assert set(by_name) == {"cache", "vector", "resume", "eval", "algo"}
        assert by_name["resume"]["details"]["max_weight_diff"] == 0.0
        assert by_name["resume"]["details"]["stale_removed"] is True
        assert by_name["eval"]["details"]["invariance_ok"] is True
        assert by_name["algo"]["details"]["math"]["clip"]["passed"] is True
        assert by_name["algo"]["details"]["math"]["normalize"]["passed"] is True

        # Re-rendering the saved report from either folder or JSON file works cleanly.
        validate_cli.show([str(out_dir)])
        validate_cli.show([str(out_dir / "validation_report.json")])
    finally:
        # Restore write bits on frozen test files so pytest tmp_path cleanup succeeds.
        for path in out_dir.rglob("*"):
            if path.is_file():
                path.chmod(path.stat().st_mode | stat.S_IWUSR)
