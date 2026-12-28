from pathlib import Path

import pandas as pd
import pytest

from carlabev_lab.cli import evaluate, report, train
from carlabev_lab.evaluation.storage import read_episodes
from carlabev_lab.tracking.sinks import JsonLines, JsonLinesTable

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_the_readme_names_every_study_learner_and_missing_command():
    from carlabev_lab.algorithms import ALGORITHMS
    from carlabev_lab.cli.app import COMMANDS

    readme = (ROOT / "README.md").read_text()
    for path in (ROOT / "configs" / "studies").glob("*.yaml"):
        grouped = path.stem.startswith("navigation_medium_")
        name = "navigation_medium_*" if grouped else path.stem
        assert f"| `{name}` |" in readme, name
    for name in ALGORITHMS.names():
        assert f"`{name}`" in readme, name
    stubs = [f"`{name}`" for name, c in COMMANDS.items() if c.target is None]
    line = next(line for line in readme.split("\n") if "not implemented yet" in line)
    assert all(stub in line for stub in stubs), stubs


@pytest.mark.integration
@pytest.mark.envdep
def test_train_resume_eval_and_report(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    runs = ["--studies", str(ROOT / "configs" / "studies")]
    experiment = ["navigation_difficulty", "exp_3", "--name", "test", "--device", "cpu"]
    size = ["--num-envs", "2", "--eval-envs", "1", "--eval-episodes", "2"]
    short = [
        "--set=algorithm.params.total_timesteps=512",
        "--set=algorithm.params.num_steps=128",
        "--set=env.max_episode_duration_s=1",
    ]
    train.main(experiment + size + short + runs)
    run = tmp_path / "runs" / "navigation_difficulty" / "exp_3-test" / "seed_0"
    eval_path = run / "episodes" / "eval.parquet"
    assert eval_path.is_file()
    assert len(read_episodes(eval_path)) == 2
    assert (run / "episodes" / "train.jsonl").is_file()
    metrics_rows = JsonLines(run / "metrics.jsonl").rows()
    assert any(
        "diagnostics/clipfrac" in r and "speed/collect_s" in r for r in metrics_rows
    )
    assert any("eval/success" in r and "eval/driving_score" in r for r in metrics_rows)
    train_rows = JsonLinesTable(run / "episodes" / "train.jsonl").rows()
    assert train_rows and "terminated" in train_rows[0] and "truncated" in train_rows[0]

    (run / "checkpoints" / "final.pt").unlink()  # killed in its final evaluation
    train.main(experiment + size + runs + ["--resume"])
    evaluate.main(
        [str(run), "--episodes", "2", "--num-envs", "1", "--device", "cpu"]
        + ["--name", "cross", "--suite", "navigation_difficulty/exp_3"]
        + runs
    )
    assert (run / "episodes" / "cross.parquet").is_file()
    report.aggregate(["--reps", "100"])
    summary = pd.read_csv(tmp_path / "results" / "summary.csv")
    assert set(summary.group) == {"navigation_difficulty/exp_3-test"}


def test_eval_library_override_updates_db_and_manifest(tmp_path):
    from carlabev_lab.config.spec import (
        AlgorithmSpec,
        EnvSpec,
        EvalSpec,
        ProtocolRef,
        RunSpec,
        SceneLibrarySpec,
    )

    spec = RunSpec(
        study_id="s",
        experiment="e",
        env=EnvSpec(
            action_profile_id="discrete9_v1",
            scene_library=SceneLibrarySpec(
                enabled=True, path="/tmp/gone/old.db", read_only=True, require_hit=True
            ),
        ),
        algorithm=AlgorithmSpec(name="ppo"),
        train=ProtocolRef(
            name="library",
            params={"manifest": "/tmp/gone/old.manifest.json", "split": "train"},
        ),
        eval=EvalSpec(
            protocols=[
                ProtocolRef(
                    name="library",
                    params={"manifest": "/tmp/gone/old.manifest.json", "split": "eval"},
                )
            ]
        ),
    )
    new_db = tmp_path / "validation_nav.db"
    updated = evaluate._apply_library_override(spec, new_db)
    assert updated.env.scene_library.path == str(new_db.resolve())
    assert updated.eval.protocols[0].params["manifest"] == str(
        tmp_path.resolve() / "validation_nav.manifest.json"
    )


@pytest.mark.unit
def test_train_takes_seeds_from_the_study_namespace(tmp_path, monkeypatch):
    import yaml

    monkeypatch.chdir(tmp_path)
    studies = tmp_path / "studies"
    studies.mkdir()
    source = ROOT / "configs" / "studies" / "navigation_difficulty.yaml"
    document = yaml.safe_load(source.read_text())
    (studies / "claims.yaml").write_text(yaml.safe_dump(document))
    document["study_id"] = "ablation"
    document["base"]["seed_namespace"] = "tuning"
    (studies / "ablation.yaml").write_text(yaml.safe_dump(document))
    common = ["exp_3", "--studies", str(studies), "--device", "cpu"]

    with pytest.raises(ValueError, match="tuning seeds are 10000-19999, got 0"):
        train.main(["ablation", *common, "--seed", "0"])
    with pytest.raises(ValueError, match="train seeds are 0-9999, got 10000"):
        train.main(["navigation_difficulty", *common, "--seed", "10000"])
    assert not (tmp_path / "runs").exists()  # rejected before any run folder
