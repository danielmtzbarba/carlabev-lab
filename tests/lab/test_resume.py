"""What `drl train --resume` keeps, restores and refuses."""

import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import torch

from carlabev_lab.cli import train
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.sinks import JsonLines, JsonLinesTable

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ("navigation_difficulty", "exp_3")
SEED = 3


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """`drl train` with training replaced by a record of what it was given."""
    given = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        train, "run_training", lambda spec, seed, run, **k: given.append((spec, k))
    )
    return given


def drl_train(*extra):
    train.main(
        [
            *EXPERIMENT,
            *("--studies", str(ROOT / "configs" / "studies")),
            *("--seed", str(SEED), "--device", "cpu"),
            *extra,
        ]
    )


def run_root(name: str = "") -> Path:
    experiment = f"{EXPERIMENT[1]}-{name}" if name else EXPERIMENT[1]
    return Path("runs") / EXPERIMENT[0] / experiment / f"seed_{SEED}"


@pytest.mark.unit
def test_a_finished_run_is_left_alone(calls, capsys):
    drl_train()
    run = run_root()
    (run / "checkpoints" / "final.pt").write_bytes(b"final")
    (run / "episodes" / "eval.parquet").write_bytes(b"the result")
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}

    drl_train("--resume")  # returns: the exit status is 0

    assert len(calls) == 1, "trained or evaluated again"
    assert "already finished" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before


@pytest.mark.unit
def test_a_run_without_a_checkpoint_resumes(calls):
    drl_train()
    with pytest.raises(SystemExit, match="continue it with --resume"):
        drl_train()
    drl_train("--resume")
    assert [kwargs["resume"] for _, kwargs in calls] == [False, True]
    with pytest.raises(SystemExit, match="No run to resume"):
        drl_train("--resume", "--name", "never-started")


@pytest.mark.unit
def test_a_kill_while_creating_a_run_leaves_no_run(calls, monkeypatch):
    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("carlabev_lab.tracking.run.write_provenance", killed)
        with pytest.raises(KeyboardInterrupt):
            drl_train()
    assert not run_root().exists()
    assert not list(run_root().parent.glob("*seed_*"))
    drl_train()
    assert RunDirectory(run_root()).provenance.is_file()


@pytest.mark.unit
@pytest.mark.parametrize("table", [JsonLines, JsonLinesTable])
def test_a_half_written_last_line_does_not_stop_a_resume(tmp_path, table):
    path = tmp_path / "log.jsonl"
    path.write_text('{"step": 4}\n{"step": 8}\n{"step": 12, "loss/cro')
    table(path).truncate(8)
    assert [row["step"] for row in table(path).rows()] == [4, 8]

    path.write_text('{"step": 4}\nnot json\n{"step": 8}\n')
    with pytest.raises(json.JSONDecodeError):  # damage, not a kill
        table(path).truncate(8)


def _same(left, right) -> bool:
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, list | tuple):
        return len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    return bool((left == right).all()) if hasattr(left, "shape") else left == right


@pytest.mark.integration
@pytest.mark.envdep
def test_restarting_before_the_first_checkpoint_gives_the_same_run(
    monkeypatch, tmp_path
):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    options = [
        *("--num-envs", "2", "--eval-envs", "1", "--eval-episodes", "2"),
        *("--name", "short"),
    ]
    settings = [
        "--set=algorithm.params.total_timesteps=96",
        "--set=algorithm.params.num_steps=16",
        "--set=algorithm.params.num_minibatches=2",
        "--set=algorithm.params.update_epochs=1",
        "--set=algorithm.params.channels=[8,16,16]",
        "--set=algorithm.params.fc_size=32",
        "--set=env.max_episode_duration_s=1",
        "--set=env.vector=sync",
    ]
    drl_train(*options, *settings, "--runs", "whole")

    logged = train.Logging.on_step

    def killed(self, algorithm, metrics):
        logged(self, algorithm, metrics)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(train.Logging, "on_step", killed)
        with pytest.raises(KeyboardInterrupt):
            drl_train(*options, *settings, "--runs", "killed")
    experiment = Path(EXPERIMENT[0]) / f"{EXPERIMENT[1]}-short" / f"seed_{SEED}"
    run = Path("killed") / experiment
    assert not (run / "checkpoints" / "last.pt").exists()
    drl_train(*options, "--runs", "killed", "--resume")

    whole = Path("whole") / experiment
    assert _same(
        *[
            torch.load(root / "checkpoints" / "final.pt", weights_only=False)
            for root in (whole, run)
        ]
    )
    pd.testing.assert_frame_equal(
        *[pd.read_parquet(root / "episodes" / "eval.parquet") for root in (whole, run)]
    )
    steps = [
        [row["step"] for row in JsonLines(root / "metrics.jsonl").rows()]
        for root in (whole, run)
    ]
    assert steps[0] == steps[1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("files", "resumes"),
    [
        ((), False),
        (("config.yaml",), True),
        (("config.yaml", "checkpoints/last.pt"), True),
    ],
)
def test_resubmitting_a_slurm_task_resumes_any_run_that_exists(
    tmp_path, files, resumes
):
    for name in files:
        path = tmp_path / "runs" / "s" / "e" / "seed_1" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "bin").mkdir()
    stub = tmp_path / "bin" / "srun"
    stub.write_text('#!/bin/sh\necho "$@"\n')
    stub.chmod(0o755)
    environment = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "STUDY": "s",
        "EXPERIMENTS": "e",
        "SEEDS": "1",
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_SUBMIT_DIR": str(tmp_path),
        "SLURM_CPUS_PER_TASK": "4",
    }
    command = subprocess.run(
        ["bash", str(ROOT / "infra" / "slurm" / "train_array.sh")],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert ("--resume" in command) is resumes
