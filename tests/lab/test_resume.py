"""What `drl train --resume` keeps, restores and refuses."""

from pathlib import Path

import pytest

from carlabev_lab.cli import train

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
