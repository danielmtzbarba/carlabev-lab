"""drl tune run / freeze, drl train --hparams, and dead-trial handling."""

import json
import os
import signal
import time
from importlib.metadata import version
from pathlib import Path

import optuna
import pytest
import torch
import yaml

from carlabev_lab.cli import train, tune
from carlabev_lab.config.spec import TuningSpec
from carlabev_lab.tuning.engine import StopWorker, TrialRun, run_trials
from carlabev_lab.tuning.liveness import (
    ENDED,
    RETRY_OF,
    Heartbeat,
    Liveness,
    reap_stale,
)
from carlabev_lab.tuning.study import open_study

ROOT = Path(__file__).resolve().parents[2]
FIRST = 10_000
State = optuna.trial.TrialState


def spec(trials=4, seeds=1) -> TuningSpec:
    return TuningSpec.model_validate(
        {
            "trials": trials,
            "seeds_per_trial": seeds,
            "budget": 100,
            "eval_every": 50,
            "space": {"quality": {"type": "float", "low": 0.0, "high": 1.0}},
            "pruner": {"kind": "none"},
            "sampler": {"kind": "random", "seed": 0},
        }
    )


def quality(run: TrialRun) -> float:
    return run.params["quality"]


def fresh(tmp_path, tuning, name="s"):
    return open_study(tmp_path / f"{name}.journal", name, tuning, "maximize")


# --- heartbeat and stale trials ------------------------------------------------


@pytest.mark.unit
def test_a_heartbeat_keeps_its_file_fresh_and_removes_it(tmp_path):
    liveness = Liveness(
        tmp_path / "alive", interval=0.05, owner={"host": "h", "pid": 1}
    )
    path = liveness.path(3)
    with Heartbeat(liveness, 3):
        first = path.stat().st_mtime
        assert json.loads(path.read_text()) == {"host": "h", "pid": 1}
        time.sleep(0.3)
        assert path.stat().st_mtime > first
    assert not path.exists()


def running_trial(study):
    trial = study.ask()
    trial.suggest_float("quality", 0.0, 1.0)
    return trial


@pytest.mark.unit
def test_stale_trials_are_failed_and_queued_again_once(tmp_path):
    tuning = spec()
    study = fresh(tmp_path, tuning)
    liveness = Liveness(tmp_path / "alive", stale_after=600)
    dead = running_trial(study)
    live = running_trial(study)
    liveness.directory.mkdir()
    liveness.path(live.number).write_text("{}")  # a fresh heartbeat

    assert reap_stale(study, liveness) == []  # nothing is old yet
    later = time.time() + 3600
    os.utime(liveness.path(live.number), (later, later))  # live keeps beating
    assert reap_stale(study, liveness, now=later) == [dead.number]

    trials = study.get_trials(deepcopy=False)
    assert trials[dead.number].state == State.FAIL
    assert trials[dead.number].user_attrs[ENDED] == "stale heartbeat"
    assert trials[live.number].state == State.RUNNING
    (retry,) = [t for t in trials if t.state == State.WAITING]
    assert retry.user_attrs[RETRY_OF] == dead.number
    # Reaping again, from this or another worker, queues nothing new.
    other = fresh(tmp_path, tuning)
    assert reap_stale(other, liveness, now=later) == []
    assert len([t for t in study.trials if t.state == State.WAITING]) == 1


@pytest.mark.unit
def test_a_retry_that_dies_is_not_queued_a_second_time(tmp_path):
    tuning = spec()
    study = fresh(tmp_path, tuning)
    liveness = Liveness(tmp_path / "alive", stale_after=600)
    running_trial(study)
    reap_stale(study, liveness, now=time.time() + 3600)
    retry = study.ask()  # the queued retry starts, draws its (queued) values ...
    retry.suggest_float("quality", 0.0, 1.0)
    assert retry.user_attrs[RETRY_OF] == 0
    assert reap_stale(study, liveness, now=time.time() + 7200) == [
        retry.number
    ]  # ... and dies
    assert not [t for t in study.trials if t.state == State.WAITING]


# --- interrupted trials --------------------------------------------------------


class StopAt:
    """Trains normally until a given trial, where it is interrupted."""

    def __init__(self, trial, error):
        self.trial, self.error = trial, error

    def __call__(self, run: TrialRun) -> float:
        if run.trial == self.trial:
            raise self.error
        return quality(run)


@pytest.mark.unit
@pytest.mark.parametrize("error", [StopWorker("signal 15"), KeyboardInterrupt()])
def test_an_interrupted_trial_is_failed_and_its_parameters_retried(tmp_path, error):
    tuning = spec(trials=4)
    study = fresh(tmp_path, tuning)
    with pytest.raises(type(error)):
        run_trials(study, tuning, StopAt(1, error), first_seed=FIRST)
    interrupted = study.trials[1]
    assert (
        interrupted.state == State.FAIL
        and interrupted.user_attrs[ENDED] == "interrupted"
    )

    run_trials(study, tuning, quality, first_seed=FIRST)  # another worker picks it up
    retry = next(t for t in study.trials if t.user_attrs.get(RETRY_OF) == 1)
    assert retry.state == State.COMPLETE and retry.params == interrupted.params
    assert len([t for t in study.trials if t.state == State.COMPLETE]) == 4


@pytest.mark.unit
def test_a_crash_is_retried_only_when_the_worker_is_stopping(tmp_path):
    tuning = spec(trials=4)
    crash = StopAt(1, RuntimeError("environment worker died"))
    study = fresh(tmp_path, tuning)
    with pytest.raises(RuntimeError):
        run_trials(study, tuning, crash, first_seed=FIRST)
    assert not [t for t in study.trials if t.state == State.WAITING]  # a real bug

    stopping = fresh(tmp_path, tuning, name="stopping")
    with pytest.raises(RuntimeError):
        run_trials(stopping, tuning, crash, first_seed=FIRST, stopping=lambda: True)
    assert [
        t.user_attrs[RETRY_OF] for t in stopping.trials if t.state == State.WAITING
    ] == [1]


@pytest.mark.unit
def test_each_running_trial_keeps_a_heartbeat(tmp_path):
    tuning = spec(trials=2)
    liveness = Liveness(tmp_path / "alive", interval=0.05)
    seen = []

    def check(run: TrialRun) -> float:
        seen.append(liveness.path(run.trial).exists())
        return quality(run)

    run_trials(
        fresh(tmp_path, tuning), tuning, check, first_seed=FIRST, liveness=liveness
    )
    assert seen == [True, True]
    assert not list(liveness.directory.glob("*.alive"))


# --- the commands, with fake training ------------------------------------------


def search_study(tmp_path, *, namespace="tuning", tuning=True, study_id="search"):
    """A random-navigation study (no scene library) on the given seeds."""
    source = ROOT / "configs" / "studies" / "navigation_difficulty.yaml"
    document = yaml.safe_load(source.read_text())
    document["study_id"] = study_id
    document["base"]["seed_namespace"] = namespace
    document["base"]["env"]["max_episode_duration_s"] = 1
    document["base"]["algorithm"] = {
        "name": "ppo",
        # 128 steps for plain drl train runs too (trials use the tuning budget).
        "params": {
            "total_timesteps": 128,
            "num_steps": 32,
            "channels": [8, 16, 16],
            "fc_size": 32,
        },
    }
    if tuning:
        document["base"]["tuning"] = {
            "trials": 3,
            "seeds_per_trial": 1,
            "budget": 128,  # 2 rollouts of 2 envs x 32 steps
            "eval_every": 64,
            "eval_episodes": 2,
            "pruner": {"kind": "none"},
            "sampler": {"kind": "random", "seed": 0},
            "space": {
                "learning_rate": {
                    "type": "float",
                    "low": 1e-4,
                    "high": 1e-3,
                    "log": True,
                },
                "ent_decay": {"type": "categorical", "choices": ["cosine", "constant"]},
            },
        }
    document["experiments"] = {"exp_1": {}}
    directory = tmp_path / "studies"
    directory.mkdir(exist_ok=True)
    (directory / f"{study_id}.yaml").write_text(yaml.safe_dump(document))
    return directory


def fake_trainer(on_trial=None):
    def make(spec, **kwargs):
        def train_seed(run: TrialRun) -> float:
            if on_trial is not None:
                on_trial(run)
            return run.params["learning_rate"] * 1000  # a larger rate "drives better"

        return train_seed

    return make


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def tune_args(studies, *extra):
    return ["search", "exp_1", "--studies", str(studies), "--num-envs", "2", *extra]


@pytest.mark.unit
def test_tune_run_stores_the_study_under_the_simulator_version(workdir, monkeypatch):
    studies = search_study(workdir)
    monkeypatch.setattr(tune, "trial_trainer", fake_trainer())
    study = tune.run(tune_args(studies))
    path = (
        workdir
        / "results"
        / version("carlabev")
        / "tuning"
        / "search"
        / "exp_1.journal"
    )
    assert path.is_file() and study.study_name == "search/exp_1:tuning"
    assert len([t for t in study.trials if t.state == State.COMPLETE]) == 3
    assert study.user_attrs["search"]["direction"] == "maximize"


@pytest.mark.unit
def test_sigterm_stops_the_worker_and_queues_its_trial_again(workdir, monkeypatch):
    studies = search_study(workdir)

    def kill_on_trial_1(run: TrialRun):
        if run.trial == 1:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)  # the handler raises here

    monkeypatch.setattr(tune, "trial_trainer", fake_trainer(kill_on_trial_1))
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as stopped:
        tune.run(tune_args(studies))
    assert stopped.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is before  # handler restored

    monkeypatch.setattr(tune, "trial_trainer", fake_trainer())
    study = tune.run(tune_args(studies))  # the next worker finishes the study
    interrupted = study.trials[1]
    assert (
        interrupted.state == State.FAIL
        and interrupted.user_attrs[ENDED] == "interrupted"
    )
    retry = next(t for t in study.trials if t.user_attrs.get(RETRY_OF) == 1)
    assert retry.state == State.COMPLETE and retry.params == interrupted.params


@pytest.mark.unit
def test_tune_freeze_writes_versioned_files_of_the_best_trial(workdir, monkeypatch):
    studies = search_study(workdir)
    with pytest.raises(SystemExit, match="No tuning study"):
        tune.freeze(["search", "exp_1", "--studies", str(studies)])
    monkeypatch.setattr(tune, "trial_trainer", fake_trainer())
    study = tune.run(tune_args(studies))

    first = tune.freeze(["search", "exp_1", "--studies", str(studies)])
    assert first == Path("configs/hparams/search_exp_1_v1.yaml")
    frozen = yaml.safe_load(first.read_text())
    best = study.best_trial
    assert frozen["trial"] == best.number and frozen["value"] == best.value
    assert frozen["params"] == best.user_attrs["params"]
    assert frozen["algorithm"] == "ppo" and frozen["direction"] == "maximize"
    assert (
        frozen["simulator"] == version("carlabev")
        and len(frozen["storage_sha256"]) == 64
    )
    assert (
        tune.freeze(["search", "exp_1", "--studies", str(studies)]).name
        == "search_exp_1_v2.yaml"
    )
    with pytest.raises(SystemExit, match="never overwritten"):
        tune.freeze(["search", "exp_1", "--studies", str(studies), "--out", str(first)])


@pytest.mark.unit
def test_tune_commands_need_a_tuning_block(workdir):
    studies = search_study(workdir, namespace="train", tuning=False, study_id="search")
    with pytest.raises(SystemExit, match="has no tuning block"):
        tune.run(tune_args(studies))


@pytest.mark.unit
def test_hparams_for_another_algorithm_are_refused(workdir):
    studies = search_study(workdir, namespace="train", tuning=False, study_id="claims")
    frozen = workdir / "dqn.yaml"
    frozen.write_text(
        yaml.safe_dump({"algorithm": "dqn", "params": {"learning_rate": 1e-4}})
    )
    with pytest.raises(
        SystemExit, match="holds dqn parameters; this experiment trains ppo"
    ):
        train.main(
            ["claims", "exp_1", "--studies", str(studies), "--hparams", str(frozen)]
        )
    assert not (workdir / "runs").exists()


# --- the real round trip -------------------------------------------------------


@pytest.mark.integration
@pytest.mark.envdep
def test_tune_freeze_then_train_with_the_frozen_hyperparameters(workdir, monkeypatch):
    (workdir / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    studies = search_study(workdir)
    search_study(workdir, namespace="train", tuning=False, study_id="claims")
    common = ["--num-envs", "2", "--eval-envs", "1", "--device", "cpu"]

    study = tune.run(["search", "exp_1", "--studies", str(studies), *common])
    assert len([t for t in study.trials if t.state == State.COMPLETE]) == 3
    frozen = tune.freeze(["search", "exp_1", "--studies", str(studies)])
    tuned = yaml.safe_load(frozen.read_text())["params"]

    claim = ["claims", "exp_1", "--studies", str(studies), "--seed", "0", *common]
    train.main(claim + ["--eval-episodes", "2", "--hparams", str(frozen)])
    run = workdir / "runs" / "claims" / "exp_1" / "seed_0"
    config = yaml.safe_load((run / "config.yaml").read_text())
    params = config["spec"]["algorithm"]["params"]
    # The frozen values reach the claim run exactly; the budget is the study's own.
    assert {k: params[k] for k in tuned} == tuned
    assert (
        config["hparams"]["file"] == str(frozen)
        and config["hparams"]["params"] == tuned
    )
    assert config["hparams"]["sha256"] == tune._sha256(frozen)
    assert "total_timesteps" not in tuned

    other = workdir / "other.yaml"
    other.write_text(
        yaml.safe_dump({"algorithm": "ppo", "params": {"learning_rate": 5e-4}})
    )
    with pytest.raises(SystemExit, match="created with other hyperparameters"):
        train.main(claim + ["--resume", "--hparams", str(other)])

    # drl train on the tuning study itself is never pruned: it trains its full budget.
    train.main(
        ["search", "exp_1", "--studies", str(studies), "--seed", "10000", *common]
        + [
            "--eval-episodes",
            "2",
            "--name",
            "plain",
        ]
    )
    plain = workdir / "runs" / "search" / "exp_1-plain" / "seed_10000"
    assert (
        torch.load(plain / "checkpoints" / "final.pt", weights_only=False)[
            "global_step"
        ]
        == 128
    )
