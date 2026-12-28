"""Pruning compares trials at shared steps, whatever their update cycle."""

from pathlib import Path

import optuna
import pytest

from carlabev_lab.cli import tune
from carlabev_lab.config.loader import load_studies
from carlabev_lab.training.callbacks import Periodic
from carlabev_lab.tuning.engine import TrialRun, run_trials
from carlabev_lab.tuning.study import build_pruner

ROOT = Path(__file__).resolve().parents[2]
SPEC = load_studies(ROOT / "configs" / "studies")["baseline_tuning"]["ppo"]


@pytest.fixture
def trainer(monkeypatch, tmp_path):
    """The real trial trainer, with training replaced by its evaluation schedule."""

    def build(num_envs, curve=lambda num_steps, step: 0.5):
        def run_training(spec, seed, run, *, params, eval_every, on_evaluation, **_):
            unit = num_envs * params.num_steps
            periodic, step = Periodic(eval_every), 0
            while step < params.total_timesteps:
                step += unit
                finished = step >= params.total_timesteps
                value = curve(params.num_steps, step)
                if periodic.due(step) or finished:
                    on_evaluation(step, {"eval/driving_score": value}, finished)
            return {"eval/driving_score": value}

        monkeypatch.setattr(tune, "run_training", run_training)
        monkeypatch.setattr(tune.RunDirectory, "create", lambda *a, **k: None)
        return tune.trial_trainer(
            SPEC, runs=tmp_path, num_envs=num_envs, eval_envs=1, device="cpu"
        )

    return build


@pytest.mark.unit
@pytest.mark.parametrize("num_envs", [1, 2, 7, 14])
def test_every_num_steps_choice_reports_at_the_same_steps(trainer, num_envs):
    train = trainer(num_envs)
    grids = {}
    for number, num_steps in enumerate(SPEC.tuning.space["num_steps"].choices):
        steps = []

        def report(step, value, steps=steps):
            steps.append(step)

        train(TrialRun(number, {"num_steps": num_steps}, 10_000, report))
        grids[num_steps] = steps
    every, budget = SPEC.tuning.eval_every, SPEC.tuning.budget
    expected = list(range(every, budget, every))
    assert grids == {num_steps: expected for num_steps in grids}


@pytest.mark.unit
def test_a_trial_that_falls_behind_is_pruned_by_the_other_num_steps(trainer):
    def curve(num_steps, step):
        if num_steps == 256:
            return step / SPEC.tuning.budget  # the reference trials keep improving
        return min(step / SPEC.tuning.budget, 0.40) + 0.01  # stalls halfway

    train = trainer(14, curve)
    tuning = SPEC.tuning.model_copy(
        update={
            "trials": 11,
            "seeds_per_trial": 1,
            "space": {"num_steps": SPEC.tuning.space["num_steps"]},
        }
    )
    study = optuna.create_study(direction="maximize", pruner=build_pruner(tuning))
    for num_steps in [256] * 10 + [128]:
        study.enqueue_trial({"num_steps": num_steps})
    run_trials(study, tuning, train, first_seed=10_000)
    assert study.trials[-1].state == optuna.trial.TrialState.PRUNED
