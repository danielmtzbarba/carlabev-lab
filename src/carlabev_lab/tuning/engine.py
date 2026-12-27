"""Run the trials of a tuning study.

Each trial samples parameters, then trains ``seeds_per_trial`` runs on the
same tuning seeds as every other trial (paired comparison). The first seed
reports its objective after each periodic evaluation, keyed by the learner's
environment step, and may be pruned; trials that survive train the other
seeds unpruned. The trial's value is the mean of the seeds' final objective.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import optuna

from carlabev_lab.config.spec import TuningSpec
from carlabev_lab.tuning.space import suggest

FINISHED = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


@dataclass(frozen=True)
class TrialRun:
    """One seed of one trial, as handed to the training function."""

    trial: int
    params: dict[str, Any]
    seed: int
    report: Callable[[int, float], None] | None
    """Set for the first seed only: call it after each periodic evaluation
    (not the final one) with the environment step and the objective. It raises
    `optuna.TrialPruned` when the trial should stop."""


TrainSeed = Callable[[TrialRun], float]
"""Trains one seed of a trial and returns its final objective."""


def _reporter(trial: optuna.Trial) -> Callable[[int, float], None]:
    last = -1

    def report(step: int, value: float) -> None:
        nonlocal last
        if step <= last:
            raise RuntimeError(
                f"trial {trial.number} reported step {step} after step {last}: "
                "steps must strictly increase"
            )
        last = step
        if not math.isfinite(value):
            return  # e.g. no valid evaluation episode: nothing to compare
        trial.report(value, step)
        if trial.should_prune():
            raise optuna.TrialPruned(f"pruned at step {step:,}")

    return report


def run_trials(
    study: optuna.Study,
    tuning: TuningSpec,
    train_seed: TrainSeed,
    *,
    first_seed: int,
    max_trials: int | None = None,
) -> None:
    """Run trials until the study has ``tuning.trials`` finished ones (complete
    or pruned, counted over every worker), or this worker has run
    ``max_trials``. Trials left running by a killed job do not count."""
    seeds = [first_seed + i for i in range(tuning.seeds_per_trial)]

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, tuning.space)
        trial.set_user_attr("params", params)
        trial.set_user_attr("seeds", seeds)
        values: list[float] = []
        for index, seed in enumerate(seeds):
            report = _reporter(trial) if index == 0 else None
            value = float(train_seed(TrialRun(trial.number, params, seed, report)))
            if not math.isfinite(value):
                raise ValueError(
                    f"trial {trial.number} seed {seed}: final {tuning.objective} "
                    f"is {value}"
                )
            values.append(value)
            trial.set_user_attr("values", values)
        return sum(values) / len(values)

    stop = optuna.study.MaxTrialsCallback(tuning.trials, states=FINISHED)
    finished = sum(1 for t in study.get_trials(deepcopy=False) if t.state in FINISHED)
    if finished >= tuning.trials:
        return
    study.optimize(
        objective,
        n_trials=max_trials,
        callbacks=[stop],
        catch=(ValueError,),
    )
