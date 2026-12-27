"""Hyperparameter tuning on tuning seeds and the tuning split.

Trials train exactly as `drl train` does (`run_training`), each seed in its own
run folder under the tuning runs directory, and report their objective after
every periodic evaluation.
"""

from pathlib import Path

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.cli.train import check_budget, run_training
from carlabev_lab.config.spec import RunSpec
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.seeding import validate_seed
from carlabev_lab.tuning.engine import TrainSeed, TrialRun


def trial_spec(spec: RunSpec, trial: TrialRun) -> RunSpec:
    """The run specification of one trial: the study's, with the sampled
    parameters and the tuning budget, in its own experiment folder."""
    document = spec.model_dump()
    document["experiment"] = f"{spec.experiment}/trial_{trial.trial:04d}"
    document["algorithm"]["params"] = {
        **spec.algorithm.params,
        **trial.params,
        "total_timesteps": spec.tuning.budget,
    }
    return RunSpec.model_validate(document)


def trial_trainer(
    spec: RunSpec,
    *,
    runs: Path,
    num_envs: int,
    eval_envs: int,
    device: str,
    deterministic: bool = False,
) -> TrainSeed:
    """Train one seed of a trial and return its final objective."""
    tuning = spec.tuning
    algorithm_class = ALGORITHMS.get(spec.algorithm.name)
    key = f"eval/{tuning.objective}"

    def train_seed(trial: TrialRun) -> float:
        run_spec = trial_spec(spec, trial)
        validate_seed(trial.seed, run_spec.seed_namespace)
        params = algorithm_class.Params.model_validate(run_spec.algorithm.params)
        check_budget(algorithm_class, params, num_envs)
        run = RunDirectory.for_run(runs, run_spec, trial.seed)
        # Trials are never resumed, so they checkpoint only at the end: no
        # multi-GiB replay writes, and no episode restarts inside the budget.
        checkpoint_every = tuning.budget
        run.create(
            run_spec,
            trial.seed,
            repo=Path.cwd(),
            num_envs=num_envs,
            checkpoint_every=checkpoint_every,
            trial=trial.trial,
            tuned=trial.params,
        )

        def on_evaluation(step: int, summary: dict, finished: bool) -> None:
            if trial.report is not None and not finished:
                trial.report(step, summary.get(key, float("nan")))

        final = run_training(
            run_spec,
            trial.seed,
            run,
            algorithm_class=algorithm_class,
            params=params,
            device=device,
            deterministic=deterministic,
            num_envs=num_envs,
            eval_envs=eval_envs,
            eval_every=tuning.eval_every,
            periodic_episodes=tuning.eval_episodes,
            final_episodes=tuning.eval_episodes,
            checkpoint_every=checkpoint_every,
            on_evaluation=on_evaluation,
        )
        return final.get(key, float("nan"))

    return train_seed
