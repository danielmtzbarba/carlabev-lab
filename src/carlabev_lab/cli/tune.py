"""Hyperparameter tuning on tuning seeds and the tuning split.

Trials train exactly as `drl train` does (`run_training`), each seed in its own
run folder under the tuning runs directory, and report their objective after
every periodic evaluation.
"""

import argparse
import hashlib
import os
import signal
import socket
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import optuna
import yaml

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.cli.config_commands import DEFAULT_STUDIES, check
from carlabev_lab.cli.session import pick_device
from carlabev_lab.cli.train import check_budget, run_training
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.spec import RunSpec
from carlabev_lab.metrics.aggregate import higher_is_better
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.seeding import SEED_NAMESPACES, validate_seed
from carlabev_lab.tuning.engine import (
    FINISHED,
    StopWorker,
    TrainSeed,
    TrialRun,
    run_trials,
)
from carlabev_lab.tuning.liveness import Liveness
from carlabev_lab.tuning.study import open_study, study_name

DEFAULT_RESULTS = Path("results")
DEFAULT_RUNS = Path("runs") / "tuning"
DEFAULT_HPARAMS = Path("configs") / "hparams"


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
                # An evaluation runs at the end of the update cycle that crosses
                # a multiple of eval_every. The cycle differs between trials
                # (PPO's num_steps) and the pruner only compares equal steps,
                # so report the multiple that was crossed.
                scheduled = step - step % tuning.eval_every
                trial.report(scheduled, summary.get(key, float("nan")))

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


# --- where studies live --------------------------------------------------------


def study_path(results: Path, spec: RunSpec) -> Path:
    """One journal per experiment, under the simulator version it ran on."""
    return (
        results
        / version("carlabev")
        / "tuning"
        / spec.study_id
        / f"{spec.experiment}.journal"
    )


def direction(objective: str) -> str:
    return "maximize" if higher_is_better(objective) else "minimize"


def tuning_spec(studies: Path, study: str, experiment: str) -> RunSpec:
    try:
        spec = load_studies(studies)[study][experiment]
    except KeyError:
        raise SystemExit(f"Unknown experiment {study}/{experiment}") from None
    if spec.tuning is None:
        raise SystemExit(f"{study}/{experiment} has no tuning block")
    return spec


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- drl tune run --------------------------------------------------------------


def parse_run(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl tune run")
    parser.add_argument("study")
    parser.add_argument("experiment")
    parser.add_argument(
        "--trials", type=int, help="at most this many trials for this worker"
    )
    parser.add_argument(
        "--worker",
        type=int,
        default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)),
        help="worker number (default: the Slurm array index, or 0); offsets the "
        "sampler seed so parallel workers do not repeat trials",
    )
    parser.add_argument("--num-envs", type=int, default=14)
    parser.add_argument("--eval-envs", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--heartbeat-interval", type=float, default=60.0, help="seconds"
    )
    parser.add_argument(
        "--stale-after",
        type=float,
        default=600.0,
        help="seconds without a heartbeat after which a running trial is dead",
    )
    return parser.parse_args(argv)


def run(argv: list[str]) -> optuna.Study:
    """Run trials of a study's tuning block; several workers may share a study."""
    args = parse_run(argv)
    spec = tuning_spec(args.studies, args.study, args.experiment)
    check(spec, num_envs=args.num_envs)
    path = study_path(args.results, spec)
    study = open_study(
        path,
        study_name(spec.study_id, spec.experiment),
        spec.tuning,
        direction(spec.tuning.objective),
        worker=args.worker,
    )
    liveness = Liveness(
        path.with_suffix(".alive"),
        interval=args.heartbeat_interval,
        stale_after=args.stale_after,
        owner={
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "worker": args.worker,
        },
    )
    trainer = trial_trainer(
        spec,
        runs=args.runs,
        num_envs=args.num_envs,
        eval_envs=args.eval_envs,
        device=pick_device(args.device),
        deterministic=args.deterministic,
    )
    received: list[int] = []

    def stop(signum, frame):
        received.append(signum)
        raise StopWorker(f"received signal {signum}")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        run_trials(
            study,
            spec.tuning,
            trainer,
            first_seed=SEED_NAMESPACES["tuning"].start,
            max_trials=args.trials,
            liveness=liveness,
            stopping=lambda: bool(received),
        )
    except Exception:
        if not received:
            raise
        print(f"Stopped by signal {received[0]}; the running trial is queued again.")
        raise SystemExit(128 + received[0]) from None
    finally:
        signal.signal(signal.SIGTERM, previous)
    finished = [t for t in study.get_trials(deepcopy=False) if t.state in FINISHED]
    print(f"{len(finished)}/{spec.tuning.trials} trials finished in {path}")
    return study


# --- drl tune freeze ------------------------------------------------------------


def next_version(directory: Path, stem: str) -> Path:
    number = 1
    while (directory / f"{stem}_v{number}.yaml").exists():
        number += 1
    return directory / f"{stem}_v{number}.yaml"


def freeze(argv: list[str]) -> Path:
    """Write the best trial's parameters to a versioned file for drl train --hparams."""
    parser = argparse.ArgumentParser(prog="drl tune freeze")
    parser.add_argument("study")
    parser.add_argument("experiment")
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--out",
        type=Path,
        help=f"default: {DEFAULT_HPARAMS}/<study>_<experiment>_vN.yaml",
    )
    args = parser.parse_args(argv)
    spec = tuning_spec(args.studies, args.study, args.experiment)
    path = study_path(args.results, spec)
    if not path.is_file():
        raise SystemExit(f"No tuning study at {path}: run drl tune run first")
    name = study_name(spec.study_id, spec.experiment)
    backend = optuna.storages.journal.JournalFileBackend(
        str(path), lock_obj=optuna.storages.journal.JournalFileOpenLock(str(path))
    )
    study = optuna.load_study(
        study_name=name, storage=optuna.storages.JournalStorage(backend)
    )
    complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if not complete:
        raise SystemExit(f"{name} has no completed trial to freeze")
    best = study.best_trial
    out = args.out or next_version(
        DEFAULT_HPARAMS, f"{spec.study_id}_{spec.experiment}"
    )
    if out.exists():
        raise SystemExit(f"{out} exists: frozen files are never overwritten")
    document = {
        "study": name,
        "algorithm": spec.algorithm.name,
        "objective": spec.tuning.objective,
        "direction": study.direction.name.lower(),
        "trial": best.number,
        "value": best.value,
        "seeds": best.user_attrs["seeds"],
        "values": best.user_attrs["values"],
        "complete_trials": len(complete),
        "storage": str(path),
        "storage_sha256": _sha256(path),
        "simulator": version("carlabev"),
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "params": best.user_attrs["params"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    header = "# Frozen by drl tune freeze; load with: drl train STUDY EXPERIMENT --hparams <this file>\n"
    out.write_text(header + yaml.safe_dump(document, sort_keys=False))
    print(
        f"Trial {best.number} ({spec.tuning.objective} {best.value:.4f}) frozen to {out}"
    )
    return out
