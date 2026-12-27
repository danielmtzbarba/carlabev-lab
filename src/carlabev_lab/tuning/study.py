"""Tuning studies: stored in an Optuna journal file, apart from training runs.

A journal file (rather than SQLite) is safe on shared cluster filesystems.
The study records the search it was created for; reopening it with a
different search (objective, budget, pruner, space, ...) is refused, so one
study never mixes trials of two searches. Only the number of trials may grow.
"""

import json
import math
from pathlib import Path

import optuna

from carlabev_lab.config.spec import TuningSpec

SEARCH_ATTR = "search"
STUDY_SUFFIX = ":tuning"


def study_name(study_id: str, experiment: str) -> str:
    """Tuning studies are named apart from anything a training run records."""
    return f"{study_id}/{experiment}{STUDY_SUFFIX}"


def search_fingerprint(tuning: TuningSpec, direction: str) -> dict:
    """Everything that defines the search, except how many trials to run."""
    search = tuning.model_dump(mode="json", exclude={"trials"})
    return json.loads(json.dumps({"direction": direction, **search}, sort_keys=True))


def build_pruner(tuning: TuningSpec) -> optuna.pruners.BasePruner:
    pruner = tuning.pruner
    if pruner.kind == "none":
        return optuna.pruners.NopPruner()
    return optuna.pruners.MedianPruner(
        n_startup_trials=pruner.startup_trials,
        # In environment steps: reports are keyed by the learner's global step.
        n_warmup_steps=math.ceil(pruner.warmup_fraction * tuning.budget),
        interval_steps=1,
    )


def build_sampler(tuning: TuningSpec, worker: int) -> optuna.samplers.BaseSampler:
    # Workers sharing one study must not propose the same trials: each offsets
    # the sampler seed by its number (worker 0 alone reproduces the study).
    seed = tuning.sampler.seed + worker
    if tuning.sampler.kind == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    return optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=max(1, tuning.pruner.startup_trials)
    )


def open_study(
    path: Path,
    name: str,
    tuning: TuningSpec,
    direction: str,
    *,
    worker: int = 0,
) -> optuna.Study:
    """Create the study, or reopen it if it was created for the same search."""
    path.parent.mkdir(parents=True, exist_ok=True)
    backend = optuna.storages.journal.JournalFileBackend(
        str(path), lock_obj=optuna.storages.journal.JournalFileOpenLock(str(path))
    )
    storage = optuna.storages.JournalStorage(backend)
    study = optuna.create_study(
        storage=storage,
        study_name=name,
        direction=direction,
        sampler=build_sampler(tuning, worker),
        pruner=build_pruner(tuning),
        load_if_exists=True,
    )
    fingerprint = search_fingerprint(tuning, direction)
    recorded = study.user_attrs.get(SEARCH_ATTR)
    if recorded is None:
        study.set_user_attr(SEARCH_ATTR, fingerprint)
    elif recorded != fingerprint:
        changed = sorted(
            key
            for key in fingerprint.keys() | recorded.keys()
            if fingerprint.get(key) != recorded.get(key)
        )
        raise ValueError(
            f"Study {name!r} in {path} was created for a different search "
            f"(differs in: {', '.join(changed)}); start a new study instead of "
            "mixing trials of two searches"
        )
    return study
