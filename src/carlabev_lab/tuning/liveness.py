"""Tell dead trials from live ones, and give a dead trial's parameters a retry.

Optuna's journal storage has no heartbeat: a trial whose job was killed stays
RUNNING forever, and its configuration is never evaluated. Each running trial
therefore keeps a small heartbeat file fresh (touched from a background
thread). Before every trial, a worker fails the RUNNING trials whose heartbeat
is older than ``stale_after`` and queues their parameters again, once. A
worker that is interrupted (SIGTERM, Ctrl-C) fails and re-queues its own trial.
"""

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import optuna

RUNNING = optuna.trial.TrialState.RUNNING
RETRY_OF = "retry_of"
ENDED = "ended"


@dataclass(frozen=True)
class Liveness:
    directory: Path
    interval: float = 60.0
    """Seconds between heartbeats of a running trial."""
    stale_after: float = 600.0
    """A RUNNING trial whose heartbeat is older than this is dead."""
    owner: dict = field(default_factory=dict)
    """Who runs the trials of this worker (host, pid, Slurm job), for the record."""

    def path(self, trial: int) -> Path:
        return self.directory / f"trial_{trial:04d}.alive"


class Heartbeat:
    """Keeps a trial's heartbeat file fresh while the trial runs."""

    def __init__(self, liveness: Liveness, trial: int):
        self.liveness, self.path = liveness, liveness.path(trial)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def _beat(self):
        while not self._stop.wait(self.liveness.interval):
            self.path.touch()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.liveness.owner))
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.path.unlink(missing_ok=True)
        return False


def requeue(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
    """Queue a dead trial's parameters again, unless it already was a retry."""
    if RETRY_OF in trial.user_attrs or not trial.params:
        return False
    study.enqueue_trial(dict(trial.params), user_attrs={RETRY_OF: trial.number})
    return True


def reap_stale(
    study: optuna.Study, liveness: Liveness, now: float | None = None
) -> list[int]:
    """Fail the RUNNING trials with a stale heartbeat and re-queue them once.

    A trial without a heartbeat file is judged by its start time. If two
    workers reap the same trial, only the one that changes its state
    re-queues it.
    """
    now = time.time() if now is None else now
    storage = study._storage  # Optuna has no public call to end another worker's trial
    reaped = []
    for trial in study.get_trials(deepcopy=False, states=(RUNNING,)):
        path = liveness.path(trial.number)
        last = (
            path.stat().st_mtime if path.exists() else trial.datetime_start.timestamp()
        )
        if now - last <= liveness.stale_after:
            continue
        owner = json.loads(path.read_text()) if path.exists() else {}
        try:
            storage.set_trial_user_attr(trial._trial_id, ENDED, "stale heartbeat")
            storage.set_trial_user_attr(trial._trial_id, "owner", owner)
            changed = storage.set_trial_state_values(
                trial._trial_id, state=optuna.trial.TrialState.FAIL
            )
        except optuna.exceptions.UpdateFinishedTrialError:
            continue  # finished meanwhile, or reaped by another worker
        if changed:
            requeue(study, trial)
            path.unlink(missing_ok=True)
            reaped.append(trial.number)
    return reaped
