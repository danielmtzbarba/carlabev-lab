import os
from collections.abc import Callable
from pathlib import Path

import torch

from carlabev_lab.core.algorithm import REPLAY_STATE_KEY, Algorithm


class Periodic:
    """Fires once each time `every` environment steps have passed, and at the end."""

    def __init__(self, every: int, start: int = 0):
        self.every = every
        self.next = (start // every + 1) * every

    def due(self, step: int) -> bool:
        if step < self.next:
            return False
        self.next = (step // self.every + 1) * self.every
        return True


# (metric, label, format) printed for learners that do not report a KL.
OFF_POLICY_COLUMNS = (
    ("loss/td", "td", "7.4f"),
    ("loss/critic", "critic", "7.4f"),
    ("loss/actor", "actor", "7.3f"),
    ("policy/alpha", "alpha", "6.3f"),
    ("schedule/epsilon", "eps", "4.2f"),
)


class Logging:
    def __init__(self, sinks, episodes, printer: Callable[[str], None] | None = print):
        self.sinks, self.episodes, self.printer = sinks, episodes, printer

    def on_step(self, algorithm: Algorithm, metrics):
        for sink in self.sinks:
            sink.log(metrics, algorithm.global_step)
        self.episodes.append(algorithm.pop_episodes())
        if self.printer is None:
            return
        if "loss/cross_entropy" in metrics:  # learning from a dataset: nothing drives
            self.printer(
                " | ".join(
                    [
                        f"step {algorithm.global_step:>9,}",
                        f"ce {metrics['loss/cross_entropy']:>7.4f}",
                        f"acc {metrics['diagnostics/accuracy']:>5.3f}",
                        f"majority {metrics['diagnostics/majority_accuracy']:>5.3f}",
                        f"{metrics['speed/steps_per_second']:>6.0f} grad steps/s",
                    ]
                )
            )
        else:
            ret = metrics.get("episode/return", float("nan"))
            succ = metrics.get("episode/success_rate", float("nan"))
            sps = metrics.get("speed/steps_per_second", 0.0)
            # The learner's own diagnostics: PPO reports kl and ev, the
            # off-policy learners their losses and exploration settings.
            if "loss/kl" in metrics:
                ev = metrics.get("diagnostics/explained_variance", float("nan"))
                own = [f"ev {ev:>5.2f}", f"kl {metrics['loss/kl']:>6.4f}"]
            else:
                own = [
                    f"{label} {metrics[key]:>{width}}"
                    for key, label, width in OFF_POLICY_COLUMNS
                    if key in metrics
                ]
            self.printer(
                " | ".join(
                    [
                        f"step {algorithm.global_step:>9,}",
                        f"ret {ret:>7.2f}",
                        f"succ {succ:>4.2f}",
                        *own,
                        f"{sps:>6.0f} sps",
                    ]
                )
            )

    def on_end(self, algorithm: Algorithm):
        for sink in self.sinks:
            sink.close()


def _save(state: dict, path: Path) -> None:
    """Atomic, so an interrupted job never leaves a half-written file."""
    partial = path.with_suffix(".tmp")
    torch.save(state, partial)
    os.replace(partial, path)


def save_checkpoint(algorithm: Algorithm, path: Path) -> None:
    _save(algorithm.snapshot(), path)


class Checkpoint:
    def __init__(self, directory: Path, every: int, start: int = 0):
        self.directory = directory
        self.periodic = Periodic(every, start)

    def on_step(self, algorithm: Algorithm, metrics):
        if self.periodic.due(algorithm.global_step) and not algorithm.finished:
            save_checkpoint(algorithm, self.directory / "last.pt")

    def on_end(self, algorithm: Algorithm):
        state = algorithm.snapshot()
        _save(state, self.directory / "last.pt")
        # A finished run is never resumed: its final checkpoint skips the replay.
        state.pop(REPLAY_STATE_KEY, None)
        _save(state, self.directory / "final.pt")


class Evaluation:
    def __init__(
        self, evaluate: Callable[[Algorithm], None], every: int, start: int = 0
    ):
        self.evaluate = evaluate
        self.periodic = Periodic(every, start)

    def on_step(self, algorithm: Algorithm, metrics):
        if self.periodic.due(algorithm.global_step) and not algorithm.finished:
            self.evaluate(algorithm)

    def on_end(self, algorithm: Algorithm):
        self.evaluate(algorithm)
