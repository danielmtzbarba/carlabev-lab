import os
from collections.abc import Callable
from pathlib import Path

import torch

from carlabev_lab.core.algorithm import Algorithm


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


class Logging:
    def __init__(self, sinks, episodes, printer: Callable[[str], None] = print):
        self.sinks, self.episodes, self.printer = sinks, episodes, printer

    def on_step(self, algorithm: Algorithm, metrics):
        for sink in self.sinks:
            sink.log(metrics, algorithm.global_step)
        self.episodes.append(algorithm.pop_episodes())
        self.printer(
            f"step {algorithm.global_step}  "
            f"return {metrics.get('episode/return', float('nan')):.2f}  "
            f"{metrics.get('speed/steps_per_second', 0):.0f} steps/s"
        )

    def on_end(self, algorithm: Algorithm):
        for sink in self.sinks:
            sink.close()


def save_checkpoint(algorithm: Algorithm, path: Path) -> None:
    """Atomic, so an interrupted job never leaves a half-written file."""
    partial = path.with_suffix(".tmp")
    torch.save(algorithm.snapshot(), partial)
    os.replace(partial, path)


class Checkpoint:
    def __init__(self, directory: Path, every: int, start: int = 0):
        self.directory = directory
        self.periodic = Periodic(every, start)

    def on_step(self, algorithm: Algorithm, metrics):
        if self.periodic.due(algorithm.global_step) and not algorithm.finished:
            save_checkpoint(algorithm, self.directory / "last.pt")

    def on_end(self, algorithm: Algorithm):
        for name in ("last.pt", "final.pt"):
            save_checkpoint(algorithm, self.directory / name)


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
