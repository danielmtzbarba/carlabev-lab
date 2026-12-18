from collections.abc import Mapping, Sequence
from typing import Protocol

from carlabev_lab.core.algorithm import Algorithm


class Callback(Protocol):
    """Checkpointing, periodic evaluation, logging and pruning each implement this."""

    def on_step(self, algorithm: Algorithm, metrics: Mapping[str, float]) -> None: ...

    def on_end(self, algorithm: Algorithm) -> None: ...


def train(algorithm: Algorithm, callbacks: Sequence[Callback] = ()) -> None:
    while not algorithm.finished:
        metrics = algorithm.step()
        for callback in callbacks:
            callback.on_step(algorithm, metrics)
    for callback in callbacks:
        callback.on_end(algorithm)
