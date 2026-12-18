from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import numpy as np
from pydantic import BaseModel

from carlabev_lab.core.policy import Policy


@dataclass
class TrainContext:
    """Dependencies injected into an algorithm. Offline learners get a dataset instead of envs."""

    rng: np.random.Generator
    device: str
    envs: Any = None
    protocol: Any = None
    dataset: Any = None


class Algorithm(Protocol):
    """One learner. The runner owns evaluation, checkpoints, logging and pruning."""

    Params: ClassVar[type[BaseModel]]
    global_step: int

    def __init__(self, params: BaseModel, context: TrainContext) -> None: ...

    @property
    def finished(self) -> bool: ...

    def step(self) -> Mapping[str, float]:
        """Run one iteration (collect and update) and return its metrics."""
        ...

    def pop_episodes(self) -> list[dict]:
        """Training episodes finished since the last call."""
        ...

    def policy(self) -> Policy: ...

    def snapshot(self) -> dict:
        """Restart the episodes and return everything needed to continue from here."""
        ...

    def restore(self, state: dict) -> None: ...
