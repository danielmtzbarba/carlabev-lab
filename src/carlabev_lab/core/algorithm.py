from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import numpy as np
from pydantic import BaseModel

from carlabev_lab.core.policy import Policy

FROM_ENVS, FROM_DATASET = "envs", "dataset"
"""What a learner learns from: driving in training envs, or recorded data."""

REPLAY_STATE_KEY = "replay"
"""Snapshot entry holding a learner's replay memory. Only resuming needs it, so
the final checkpoint of a run is saved without it."""


@dataclass
class TrainContext:
    """Dependencies injected into an algorithm. Offline learners get a dataset instead of envs."""

    rng: np.random.Generator
    device: str
    envs: Any = None
    protocol: Any = None
    dataset: Any = None
    frame_stack: int = 1
    """Frames stacked along the observation's first axis, which replay memory may
    store one frame at a time; 1 stores observations whole."""


class Algorithm(Protocol):
    """One learner. The runner owns evaluation, checkpoints, logging and pruning."""

    Params: ClassVar[type[BaseModel]]
    action_spaces: ClassVar[tuple[str, ...]]
    """Final action spaces the learner supports: "discrete", "continuous"."""
    learns_from: ClassVar[str]
    """`FROM_ENVS` or `FROM_DATASET`; `drl train` builds training envs only for
    the former."""
    checkpoint_every: ClassVar[int]
    """Default steps between resumable checkpoints."""
    eval_every: ClassVar[int]
    """Default steps between evaluations (`drl train --eval-every`). Both count
    in the learner's own steps: environment or gradient steps."""
    global_step: int

    def __init__(self, params: BaseModel, context: TrainContext) -> None: ...

    @staticmethod
    def budget_unit(params: BaseModel, num_envs: int) -> int:
        """Environment steps the learner advances by between budget checks.

        A run stops exactly at `total_timesteps` only if it is a multiple of
        this, which `drl train` requires, so every learner given the same
        budget trains for the same number of steps.
        """
        ...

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
