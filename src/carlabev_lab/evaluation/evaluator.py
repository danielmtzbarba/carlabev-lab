from collections.abc import Iterator, Sequence
from typing import Any

from carlabev_lab.core.policy import Policy
from carlabev_lab.core.records import EpisodeRecord


def evaluate(
    policy: Policy, envs: Any, episodes: Sequence[dict]
) -> Iterator[EpisodeRecord]:
    """Play every listed episode exactly once, independent of the number of envs."""
    raise NotImplementedError("Phase 2")
