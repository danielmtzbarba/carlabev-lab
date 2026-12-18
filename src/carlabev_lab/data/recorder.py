from collections.abc import Sequence
from pathlib import Path
from typing import Any

from carlabev_lab.core.policy import Policy


def record(
    policy: Policy,
    envs: Any,
    episodes: Sequence[dict],
    out: Path,
    *,
    labeller: Policy | None = None,
) -> Path:
    """Write observations, executed actions, optional reference actions and a manifest."""
    raise NotImplementedError("Phase 3")
