from typing import Protocol

import numpy as np

from carlabev_lab.core.registry import Registry


class ResetProtocol(Protocol):
    """Decides which episodes each env slot plays."""

    def seeds(self, mask: np.ndarray) -> list[int] | None: ...

    def options(self, mask: np.ndarray) -> dict: ...


PROTOCOLS: Registry[type[ResetProtocol]] = Registry("reset protocol")
