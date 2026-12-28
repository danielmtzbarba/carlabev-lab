from typing import Literal, Protocol

import numpy as np

PolicyMode = Literal["deterministic", "stochastic", "rule_based"]


class Policy(Protocol):
    """Anything that can drive: a checkpoint, a scripted driver, a random baseline."""

    policy_id: str
    mode: PolicyMode

    def reset(self, mask: np.ndarray) -> None: ...

    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        """``info`` describes ``obs`` slot by slot: from the reset for a slot
        that just reset, from the last step for the others."""
        ...
