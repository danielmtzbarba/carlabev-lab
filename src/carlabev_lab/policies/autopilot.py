"""The simulator's rule-based driver as a policy."""

from collections.abc import Callable

import numpy as np

POLICY_ID = "autopilot"


class AutopilotPolicy:
    """Plays the reference action the simulator reports in ``info["autopilot"]``.

    The simulator computes it inside each env, in the env's own action profile,
    so this needs no access to simulator state and works with async vector
    envs. The envs must be built with ``autopilot_info=True``. ``convert`` maps
    the actions into the policy's action space where a wrapper changes it (see
    `envs.actions.autopilot_conversion`).
    """

    policy_id = POLICY_ID
    mode = "rule_based"

    def __init__(self, convert: Callable[[np.ndarray], np.ndarray] | None = None):
        self.convert = convert

    def reset(self, mask: np.ndarray) -> None:
        """The driver's state lives in the simulator, which resets it."""

    def act(self, obs: np.ndarray, info: dict) -> np.ndarray:
        if "autopilot" not in info:
            raise RuntimeError(
                'info has no "autopilot" entry: build the envs with autopilot_info=True'
            )
        reported = info["autopilot"]
        has_action = np.asarray(info["_autopilot"]) & np.asarray(reported["_action"])
        if not has_action.all():
            raise RuntimeError(
                "the simulator reported no autopilot action for slots "
                f"{np.flatnonzero(~has_action).tolist()}"
            )
        # Continuous actions arrive as one list per slot in an object array.
        actions = np.asarray(list(reported["action"]))
        kind = np.int64 if actions.dtype.kind in "iu" else np.float32
        actions = actions.astype(kind)
        return actions if self.convert is None else self.convert(actions)
