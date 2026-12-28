"""Action spaces built on top of the simulator's action profiles.

Use them through `env.wrappers` in a study, e.g.

    wrappers:
      - target: carlabev_lab.envs.actions:DiscreteSubset
        params: {subset: discrete30_sub16_v1}

Both wrappers check the simulator's configured action profile when they are
built, so a study cannot pair them with the wrong base profile.
"""

import importlib
from collections.abc import Callable

import gymnasium as gym
import numpy as np
from CarlaBEV.config.action_profiles import get_action_profile_spec

# (gas, steer, brake) entries of `discrete30_v1`. Each subset keeps braking,
# straight driving at every throttle level and the sharpest low-speed turns, so
# only the number of actions differs from the full profile.
DISCRETE_SUBSETS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "discrete30_sub16_v1": (
        (0.0, 0.0, 1.0),
        *((0.7, steer, 0.0) for steer in (-0.5, -0.2, 0.0, 0.2, 0.5)),
        *((0.3, steer, 0.0) for steer in (-0.7, -0.3, 0.0, 0.3, 0.7)),
        *((0.0, steer, 0.0) for steer in (-1.0, -0.3, 0.0, 0.3, 1.0)),
    ),
    "discrete30_sub10_v1": (
        (0.0, 0.0, 1.0),
        *((0.7, steer, 0.0) for steer in (-0.2, 0.0, 0.2)),
        *((0.3, steer, 0.0) for steer in (-0.5, 0.0, 0.5)),
        *((0.0, steer, 0.0) for steer in (-1.0, 0.0, 1.0)),
    ),
}
SUBSET_BASE_PROFILE = "discrete30_v1"
CONTINUOUS_BASE_PROFILE = "continuous_gsb_v1"


def _profile_id(env: gym.Env) -> str:
    return str(env.unwrapped.cfg.action_profile_id)


def subset_indices(subset: str) -> list[int]:
    """Indices of ``subset``'s actions in the base profile's action table."""
    if subset not in DISCRETE_SUBSETS:
        raise ValueError(
            f"Unknown subset {subset!r}; known: {sorted(DISCRETE_SUBSETS)}"
        )
    table = [
        tuple(round(float(v), 6) for v in action)
        for action in get_action_profile_spec(SUBSET_BASE_PROFILE).discrete_actions
    ]
    indices = []
    for action in DISCRETE_SUBSETS[subset]:
        key = tuple(round(v, 6) for v in action)
        if key not in table:
            raise ValueError(f"{subset}: {action} is not in {SUBSET_BASE_PROFILE}")
        indices.append(table.index(key))
    return indices


class DiscreteSubset(gym.ActionWrapper):
    """A named subset of `discrete30_v1`; action ``i`` plays the subset's ``i``-th entry."""

    def __init__(self, env: gym.Env, subset: str):
        super().__init__(env)
        if _profile_id(env) != SUBSET_BASE_PROFILE:
            raise ValueError(
                f"{subset} needs action_profile_id={SUBSET_BASE_PROFILE!r}, "
                f"got {_profile_id(env)!r}"
            )
        self.subset = subset
        self.indices = np.asarray(subset_indices(subset), dtype=np.int64)
        self.action_space = gym.spaces.Discrete(len(self.indices))

    def action(self, action):
        return int(self.indices[int(action)])


class Continuous2D(gym.ActionWrapper):
    """Steering and combined acceleration in [-1, 1] (as in CaRL and Roach).

    Positive acceleration is throttle, negative is brake: ``(steer, a)`` plays
    ``(gas=max(a, 0), steer, brake=max(-a, 0))`` on `continuous_gsb_v1`.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        if _profile_id(env) != CONTINUOUS_BASE_PROFILE:
            raise ValueError(
                f"Continuous2D needs action_profile_id={CONTINUOUS_BASE_PROFILE!r}, "
                f"got {_profile_id(env)!r}"
            )
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def action(self, action):
        steer, acceleration = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        gas, brake = max(acceleration, 0.0), max(-acceleration, 0.0)
        return np.asarray([gas, steer, brake], dtype=np.float32)


def final_action_space(env_spec) -> tuple[str, int]:
    """``("discrete", n)`` or ``("continuous", dims)`` after the study's wrappers.

    Lets configuration checks pair policy heads with action spaces without
    building an environment.
    """
    profile = get_action_profile_spec(env_spec.action_profile_id)
    if profile.action_mode == "discrete":
        kind, size = "discrete", len(profile.discrete_actions)
    else:
        kind, size = "continuous", len(profile.low)
    for ref in env_spec.wrappers:
        if ref.target.endswith(":DiscreteSubset"):
            kind, size = "discrete", len(subset_indices(ref.params["subset"]))
        elif ref.target.endswith(":Continuous2D"):
            kind, size = "continuous", 2
    return kind, size


def to_continuous2d(actions: np.ndarray) -> np.ndarray:
    """``(gas, steer, brake)`` as the `Continuous2D` action that plays it."""
    gas, steer, brake = np.asarray(actions, dtype=np.float32).T
    if ((gas > 0) & (brake > 0)).any():
        raise ValueError("Continuous2D cannot play gas and brake at the same time")
    return np.stack([steer, gas - brake], axis=-1)


def autopilot_conversion(env_spec) -> Callable[[np.ndarray], np.ndarray] | None:
    """What turns the simulator's autopilot actions into the study's action space.

    The autopilot answers in the simulator's action profile, whichever it is,
    so without action wrappers there is nothing to convert (None).
    `Continuous2D` can play every one of its actions exactly. Any other action
    wrapper is an error: the simulator does not know that action space, and
    choosing substitute actions is the driver's job, not the lab's.
    """
    wrappers = []
    for ref in env_spec.wrappers:
        module, name = ref.target.split(":")
        wrapper = getattr(importlib.import_module(module), name)
        if isinstance(wrapper, type) and issubclass(wrapper, gym.ActionWrapper):
            wrappers.append(wrapper)
    if not wrappers:
        return None
    if wrappers == [Continuous2D]:
        return to_continuous2d
    names = ", ".join(wrapper.__name__ for wrapper in wrappers)
    raise ValueError(
        f"the autopilot cannot drive through {names}: it answers in the action "
        f"profile {env_spec.action_profile_id!r}, which that wrapper changes. Use "
        "an experiment on one of the simulator's action profiles or on Continuous2D"
    )


def played_controls(profile_id: str, actions: np.ndarray) -> np.ndarray:
    """``(gas, steer, brake)`` of actions on a simulator profile or on `Continuous2D`."""
    actions = np.asarray(actions)
    if actions.ndim == 1:
        return action_table(profile_id)[actions]
    if actions.shape[1] == 2:
        steer, acceleration = actions.T
        gas, brake = np.maximum(acceleration, 0.0), np.maximum(-acceleration, 0.0)
        return np.stack([gas, steer, brake], axis=-1)
    return actions


def action_table(profile_id: str) -> np.ndarray:
    """The ``(gas, steer, brake)`` of each action of a discrete profile."""
    return np.asarray(get_action_profile_spec(profile_id).discrete_actions, float)
