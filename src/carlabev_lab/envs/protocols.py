"""Which episodes each env slot plays.

Every draw is a hash of (seed, key, slot, reset count), so a slot's schedule does
not depend on which other slots reset, and resuming only needs the counts.
"""

import hashlib
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
from CarlaBEV.config import (
    AuthoredSceneReset,
    RandomNavigationReset,
    ScenarioConfigReset,
    ScenarioPresetReset,
    build_authored_scene_options,
    build_random_navigation_options,
    build_scenario_config_options,
    build_scenario_preset_options,
)
from pydantic import BaseModel, ConfigDict, model_validator

from carlabev_lab.config.scenes import SplitName, load_manifest
from carlabev_lab.config.spec import ProtocolRef
from carlabev_lab.core.registry import Registry
from carlabev_lab.envs.curriculum import Curriculum

PROTOCOLS: Registry[type["ResetProtocol"]] = Registry("reset protocol")


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ResetProtocol(ABC):
    Params: ClassVar[type[Params]]

    def __init__(self, params: Params, *, seed: int, key: str, num_envs: int):
        self.params = params
        self.seed = seed
        self.key = key
        self.counts = [0] * num_envs

    def _draw(self, slot: int, count: int) -> int:
        token = f"{self.seed}:{self.key}:{slot}:{count}"
        return int(hashlib.sha256(token.encode()).hexdigest()[:16], 16)

    @abstractmethod
    def options(self, slot: int, count: int, rng: random.Random) -> dict:
        """Reset options for the `count`-th episode of `slot`."""

    def reset_args(self, mask: np.ndarray) -> tuple[list[int], dict]:
        """`seed` and `options` for a vector reset of the masked slots."""
        mask = np.asarray(mask, dtype=bool)
        seeds, per_slot = [], []
        for slot, resetting in enumerate(mask):
            count = self.counts[slot]
            draw = self._draw(slot, count)
            seeds.append(draw % (2**31 - 1))
            per_slot.append(
                self.options(slot, count, random.Random(draw)) if resetting else {}
            )
            self.counts[slot] += int(resetting)
        return seeds, {"reset_mask": mask.copy(), "per_slot": per_slot}

    def update(self, mean_return: float) -> None:
        """Feedback from training, for protocols that adapt."""

    def state_dict(self) -> dict:
        return {"counts": list(self.counts)}

    def load_state_dict(self, state: dict) -> None:
        if len(state["counts"]) != len(self.counts):
            raise ValueError("Protocol state was saved with a different number of envs")
        self.counts = list(state["counts"])


@PROTOCOLS.register("random_navigation")
class RandomNavigation(ResetProtocol):
    class Params(Params):
        difficulty: str | None = None
        num_vehicles: int | None = None
        route_dist_range: tuple[int, int] | None = None
        curriculum: Literal["off", "vehicles", "route", "both"] = "off"
        """Adapts the explicit fields once `update` receives returns."""
        max_vehicles: int = 25

        @model_validator(mode="after")
        def _one_definition(self):
            explicit = [self.num_vehicles, self.route_dist_range]
            given = [value is not None for value in explicit]
            if not (all(given) if self.difficulty is None else not any(given)):
                raise ValueError(
                    "give difficulty, or both num_vehicles and route_dist_range"
                )
            if self.curriculum != "off" and self.difficulty is not None:
                raise ValueError("curriculum needs the explicit fields")
            return self

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.current = params.num_vehicles, params.route_dist_range
        self.curriculum = (
            None
            if params.curriculum == "off"
            else Curriculum(params.curriculum, params.max_vehicles)
        )

    def update(self, mean_return):
        if self.curriculum is not None:
            self.current = self.curriculum.step(mean_return)

    def state_dict(self):
        state = super().state_dict()
        if self.curriculum is not None:
            state["current"] = self.current
            state["curriculum"] = self.curriculum.state_dict()
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        if self.curriculum is not None:
            self.current = tuple(state["current"])
            self.curriculum.load_state_dict(state["curriculum"])

    def options(self, slot, count, rng):
        if self.params.difficulty is not None:
            request = RandomNavigationReset(difficulty_preset_id=self.params.difficulty)
        else:
            request = RandomNavigationReset(
                num_vehicles=self.current[0],
                route_dist_range=self.current[1],
            )
        return build_random_navigation_options(request)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    config_file: str | None = None
    preset_id: str | None = None
    scenario_id: str | None = None
    level: int | None = None
    parameters: dict = {}


@PROTOCOLS.register("scenario_catalog")
class ScenarioCatalog(ResetProtocol):
    class Params(Params):
        scenarios: list[Scenario] = []
        files: list[str] = []
        """Glob patterns of authored scene files, relative to the working directory."""
        order: Literal["random", "cycle"] = "random"
        vary: bool = False

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        authored = [
            Scenario(config_file=str(path))
            for pattern in params.files
            for path in sorted(Path().glob(pattern))
        ]
        self.scenarios = [*params.scenarios, *authored]
        if not self.scenarios:
            raise ValueError(f"No scenarios found for {self.key!r}")

    def options(self, slot, count, rng):
        if self.params.order == "cycle":
            index = (count * len(self.counts) + slot) % len(self.scenarios)
            scenario = self.scenarios[index]
        else:
            scenario = rng.choice(self.scenarios)
        variation = rng.randrange(2**31) if self.params.vary else None

        if scenario.config_file is not None:
            return build_authored_scene_options(
                AuthoredSceneReset(
                    config_file=scenario.config_file,
                    variation_enabled=self.params.vary,
                    variation_seed=variation,
                )
            )
        if scenario.preset_id is not None:
            options = build_scenario_preset_options(
                ScenarioPresetReset(
                    preset_id=scenario.preset_id, overrides=dict(scenario.parameters)
                )
            )
            return options | ({"level": scenario.level} if scenario.level else {})
        return build_scenario_config_options(
            ScenarioConfigReset(
                scenario_id=scenario.scenario_id or "rdm",
                level=scenario.level or 1,
                parameters=dict(scenario.parameters),
            )
        )


@PROTOCOLS.register("library")
class LibraryProtocol(ResetProtocol):
    """Draw episodes strictly from a versioned scene-library manifest split."""

    class Params(Params):
        manifest: str
        split: SplitName
        order: Literal["shuffled", "sequential"] = "sequential"
        vary: bool = False
        profiles: list[str] | None = None

    def __init__(self, params: Params, **kwargs):
        super().__init__(params, **kwargs)
        manifest = load_manifest(Path(params.manifest))
        self.manifest_path = Path(params.manifest)
        self.suite_id = manifest.suite_id
        entries = list(manifest.splits.get(params.split, []))
        if params.profiles is not None:
            allowed = set(params.profiles)
            entries = [entry for entry in entries if entry.profile in allowed]
        self.entries = entries
        if not self.entries:
            raise ValueError(
                f"Manifest {params.manifest!r} has no entries for split {params.split!r}"
            )

    def _pick(self, slot, count, rng):
        if self.params.order == "sequential":
            index = (count * len(self.counts) + slot) % len(self.entries)
            return self.entries[index]
        return rng.choice(self.entries)

    def entry(self, slot: int, count: int):
        """The manifest entry behind the ``count``-th episode of ``slot``."""
        return self._pick(slot, count, random.Random(self._draw(slot, count)))

    def options(self, slot, count, rng):
        entry = self._pick(slot, count, rng)
        opts = dict(entry.options)
        if self.params.vary:
            opts["variation_seed"] = rng.randrange(2**31)
        return opts


def build_protocol(
    ref: ProtocolRef, *, seed: int, key: str, num_envs: int
) -> ResetProtocol:
    protocol = PROTOCOLS.get(ref.name)
    return protocol(
        protocol.Params.model_validate(ref.params),
        seed=seed,
        key=key,
        num_envs=num_envs,
    )
