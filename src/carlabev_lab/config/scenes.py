"""Declarative scene-library suites, build plans, and versioned manifests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from itertools import chain, zip_longest
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from carlabev_lab.config.spec import Spec

SplitName = Literal["train", "tuning", "eval"]
ALL_SPLITS: tuple[SplitName, ...] = ("train", "tuning", "eval")


class SuiteEnvSpec(Spec):
    """Environment settings that affect scene generation identity."""

    map_name: str = "Town01"
    size: int = 128
    fps: int = 60
    physics_dt: float | None = None
    traffic_enabled: bool = True
    signals_enabled: bool = False
    generator_version: str | None = None


class ProfileSpec(Spec):
    """One scenario/traffic profile inside a suite."""

    id: str
    family: str = "navigation"
    variant: str = ""
    difficulty_preset_id: str | None = None
    route_extent: str | None = None
    traffic_density: str | None = None
    speed_profile: str | None = None
    num_vehicles: int | None = None
    num_vehicles_near_ego: int | None = None
    route_dist_range: tuple[int, int] | None = None
    traffic_role_profile: str | None = None
    guaranteed_candidate_role: str | None = None
    ego_route_graph: str = "full_vehicle"


class SplitBudget(Spec):
    episodes_per_profile: int = Field(ge=0)


class SuiteSpec(Spec):
    suite_id: str
    version: str = "1"
    env: SuiteEnvSpec = Field(default_factory=SuiteEnvSpec)
    splits: dict[SplitName, SplitBudget]
    profiles: list[ProfileSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_profiles(self):
        ids = [profile.id for profile in self.profiles]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate profile ids in suite {self.suite_id!r}")
        return self


class PlannedScene(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    suite_id: str
    version: str
    split: SplitName
    profile: ProfileSpec
    episode_index: int
    scene_seed: int
    route_seed: int
    traffic_seed: int
    scenario_seed: int


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    scene_key: str
    profile: str
    family: str = "navigation"
    variant: str = ""
    scene_seed: int
    route_seed: int
    traffic_seed: int
    scenario_seed: int
    options: dict[str, Any]
    route_profile: str | None = None
    main_actor_role: str | None = None
    spawned_num_vehicles: int | None = None


class SceneManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    suite_id: str
    version: str
    carlabev_version: str
    generator_version: str
    library_sha256: str | None = None
    frozen: bool = False
    env: SuiteEnvSpec
    counts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    splits: dict[SplitName, list[ManifestEntry]] = Field(default_factory=dict)


def derive_component_seed(
    *,
    suite_id: str,
    version: str,
    split: str,
    profile_id: str,
    episode_index: int,
    kind: str,
) -> int:
    token = f"{suite_id}:v{version}:{split}:{profile_id}:{episode_index}:{kind}"
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**31 - 1)


def plan_suite(
    suite: SuiteSpec,
    *,
    splits: tuple[SplitName, ...] | list[SplitName] | None = None,
    profiles: tuple[str, ...] | list[str] | None = None,
    episodes_per_profile: int | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
) -> list[PlannedScene]:
    """Deterministic scene build plan, optionally sliced into disjoint shards."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index must be in [0, {num_shards}), got {shard_index}")

    selected = tuple(splits) if splits is not None else tuple(suite.splits)
    if profiles is not None:
        known = {p.id for p in suite.profiles}
        unknown = [pid for pid in profiles if pid not in known]
        if unknown:
            raise KeyError(
                f"Unknown profile(s) {unknown} in suite {suite.suite_id!r}; "
                f"available: {sorted(known)}"
            )
        selected_profiles = [p for p in suite.profiles if p.id in set(profiles)]
    else:
        selected_profiles = list(suite.profiles)

    planned: list[PlannedScene] = []
    for split in selected:
        if split not in suite.splits:
            raise KeyError(f"Split {split!r} not defined in suite {suite.suite_id!r}")
        count = (
            episodes_per_profile
            if episodes_per_profile is not None
            else suite.splits[split].episodes_per_profile
        )
        for profile in selected_profiles:
            for episode_index in range(count):
                seeds = {
                    f"{kind}_seed": derive_component_seed(
                        suite_id=suite.suite_id,
                        version=suite.version,
                        split=split,
                        profile_id=profile.id,
                        episode_index=episode_index,
                        kind=kind,
                    )
                    for kind in ("scene", "route", "traffic", "scenario")
                }
                planned.append(
                    PlannedScene(
                        suite_id=suite.suite_id,
                        version=suite.version,
                        split=split,
                        profile=profile,
                        episode_index=episode_index,
                        **seeds,
                    )
                )
    if num_shards == 1:
        return planned
    return [item for idx, item in enumerate(planned) if idx % num_shards == shard_index]


def manifest_counts(
    splits: dict[SplitName, list[ManifestEntry]],
) -> dict[str, dict[str, Any]]:
    counts: dict[str, dict[str, Any]] = {}
    for split, entries in splits.items():
        by_profile: dict[str, int] = {}
        by_family: dict[str, int] = {}
        by_variant: dict[str, int] = {}
        for entry in entries:
            by_profile[entry.profile] = by_profile.get(entry.profile, 0) + 1
            by_family[entry.family] = by_family.get(entry.family, 0) + 1
            if entry.variant:
                by_variant[entry.variant] = by_variant.get(entry.variant, 0) + 1
        counts[split] = {
            "total": len(entries),
            "by_profile": dict(sorted(by_profile.items())),
            "by_family": dict(sorted(by_family.items())),
            "by_variant": dict(sorted(by_variant.items())),
        }
    return counts


def default_manifest_path(db_path: Path) -> Path:
    return db_path.with_suffix(".manifest.json")


def load_suite(path: Path) -> SuiteSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return SuiteSpec.model_validate(raw)


def load_suites(directory: Path) -> dict[str, SuiteSpec]:
    suites: dict[str, SuiteSpec] = {}
    for path in sorted(directory.glob("*.yaml")):
        suite = load_suite(path)
        if suite.suite_id in suites:
            raise ValueError(f"Duplicate suite_id {suite.suite_id!r}")
        suites[suite.suite_id] = suite
    return suites


def save_manifest(manifest: SceneManifest, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def load_manifest(path: Path) -> SceneManifest:
    return SceneManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))


def balanced_positions(entries: Sequence[ManifestEntry], count: int) -> list[int]:
    """Positions of ``count`` episodes spread evenly over a split's strata.

    Manifests list one profile after another, so their first entries are not a
    sample of the split. Strata (family, profile, variant) take turns, each in
    its manifest order. Positions come back sorted and continue past the end of
    the split for further passes, so a whole split keeps its order and every
    position is the same episode as in a full evaluation.
    """
    strata: dict[tuple[str, str, str], list[int]] = {}
    for position, entry in enumerate(entries):
        key = (entry.family, entry.profile, entry.variant)
        strata.setdefault(key, []).append(position)
    turns = chain.from_iterable(zip_longest(*(strata[key] for key in sorted(strata))))
    order = [position for position in turns if position is not None]
    passes, rest = divmod(count, len(entries))
    done = passes * len(entries)
    return sorted([*range(done), *(done + position for position in order[:rest])])
