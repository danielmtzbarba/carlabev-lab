"""Simulator-backed scene library building and strict replay verification."""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path
from typing import Any

from CarlaBEV.config import (
    EnvConfig,
    RandomNavigationReset,
    build_random_navigation_options,
)
from CarlaBEV.envs.carlabev import CarlaBEV
from CarlaBEV.src.managers.scene_library import SceneLibraryMissError

from carlabev_lab.config.scenes import (
    ManifestEntry,
    PlannedScene,
    SceneManifest,
    SplitName,
    SuiteEnvSpec,
    SuiteSpec,
    balanced_positions,
    default_manifest_path,
    manifest_counts,
    save_manifest,
)


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _builder_env_config(
    env_spec: SuiteEnvSpec,
    *,
    db_path: Path,
    read_only: bool,
    require_hit: bool,
) -> EnvConfig:
    optional: dict[str, Any] = {}
    if env_spec.physics_dt is not None:
        optional["physics_dt"] = env_spec.physics_dt
    if env_spec.generator_version is not None:
        optional["scene_library_generator_version"] = env_spec.generator_version
    return EnvConfig(
        **optional,
        map_name=env_spec.map_name,
        size=env_spec.size,
        fps=env_spec.fps,
        traffic_enabled=env_spec.traffic_enabled,
        obs_mode="bev_rgb",
        action_mode="discrete",
        render_mode="rgb_array",
        scene_library_enabled=True,
        scene_library_path=str(db_path),
        scene_library_read_only=read_only,
        scene_library_require_hit=require_hit,
    )


def build_navigation_options(
    planned: PlannedScene, *, signals_enabled: bool | None = None
) -> dict[str, Any]:
    """Build exact simulator reset options for a planned navigation scene."""
    profile = planned.profile
    request = RandomNavigationReset(
        scene_benchmark_id=f"{planned.suite_id}_v{planned.version}",
        scene_profile_id=profile.id,
        scene_split=planned.split,
        difficulty_preset_id=profile.difficulty_preset_id,
        route_extent=profile.route_extent,
        traffic_density=profile.traffic_density,
        speed_profile=profile.speed_profile,
        num_vehicles=profile.num_vehicles,
        num_vehicles_near_ego=profile.num_vehicles_near_ego,
        route_dist_range=profile.route_dist_range,
        traffic_role_profile=profile.traffic_role_profile,
        guaranteed_candidate_role=profile.guaranteed_candidate_role,
        ego_route_graph=profile.ego_route_graph,
        signals_enabled=signals_enabled,
        scene_seed=planned.scene_seed,
        route_seed=planned.route_seed,
        traffic_seed=planned.traffic_seed,
        scenario_seed=planned.scenario_seed,
    )
    return build_random_navigation_options(request)


def build_suite_shard(
    suite: SuiteSpec,
    planned: list[PlannedScene],
    db_path: Path,
    manifest_path: Path | None = None,
) -> SceneManifest:
    """Populate `db_path` with `planned` scenes and write the matching manifest."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    mpath = manifest_path or default_manifest_path(db_path)
    cfg = _builder_env_config(
        suite.env, db_path=db_path, read_only=False, require_hit=False
    )
    generator_version = cfg.scene_library_generator_version
    splits: dict[SplitName, list[ManifestEntry]] = {}

    env = CarlaBEV(cfg)
    try:
        for item in planned:
            options = build_navigation_options(
                item, signals_enabled=suite.env.signals_enabled
            )
            _, info = env.reset(options=options)
            if suite.env.signals_enabled and not env.scene_spec.signals:
                raise RuntimeError(
                    f"No traffic lights generated for {item.split}/{item.profile.id}#{item.episode_index}"
                )
            cache = info.get("scene_cache", {})
            descriptor = info.get("scene_descriptor", {})
            scene_key = str(cache.get("scene_key") or descriptor.get("scene_key") or "")
            if not scene_key:
                raise RuntimeError(
                    f"Simulator returned no scene_key for {item.split}/{item.profile.id}#{item.episode_index}"
                )
            bucket = splits.setdefault(item.split, [])
            bucket.append(
                ManifestEntry(
                    index=item.episode_index,
                    scene_key=scene_key,
                    profile=item.profile.id,
                    family=item.profile.family,
                    variant=item.profile.variant,
                    scene_seed=item.scene_seed,
                    route_seed=item.route_seed,
                    traffic_seed=item.traffic_seed,
                    scenario_seed=item.scenario_seed,
                    options=options,
                    route_profile=descriptor.get("route_profile"),
                    main_actor_role=descriptor.get("main_actor_role"),
                    spawned_num_vehicles=descriptor.get("spawned_num_vehicles"),
                )
            )
    finally:
        env.close()

    manifest = SceneManifest(
        suite_id=suite.suite_id,
        version=suite.version,
        carlabev_version=version("carlabev"),
        generator_version=generator_version,
        library_sha256=_file_sha256(db_path),
        frozen=False,
        env=suite.env,
        counts=manifest_counts(splits),
        splits=splits,
    )
    save_manifest(manifest, mpath)
    return manifest


def verify_strict_replay(
    db_path: Path,
    manifest: SceneManifest,
    *,
    sample_size: int = 5,
) -> dict[str, int]:
    """Reset sampled scenes in strict read-only + require-hit mode and verify 100% hits."""
    cfg = _builder_env_config(
        manifest.env.model_copy(
            update={"generator_version": manifest.generator_version}
        ),
        db_path=db_path,
        read_only=True,
        require_hit=True,
    )
    checked: dict[str, int] = {}
    env = CarlaBEV(cfg)
    try:
        for split, entries in manifest.splits.items():
            subset = entries
            if 0 < sample_size < len(entries):
                subset = [entries[i] for i in balanced_positions(entries, sample_size)]
            for entry in subset:
                _, info = env.reset(options=dict(entry.options))
                cache = info.get("scene_cache", {})
                if manifest.env.signals_enabled and not env.scene_spec.signals:
                    raise RuntimeError(
                        f"Missing traffic lights on replay for {split}#{entry.index}"
                    )
                if not cache.get("hit", False):
                    raise RuntimeError(
                        f"Strict replay missed cache for {split}#{entry.index} ({entry.scene_key})"
                    )
                if str(cache.get("scene_key", "")) != entry.scene_key:
                    raise RuntimeError(
                        f"Strict replay key mismatch for {split}#{entry.index}: "
                        f"expected {entry.scene_key}, got {cache.get('scene_key')}"
                    )
            checked[split] = len(subset)
    finally:
        env.close()
    return checked


def verify_strict_miss_rejected(db_path: Path, manifest: SceneManifest) -> bool:
    """Confirm strict read-only + require-hit mode rejects uncached scenes loudly."""
    cfg = _builder_env_config(
        manifest.env.model_copy(
            update={"generator_version": manifest.generator_version}
        ),
        db_path=db_path,
        read_only=True,
        require_hit=True,
    )
    env = CarlaBEV(cfg)
    try:
        try:
            env.reset(
                seed=2_147_483_640,
                options={
                    "scene": "rdm",
                    "difficulty_preset_id": "hard",
                    "scene_seed": 2_147_483_640,
                    "route_seed": 2_147_483_639,
                    "traffic_seed": 2_147_483_638,
                    "scenario_seed": 2_147_483_637,
                },
            )
        except SceneLibraryMissError:
            return True
        raise RuntimeError(
            "Strict require-hit mode did not raise SceneLibraryMissError on an uncached scene"
        )
    finally:
        env.close()
