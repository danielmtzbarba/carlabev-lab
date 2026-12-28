"""SQLite scene-library merge, verification, content overlap, and freeze utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import stat
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from carlabev_lab.config.scenes import (
    ALL_SPLITS,
    ManifestEntry,
    SceneManifest,
    SplitName,
    default_manifest_path,
    load_manifest,
    manifest_counts,
    save_manifest,
)

REQUIRED_TABLES = ("scenes", "npcs")
CANONICAL_SCENE_FIELDS = (
    "generator_version",
    "actors_json",
    "resolved_options_json",
    "scene_descriptor_json",
    "scenario_context_json",
)


class ShardConflictError(ValueError):
    """Two shards contain the same `scene_key` with differing scene or NPC payloads."""


@dataclass(frozen=True)
class MergeSummary:
    output_path: Path
    input_paths: list[Path]
    scenes_scanned: int
    scenes_inserted: int
    scenes_skipped: int
    total_scenes: int
    total_npcs: int


@dataclass(frozen=True)
class VerifyReport:
    db_path: Path
    manifest_path: Path
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    split_counts: dict[str, int] = field(default_factory=dict)
    coverage: dict[str, dict[str, Any]] = field(default_factory=dict)
    route_overlaps: dict[str, list[str]] = field(default_factory=dict)
    start_goal_overlaps: dict[str, list[str]] = field(default_factory=dict)


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise FileNotFoundError(f"Scene library not found: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _columns(
    conn: sqlite3.Connection, table: str, *, skip: set[str] = frozenset()
) -> list[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return [str(row[1]) for row in rows if str(row[1]) not in skip]


def _copy_schema(source: sqlite3.Connection, target: sqlite3.Connection) -> None:
    statements = source.execute(
        """
        SELECT sql FROM sqlite_master
        WHERE type IN ('table', 'index')
          AND name NOT LIKE 'sqlite_%'
          AND sql IS NOT NULL
        ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END, name
        """
    ).fetchall()
    for (sql,) in statements:
        target.execute(
            sql.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ", 1).replace(
                "CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ", 1
            )
        )


def _canonical_npcs(conn: sqlite3.Connection, scene_key: str) -> list[tuple[Any, ...]]:
    rows = conn.execute(
        """
        SELECT ordinal, npc_id, kind, spec_json
        FROM npcs
        WHERE scene_key = ?
        ORDER BY ordinal
        """,
        (scene_key,),
    ).fetchall()
    return [tuple(row) for row in rows]


def _canonical_scene(row: sqlite3.Row) -> tuple[Any, ...]:
    keys = set(row.keys())
    return tuple(row[col] if col in keys else None for col in CANONICAL_SCENE_FIELDS)


def merge_shards(output_db: Path, input_dbs: list[Path]) -> MergeSummary:
    """Merge SQLite shard databases (`scenes` and `npcs`) with conflict detection."""
    output_path = output_db.resolve()
    shards = sorted(
        {path.resolve() for path in input_dbs if path.resolve() != output_path}
    )
    if not shards:
        raise ValueError("No input shard databases provided")
    for shard in shards:
        if not shard.is_file():
            raise FileNotFoundError(f"Shard database not found: {shard}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scenes_scanned = 0
    scenes_inserted = 0
    scenes_skipped = 0

    with sqlite3.connect(output_path) as out_conn:
        out_conn.row_factory = sqlite3.Row
        if not set(REQUIRED_TABLES).issubset(_tables(out_conn)):
            with _connect_ro(shards[0]) as first_conn:
                missing = [t for t in REQUIRED_TABLES if t not in _tables(first_conn)]
                if missing:
                    raise ValueError(f"Shard {shards[0]} lacks tables {missing}")
                _copy_schema(first_conn, out_conn)
            out_conn.commit()

        out_scene_cols = _columns(out_conn, "scenes", skip={"scene_id"})
        out_npc_cols = _columns(out_conn, "npcs")

        for shard in shards:
            with _connect_ro(shard) as src_conn:
                missing = [t for t in REQUIRED_TABLES if t not in _tables(src_conn)]
                if missing:
                    raise ValueError(f"Shard {shard} lacks tables {missing}")
                src_scene_cols = _columns(src_conn, "scenes", skip={"scene_id"})
                src_npc_cols = _columns(src_conn, "npcs")
                scene_cols = [c for c in out_scene_cols if c in src_scene_cols]
                npc_cols = [c for c in out_npc_cols if c in src_npc_cols]
                scene_select = ", ".join(scene_cols)
                scene_placeholders = ", ".join("?" for _ in scene_cols)
                npc_select = ", ".join(npc_cols)
                npc_placeholders = ", ".join("?" for _ in npc_cols)

                rows = src_conn.execute(f"SELECT {scene_select} FROM scenes").fetchall()
                for row in rows:
                    scenes_scanned += 1
                    key = str(row["scene_key"])
                    existing = out_conn.execute(
                        f"SELECT {', '.join(CANONICAL_SCENE_FIELDS)} FROM scenes WHERE scene_key = ?",
                        (key,),
                    ).fetchone()
                    src_npcs = _canonical_npcs(src_conn, key)
                    if existing is not None:
                        out_npcs = _canonical_npcs(out_conn, key)
                        if (
                            _canonical_scene(existing) != _canonical_scene(row)
                            or out_npcs != src_npcs
                        ):
                            raise ShardConflictError(
                                f"Conflicting scene content for scene_key={key} in {shard}"
                            )
                        scenes_skipped += 1
                        continue

                    out_conn.execute(
                        f"INSERT INTO scenes ({scene_select}) VALUES ({scene_placeholders})",
                        tuple(row[c] for c in scene_cols),
                    )
                    npc_rows = src_conn.execute(
                        f"SELECT {npc_select} FROM npcs WHERE scene_key = ? ORDER BY ordinal",
                        (key,),
                    ).fetchall()
                    if npc_rows:
                        out_conn.executemany(
                            f"INSERT INTO npcs ({npc_select}) VALUES ({npc_placeholders})",
                            [tuple(nr[c] for c in npc_cols) for nr in npc_rows],
                        )
                    scenes_inserted += 1
            out_conn.commit()

        total_scenes = int(
            out_conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0]
        )
        total_npcs = int(out_conn.execute("SELECT COUNT(*) FROM npcs").fetchone()[0])

    return MergeSummary(
        output_path=output_path,
        input_paths=shards,
        scenes_scanned=scenes_scanned,
        scenes_inserted=scenes_inserted,
        scenes_skipped=scenes_skipped,
        total_scenes=total_scenes,
        total_npcs=total_npcs,
    )


def merge_manifests(
    manifests: list[SceneManifest], *, library_path: Path | None = None
) -> SceneManifest:
    """Merge shard manifests for one suite into a canonical sorted manifest."""
    if not manifests:
        raise ValueError("No manifests provided to merge")
    first = manifests[0]
    for other in manifests[1:]:
        if (
            other.suite_id != first.suite_id
            or other.version != first.version
            or other.generator_version != first.generator_version
            or other.env != first.env
        ):
            raise ValueError(
                f"Cannot merge incompatible manifests: {other.suite_id}/v{other.version} "
                f"vs {first.suite_id}/v{first.version}"
            )

    merged_splits: dict[SplitName, list[ManifestEntry]] = {}
    for split in ALL_SPLITS:
        by_key: dict[str, ManifestEntry] = {}
        for m in manifests:
            for entry in m.splits.get(split, []):
                prev = by_key.get(entry.scene_key)
                if prev is not None and prev.options != entry.options:
                    raise ShardConflictError(
                        f"Conflicting manifest options for {entry.scene_key} in split {split}"
                    )
                by_key[entry.scene_key] = entry
        if by_key:
            ordered = sorted(
                by_key.values(), key=lambda e: (e.profile, e.index, e.scene_key)
            )
            merged_splits[split] = [
                entry.model_copy(update={"index": idx})
                for idx, entry in enumerate(ordered)
            ]

    sha = file_sha256(library_path) if library_path and library_path.is_file() else None
    return SceneManifest(
        suite_id=first.suite_id,
        version=first.version,
        carlabev_version=first.carlabev_version,
        generator_version=first.generator_version,
        library_sha256=sha,
        frozen=False,
        env=first.env,
        counts=manifest_counts(merged_splits),
        splits=merged_splits,
    )


def route_signature_from_actors(actors: dict[str, Any]) -> str | None:
    agent = actors.get("agent")
    if not isinstance(agent, dict):
        return None
    rx, ry = agent.get("route_x"), agent.get("route_y")
    if (
        not isinstance(rx, list)
        or not isinstance(ry, list)
        or not rx
        or len(rx) != len(ry)
    ):
        return None
    points = [
        [round(float(x), 2), round(float(y), 2)] for x, y in zip(rx, ry, strict=True)
    ]
    encoded = json.dumps(points, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def ego_route_problem(actors: dict[str, Any]) -> str | None:
    """Why a stored ego route cannot be driven and measured; None when it can."""
    agent = actors.get("agent")
    if not isinstance(agent, dict):
        return "no ego agent"
    rx, ry = agent.get("route_x"), agent.get("route_y")
    if not isinstance(rx, list) or not isinstance(ry, list) or len(rx) != len(ry):
        return "malformed ego route"
    if len(rx) < 2:
        return f"ego route has {len(rx)} point(s)"
    length = sum(
        math.dist((rx[i], ry[i]), (rx[i + 1], ry[i + 1])) for i in range(len(rx) - 1)
    )
    if length <= 0.0:
        return "zero-length ego route"
    return None


def start_goal_from_actors(actors: dict[str, Any]) -> str | None:
    agent = actors.get("agent")
    if not isinstance(agent, dict):
        return None
    rx, ry = agent.get("route_x"), agent.get("route_y")
    if (
        not isinstance(rx, list)
        or not isinstance(ry, list)
        or len(rx) < 2
        or len(rx) != len(ry)
    ):
        return None
    return (
        f"({round(float(rx[0]), 1)},{round(float(ry[0]), 1)})->"
        f"({round(float(rx[-1]), 1)},{round(float(ry[-1]), 1)})"
    )


def verify_library(
    db_path: Path,
    manifest_path: Path | None = None,
    *,
    content_check: bool = False,
    check_hash: bool = True,
) -> VerifyReport:
    """Verify schema, manifest integrity, split disjointness, and optional route overlap."""
    mpath = manifest_path or default_manifest_path(db_path)
    errors: list[str] = []
    warnings: list[str] = []
    split_counts: dict[str, int] = {}
    coverage: dict[str, dict[str, Any]] = {}
    route_overlaps: dict[str, list[str]] = {}
    start_goal_overlaps: dict[str, list[str]] = {}

    if not db_path.is_file():
        return VerifyReport(
            db_path, mpath, False, errors=[f"Database not found: {db_path}"]
        )
    if not mpath.is_file():
        return VerifyReport(
            db_path, mpath, False, errors=[f"Manifest not found: {mpath}"]
        )

    manifest = load_manifest(mpath)
    if check_hash and manifest.library_sha256 is not None:
        actual = file_sha256(db_path)
        if actual != manifest.library_sha256:
            errors.append(
                f"SHA-256 mismatch: manifest={manifest.library_sha256[:12]}.. actual={actual[:12]}.."
            )

    seen_in_split: dict[str, str] = {}
    route_sigs_by_split: dict[str, set[str]] = {}
    start_goals_by_split: dict[str, set[str]] = {}

    with _connect_ro(db_path) as conn:
        missing_tables = [t for t in REQUIRED_TABLES if t not in _tables(conn)]
        if missing_tables:
            errors.append(f"Missing required tables: {missing_tables}")
            return VerifyReport(db_path, mpath, False, errors=errors)

        for split, entries in manifest.splits.items():
            split_counts[split] = len(entries)
            local_seen: set[str] = set()
            route_profiles: Counter[str] = Counter()
            actor_roles: Counter[str] = Counter()
            vehicles: list[int] = []
            route_sigs_by_split[split] = set()
            start_goals_by_split[split] = set()

            for entry in entries:
                key = entry.scene_key
                if key in local_seen:
                    errors.append(f"Duplicate scene_key {key} within split {split!r}")
                local_seen.add(key)

                prev_split = seen_in_split.get(key)
                if prev_split is not None and prev_split != split:
                    errors.append(
                        f"Cross-split duplicate scene_key {key} in {prev_split!r} and {split!r}"
                    )
                else:
                    seen_in_split[key] = split

                row = conn.execute(
                    """
                    SELECT generator_version, actors_json, route_profile,
                           main_actor_role, spawned_num_vehicles
                    FROM scenes WHERE scene_key = ?
                    """,
                    (key,),
                ).fetchone()
                if row is None:
                    errors.append(
                        f"Missing scene_key {key} (split {split!r}) in database"
                    )
                    continue

                if row["generator_version"] != manifest.generator_version:
                    errors.append(
                        f"Generator mismatch for {key}: db={row['generator_version']!r} "
                        f"manifest={manifest.generator_version!r}"
                    )

                actors = json.loads(row["actors_json"])
                if manifest.env.signals_enabled and not actors.get("signals"):
                    errors.append(f"Missing traffic lights for {key} (split {split!r})")
                problem = ego_route_problem(actors)
                if problem:
                    errors.append(f"Invalid scene {key} (split {split!r}): {problem}")
                expected_npcs = actors.get("npc_uids")
                if isinstance(expected_npcs, list):
                    actual_npcs = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM npcs WHERE scene_key = ?", (key,)
                        ).fetchone()[0]
                    )
                    if actual_npcs != len(expected_npcs):
                        errors.append(
                            f"NPC row mismatch for {key}: expected {len(expected_npcs)}, found {actual_npcs}"
                        )

                if row["route_profile"]:
                    route_profiles[str(row["route_profile"])] += 1
                if row["main_actor_role"]:
                    actor_roles[str(row["main_actor_role"])] += 1
                if row["spawned_num_vehicles"] is not None:
                    vehicles.append(int(row["spawned_num_vehicles"]))

                if content_check:
                    rsig = route_signature_from_actors(actors)
                    if rsig:
                        route_sigs_by_split[split].add(rsig)
                    sg = start_goal_from_actors(actors)
                    if sg:
                        start_goals_by_split[split].add(sg)

            coverage[split] = {
                "episodes": len(entries),
                "route_profiles": dict(sorted(route_profiles.items())),
                "main_actor_roles": dict(sorted(actor_roles.items())),
                "mean_vehicles": (sum(vehicles) / len(vehicles)) if vehicles else 0.0,
            }

    if content_check:
        splits = list(manifest.splits)
        for i, left in enumerate(splits):
            for right in splits[i + 1 :]:
                pair = f"{left}∩{right}"
                shared_routes = sorted(
                    route_sigs_by_split[left] & route_sigs_by_split[right]
                )
                if shared_routes:
                    route_overlaps[pair] = shared_routes
                    warnings.append(
                        f"Content overlap ({pair}): {len(shared_routes)} shared route signature(s)"
                    )
                shared_sg = sorted(
                    start_goals_by_split[left] & start_goals_by_split[right]
                )
                if shared_sg:
                    start_goal_overlaps[pair] = shared_sg
                    warnings.append(
                        f"Content overlap ({pair}): {len(shared_sg)} shared start->goal pair(s)"
                    )

    return VerifyReport(
        db_path=db_path,
        manifest_path=mpath,
        ok=not errors,
        errors=errors,
        warnings=warnings,
        split_counts=split_counts,
        coverage=coverage,
        route_overlaps=route_overlaps,
        start_goal_overlaps=start_goal_overlaps,
    )


def freeze_library(db_path: Path, manifest_path: Path | None = None) -> SceneManifest:
    """Verify, stamp final SHA-256, and mark library and manifest read-only (`a-w`)."""
    mpath = manifest_path or default_manifest_path(db_path)
    report = verify_library(db_path, mpath, check_hash=False)
    if not report.ok:
        raise ValueError(
            "Cannot freeze invalid scene library:\n" + "\n".join(report.errors)
        )

    manifest = load_manifest(mpath)
    frozen = manifest.model_copy(
        update={
            "library_sha256": file_sha256(db_path),
            "frozen": True,
            "counts": manifest_counts(manifest.splits),
        }
    )
    if mpath.exists() and not os.access(mpath, os.W_OK):
        mpath.chmod(mpath.stat().st_mode | stat.S_IWUSR)
    save_manifest(frozen, mpath)

    for path in (db_path, mpath):
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return frozen
