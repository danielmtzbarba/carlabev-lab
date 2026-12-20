"""CLI commands for building, merging, verifying, and freezing scene libraries."""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from carlabev_lab.config.scenes import (
    ALL_SPLITS,
    SuiteSpec,
    default_manifest_path,
    load_manifest,
    load_suite,
    load_suites,
    plan_suite,
    save_manifest,
)
from carlabev_lab.data.scenes import (
    freeze_library,
    merge_manifests,
    merge_shards,
    verify_library,
)
from carlabev_lab.envs.scene_builder import build_suite_shard, verify_strict_replay

DEFAULT_SUITES = Path("configs/suites")


def _resolve_suite(suite_arg: str, suites_dir: Path) -> SuiteSpec:
    candidate = Path(suite_arg)
    if candidate.is_file():
        return load_suite(candidate)
    suites = load_suites(suites_dir)
    if suite_arg not in suites:
        available = ", ".join(sorted(suites)) or "(none)"
        raise SystemExit(f"Unknown suite {suite_arg!r}. Available: {available}")
    return suites[suite_arg]


def _run_worker_shard(args: tuple[dict, list[dict], str, str]) -> str:
    suite_dict, planned_dicts, db_str, manifest_str = args
    from carlabev_lab.config.scenes import PlannedScene, SuiteSpec

    suite = SuiteSpec.model_validate(suite_dict)
    planned = [PlannedScene.model_validate(item) for item in planned_dicts]
    build_suite_shard(suite, planned, Path(db_str), Path(manifest_str))
    return manifest_str


def build(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl scene build")
    parser.add_argument("--suite", required=True, help="Suite id or YAML path")
    parser.add_argument("--suites", type=Path, default=DEFAULT_SUITES)
    parser.add_argument(
        "--splits", nargs="+", choices=ALL_SPLITS, default=None, help="Splits to build"
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=None,
        help="Optional subset of suite profile ids to build",
    )
    parser.add_argument(
        "--episodes-per-profile",
        type=int,
        default=None,
        help="Override episode count per profile for every selected split",
    )
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="Build only this shard index (0-based) without merging",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output .db path")
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    suite = _resolve_suite(args.suite, args.suites)
    mpath = args.manifest or default_manifest_path(args.out)

    if args.shards == 1 or args.shard_index is not None:
        shard_idx = 0 if args.shard_index is None else args.shard_index
        planned = plan_suite(
            suite,
            splits=args.splits,
            profiles=args.profiles,
            episodes_per_profile=args.episodes_per_profile,
            shard_index=shard_idx,
            num_shards=args.shards,
        )
        manifest = build_suite_shard(suite, planned, args.out, mpath)
    else:
        with tempfile.TemporaryDirectory(prefix="carlabev_shards_") as tmp:
            tmp_dir = Path(tmp)
            jobs = []
            shard_dbs: list[Path] = []
            shard_manifests: list[Path] = []
            suite_dump = suite.model_dump(mode="json")
            for idx in range(args.shards):
                planned = plan_suite(
                    suite,
                    splits=args.splits,
                    profiles=args.profiles,
                    episodes_per_profile=args.episodes_per_profile,
                    shard_index=idx,
                    num_shards=args.shards,
                )
                if not planned:
                    continue
                shard_db = tmp_dir / f"shard_{idx}.db"
                shard_m = default_manifest_path(shard_db)
                shard_dbs.append(shard_db)
                shard_manifests.append(shard_m)
                jobs.append(
                    (
                        suite_dump,
                        [p.model_dump(mode="json") for p in planned],
                        str(shard_db),
                        str(shard_m),
                    )
                )
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx) as pool:
                list(pool.map(_run_worker_shard, jobs))
            merge_shards(args.out, shard_dbs)
            merged = merge_manifests(
                [load_manifest(p) for p in shard_manifests], library_path=args.out
            )
            save_manifest(merged, mpath)
            manifest = merged

    totals = {s: len(entries) for s, entries in manifest.splits.items()}
    print(
        f"Built {args.out} ({mpath}): splits={totals} sha256={manifest.library_sha256}"
    )


def merge(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl scene merge")
    parser.add_argument("--out", type=Path, required=True, help="Merged .db path")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input shard .db paths or glob patterns",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    expanded: list[Path] = []
    for pattern in args.inputs:
        matches = sorted(glob.glob(pattern))
        expanded.extend(Path(m) for m in (matches or [pattern]))

    summary = merge_shards(args.out, expanded)
    sidecar_manifests = [
        default_manifest_path(p)
        for p in summary.input_paths
        if default_manifest_path(p).is_file()
    ]
    if sidecar_manifests:
        mpath = args.manifest or default_manifest_path(args.out)
        merged = merge_manifests(
            [load_manifest(p) for p in sidecar_manifests], library_path=args.out
        )
        save_manifest(merged, mpath)
    print(
        f"Merged {len(summary.input_paths)} shard(s) -> {summary.output_path}: "
        f"inserted={summary.scenes_inserted}, skipped={summary.scenes_skipped}, "
        f"total_scenes={summary.total_scenes}, total_npcs={summary.total_npcs}"
    )


def verify(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl scene verify")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--content-check", action="store_true")
    parser.add_argument(
        "--replay-sample",
        type=int,
        default=0,
        help="If > 0, reset this many scenes per split in strict read-only require-hit mode",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = verify_library(
        args.library, args.manifest, content_check=args.content_check
    )
    replay_checked: dict[str, int] = {}
    if report.ok and args.replay_sample > 0:
        manifest = load_manifest(report.manifest_path)
        replay_checked = verify_strict_replay(
            args.library, manifest, sample_size=args.replay_sample
        )

    payload = {
        "ok": report.ok,
        "library": str(report.db_path),
        "manifest": str(report.manifest_path),
        "split_counts": report.split_counts,
        "coverage": report.coverage,
        "route_overlaps": report.route_overlaps,
        "start_goal_overlaps": report.start_goal_overlaps,
        "replay_checked": replay_checked,
        "warnings": report.warnings,
        "errors": report.errors,
    }
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        status = "OK" if report.ok else "FAILED"
        print(f"Verify {args.library}: {status} splits={report.split_counts}")
        for warning in report.warnings:
            print(f"  warning: {warning}")
        for error in report.errors:
            print(f"  error: {error}")
    if not report.ok:
        raise SystemExit(1)


def freeze(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl scene freeze")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest = freeze_library(args.library, args.manifest)
    print(
        f"Frozen {args.library} (sha256={manifest.library_sha256}, "
        f"splits={ {s: len(e) for s, e in manifest.splits.items()} })"
    )
