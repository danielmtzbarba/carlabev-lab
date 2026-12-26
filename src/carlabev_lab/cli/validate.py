"""End-to-end validation suite for simulator, cache, vector envs, resume, eval, and PPO."""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing, redirect_stdout
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from rich import box
from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from carlabev_lab.algorithms import ALGORITHMS, ppo  # noqa: F401
from carlabev_lab.cli import scene as scene_cli
from carlabev_lab.cli.config_commands import DEFAULT_STUDIES
from carlabev_lab.cli.session import default_eval_count, evaluate_to_file, pick_device
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.scenes import (
    SceneManifest,
    default_manifest_path,
    load_manifest,
)
from carlabev_lab.config.spec import (
    AlgorithmSpec,
    EvalSpec,
    ProtocolRef,
    RunSpec,
    SceneLibrarySpec,
)
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.data.scenes import freeze_library, verify_library
from carlabev_lab.envs.factory import build_vector_env
from carlabev_lab.envs.protocols import build_protocol
from carlabev_lab.envs.scene_builder import (
    verify_strict_miss_rejected,
    verify_strict_replay,
)
from carlabev_lab.evaluation.storage import read_episodes
from carlabev_lab.metrics.aggregate import RATES, summarise, summarize_eval_records
from carlabev_lab.policies.actor import load_policy
from carlabev_lab.tracking.provenance import collect_provenance, write_provenance
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.seeding import seed_everything, validate_seed
from carlabev_lab.tracking.sinks import JsonLines, JsonLinesTable, TensorBoard
from carlabev_lab.training.callbacks import Checkpoint, Evaluation, Logging
from carlabev_lab.training.runner import train

ALL_CHECKS = ("env", "cache", "vector", "resume", "eval", "algo")
CHECK_TITLES = {
    "env": "Simulator benchmark & replay determinism",
    "cache": "Scene library build, shard merge, freeze & strict cache",
    "vector": "Sync vs. async (spawn) equivalence & throughput",
    "resume": "Deterministic kill-and-resume & log truncation",
    "eval": "Fixed-list invariance, Parquet export & rliable",
    "algo": "PPO synthetic math & driving PoC (clip vs. normalize)",
}
DEFAULT_SUITE = Path("configs/suites/navigation_v1.yaml")
Status = Literal["PASS", "WARN", "FAIL"]


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def _status_badge(status: Status) -> str:
    styles = {
        "PASS": "[bold green]PASS[/bold green]",
        "WARN": "[bold yellow]WARN[/bold yellow]",
        "FAIL": "[bold red]FAIL[/bold red]",
    }
    return styles[status]


def _styled_summary(text: str) -> str:
    """Colorize dot-separated summary segments without mutating plain JSON summaries."""
    segments = text.split(" · ")
    styled: list[str] = []
    bad_tokens = ("FAIL", "DIFF", "ALLOWED", "<100%", "Error:")
    good_tokens = (
        "100% hits",
        "bit-identical",
        "rejected",
        "0 route overlaps",
        "exact",
        "OK",
        "PASS",
        "weight diff 0.0e+00",
    )
    metric_tokens = ("sps", "scenes", "steps", "math (", "drive (")
    for seg in segments:
        safe = escape(seg)
        if any(tok in seg for tok in bad_tokens):
            styled.append(f"[bold red]{safe}[/bold red]")
        elif any(tok in seg for tok in good_tokens):
            styled.append(f"[green]{safe}[/green]")
        elif any(tok in seg for tok in metric_tokens):
            styled.append(f"[cyan]{safe}[/cyan]")
        else:
            styled.append(safe)
    return " [dim]·[/dim] ".join(styled)


def _render_vector_table(console: Console, details: dict[str, Any]) -> None:
    table = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan")
    table.add_column("Mode")
    table.add_column("Envs", justify="right")
    table.add_column("Steps/s", justify="right")
    table.add_column("Resets", justify="right")
    table.add_column("Cache Hits", justify="right")
    table.add_column("Terminations")
    for row in details.get("benchmarks", []):
        terms = ", ".join(f"{k}:{v}" for k, v in sorted(row["terminations"].items()))
        table.add_row(
            row["vector"],
            str(row["num_envs"]),
            f"{row['steps_per_second']:,.1f}",
            str(row["resets"]),
            f"{row['cache_hit_rate'] * 100:.0f}%",
            terms or "-",
        )
    uncached = details.get("uncached")
    if uncached:
        table.add_row(
            "[dim]uncached[/dim]",
            str(uncached["num_envs"]),
            f"[dim]{uncached['steps_per_second']:,.1f}[/dim]",
            "-",
            "[dim]0%[/dim]",
            "[dim]reference[/dim]",
        )
    console.print(table)


def _render_algo_table(console: Console, details: dict[str, Any]) -> None:
    math_res = details.get("math", {})
    if math_res:
        parts = [
            f"[bold]{m}[/bold]: ret={d['final_return']:.2f} "
            f"succ={d['success_rate'] * 100:.0f}% ev={d['explained_variance']}"
            for m, d in math_res.items()
        ]
        console.print("  [dim]algo-math:[/dim] " + "  |  ".join(parts))

    drive = details.get("drive", {})
    if not drive:
        return
    table = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan")
    table.add_column("Reward")
    table.add_column("Success (0 -> end)", justify="right")
    table.add_column("Route Comp", justify="right")
    table.add_column("Driving Score", justify="right")
    table.add_column("Tail EV", justify="right")
    table.add_column("Epochs", justify="right")
    table.add_column("Entropy", justify="right")
    table.add_column("Steps/s", justify="right")
    table.add_column("Time", justify="right")
    for mode, d in drive.items():
        s0 = d.get("step0_eval", {})
        sf = d.get("final_eval", {})
        ev = d.get("tail_explained_variance")
        ent = d.get("final_entropy")
        table.add_row(
            f"[bold]{mode}[/bold]",
            f"{s0.get('eval/success', 0) * 100:4.1f}% -> {sf.get('eval/success', 0) * 100:4.1f}%",
            f"{s0.get('eval/route_completion', 0) * 100:4.1f}% -> {sf.get('eval/route_completion', 0) * 100:4.1f}%",
            f"{sf.get('eval/driving_score', 0):.3f}",
            f"{ev:+.3f}" if ev is not None else "-",
            f"{d.get('mean_epochs_run', 0):.2f}",
            f"{ent:.3f}" if ent is not None else "-",
            f"{d.get('mean_sps', 0):,.1f}",
            _fmt_duration(d.get("elapsed_s", 0.0)),
        )
    console.print(table)
    for w in details.get("warnings", []):
        console.print(f"  [yellow]warning:[/yellow] {w}")


@dataclass
class CheckResult:
    name: str
    status: Status
    elapsed_s: float
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


class _CorridorImageEnv(gym.Env):
    """Tiny CHW image env with unique optimal return (+0.85) and time-limit truncation."""

    def __init__(self, *, max_steps: int = 10):
        super().__init__()
        self.max_steps = max_steps
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(4, 48, 48), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(2)
        self.pos = 0
        self.steps = 0
        self.ep_return = 0.0

    def _obs(self) -> np.ndarray:
        obs = np.zeros((4, 48, 48), dtype=np.float32)
        col = int((self.pos + 2) * 8)
        obs[0, 16:32, col : col + 8] = 1.0
        obs[1, 16:32, 40:48] = 1.0
        obs[2, :, :] = self.steps / float(self.max_steps)
        obs[3, :, :] = (self.pos + 2) / 5.0
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = 0
        self.steps = 0
        self.ep_return = 0.0
        return self._obs(), {}

    def step(self, action: int):
        self.steps += 1
        if int(action) == 1:
            self.pos = min(3, self.pos + 1)
            reward = -0.05
        else:
            self.pos = max(-2, self.pos - 1)
            reward = -0.20
        terminated = self.pos == 3
        if terminated:
            reward += 1.0
        truncated = (not terminated) and (self.steps >= self.max_steps)
        self.ep_return += reward
        info: dict[str, Any] = {}
        if terminated or truncated:
            info["episode_info"] = {
                "return": float(self.ep_return),
                "length": int(self.steps),
                "termination": "success" if terminated else "max_actions",
                "final_progress": float((self.pos + 2) / 5.0),
            }
        return self._obs(), float(reward), terminated, truncated, info


class _DummyProtocol:
    def __init__(self, num_envs: int):
        self.counts = [0] * num_envs

    def reset_args(self, mask: np.ndarray):
        mask = np.asarray(mask, dtype=bool)
        seeds = []
        for slot, resetting in enumerate(mask):
            seeds.append(self.counts[slot] * 100 + slot)
            self.counts[slot] += int(resetting)
        return seeds, {"reset_mask": mask.copy()}

    def update(self, mean_return: float) -> None:
        pass

    def state_dict(self) -> dict:
        return {"counts": list(self.counts)}

    def load_state_dict(self, state: dict) -> None:
        self.counts = list(state["counts"])


def _library_run_spec(
    base: RunSpec,
    *,
    db_path: Path,
    manifest_path: Path,
    manifest: SceneManifest,
    experiment: str,
    profiles: list[str] | None = None,
    vector: Literal["sync", "async"] = "async",
    train_vary: bool = False,
    max_episode_duration_s: float | None = None,
    algorithm_params: dict[str, Any] | None = None,
) -> RunSpec:
    env_updates: dict[str, Any] = {
        "map_name": manifest.env.map_name,
        "size": manifest.env.size,
        "fps": manifest.env.fps,
        "traffic_enabled": manifest.env.traffic_enabled,
        "vector": vector,
        "scene_library": SceneLibrarySpec(
            enabled=True,
            path=str(db_path),
            read_only=True,
            require_hit=True,
            generator_version=manifest.generator_version,
        ),
    }
    if manifest.env.physics_dt is not None:
        env_updates["physics_dt"] = manifest.env.physics_dt
    if max_episode_duration_s is not None:
        env_updates["max_episode_duration_s"] = max_episode_duration_s

    train_params: dict[str, Any] = {
        "manifest": str(manifest_path),
        "split": "train",
        "order": "shuffled",
        "vary": train_vary,
    }
    eval_params: dict[str, Any] = {
        "manifest": str(manifest_path),
        "split": "eval",
        "order": "sequential",
    }
    if profiles is not None:
        train_params["profiles"] = list(profiles)
        eval_params["profiles"] = list(profiles)

    algo_params = dict(base.algorithm.params)
    if algorithm_params:
        algo_params.update(algorithm_params)

    return RunSpec(
        study_id=base.study_id,
        experiment=experiment,
        env=base.env.model_copy(update=env_updates),
        algorithm=AlgorithmSpec(name=base.algorithm.name, params=algo_params),
        train=ProtocolRef(name="library", params=train_params),
        eval=EvalSpec(
            protocols=[ProtocolRef(name="library", params=eval_params)],
            episodes=base.eval.episodes,
            policy_mode="deterministic",
        ),
        tags=list(base.tags),
    )


class _SpacedProgress(Progress):
    """Render one blank spacer line above live progress bars without splitting logs."""

    def get_renderable(self):
        return Group(Text(""), super().get_renderable())


def _make_progress(console: Console, *, indent: str = "  ") -> Progress:
    return _SpacedProgress(
        TextColumn(indent, table_column=None),
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TextColumn("[dim]{task.fields[stats]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    )


def _check_env(out_dir: Path, profile: str, *, console: Console) -> CheckResult:
    started = time.perf_counter()
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy"}
    bench_dir = out_dir / "env_benchmark"
    bench_cmd = [
        sys.executable,
        "-m",
        "CarlaBEV.cli.main",
        "benchmark",
        "run",
        "--profile",
        profile,
        "--strict",
        "--out",
        str(bench_dir),
    ]
    replay_cmd = [
        sys.executable,
        "-m",
        "CarlaBEV.cli.main",
        "validate",
        "replay",
        "--cache-mode",
        "miss-then-hit",
        "--steps",
        "40",
        "--quiet",
    ]
    with _make_progress(console) as progress:
        task = progress.add_task(
            "env", total=2, stats=f"running {profile} benchmark..."
        )
        bench = subprocess.run(bench_cmd, env=env, capture_output=True, text=True)
        progress.update(
            task, completed=1, stats="running cross-process replay check..."
        )
        replay = subprocess.run(replay_cmd, env=env, capture_output=True, text=True)
        progress.update(task, completed=2, stats="done")

    report_path = bench_dir / "report.json"
    details: dict[str, Any] = {
        "benchmark_exit": bench.returncode,
        "replay_exit": replay.returncode,
        "benchmark_report": str(report_path) if report_path.is_file() else None,
    }
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        details["verdict"] = report.get("verdict")
        details["suite_verdicts"] = {
            name: sec.get("verdict")
            for name, sec in report.get("suites", {}).items()
            if isinstance(sec, dict)
        }
    ok = bench.returncode == 0 and replay.returncode == 0
    if not ok:
        details["benchmark_stderr"] = bench.stderr[-800:]
        details["replay_stderr"] = replay.stderr[-800:]
    summary = (
        f"{profile} benchmark {details.get('verdict', 'PASS')} · replay bit-identical"
        if ok
        else f"benchmark rc={bench.returncode} · replay rc={replay.returncode}"
    )
    return CheckResult(
        name="env",
        status="PASS" if ok else "FAIL",
        elapsed_s=time.perf_counter() - started,
        summary=summary,
        details=details,
    )


def _build_one_shard(
    args: tuple[str, int | None, list[str] | None, int, int, str],
) -> str:
    suite, scenes_per_profile, profiles, shards, idx, shard_db = args
    cli_args = [
        "--suite",
        suite,
        "--shards",
        str(shards),
        "--shard-index",
        str(idx),
        "--out",
        shard_db,
    ]
    if scenes_per_profile is not None:
        cli_args += ["--episodes-per-profile", str(scenes_per_profile)]
    if profiles is not None:
        cli_args += ["--profiles", *profiles]
    with redirect_stdout(io.StringIO()):
        scene_cli.build(cli_args)
    return shard_db


def _stage_to_local_scratch(
    db_path: Path, manifest_path: Path
) -> tuple[Path, Path, bool]:
    """Copy a frozen SQLite library onto node-local scratch ($TMPDIR) when available."""
    tmpdir = os.environ.get("TMPDIR")
    if not tmpdir:
        return db_path, manifest_path, False
    scratch_root = Path(tmpdir)
    if not scratch_root.is_dir() or not os.access(scratch_root, os.W_OK):
        return db_path, manifest_path, False
    try:
        if db_path.resolve().is_relative_to(scratch_root.resolve()):
            return db_path, manifest_path, False
    except ValueError:
        pass
    stage_dir = scratch_root / f"carlabev_val_{os.getpid()}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_db = stage_dir / db_path.name
    staged_manifest = stage_dir / manifest_path.name
    if not staged_db.exists():
        shutil.copy2(db_path, staged_db)
    if not staged_manifest.exists():
        shutil.copy2(manifest_path, staged_manifest)
    return staged_db, staged_manifest, True


def _build_or_reuse_library(
    out_dir: Path,
    *,
    suite: str,
    scenes_per_profile: int | None,
    profiles: list[str] | None,
    shards: int,
    existing_library: Path | None,
    studies_dir: Path,
    console: Console,
) -> tuple[CheckResult, Path, Path]:
    started = time.perf_counter()
    build_units = (
        0
        if existing_library is not None
        else (max(1, shards) + (1 if shards > 1 else 0))
    )
    total_units = build_units + 4  # verify, replay, freeze+miss, strict protocol hits

    with _make_progress(console) as progress:
        task = progress.add_task(
            "cache",
            total=total_units,
            stats="reusing library..."
            if existing_library
            else f"building {shards} shard(s)...",
        )
        done_units = 0
        if existing_library is not None:
            db_path = existing_library.resolve()
            manifest_path = default_manifest_path(db_path)
        else:
            lib_dir = out_dir / "library"
            lib_dir.mkdir(parents=True, exist_ok=True)
            db_path = lib_dir / "validation_nav.db"
            manifest_path = default_manifest_path(db_path)
            if shards <= 1:
                cli_args = [
                    "--suite",
                    suite,
                    "--shards",
                    "1",
                    "--out",
                    str(db_path),
                ]
                if scenes_per_profile is not None:
                    cli_args += ["--episodes-per-profile", str(scenes_per_profile)]
                if profiles is not None:
                    cli_args += ["--profiles", *profiles]
                with redirect_stdout(io.StringIO()):
                    scene_cli.build(cli_args)
                done_units += 1
                progress.update(task, completed=done_units, stats="verifying library...")
            else:
                # Build shards on local $TMPDIR when available for faster SQLite writes.
                scratch_base = os.environ.get("TMPDIR")
                with tempfile.TemporaryDirectory(
                    prefix="carlabev_shards_",
                    dir=scratch_base
                    if scratch_base and Path(scratch_base).is_dir()
                    else str(lib_dir),
                ) as shard_tmp:
                    shard_root = Path(shard_tmp)
                    jobs = [
                        (
                            suite,
                            scenes_per_profile,
                            profiles,
                            shards,
                            idx,
                            str(shard_root / f"shard_{idx}.db"),
                        )
                        for idx in range(shards)
                    ]
                    ctx = multiprocessing.get_context("spawn")
                    shard_dbs: list[Path] = []
                    with ProcessPoolExecutor(
                        max_workers=shards, mp_context=ctx
                    ) as pool:
                        futures = [pool.submit(_build_one_shard, job) for job in jobs]
                        for fut in as_completed(futures):
                            shard_dbs.append(Path(fut.result()))
                            done_units += 1
                            progress.update(
                                task,
                                completed=done_units,
                                stats=f"built {len(shard_dbs)}/{shards} shards",
                            )
                    progress.update(task, stats=f"merging {shards} shards...")
                    with redirect_stdout(io.StringIO()):
                        scene_cli.merge(
                            [
                                "--out",
                                str(db_path),
                                "--inputs",
                                *[str(p) for p in sorted(shard_dbs)],
                            ]
                        )
                done_units += 1
                progress.update(task, completed=done_units, stats="verifying library...")

        report = verify_library(db_path, manifest_path, content_check=True)
        done_units += 1
        progress.update(task, completed=done_units, stats="checking strict replay...")
        if not report.ok:
            return (
                CheckResult(
                    name="cache",
                    status="FAIL",
                    elapsed_s=time.perf_counter() - started,
                    summary="; ".join(report.errors[:3]),
                    details={"errors": report.errors, "warnings": report.warnings},
                ),
                db_path,
                manifest_path,
            )

        manifest = load_manifest(manifest_path)
        replay_sample = min(10, min(len(v) for v in manifest.splits.values()))
        replay_checked = verify_strict_replay(
            db_path, manifest, sample_size=max(1, replay_sample)
        )
        done_units += 1
        progress.update(task, completed=done_units, stats="freezing & checking miss...")
        if existing_library is None or not manifest.frozen:
            manifest = freeze_library(db_path, manifest_path)
        miss_rejected = verify_strict_miss_rejected(db_path, manifest)
        done_units += 1
        progress.update(task, completed=done_units, stats="checking LibraryProtocol hits...")

        # Verify strict read-only hits through LibraryProtocol across all splits.
        base_spec = load_studies(studies_dir)["navigation_difficulty"]["exp_2"]
        strict_spec = _library_run_spec(
            base_spec,
            db_path=db_path,
            manifest_path=manifest_path,
            manifest=manifest,
            experiment="cache_probe",
            max_episode_duration_s=2.0,
        )
        hits_by_split: dict[str, float] = {}
        with closing(build_vector_env(strict_spec.env, num_envs=2, seed=0)) as envs:
            for split in manifest.splits:
                proto = build_protocol(
                    ProtocolRef(
                        name="library",
                        params={
                            "manifest": str(manifest_path),
                            "split": split,
                            "order": "sequential",
                        },
                    ),
                    seed=0,
                    key=f"validate:{split}",
                    num_envs=2,
                )
                seeds, opts = proto.reset_args(np.array([True, True]))
                _, info = envs.reset(seed=seeds, options=opts)
                hits = list(info["scene_cache"]["hit"])
                hits_by_split[split] = sum(bool(h) for h in hits) / len(hits)
        done_units += 1
        progress.update(task, completed=done_units, stats="done")

    all_hits = all(rate == 1.0 for rate in hits_by_split.values())
    frozen_ro = (not os.access(db_path, os.W_OK)) and (
        not os.access(manifest_path, os.W_OK)
    )
    ok = report.ok and miss_rejected and all_hits and frozen_ro
    size_mb = db_path.stat().st_size / (1024 * 1024)
    details = {
        "db_path": str(db_path),
        "manifest_path": str(manifest_path),
        "db_size_mb": round(size_mb, 2),
        "split_counts": report.split_counts,
        "route_overlaps": {k: len(v) for k, v in report.route_overlaps.items()},
        "start_goal_overlaps": {
            k: len(v) for k, v in report.start_goal_overlaps.items()
        },
        "replay_checked": replay_checked,
        "hits_by_split": hits_by_split,
        "miss_rejected": miss_rejected,
        "frozen_read_only": frozen_ro,
        "warnings": report.warnings,
    }
    total_scenes = sum(report.split_counts.values())
    split_str = "/".join(
        str(report.split_counts.get(s, 0)) for s in ("train", "tuning", "eval")
    )
    total_overlaps = sum(details["route_overlaps"].values())
    summary = (
        f"{total_scenes} scenes ({split_str}, {size_mb:.1f} MB) · "
        f"{'100%' if all_hits else '<100%'} hits · "
        f"miss {'rejected' if miss_rejected else 'ALLOWED'} · "
        f"{total_overlaps} route overlaps"
    )
    return (
        CheckResult(
            name="cache",
            status="PASS" if ok else "FAIL",
            elapsed_s=time.perf_counter() - started,
            summary=summary,
            details=details,
        ),
        db_path,
        manifest_path,
    )


def _check_vector(
    db_path: Path,
    manifest_path: Path,
    *,
    num_envs: int,
    vector_steps: int,
    studies_dir: Path,
    console: Console,
) -> CheckResult:
    started = time.perf_counter()
    manifest = load_manifest(manifest_path)
    base_spec = load_studies(studies_dir)["navigation_difficulty"]["exp_2"]
    env_counts = sorted({1, min(4, num_envs), num_envs})
    total_stages = 1 + 2 * len(env_counts) + 1  # eq + sync/async sweeps + uncached

    with _make_progress(console) as progress:
        task = progress.add_task(
            "vector", total=total_stages, stats="checking sync == async equivalence..."
        )
        done_stages = 0

        # 1. Bit-exact sync vs async equivalence across real episode boundaries & partial resets.
        sync_spec = _library_run_spec(
            base_spec,
            db_path=db_path,
            manifest_path=manifest_path,
            manifest=manifest,
            experiment="vec_sync",
            vector="sync",
            max_episode_duration_s=2.0,
        )
        async_spec = sync_spec.model_copy(
            update={"env": sync_spec.env.model_copy(update={"vector": "async"})}
        )
        eq_resets = 0
        eq_hits = 0
        with (
            closing(build_vector_env(sync_spec.env, num_envs=2, seed=0)) as sync_envs,
            closing(build_vector_env(async_spec.env, num_envs=2, seed=0)) as async_envs,
        ):
            proto_s = build_protocol(sync_spec.train, seed=0, key="vec:eq", num_envs=2)
            proto_a = build_protocol(async_spec.train, seed=0, key="vec:eq", num_envs=2)
            seeds_s, opts_s = proto_s.reset_args(np.array([True, True]))
            seeds_a, opts_a = proto_a.reset_args(np.array([True, True]))
            obs_s, info_s = sync_envs.reset(seed=seeds_s, options=opts_s)
            obs_a, info_a = async_envs.reset(seed=seeds_a, options=opts_a)
            np.testing.assert_array_equal(obs_s, obs_a)
            eq_resets += 2
            eq_hits += int(sum(bool(h) for h in info_a["scene_cache"]["hit"]))

            for step_idx in range(60):
                action = np.array([step_idx % 3, (step_idx + 1) % 3], dtype=np.int64)
                obs_s, rew_s, term_s, trunc_s, _ = sync_envs.step(action)
                obs_a, rew_a, term_a, trunc_a, _ = async_envs.step(action)
                np.testing.assert_array_equal(obs_s, obs_a)
                np.testing.assert_allclose(rew_s, rew_a)
                np.testing.assert_array_equal(term_s, term_a)
                np.testing.assert_array_equal(trunc_s, trunc_a)
                done = np.asarray(term_s, dtype=bool) | np.asarray(trunc_s, dtype=bool)
                if done.any():
                    seeds_s, opts_s = proto_s.reset_args(done)
                    seeds_a, opts_a = proto_a.reset_args(done)
                    obs_s, _ = sync_envs.reset(seed=seeds_s, options=opts_s)
                    obs_a, info_a = async_envs.reset(seed=seeds_a, options=opts_a)
                    np.testing.assert_array_equal(obs_s, obs_a)
                    for slot in np.flatnonzero(done):
                        eq_resets += 1
                        eq_hits += int(bool(info_a["scene_cache"]["hit"][slot]))
        done_stages += 1
        progress.update(task, completed=done_stages, stats=f"sync==async OK ({eq_resets} resets)")

        # 2. Throughput + concurrent SQLite read stress across sync & async.
        benchmarks: list[dict[str, Any]] = []
        all_hits_ok = eq_hits == eq_resets
        for mode in ("sync", "async"):
            for n_env in env_counts:
                progress.update(
                    task, stats=f"benchmarking {mode}@{n_env} ({vector_steps:,} steps)..."
                )
                spec = _library_run_spec(
                    base_spec,
                    db_path=db_path,
                    manifest_path=manifest_path,
                    manifest=manifest,
                    experiment=f"vec_{mode}_{n_env}",
                    vector=mode,
                    max_episode_duration_s=10.0,
                )
                proto = build_protocol(
                    spec.train, seed=0, key=f"bench:{mode}", num_envs=n_env
                )
                rng = np.random.default_rng(0)
                term_counts: Counter[str] = Counter()
                resets = 0
                hits = 0
                n_iters = max(1, vector_steps // n_env)
                with closing(build_vector_env(spec.env, num_envs=n_env, seed=0)) as envs:
                    t0 = time.perf_counter()
                    seeds, opts = proto.reset_args(np.ones(n_env, dtype=bool))
                    _, info = envs.reset(seed=seeds, options=opts)
                    resets += n_env
                    hits += int(sum(bool(h) for h in info["scene_cache"]["hit"]))
                    for _ in range(n_iters):
                        actions = rng.integers(
                            0, envs.single_action_space.n, size=n_env
                        )
                        _, _, term, trunc, info = envs.step(actions)
                        done = np.asarray(term, dtype=bool) | np.asarray(
                            trunc, dtype=bool
                        )
                        if done.any():
                            ep = info["episode_info"]
                            for slot in np.flatnonzero(done):
                                term_counts[str(ep["termination"][slot])] += 1
                            seeds, opts = proto.reset_args(done)
                            _, r_info = envs.reset(seed=seeds, options=opts)
                            for slot in np.flatnonzero(done):
                                resets += 1
                                hits += int(bool(r_info["scene_cache"]["hit"][slot]))
                    elapsed = time.perf_counter() - t0
                steps_done = n_iters * n_env
                hit_rate = hits / resets if resets else 0.0
                sps = round(steps_done / elapsed, 1)
                all_hits_ok = all_hits_ok and (hit_rate == 1.0)
                benchmarks.append(
                    {
                        "vector": mode,
                        "num_envs": n_env,
                        "steps": steps_done,
                        "elapsed_s": round(elapsed, 3),
                        "steps_per_second": sps,
                        "resets": resets,
                        "cache_hit_rate": hit_rate,
                        "terminations": dict(term_counts),
                    }
                )
                done_stages += 1
                progress.update(
                    task, completed=done_stages, stats=f"{mode}@{n_env}: {sps:,.1f} sps"
                )

        # 3. Short uncached comparison to quantify cache speedup.
        uncached_n = min(4, num_envs)
        uncached_steps = min(2000, vector_steps)
        progress.update(
            task, stats=f"benchmarking uncached@{uncached_n} ({uncached_steps:,} steps)..."
        )
        uncached_env = base_spec.env.model_copy(
            update={"max_episode_duration_s": 10.0, "vector": "sync"}
        )
        uncached_proto = build_protocol(
            base_spec.train, seed=0, key="bench:uncached", num_envs=uncached_n
        )
        uncached_iters = max(1, uncached_steps // uncached_n)
        rng = np.random.default_rng(0)
        with closing(
            build_vector_env(uncached_env, num_envs=uncached_n, seed=0)
        ) as envs:
            t0 = time.perf_counter()
            seeds, opts = uncached_proto.reset_args(np.ones(uncached_n, dtype=bool))
            envs.reset(seed=seeds, options=opts)
            for _ in range(uncached_iters):
                actions = rng.integers(0, envs.single_action_space.n, size=uncached_n)
                _, _, term, trunc, _ = envs.step(actions)
                done = np.asarray(term, dtype=bool) | np.asarray(trunc, dtype=bool)
                if done.any():
                    seeds, opts = uncached_proto.reset_args(done)
                    envs.reset(seed=seeds, options=opts)
            uncached_elapsed = time.perf_counter() - t0
        uncached_sps = round((uncached_iters * uncached_n) / uncached_elapsed, 1)
        done_stages += 1
        progress.update(task, completed=done_stages, stats="done")

    best = max(benchmarks, key=lambda b: b["steps_per_second"])
    speedup = best["steps_per_second"] / uncached_sps if uncached_sps > 0 else 0.0
    summary = (
        f"sync == async ({eq_resets} resets) · "
        f"best {best['vector']}@{best['num_envs']} {best['steps_per_second']:,.1f} sps "
        f"({speedup:.1f}x vs uncached) · 100% hits"
    )
    return CheckResult(
        name="vector",
        status="PASS" if all_hits_ok else "FAIL",
        elapsed_s=time.perf_counter() - started,
        summary=summary,
        details={
            "equivalence_resets": eq_resets,
            "equivalence_hits": eq_hits,
            "benchmarks": benchmarks,
            "uncached": {
                "num_envs": uncached_n,
                "steps": uncached_iters * uncached_n,
                "steps_per_second": uncached_sps,
            },
        },
    )


class _ProgressCallback:
    def __init__(self, on_step_fn: Callable[[int, dict[str, float]], None]):
        self.on_step_fn = on_step_fn

    def on_step(self, algorithm, metrics) -> None:
        self.on_step_fn(algorithm.global_step, dict(metrics))

    def on_end(self, algorithm) -> None:
        pass


def _run_training_session(
    spec: RunSpec,
    *,
    runs_dir: Path,
    seed: int,
    num_envs: int,
    eval_envs: int,
    device: str,
    deterministic: bool,
    checkpoint_every: int,
    eval_every: int,
    eval_episodes: int | None,
    resume: bool = False,
    stop_after_iterations: int | None = None,
    eval_at_step_zero: bool = False,
    on_step_progress: Callable[[int, dict[str, float]], None] | None = None,
    on_eval_summary: Callable[[int, dict[str, float]], None] | None = None,
) -> RunDirectory:
    run = RunDirectory.for_run(runs_dir, spec, seed)
    rng = seed_everything(seed, deterministic=deterministic)
    algorithm_class = ALGORITHMS.get(spec.algorithm.name)
    params = algorithm_class.Params.model_validate(spec.algorithm.params)
    if not resume:
        run.create(spec, seed, repo=Path.cwd(), num_envs=num_envs)

    envs = build_vector_env(spec.env, num_envs=num_envs, seed=seed)
    protocol = build_protocol(
        spec.train,
        seed=seed,
        key=f"{spec.study_id}:train",
        num_envs=num_envs,
    )
    with closing(envs):
        context = TrainContext(rng, device, envs=envs, protocol=protocol)
        algorithm = algorithm_class(params, context)
        episodes = JsonLinesTable(run.episodes / "train.jsonl")
        metrics_sink = JsonLines(run.root / "metrics.jsonl")
        if resume:
            state = torch.load(
                run.checkpoints / "last.pt", map_location=device, weights_only=False
            )
            algorithm.restore(state)
            episodes.truncate(algorithm.global_step)
            metrics_sink.truncate(algorithm.global_step)
            write_provenance(
                run.root / f"provenance_resume_{algorithm.global_step}.json",
                Path.cwd(),
            )

        sinks = [metrics_sink, TensorBoard(run.root / "tensorboard")]
        ep_count = default_eval_count(spec, eval_episodes)

        def run_eval(learner, *, name: str) -> None:
            records = evaluate_to_file(
                learner.policy(),
                spec,
                run.episodes / f"{name}.parquet",
                episodes=ep_count,
                num_envs=eval_envs,
                seed=seed,
                step=learner.global_step,
                run_id=f"{spec.study_id}/{spec.experiment}/seed_{seed}",
                quiet=True,
            )
            summary = summarize_eval_records(records)
            if summary:
                for sink in sinks:
                    sink.log(summary, learner.global_step)
                if on_eval_summary is not None:
                    on_eval_summary(learner.global_step, summary)

        if eval_at_step_zero and not resume:
            run_eval(algorithm, name="eval_0")

        if stop_after_iterations is not None:
            callbacks: list[Any] = [
                Logging(sinks, episodes, printer=None),
                Checkpoint(run.checkpoints, checkpoint_every, algorithm.global_step),
            ]
            if on_step_progress is not None:
                callbacks.append(_ProgressCallback(on_step_progress))
            for _ in range(stop_after_iterations):
                if algorithm.finished:
                    break
                metrics = algorithm.step()
                for cb in callbacks:
                    cb.on_step(algorithm, metrics)
            for sink in sinks:
                sink.close()
        else:
            start = algorithm.global_step
            callbacks = [
                Logging(sinks, episodes, printer=None),
                Evaluation(
                    lambda learner: run_eval(
                        learner,
                        name="eval"
                        if learner.finished
                        else f"eval_{learner.global_step}",
                    ),
                    eval_every,
                    start,
                ),
                Checkpoint(run.checkpoints, checkpoint_every, start),
            ]
            if on_step_progress is not None:
                callbacks.append(_ProgressCallback(on_step_progress))
            train(algorithm, callbacks)
    return run


def _check_resume(
    out_dir: Path,
    db_path: Path,
    manifest_path: Path,
    *,
    num_envs: int,
    eval_envs: int,
    resume_steps: int,
    device: str,
    seed: int,
    studies_dir: Path,
    console: Console,
) -> tuple[CheckResult, Path, RunSpec]:
    started = time.perf_counter()
    manifest = load_manifest(manifest_path)
    base_spec = load_studies(studies_dir)["navigation_difficulty"]["exp_1"]
    n_envs = min(4, num_envs)
    num_steps = 128
    batch = n_envs * num_steps
    half_iters = max(2, (resume_steps // (2 * batch)))
    total_steps = 2 * half_iters * batch
    midpoint = half_iters * batch

    runs_dir = out_dir / "resume_runs"
    spec_a = _library_run_spec(
        base_spec,
        db_path=db_path,
        manifest_path=manifest_path,
        manifest=manifest,
        experiment="resume_uninterrupted",
        max_episode_duration_s=3.0,
        algorithm_params={
            "total_timesteps": total_steps,
            "num_steps": num_steps,
            "channels": [16, 32, 32],
            "fc_size": 128,
        },
    )
    spec_b = spec_a.model_copy(update={"experiment": "resume_interrupted"})

    with _make_progress(console) as progress:
        task = progress.add_task(
            "resume", total=2 * total_steps, stats="leg 1/2 uninterrupted..."
        )
        run_a = _run_training_session(
            spec_a,
            runs_dir=runs_dir,
            seed=seed,
            num_envs=n_envs,
            eval_envs=eval_envs,
            device=device,
            deterministic=True,
            checkpoint_every=midpoint,
            eval_every=total_steps * 10,
            eval_episodes=min(8, len(manifest.splits["eval"])),
            on_step_progress=lambda step_now, _m: progress.update(
                task, completed=step_now, stats="leg 1/2 uninterrupted"
            ),
        )

        # First leg: stop right after midpoint checkpoint, then inject stale post-checkpoint rows.
        run_b = _run_training_session(
            spec_b,
            runs_dir=runs_dir,
            seed=seed,
            num_envs=n_envs,
            eval_envs=eval_envs,
            device=device,
            deterministic=True,
            checkpoint_every=midpoint,
            eval_every=total_steps * 10,
            eval_episodes=min(8, len(manifest.splits["eval"])),
            stop_after_iterations=half_iters,
            on_step_progress=lambda step_now, _m: progress.update(
                task, completed=total_steps + step_now, stats="leg 2/2 pre-kill"
            ),
        )
        JsonLines(run_b.root / "metrics.jsonl").log(
            {"loss/policy": 999.0}, midpoint + 999
        )
        JsonLinesTable(run_b.episodes / "train.jsonl").append(
            [
                {
                    "step": midpoint + 999,
                    "return": -999.0,
                    "length": 1,
                    "termination": "stale",
                }
            ]
        )

        # Second leg: resume to completion.
        _run_training_session(
            spec_b,
            runs_dir=runs_dir,
            seed=seed,
            num_envs=n_envs,
            eval_envs=eval_envs,
            device=device,
            deterministic=True,
            checkpoint_every=midpoint,
            eval_every=total_steps * 10,
            eval_episodes=min(8, len(manifest.splits["eval"])),
            resume=True,
            on_step_progress=lambda step_now, _m: progress.update(
                task, completed=total_steps + step_now, stats="leg 2/2 resumed"
            ),
        )
        progress.update(
            task, completed=2 * total_steps, stats="comparing weights & logs..."
        )

    state_a = torch.load(
        run_a.checkpoints / "final.pt", map_location="cpu", weights_only=False
    )
    state_b = torch.load(
        run_b.checkpoints / "final.pt", map_location="cpu", weights_only=False
    )
    max_diff = max(
        float((state_a["model"][k] - state_b["model"][k]).abs().max().item())
        for k in state_a["model"]
    )
    eval_a = read_episodes(run_a.episodes / "eval.parquet")
    eval_b = read_episodes(run_b.episodes / "eval.parquet")
    eval_match = eval_a.drop(columns=["run_id", "policy_id"]).equals(
        eval_b.drop(columns=["run_id", "policy_id"])
    )

    metrics_a = [r["step"] for r in JsonLines(run_a.root / "metrics.jsonl").rows()]
    metrics_b = [r["step"] for r in JsonLines(run_b.root / "metrics.jsonl").rows()]
    train_a = JsonLinesTable(run_a.episodes / "train.jsonl").rows()
    train_b = JsonLinesTable(run_b.episodes / "train.jsonl").rows()
    stale_removed = not any(r.get("termination") == "stale" for r in train_b) and (
        midpoint + 999 not in metrics_b
    )
    logs_match = (metrics_a == metrics_b) and (train_a == train_b) and stale_removed

    # Reset deterministic flag so subsequent throughput/algo runs aren't slowed unnecessarily.
    torch.use_deterministic_algorithms(False)

    ok = (max_diff == 0.0) and eval_match and logs_match
    summary = (
        f"{device} · {total_steps:,} steps · weight diff {max_diff:.1e} · "
        f"eval {'exact' if eval_match else 'DIFF'} · "
        f"logs {'exact' if logs_match else 'DIFF'}"
    )
    return (
        CheckResult(
            name="resume",
            status="PASS" if ok else "FAIL",
            elapsed_s=time.perf_counter() - started,
            summary=summary,
            details={
                "device": device,
                "total_steps": total_steps,
                "midpoint": midpoint,
                "max_weight_diff": max_diff,
                "eval_match": eval_match,
                "logs_match": logs_match,
                "stale_removed": stale_removed,
            },
        ),
        run_a.checkpoints / "final.pt",
        spec_a,
    )


def _check_eval(
    out_dir: Path,
    db_path: Path,
    manifest_path: Path,
    *,
    checkpoint_path: Path | None,
    run_spec: RunSpec | None,
    eval_envs: int,
    device: str,
    seed: int,
    studies_dir: Path,
    console: Console,
) -> CheckResult:
    started = time.perf_counter()
    manifest = load_manifest(manifest_path)
    expected_keys = {e.scene_key for e in manifest.splits["eval"]}

    if checkpoint_path is None or run_spec is None:
        base_spec = load_studies(studies_dir)["navigation_difficulty"]["exp_1"]
        run_spec = _library_run_spec(
            base_spec,
            db_path=db_path,
            manifest_path=manifest_path,
            manifest=manifest,
            experiment="eval_seed_ckpt",
            max_episode_duration_s=3.0,
            algorithm_params={
                "total_timesteps": 128,
                "num_steps": 64,
                "channels": [16, 32, 32],
                "fc_size": 128,
            },
        )
        run = _run_training_session(
            run_spec,
            runs_dir=out_dir / "eval_ckpt_run",
            seed=seed,
            num_envs=2,
            eval_envs=1,
            device=device,
            deterministic=False,
            checkpoint_every=1000,
            eval_every=1000,
            eval_episodes=2,
        )
        checkpoint_path = run.checkpoints / "final.pt"

    policy, step = load_policy(checkpoint_path, device=device, deterministic=True)
    eval_dir = out_dir / "eval_invariance"
    n_par = max(2, min(4, eval_envs))
    configs = [
        ("sync_1", "sync", 1),
        (f"sync_{n_par}", "sync", n_par),
        (f"async_{n_par}", "async", n_par),
    ]
    frames: dict[str, pd.DataFrame] = {}
    with _make_progress(console) as progress:
        task = progress.add_task(
            "eval", total=len(configs) + 1, stats=f"evaluating {len(expected_keys)} scenes..."
        )
        for idx, (label, vector_mode, n_env) in enumerate(configs):
            progress.update(
                task,
                completed=idx,
                stats=f"{vector_mode}@{n_env} ({len(expected_keys)} scenes)...",
            )
            spec = run_spec.model_copy(
                update={"env": run_spec.env.model_copy(update={"vector": vector_mode})}
            )
            path = eval_dir / f"{label}.parquet"
            evaluate_to_file(
                policy,
                spec,
                path,
                episodes=None,
                num_envs=n_env,
                seed=seed,
                step=step,
                run_id=f"validate/{label}",
                quiet=True,
            )
            frames[label] = read_episodes(path)

        progress.update(task, completed=len(configs), stats="running rliable...")
        ref = frames["sync_1"].drop(columns=["run_id"])
        invariance_ok = all(
            ref.equals(df.drop(columns=["run_id"])) for df in frames.values()
        )
        keys = list(frames["sync_1"]["scene_key"])
        coverage_ok = (
            len(keys) == len(expected_keys)
            and len(set(keys)) == len(expected_keys)
            and set(keys) == expected_keys
        )

        # Verify rliable aggregation works cleanly over Parquet-loaded frames.
        agg_input = pd.concat(
            [
                frames["sync_1"].assign(group="validate/ppo", seed=0),
                frames[f"sync_{n_par}"].assign(group="validate/ppo", seed=1),
            ],
            ignore_index=True,
        )
        # Rates are always defined; collisions per km is NaN for a run that
        # drove no distance (e.g. a policy standing still), which is not a failure.
        table = summarise(agg_input, metric_names=RATES, reps=1000, seed=0)
        progress.update(task, completed=len(configs) + 1, stats="done")
    rliable_ok = bool(
        not table.empty
        and table[["mean", "iqm", "ci_low", "ci_high"]].notna().all().all()
    )

    ok = invariance_ok and coverage_ok and rliable_ok
    summary = (
        f"{len(set(keys))}/{len(expected_keys)} unique scenes · "
        f"sync@1 == sync@{n_par} == async@{n_par} "
        f"({'OK' if invariance_ok else 'FAIL'}) · "
        f"Parquet & rliable {'OK' if rliable_ok else 'FAIL'}"
    )
    return CheckResult(
        name="eval",
        status="PASS" if ok else "FAIL",
        elapsed_s=time.perf_counter() - started,
        summary=summary,
        details={
            "expected_eval_episodes": len(expected_keys),
            "observed_eval_episodes": len(keys),
            "invariance_ok": invariance_ok,
            "coverage_ok": coverage_ok,
            "rliable_ok": rliable_ok,
            "summary_rows": table.to_dict(orient="records"),
        },
    )


def _check_algo(
    out_dir: Path,
    db_path: Path,
    manifest_path: Path,
    *,
    study: str,
    experiment: str,
    profiles: list[str] | None,
    vector: Literal["sync", "async"],
    train_vary: bool,
    steps: int,
    eval_every: int,
    math_steps: int,
    reward_modes: list[str],
    num_envs: int,
    eval_envs: int,
    device: str,
    seed: int,
    studies_dir: Path,
    console: Console,
) -> CheckResult:
    started = time.perf_counter()
    math_results: dict[str, dict[str, Any]] = {}
    drive_results: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    warnings: list[str] = []

    # 1. Synthetic RL math check (isolated from CarlaBEV) for every reward mode.
    with _make_progress(console) as progress:
        for mode in reward_modes:
            task = progress.add_task(
                f"math ({mode})", total=math_steps, stats="starting..."
            )
            rng = seed_everything(seed, deterministic=False)
            n_math_envs = 4
            envs = gym.vector.SyncVectorEnv(
                [lambda: _CorridorImageEnv(max_steps=10) for _ in range(n_math_envs)],
                autoreset_mode=gym.vector.AutoresetMode.DISABLED,
            )
            with closing(envs):
                params = ppo.PPO.Params(
                    total_timesteps=math_steps,
                    num_steps=64,
                    num_minibatches=2,
                    update_epochs=4,
                    learning_rate=1e-3,
                    ent_coef=0.01,
                    channels=[8, 16, 16],
                    fc_size=64,
                    reward=mode,
                )
                algo = ppo.PPO(
                    params,
                    TrainContext(
                        rng, device, envs=envs, protocol=_DummyProtocol(n_math_envs)
                    ),
                )
                last_metrics: dict[str, float] = {}
                finite = True
                while not algo.finished:
                    last_metrics = algo.step()
                    if not all(np.isfinite(v) for v in last_metrics.values()):
                        finite = False
                        break
                    progress.update(
                        task,
                        completed=min(algo.global_step, math_steps),
                        stats=f"ret={last_metrics.get('episode/return', 0):+.2f} "
                        f"succ={last_metrics.get('episode/success_rate', 0) * 100:.0f}%",
                    )
            ret = float(last_metrics.get("episode/return", float("nan")))
            succ = float(last_metrics.get("episode/success_rate", float("nan")))
            ev = float(last_metrics.get("diagnostics/explained_variance", float("nan")))
            passed = finite and (ret >= 0.70) and (succ >= 0.90)
            math_results[mode] = {
                "passed": passed,
                "finite": finite,
                "final_return": round(ret, 3),
                "success_rate": round(succ, 3),
                "explained_variance": round(ev, 3) if np.isfinite(ev) else None,
                "steps": algo.global_step,
            }
            if not passed:
                failures.append(
                    f"algo-math[{mode}] return={ret:.2f} succ={succ:.2f} finite={finite}"
                )

    # 2. Real CarlaBEV PPO PoC (default 1M steps) comparing reward modes.
    if steps > 0:
        manifest = load_manifest(manifest_path)
        base_spec = load_studies(studies_dir)[study][experiment]
        runs_dir = out_dir / "algo_runs"
        for mode in reward_modes:
            t_run = time.perf_counter()
            spec = _library_run_spec(
                base_spec,
                db_path=db_path,
                manifest_path=manifest_path,
                manifest=manifest,
                experiment=f"{experiment}_val_{mode}",
                profiles=profiles,
                vector=vector,
                train_vary=train_vary,
                algorithm_params={
                    "total_timesteps": steps,
                    "reward": mode,
                },
            )
            ckpt_every = max(steps // 4, 50_000)
            console.print()
            console.print(
                f"  [bold cyan]▸ PPO driving PoC[/bold cyan] "
                f"[dim](reward={mode}, vector={vector}, vary={train_vary})[/dim]"
            )
            with _make_progress(console, indent="    ") as progress:
                task_id = progress.add_task(
                    f"train ({mode})", total=steps, stats="starting..."
                )

                def _on_step(step_now: int, m: dict[str, float]) -> None:
                    ret = m.get("episode/return", float("nan"))
                    succ = m.get("episode/success_rate", float("nan"))
                    ev = m.get("diagnostics/explained_variance", float("nan"))
                    sps = m.get("speed/steps_per_second", 0.0)
                    progress.update(
                        task_id,
                        completed=min(step_now, steps),
                        stats=f"ret={ret:+.1f} succ={succ * 100:.0f}% ev={ev:+.2f} {sps:.0f} sps",
                    )

                def _on_eval(step_now: int, s: dict[str, float]) -> None:
                    progress.console.print(
                        f"    [dim]eval @{step_now:>10,}[/dim]  │  "
                        f"succ [bold]{s['eval/success'] * 100:5.1f}%[/bold]  │  "
                        f"coll {s['eval/collision'] * 100:5.1f}%  │  "
                        f"to {s['eval/timeout'] * 100:5.1f}%  │  "
                        f"rc {s['eval/route_completion'] * 100:5.1f}%  │  "
                        f"DS {s['eval/driving_score']:.3f}  │  "
                        f"ret {s['eval/return']:+6.1f}"
                    )

                run = _run_training_session(
                    spec,
                    runs_dir=runs_dir,
                    seed=seed,
                    num_envs=num_envs,
                    eval_envs=eval_envs,
                    device=device,
                    deterministic=False,
                    checkpoint_every=ckpt_every,
                    eval_every=eval_every,
                    eval_episodes=None,
                    eval_at_step_zero=True,
                    on_step_progress=_on_step,
                    on_eval_summary=_on_eval,
                )
            console.print()
            elapsed_run = time.perf_counter() - t_run
            rows = JsonLines(run.root / "metrics.jsonl").rows()
            train_rows = [r for r in rows if "loss/policy" in r]
            eval_rows = [r for r in rows if "eval/success" in r]

            finite = all(
                all(
                    np.isfinite(v)
                    for k, v in r.items()
                    if k != "step" and isinstance(v, (int, float))
                )
                for r in rows
            )
            hit_rates = [r["cache/hit_rate"] for r in train_rows if "cache/hit_rate" in r]
            min_hit_rate = min(hit_rates) if hit_rates else 0.0
            step0 = eval_rows[0] if eval_rows else {}
            final_eval = eval_rows[-1] if eval_rows else {}
            tail = train_rows[-min(10, len(train_rows)) :]
            ev_tail = [
                r["diagnostics/explained_variance"]
                for r in tail
                if "diagnostics/explained_variance" in r
            ]
            mean_ev = float(np.mean(ev_tail)) if ev_tail else float("nan")
            mean_sps = (
                float(np.mean([r["speed/steps_per_second"] for r in train_rows]))
                if train_rows
                else 0.0
            )
            mean_epochs = (
                float(np.mean([r["diagnostics/epochs_run"] for r in train_rows]))
                if train_rows
                else 0.0
            )
            final_ent = float(tail[-1]["loss/entropy"]) if tail else float("nan")

            improved = (
                float(final_eval.get("eval/route_completion", 0.0))
                > float(step0.get("eval/route_completion", 0.0))
                or float(final_eval.get("eval/success", 0.0))
                > float(step0.get("eval/success", 0.0))
                or float(final_eval.get("eval/return", float("-inf")))
                > float(step0.get("eval/return", float("-inf")))
            )

            mode_ok = finite and (min_hit_rate == 1.0)
            if not finite:
                failures.append(f"algo-drive[{mode}] produced non-finite metrics")
            if min_hit_rate < 1.0:
                failures.append(f"algo-drive[{mode}] cache hit rate={min_hit_rate:.3f}")
            if steps >= 200_000 and not improved:
                warnings.append(
                    f"algo-drive[{mode}] did not improve over step-0 eval "
                    f"(rc {step0.get('eval/route_completion', 0):.2f} -> "
                    f"{final_eval.get('eval/route_completion', 0):.2f})"
                )
            if steps >= 100_000 and np.isfinite(mean_ev) and mean_ev <= 0.0:
                warnings.append(
                    f"algo-drive[{mode}] tail explained_variance={mean_ev:.3f} <= 0"
                )
            if np.isfinite(final_ent) and final_ent < 0.01:
                warnings.append(
                    f"algo-drive[{mode}] entropy collapsed ({final_ent:.4f})"
                )

            drive_results[mode] = {
                "ok": mode_ok,
                "run_dir": str(run.root),
                "elapsed_s": round(elapsed_run, 1),
                "mean_sps": round(mean_sps, 1),
                "mean_epochs_run": round(mean_epochs, 2),
                "min_cache_hit_rate": min_hit_rate,
                "tail_explained_variance": round(mean_ev, 3)
                if np.isfinite(mean_ev)
                else None,
                "final_entropy": round(final_ent, 4) if np.isfinite(final_ent) else None,
                "step0_eval": {
                    k: round(float(v), 4)
                    for k, v in step0.items()
                    if k.startswith("eval/")
                },
                "final_eval": {
                    k: round(float(v), 4)
                    for k, v in final_eval.items()
                    if k.startswith("eval/")
                },
                "eval_curve": [
                    {
                        "step": int(r["step"]),
                        **{
                            k: round(float(v), 4)
                            for k, v in r.items()
                            if k.startswith("eval/")
                        },
                    }
                    for r in eval_rows
                ],
                "improved": improved,
            }

    status: Status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    math_summary = ", ".join(
        f"{m} {d['final_return']:.2f}" for m, d in math_results.items()
    )
    summary_parts = [f"math ({math_summary})"]
    if drive_results:
        drive_summary = ", ".join(
            f"{m} {d['final_eval'].get('eval/success', 0) * 100:.0f}% succ / "
            f"{d['final_eval'].get('eval/route_completion', 0) * 100:.0f}% rc"
            for m, d in drive_results.items()
        )
        summary_parts.append(f"drive ({drive_summary})")
    return CheckResult(
        name="algo",
        status=status,
        elapsed_s=time.perf_counter() - started,
        summary=" · ".join(summary_parts),
        details={
            "math": math_results,
            "drive": drive_results,
            "warnings": warnings,
            "failures": failures,
        },
    )


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl validate")
    parser.add_argument(
        "--checks",
        nargs="+",
        choices=("all", *ALL_CHECKS),
        default=["all"],
        help="Validation checks to run (default: all)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: runs/validate/<timestamp>)",
    )
    parser.add_argument("--num-envs", type=int, default=14)
    parser.add_argument("--eval-envs", type=int, default=8)
    parser.add_argument(
        "--vector",
        choices=("async", "sync"),
        default="async",
        help="Vector env backend for algo training & eval (default: async)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--env-profile", choices=("quick", "standard"), default="quick"
    )
    parser.add_argument("--suite", default=str(DEFAULT_SUITE))
    parser.add_argument(
        "--scenes-per-profile",
        type=int,
        default=None,
        help="Override every split's episodes/profile (default: use suite YAML splits)",
    )
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="Reuse an existing scene-library .db instead of building one",
    )
    parser.add_argument("--vector-steps", type=int, default=10_000)
    parser.add_argument("--resume-steps", type=int, default=20_480)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=200_000)
    parser.add_argument("--math-steps", type=int, default=24_576)
    parser.add_argument(
        "--no-vary",
        action="store_true",
        help="Disable Layer-3 spawn variation during algo training",
    )
    parser.add_argument(
        "--reward-modes",
        nargs="+",
        choices=("clip", "normalize"),
        default=["clip", "normalize"],
        help="Reward scaling modes to test in `algo` (default: clip normalize)",
    )
    parser.add_argument("--study", default="navigation_difficulty")
    parser.add_argument("--experiment", default="exp_1")
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["no_traffic"],
        help="Library profiles for algo-drive (`all` for every profile in the manifest)",
    )
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    return parser.parse_args(argv)


def _print_summary(
    console: Console, results: list[CheckResult], overall: Status, report_path: Path
) -> None:
    console.print()
    console.rule("[bold cyan]Validation Summary[/bold cyan]", align="left")
    table = Table(
        box=box.ROUNDED,
        header_style="bold white",
        expand=False,
    )
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Time", justify="right", style="dim")
    table.add_column("Summary")
    for res in results:
        table.add_row(
            res.name,
            _status_badge(res.status),
            _fmt_duration(res.elapsed_s),
            _styled_summary(res.summary),
        )
    console.print(table)
    total_s = sum(r.elapsed_s for r in results)
    console.print(
        f"Overall: {_status_badge(overall)}  "
        f"[dim](total {_fmt_duration(total_s)} | report: {report_path})[/dim]"
    )


def main(argv: list[str]) -> None:
    args = parse(argv)
    validate_seed(args.seed, "train")
    selected = (
        list(ALL_CHECKS) if "all" in args.checks else list(dict.fromkeys(args.checks))
    )
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = (args.out or Path("runs/validate") / stamp).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    profiles = None if args.profiles == ["all"] else list(args.profiles)
    console = Console()

    gpu_label = (
        torch.cuda.get_device_name(0)
        if device == "cuda" and torch.cuda.is_available()
        else device
    )
    console.print(
        Panel.fit(
            f"[bold]Checks:[/bold] {', '.join(selected)}\n"
            f"[bold]Device:[/bold] {gpu_label}  |  "
            f"[bold]Envs:[/bold] {args.num_envs} ({args.vector}, eval {args.eval_envs})\n"
            f"[bold]Algo PoC:[/bold] {args.steps:,} steps  |  "
            f"rewards={', '.join(args.reward_modes)}  |  "
            f"profiles={', '.join(args.profiles)}  |  vary={not args.no_vary}\n"
            f"[bold]Output:[/bold] {out_dir}",
            title="[bold cyan]CarlaBEV Validation Suite[/bold cyan]",
            border_style="cyan",
        )
    )

    results: list[CheckResult] = []
    db_path: Path | None = None
    manifest_path: Path | None = None
    staged_db: Path | None = None
    staged_manifest: Path | None = None
    resume_ckpt: Path | None = None
    resume_spec: RunSpec | None = None

    def ensure_library() -> tuple[Path, Path]:
        nonlocal db_path, manifest_path, staged_db, staged_manifest
        if staged_db is not None and staged_manifest is not None:
            return staged_db, staged_manifest
        res, db_path, manifest_path = _build_or_reuse_library(
            out_dir,
            suite=args.suite,
            scenes_per_profile=args.scenes_per_profile,
            profiles=profiles,
            shards=args.shards,
            existing_library=args.library,
            studies_dir=args.studies,
            console=console,
        )
        if "cache" in selected:
            results.append(res)
        elif res.status == "FAIL":
            raise RuntimeError(f"Failed to prepare validation library: {res.summary}")
        staged_db, staged_manifest, was_staged = _stage_to_local_scratch(
            db_path, manifest_path
        )
        if was_staged:
            res.details["staged_tmpdir"] = str(staged_db)
        return staged_db, staged_manifest

    total_checks = len(selected)
    for idx, check in enumerate(selected, start=1):
        title = CHECK_TITLES.get(check, check)
        console.print()
        console.rule(
            f"[bold cyan][{idx}/{total_checks}] {check}[/bold cyan] — {title}",
            align="left",
        )
        before_len = len(results)
        try:
            if check == "env":
                results.append(_check_env(out_dir, args.env_profile, console=console))
            elif check == "cache":
                ensure_library()
            elif check == "vector":
                db, mf = ensure_library()
                results.append(
                    _check_vector(
                        db,
                        mf,
                        num_envs=args.num_envs,
                        vector_steps=args.vector_steps,
                        studies_dir=args.studies,
                        console=console,
                    )
                )
            elif check == "resume":
                db, mf = ensure_library()
                res, resume_ckpt, resume_spec = _check_resume(
                    out_dir,
                    db,
                    mf,
                    num_envs=args.num_envs,
                    eval_envs=args.eval_envs,
                    resume_steps=args.resume_steps,
                    device=device,
                    seed=args.seed,
                    studies_dir=args.studies,
                    console=console,
                )
                results.append(res)
            elif check == "eval":
                db, mf = ensure_library()
                results.append(
                    _check_eval(
                        out_dir,
                        db,
                        mf,
                        checkpoint_path=resume_ckpt,
                        run_spec=resume_spec,
                        eval_envs=args.eval_envs,
                        device=device,
                        seed=args.seed,
                        studies_dir=args.studies,
                        console=console,
                    )
                )
            elif check == "algo":
                db, mf = ensure_library()
                results.append(
                    _check_algo(
                        out_dir,
                        db,
                        mf,
                        study=args.study,
                        experiment=args.experiment,
                        profiles=profiles,
                        vector=args.vector,
                        train_vary=not args.no_vary,
                        steps=args.steps,
                        eval_every=args.eval_every,
                        math_steps=args.math_steps,
                        reward_modes=list(args.reward_modes),
                        num_envs=args.num_envs,
                        eval_envs=args.eval_envs,
                        device=device,
                        seed=args.seed,
                        studies_dir=args.studies,
                        console=console,
                    )
                )
        except Exception as exc:
            results.append(
                CheckResult(
                    name=check,
                    status="FAIL",
                    elapsed_s=0.0,
                    summary=f"{type(exc).__name__}: {exc}",
                    details={"error": repr(exc)},
                )
            )

        if len(results) > before_len:
            res = results[-1]
            if res.name == "vector" and res.details.get("benchmarks"):
                _render_vector_table(console, res.details)
            elif res.name == "algo":
                _render_algo_table(console, res.details)
            console.print(
                f"  {_status_badge(res.status)} [dim]({_fmt_duration(res.elapsed_s)})[/dim]  {_styled_summary(res.summary)}"
            )

    overall: Status = (
        "FAIL"
        if any(r.status == "FAIL" for r in results)
        else ("WARN" if any(r.status == "WARN" for r in results) else "PASS")
    )
    report = {
        "provenance": collect_provenance(Path.cwd()),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "results": [asdict(r) for r in results],
        "overall": overall,
    }

    def _json_default(obj: Any):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    report_path = out_dir / "validation_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, default=_json_default), encoding="utf-8"
    )
    _print_summary(console, results, overall, report_path)
    if overall == "FAIL":
        raise SystemExit(1)


def _resolve_report_path(target: Path | None) -> Path:
    if target is None:
        candidates = sorted(Path("runs/validate").glob("*/validation_report.json"))
        if not candidates:
            raise SystemExit(
                "No validation_report.json found under runs/validate/; pass a path."
            )
        return candidates[-1]
    if target.is_dir():
        candidate = target / "validation_report.json"
        if candidate.is_file():
            return candidate
        raise SystemExit(f"No validation_report.json inside {target}")
    if not target.is_file():
        raise SystemExit(f"Validation report not found: {target}")
    return target


def show(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl validate show")
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=None,
        help="Path to validation_report.json or its run folder (default: latest under runs/validate/)",
    )
    args = parser.parse_args(argv)
    report_path = _resolve_report_path(args.path)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    prov = report.get("provenance", {})
    saved_args = report.get("args", {})
    pkgs = prov.get("packages", {})
    git_info = prov.get("git", {})
    commit = (git_info.get("commit") or "?")[:8]
    dirty = " (dirty)" if git_info.get("dirty") else ""
    gpu = prov.get("gpu") or saved_args.get("device") or "cpu"
    host = prov.get("hostname") or "?"
    created = prov.get("created_at") or "?"

    console = Console()
    console.print(
        Panel.fit(
            f"[bold]Host / GPU:[/bold] {host}  |  {gpu}\n"
            f"[bold]Versions:[/bold] carlabev={pkgs.get('carlabev', '?')}  |  "
            f"torch={pkgs.get('torch', '?')}  |  git={commit}{dirty}\n"
            f"[bold]Recorded:[/bold] {created}\n"
            f"[bold]Report:[/bold] {report_path}",
            title="[bold cyan]CarlaBEV Validation Report[/bold cyan]",
            border_style="cyan",
        )
    )

    results = [
        CheckResult(
            name=r["name"],
            status=r["status"],
            elapsed_s=float(r["elapsed_s"]),
            summary=r["summary"],
            details=r.get("details", {}),
        )
        for r in report.get("results", [])
    ]
    for res in results:
        if res.name == "vector" and res.details.get("benchmarks"):
            console.print()
            console.rule("[bold cyan]vector[/bold cyan] — Throughput & Cache", align="left")
            _render_vector_table(console, res.details)
        elif res.name == "algo" and (
            res.details.get("math") or res.details.get("drive")
        ):
            console.print()
            console.rule(
                "[bold cyan]algo[/bold cyan] — PPO Math & Driving PoC", align="left"
            )
            _render_algo_table(console, res.details)

    overall: Status = report.get("overall", "PASS")
    _print_summary(console, results, overall, report_path)
