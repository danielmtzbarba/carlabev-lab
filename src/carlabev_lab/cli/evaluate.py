import argparse
import time
from pathlib import Path

import yaml
from rich import box
from rich.console import Console, Group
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

from carlabev_lab.cli.config_commands import DEFAULT_STUDIES
from carlabev_lab.cli.session import default_eval_count, evaluate_to_file, pick_device
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.scenes import default_manifest_path
from carlabev_lab.config.spec import ProtocolRef, RunSpec
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.evaluation.episodes import episode_list
from carlabev_lab.metrics.aggregate import RunningSummary, summarize_eval_records
from carlabev_lab.policies.actor import load_policy


class _SpacedProgress(Progress):
    """Progress bar rendered with a single blank spacer line above it."""

    def get_renderable(self):
        return Group(Text(""), super().get_renderable())


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def _make_progress(console: Console) -> Progress:
    return _SpacedProgress(
        TextColumn("  "),
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}[/bold cyan]"),
        BarColumn(bar_width=24),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn("[dim]{task.fields[stats]}[/dim]"),
        console=console,
        transient=True,
    )


def _apply_library_override(spec: RunSpec, library_path: Path) -> RunSpec:
    db_path = library_path.resolve()
    manifest_path = default_manifest_path(db_path)
    updated_env = spec.env.model_copy(
        update={
            "scene_library": spec.env.scene_library.model_copy(
                update={"enabled": True, "path": str(db_path)}
            )
        }
    )
    updated_protocols: list[ProtocolRef] = []
    for ref in spec.eval.protocols:
        if ref.name == "library":
            params = {**ref.params, "manifest": str(manifest_path)}
            updated_protocols.append(ref.model_copy(update={"params": params}))
        else:
            updated_protocols.append(ref)
    return spec.model_copy(
        update={
            "env": updated_env,
            "eval": spec.eval.model_copy(update={"protocols": updated_protocols}),
        }
    )


def _render_summary(
    console: Console,
    records: list[EpisodeRecord],
    *,
    output_path: Path,
    elapsed_s: float,
) -> None:
    stats = summarize_eval_records(records)
    console.print()
    console.rule("[bold cyan]Evaluation Summary[/bold cyan]", align="left")
    table = Table(box=box.ROUNDED, header_style="bold white", expand=False)
    table.add_column("Episodes", justify="right")
    table.add_column("Success", justify="right")
    table.add_column("Collision", justify="right")
    table.add_column("Timeout", justify="right")
    table.add_column("Route Comp", justify="right")
    table.add_column("Driving Score", justify="right")
    table.add_column("Return", justify="right")
    table.add_column("Mean Len", justify="right")
    table.add_column("Time", justify="right", style="dim")
    table.add_row(
        str(len(records)),
        f"[bold green]{stats['eval/success'] * 100:.1f}%[/bold green]",
        f"{stats['eval/collision'] * 100:.1f}%",
        f"{stats['eval/timeout'] * 100:.1f}%",
        f"{stats['eval/route_completion'] * 100:.1f}%",
        f"{stats['eval/driving_score']:.3f}",
        f"{stats['eval/return']:+.2f}",
        f"{stats['eval/length']:.1f}",
        _fmt_duration(elapsed_s),
    )
    console.print(table)
    console.print(f"  [dim]Saved {len(records)} episodes -> {output_path}[/dim]\n")


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl eval")
    parser.add_argument("run", type=Path, help="run folder, e.g. runs/s/exp_1/seed_0")
    parser.add_argument("--checkpoint", default="final.pt")
    parser.add_argument("--episodes", type=int, help="default: from the study")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument(
        "--vector",
        choices=("async", "sync"),
        default=None,
        help="override vector env backend from saved config",
    )
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="override scene-library .db path (and matching manifest) for eval",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument(
        "--suite",
        metavar="STUDY/EXPERIMENT",
        help="evaluate on the episodes and traffic of another experiment",
    )
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    parser.add_argument("--name", default="eval", help="output file name")
    parser.add_argument(
        "--format",
        choices=("parquet", "csv"),
        default="parquet",
        help="output episode format",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress Rich progress and summary table",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse(argv)
    saved = yaml.safe_load((args.run / "config.yaml").read_text())
    spec = RunSpec.model_validate(saved["spec"])
    if args.suite:
        study, experiment = args.suite.split("/")
        other = load_studies(args.studies)[study][experiment]
        env_updates = {
            "traffic_enabled": other.env.traffic_enabled,
            "scene_library": other.env.scene_library,
        }
        spec = spec.model_copy(
            update={"env": spec.env.model_copy(update=env_updates), "eval": other.eval}
        )
    if args.library is not None:
        spec = _apply_library_override(spec, args.library)
    if args.vector is not None:
        spec = spec.model_copy(
            update={"env": spec.env.model_copy(update={"vector": args.vector})}
        )

    device = pick_device(args.device)
    deterministic = spec.eval.policy_mode == "deterministic" and not args.stochastic
    policy, step = load_policy(
        args.run / "checkpoints" / args.checkpoint,
        device=device,
        deterministic=deterministic,
    )

    episode_count = default_eval_count(spec, args.episodes)
    schedule_len = len(episode_list(spec.eval.protocols, count=episode_count))
    num_envs = min(args.num_envs, schedule_len)
    output_path = args.run / "episodes" / f"{args.name}.{args.format}"
    run_id = f"{spec.study_id}/{spec.experiment}/seed_{saved['seed']}"

    if args.quiet:
        evaluate_to_file(
            policy,
            spec,
            output_path,
            episodes=episode_count,
            num_envs=num_envs,
            seed=saved["seed"],
            step=step,
            run_id=run_id,
            quiet=True,
        )
        return

    console = Console()
    mode_label = "deterministic" if deterministic else "stochastic"
    suite_label = args.suite or ", ".join(p.name for p in spec.eval.protocols)
    console.print(
        Panel(
            f"[bold]Run:[/bold] {args.run}\n"
            f"[bold]Checkpoint:[/bold] {args.checkpoint} (step {step:,})  "
            f"[bold]Policy:[/bold] {mode_label}\n"
            f"[bold]Eval:[/bold] {suite_label} ({schedule_len} episodes)  "
            f"[bold]Envs:[/bold] {num_envs} ({spec.env.vector})  "
            f"[bold]Device:[/bold] {device}",
            title="[bold cyan]CarlaBEV Evaluation[/bold cyan]",
            border_style="cyan",
            expand=False,
        )
    )

    started = time.perf_counter()
    running = RunningSummary()
    with _make_progress(console) as progress:
        task = progress.add_task(
            "eval", total=schedule_len, stats="starting vector envs..."
        )

        def on_record(record: EpisodeRecord, completed: int, total: int) -> None:
            running.add(record)  # O(1); the bar is refreshed after every episode
            cur = running.stats()
            progress.update(
                task,
                completed=completed,
                stats=(
                    f"succ={cur['eval/success'] * 100:.0f}% "
                    f"coll={cur['eval/collision'] * 100:.0f}% "
                    f"to={cur['eval/timeout'] * 100:.0f}% "
                    f"rc={cur['eval/route_completion'] * 100:.0f}% "
                    f"len={cur['eval/length']:.0f}"
                ),
            )

        records = evaluate_to_file(
            policy,
            spec,
            output_path,
            episodes=episode_count,
            num_envs=num_envs,
            seed=saved["seed"],
            step=step,
            run_id=run_id,
            quiet=True,
            on_record=on_record,
        )
    elapsed_s = time.perf_counter() - started
    _render_summary(console, records, output_path=output_path, elapsed_s=elapsed_s)
