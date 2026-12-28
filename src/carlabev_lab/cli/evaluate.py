import argparse
import time
from pathlib import Path

import yaml
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from carlabev_lab.cli.config_commands import DEFAULT_STUDIES
from carlabev_lab.cli.session import default_eval_count, evaluate_to_file, pick_device
from carlabev_lab.cli.style import fmt_duration as _fmt_duration
from carlabev_lab.cli.style import progress as _make_progress
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.scenes import default_manifest_path
from carlabev_lab.config.spec import ProtocolRef, RunSpec
from carlabev_lab.core.policy import Policy
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.envs.actions import autopilot_conversion
from carlabev_lab.envs.factory import env_config
from carlabev_lab.evaluation.episodes import episode_list
from carlabev_lab.metrics.aggregate import RunningSummary, summarize_eval_records
from carlabev_lab.policies.autopilot import POLICY_ID, AutopilotPolicy
from carlabev_lab.policies.checkpoint import load_policy
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.seeding import SEED_NAMESPACES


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


def _evaluation_arguments(parser: argparse.ArgumentParser) -> None:
    """The options `drl eval` and `drl eval policy` share."""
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


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl eval")
    parser.add_argument("run", type=Path, help="run folder, e.g. runs/s/exp_1/seed_0")
    parser.add_argument("--checkpoint", default="final.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stochastic", action="store_true")
    _evaluation_arguments(parser)
    return parser.parse_args(argv)


def parse_policy(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl eval policy")
    parser.add_argument("study", help="whose scenes, observations and actions to use")
    parser.add_argument("experiment")
    parser.add_argument("--policy", choices=(POLICY_ID,), required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    _evaluation_arguments(parser)
    return parser.parse_args(argv)


def _with_overrides(spec: RunSpec, args: argparse.Namespace) -> RunSpec:
    """The specification to evaluate, after --suite, --library and --vector."""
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
    return spec


def main(argv: list[str]) -> None:
    args = parse(argv)
    saved = yaml.safe_load((args.run / "config.yaml").read_text())
    spec = _with_overrides(RunSpec.model_validate(saved["spec"]), args)

    device = pick_device(args.device)
    deterministic = spec.eval.policy_mode == "deterministic" and not args.stochastic
    policy, step = load_policy(
        args.run / "checkpoints" / args.checkpoint,
        device=device,
        deterministic=deterministic,
    )

    mode_label = "deterministic" if deterministic else "stochastic"
    _evaluate_and_report(
        args,
        spec,
        policy,
        run=args.run,
        run_id=f"{spec.study_id}/{spec.experiment}/seed_{saved['seed']}",
        seed=saved["seed"],
        step=step,
        who=(
            f"[bold]Checkpoint:[/bold] {args.checkpoint} (step {step:,})  "
            f"[bold]Policy:[/bold] {mode_label}"
        ),
        where=f"  [bold]Device:[/bold] {device}",
    )


def policy(argv: list[str]) -> None:
    """Evaluate the autopilot on an experiment's scenes, in its action space.

    The results are a run of their own, ``<experiment>-<policy>``, in the
    format `drl eval` writes, so the reports pick them up like a learner's.
    """
    args = parse_policy(argv)
    try:
        study = load_studies(args.studies)[args.study]
        base = study[args.experiment]
    except KeyError:
        raise SystemExit(f"Unknown experiment {args.study}/{args.experiment}") from None
    try:
        convert = autopilot_conversion(base.env)
    except ValueError as error:
        raise SystemExit(f"{args.study}/{args.experiment}: {error}") from None

    # The policy is not seeded: the first seed of the study's namespace only
    # names the run and keeps it apart from the other namespace's.
    seed = SEED_NAMESPACES[base.seed_namespace].start
    own = base.model_copy(update={"experiment": f"{base.experiment}-{args.policy}"})
    spec = _with_overrides(own, args)
    run = RunDirectory.for_run(args.runs, own, seed)
    settings = {
        "policy": args.policy,
        "autopilot": env_config(own.env).autopilot.model_dump(mode="json"),
    }
    _open_policy_run(run, own, seed, settings)
    _evaluate_and_report(
        args,
        spec,
        AutopilotPolicy(convert),
        run=run.root,
        run_id=f"{own.study_id}/{own.experiment}/seed_{seed}",
        seed=seed,
        step=0,
        who=f"[bold]Policy:[/bold] {args.policy} (rule-based, no checkpoint)",
        autopilot_info=True,
    )


def _open_policy_run(run: RunDirectory, spec: RunSpec, seed: int, settings: dict):
    """Create the policy's run, or reuse it to add another evaluation to it."""
    if not run.root.exists():
        run.create(spec, seed, repo=Path.cwd(), **settings)
        return
    saved = yaml.safe_load(run.config.read_text()) if run.config.is_file() else {}
    same = all(saved.get(key) == value for key, value in settings.items())
    if not same or RunSpec.model_validate(saved["spec"]) != spec:
        raise SystemExit(
            f"{run.root} holds another run (different policy, settings or "
            "experiment): move it or pass --runs"
        )


def _evaluate_and_report(
    args: argparse.Namespace,
    spec: RunSpec,
    policy: Policy,
    *,
    run: Path,
    run_id: str,
    seed: int,
    step: int,
    who: str,
    where: str = "",
    autopilot_info: bool = False,
) -> None:
    episode_count = default_eval_count(spec, args.episodes)
    schedule_len = len(episode_list(spec.eval.protocols, count=episode_count))
    num_envs = min(args.num_envs, schedule_len)
    output_path = run / "episodes" / f"{args.name}.{args.format}"

    if args.quiet:
        evaluate_to_file(
            policy,
            spec,
            output_path,
            episodes=episode_count,
            num_envs=num_envs,
            seed=seed,
            step=step,
            run_id=run_id,
            quiet=True,
            autopilot_info=autopilot_info,
        )
        return

    console = Console()
    suite_label = args.suite or ", ".join(p.name for p in spec.eval.protocols)
    console.print(
        Panel(
            f"[bold]Run:[/bold] {run}\n"
            f"{who}\n"
            f"[bold]Eval:[/bold] {suite_label} ({schedule_len} episodes)  "
            f"[bold]Envs:[/bold] {num_envs} ({spec.env.vector}){where}",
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
            seed=seed,
            step=step,
            run_id=run_id,
            quiet=True,
            autopilot_info=autopilot_info,
            on_record=on_record,
        )
    elapsed_s = time.perf_counter() - started
    _render_summary(console, records, output_path=output_path, elapsed_s=elapsed_s)
