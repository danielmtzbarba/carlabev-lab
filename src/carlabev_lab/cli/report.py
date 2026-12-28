"""`drl report aggregate` and `drl report tables`: statistics across seeds."""

import argparse
import glob
import math
import time
from pathlib import Path

import pandas as pd
from rich.console import Console

from carlabev_lab.cli import style
from carlabev_lab.evaluation.external import read_external_records
from carlabev_lab.evaluation.storage import episodes_frame, read_episodes
from carlabev_lab.metrics.aggregate import (
    FAMILY_MEAN,
    METRICS,
    OVER_EPISODES,
    TASK_KEY,
    family_table,
    higher_is_better,
    improvement_from_runs,
    invalid_counts,
    invalid_mask,
    per_run,
    single_run_episodes,
    summarise_runs,
    variant_differences,
)
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1
from carlabev_lab.metrics.driving_score import DEFAULT_PENALTIES

EPISODE_INTERVALS = (
    "  [dim]one rule-based run, intervals over episodes: rates by Wilson, "
    "differences of rates by Newcombe, the rest by bootstrap[/dim]"
)
ONE_SEED = "  [dim]one seed: no spread over seeds, so no std or interval[/dim]"
TABLE_METRICS = (
    "success",
    "route_completed",
    "infraction_free",
    "collision",
    "driving_score",
    "collisions_per_km",
)


def load_episodes(runs: Path, name: str) -> pd.DataFrame:
    seen: dict[Path, Path] = {}
    for ext in ("parquet", "csv"):
        for path in sorted(runs.glob(f"*/*/seed_*/episodes/{name}.{ext}")):
            seen.setdefault(path.parent, path)
    frames = [
        read_episodes(path).assign(group="/".join(path.parts[-5:-3]))
        for _, path in sorted(seen.items())
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_external(specs: list[str]) -> pd.DataFrame:
    """``GROUP=PATH`` pairs; PATH may be a glob of JSONL files."""
    frames = []
    for spec in specs:
        group, sep, pattern = spec.partition("=")
        if not sep or not group or not pattern:
            raise SystemExit(f"--external needs GROUP=PATH, got {spec!r}")
        # glob.glob, unlike Path.glob, accepts absolute patterns.
        paths = [Path(match) for match in sorted(glob.glob(pattern))]
        paths = [path for path in paths if path.is_file()]
        if not paths:
            raise SystemExit(f"--external {spec!r}: no such file")
        for path in paths:
            frames.append(
                episodes_frame(read_external_records(path)).assign(group=group)
            )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="eval", help="episode file name in runs")
    parser.add_argument(
        "--external",
        action="append",
        default=[],
        metavar="GROUP=PATH",
        help="external JSONL episode records (e.g. from CARLA); repeatable",
    )
    parser.add_argument("--reps", type=int, default=50_000, help="bootstrap reps")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")


def _metric_list(text: str | None, default) -> list[str]:
    names = list(default) if text is None else [m for m in text.split(",") if m]
    for name in names:
        higher_is_better(name)  # raises on an unknown metric
    return names


def _load(args, console: Console) -> pd.DataFrame:
    frames = [load_episodes(args.runs, args.name), load_external(args.external)]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise SystemExit(f"No {args.name}.parquet or {args.name}.csv under {args.runs}")
    episodes = pd.concat(frames, ignore_index=True)
    invalid = episodes[invalid_mask(episodes)]
    if len(invalid):
        reasons = invalid["invalid_reason"].value_counts().to_dict()
        style.warning(console, f"{len(invalid)} invalid episode(s) left out: {reasons}")
    return episodes


def _sources(args) -> str:
    parts = [f"{args.runs}/*/*/seed_*/episodes/{args.name}.*"]
    parts += [f"external {spec}" for spec in args.external]
    return "  |  ".join(parts)


def _overview(episodes: pd.DataFrame) -> str:
    groups = episodes["group"].nunique()
    seeds = episodes.groupby("group")["seed"].nunique()
    invalid = int(invalid_mask(episodes).sum())
    seeds_text = (
        f"{seeds.min()}"
        if seeds.min() == seeds.max()
        else f"{seeds.min()}–{seeds.max()}"
    )
    return (
        f"{len(episodes):,} episodes  |  {groups} group(s)  |  "
        f"{seeds_text} seed(s) per group  |  {invalid} invalid"
    )


def _tables_line() -> str:
    return f"{DEFAULT_PENALTIES.version}  |  {NUPLAN_COMFORT_V1.version}"


def aggregate(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl report aggregate")
    _common_arguments(parser)
    parser.add_argument(
        "--task-key",
        default=",".join(TASK_KEY),
        help="columns whose values define the rliable strata",
    )
    parser.add_argument("--metrics", help=f"comma list (default: all {len(METRICS)})")
    parser.add_argument("--out", type=Path, default=Path("results/summary.csv"))
    parser.add_argument(
        "--compare", nargs=2, metavar=("A", "B"), help="probability that A beats B"
    )
    args = parser.parse_args(argv)
    metric_names = _metric_list(args.metrics, METRICS)
    task_key = tuple(c for c in args.task_key.split(",") if c)

    console = Console()
    started = time.perf_counter()
    episodes = _load(args, console)
    style.header(
        console,
        "CarlaBEV Report · Aggregate",
        {
            "Sources": _sources(args),
            "Episodes": _overview(episodes),
            "Strata": " × ".join(task_key),
            "Bootstrap": f"{args.reps:,} reps  |  seed {args.seed}  |  IQM, 95% CI",
            "Tables": _tables_line(),
        },
    )

    runs = per_run(episodes, task_key)  # once; every metric reuses it
    invalid = invalid_counts(episodes)
    single = single_run_episodes(episodes, task_key)
    parts = []
    with style.progress(console) as bar:
        task = bar.add_task("bootstrap", total=len(metric_names), stats="")
        for metric in metric_names:
            bar.update(task, stats=style.label(metric).strip())
            parts.append(
                summarise_runs(
                    runs,
                    invalid=invalid,
                    single=single,
                    metric_names=[metric],
                    reps=args.reps,
                    seed=args.seed,
                )
            )
            bar.advance(task)
    table = pd.concat(parts, ignore_index=True)
    table["metric"] = pd.Categorical(table["metric"], metric_names, ordered=True)
    table = table.sort_values(["group", "metric"]).reset_index(drop=True)
    table["metric"] = table["metric"].astype(str)

    for group, rows in table.groupby("group", sort=True):
        first = rows.iloc[0]
        by_episode = first["uncertainty"] == OVER_EPISODES
        runs_text = "1 run" if by_episode else f"{first['seeds']} seeds"
        style.section(
            console,
            group,
            f"{runs_text} · {first['tasks']} strata · "
            f"{first['invalid_episodes']} invalid",
        )
        if by_episode:
            columns = [("Mean [95% CI]", "right")]
        else:
            columns = [("Mean ± std", "right"), ("IQM [95% CI]", "right")]
        out = style.detail_table(("Metric", "left"), ("", "center"), *columns)
        for _, row in rows.iterrows():
            metric = row["metric"]
            name = style.label(metric)
            if metric == "success":
                name = f"[bold]{name}[/bold]"
            if by_episode:
                cells = [style.mean_interval(metric, row)]
            else:
                cells = [
                    style.mean_std(metric, row),
                    style.interval(metric, row["iqm"], row["ci_low"], row["ci_high"]),
                ]
            out.add_row(name, style.arrow(metric), *cells)
        console.print(out)
        if by_episode:
            console.print(EPISODE_INTERVALS)
        elif first["seeds"] == 1:
            console.print(ONE_SEED)

    written = [args.out]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    if args.compare:
        a, b = args.compare
        rows = []
        for metric in metric_names:
            point, low, high = improvement_from_runs(
                runs, a, b, metric, single=single, reps=args.reps, seed=args.seed
            )
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "metric": metric,
                    "probability": point,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
        compare = pd.DataFrame(rows)
        style.section(console, "compare", f"P({a} is better than {b})")
        out = style.detail_table(("Metric", "left"), ("P [95% CI]", "right"))
        for _, row in compare.iterrows():
            text = style.interval(
                "probability", row["probability"], row["ci_low"], row["ci_high"]
            )
            if row["ci_low"] > 0.5:
                text = f"[bold green]{text}[/bold green]"
            elif row["ci_high"] < 0.5:
                text = f"[bold red]{text}[/bold red]"
            out.add_row(style.label(row["metric"]), text)
        console.print(out)
        path = args.out.with_name(f"{args.out.stem}_compare.csv")
        compare.to_csv(path, index=False)
        written.append(path)

    console.print()
    style.saved(console, written)
    console.print(f"  [dim]Done in {time.perf_counter() - started:.1f}s[/dim]\n")


def paired_families(episodes: pd.DataFrame, a: str, b: str) -> list[str]:
    """Families with valid episodes of both variants."""
    if "family" not in episodes or "variant" not in episodes:
        return []
    valid = episodes[~invalid_mask(episodes)]
    seen = valid.groupby("family")["variant"].agg(lambda v: set(v.fillna("")))
    return sorted(family for family, variants in seen.items() if {a, b} <= variants)


def _split(task: str, by: tuple[str, ...]) -> list[str]:
    if task == FAMILY_MEAN:
        return ["[bold]mean[/bold]"] + [""] * (len(by) - 1)
    values = task.split("/")
    return [v or "[dim]—[/dim]" for v in values]


def _difference(metric: str, row) -> str:
    options = {"signed": True, "bare": True, "stacked": True}
    if row["uncertainty"] == OVER_EPISODES:
        text = style.mean_interval(metric, row, **options)
    else:
        text = style.interval(
            metric, row["mean"], row["ci_low"], row["ci_high"], **options
        )
    if any(math.isnan(x) for x in (row["ci_low"], row["ci_high"])):
        return text
    if row["ci_low"] > 0 or row["ci_high"] < 0:
        better = (row["mean"] > 0) == higher_is_better(metric)
        colour = "green" if better else "red"
        point, _, rest = text.partition("\n")
        return f"[bold {colour}]{point}[/bold {colour}]\n{rest}"
    return text


def tables(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl report tables")
    _common_arguments(parser)
    parser.add_argument(
        "--metrics", help=f"comma list (default: {','.join(TABLE_METRICS)})"
    )
    parser.add_argument("--by", default="family,variant", help="rows of the table")
    parser.add_argument("--a", default="reactive", help="variant A in A - B")
    parser.add_argument("--b", default="non_reactive", help="variant B in A - B")
    parser.add_argument("--out", type=Path, default=Path("results/tables"))
    args = parser.parse_args(argv)
    metric_names = _metric_list(args.metrics, TABLE_METRICS)
    by = tuple(c for c in args.by.split(",") if c)

    console = Console()
    started = time.perf_counter()
    episodes = _load(args, console)
    style.header(
        console,
        "CarlaBEV Report · Tables",
        {
            "Sources": _sources(args),
            "Episodes": _overview(episodes),
            "Rows": " × ".join(by) + "  +  mean (each family weighs the same)",
            "Variants": f"{args.a} − {args.b}, paired by seed",
            "Bootstrap": f"{args.reps:,} reps  |  seed {args.seed}  |  95% CI",
            "Tables": _tables_line(),
        },
    )

    with style.progress(console) as bar:
        groups = sorted(episodes["group"].unique())
        task = bar.add_task("bootstrap", total=1 + len(groups), stats="families")
        families = family_table(
            episodes, by=by, metric_names=metric_names, reps=args.reps, seed=args.seed
        )
        args.out.mkdir(parents=True, exist_ok=True)
        written = [args.out / "families.csv"]
        families.to_csv(written[0], index=False)
        bar.advance(task)

        paired, skipped = [], []
        for group in groups:
            bar.update(task, stats=f"variants · {group}")
            found = paired_families(
                episodes[episodes["group"] == group], args.a, args.b
            )
            if not found:
                skipped.append(f"{group}: no family has both variants")
            else:
                try:
                    paired.append(
                        variant_differences(
                            episodes[
                                (episodes["group"] == group)
                                & episodes["family"].isin(found)
                            ],
                            a=args.a,
                            b=args.b,
                            metric_names=metric_names,
                            reps=args.reps,
                            seed=args.seed,
                        )
                    )
                except ValueError as error:
                    skipped.append(str(error))
            bar.advance(task)

    differences = pd.concat(paired, ignore_index=True) if paired else None
    if differences is not None:
        written.append(args.out / "variants.csv")
        differences.to_csv(written[1], index=False)

    for group in sorted(families["group"].unique()):
        rows = families[families["group"] == group]
        by_episode = rows.iloc[0]["uncertainty"] == OVER_EPISODES
        shows = "mean [95% CI] over episodes" if by_episode else "mean ± std over seeds"
        cell = style.mean_interval if by_episode else style.mean_std
        style.section(console, group, f"per {' × '.join(by)} · {shows}")
        out = style.detail_table(
            *[(column.capitalize(), "left") for column in by],
            *[(style.column(m, stacked=True), "right") for m in metric_names],
        )
        tasks = list(dict.fromkeys(rows["task"]))
        for column, values in zip(
            out.columns,
            zip(*(t.split("/") for t in tasks if t != FAMILY_MEAN), strict=False),
            strict=False,
        ):
            column.min_width = max(len(v) for v in values)
        for task_name in tasks:
            cells = rows[rows["task"] == task_name].set_index("metric")
            values = [
                cell(m, cells.loc[m], bare=True, stacked=True) for m in metric_names
            ]
            if task_name == FAMILY_MEAN:
                out.add_section()
            out.add_row(*_split(task_name, by), *values)
        console.print(out)
        if by_episode:
            console.print(EPISODE_INTERVALS)
        elif rows.iloc[0]["seeds"] == 1:
            console.print(ONE_SEED)

        if differences is None:
            continue
        rows = differences[differences["group"] == group]
        if rows.empty:
            continue
        pairing = "over episodes, unpaired" if by_episode else "paired by seed"
        style.section(
            console, group, f"{args.a} − {args.b} · {pairing} · mean [95% CI]"
        )
        families_seen = list(dict.fromkeys(rows["family"]))
        out = style.detail_table(
            ("Δ Metric", "left"),
            ("", "center"),
            *[("mean" if f == FAMILY_MEAN else f, "right") for f in families_seen],
        )
        names = {
            m: style.column(m, delta=True).rsplit(" ", 1)[0].removeprefix("Δ ")
            for m in metric_names
        }
        style.keep_first_column(out, max(map(len, names.values())))
        for index, metric in enumerate(metric_names):
            cells = rows[rows["metric"] == metric].set_index("family")
            if index:
                out.add_row()
            out.add_row(
                names[metric],
                style.arrow(metric),
                *[_difference(metric, cells.loc[f]) for f in families_seen],
            )
        console.print(out)
        console.print(
            "  [dim]green / red: the CI excludes 0 and "
            f"{args.a} is better / worse than {args.b}[/dim]"
        )

    if skipped:
        console.print()
        for reason in skipped:
            style.warning(console, f"variant differences skipped for {reason}")
    console.print()
    style.saved(console, written)
    console.print(f"  [dim]Done in {time.perf_counter() - started:.1f}s[/dim]\n")
