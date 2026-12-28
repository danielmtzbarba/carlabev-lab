"""`drl data stats`: what a recorded dataset contains."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console

from carlabev_lab.cli import style
from carlabev_lab.data.demonstrations import RecordedDataset, read_dataset
from carlabev_lab.envs.actions import action_table, played_controls
from carlabev_lab.evaluation.storage import read_episodes
from carlabev_lab.metrics import demonstrations as metrics
from carlabev_lab.metrics.aggregate import invalid_mask

TOP_ACTIONS = 8
COMPONENTS = {
    2: (("steer", -1.0, 1.0), ("acceleration", -1.0, 1.0)),
    3: (("gas", 0.0, 1.0), ("steer", -1.0, 1.0), ("brake", 0.0, 1.0)),
}


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl data stats")
    parser.add_argument("dataset", type=Path, help="a folder of drl data record")
    parser.add_argument(
        "--reference",
        type=Path,
        help="the expert's episodes of drl eval policy, e.g. on the tuning split",
    )
    parser.add_argument("--out", type=Path, help="also write CSV and JSON here")
    return parser.parse_args(argv)


def dataset_statistics(
    recorded: RecordedDataset, reference: pd.DataFrame | None = None
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """The summary and the tables `drl data stats` prints and writes."""
    episodes, settings = recorded.episodes, recorded.settings
    covered = metrics.coverage(episodes)
    total = covered.iloc[-1].drop(["suite", "family", "profile", "variant"])

    of = recorded.steps["episode"]
    valid = np.isin(of, metrics.select_episodes(episodes, "all"))
    successful = np.isin(of, metrics.select_episodes(episodes, "successful"))[valid]
    labels = recorded.steps["expert_action"][valid]
    profile, size = settings["env"]["action_profile_id"], settings["action_space"]
    if size["kind"] == "discrete":
        table = action_table(profile)
        if len(table) != size["size"]:
            raise ValueError(
                f"{profile} has {len(table)} actions in this simulator, but "
                f"{size['size']} in the dataset"
            )
        actions = metrics.action_shares(labels, table, successful)
        most_common = float(actions["share"].max())
    else:
        components = COMPONENTS[labels.shape[1]]
        actions = metrics.action_bins(labels, components, successful)
        most_common = None
    braking = played_controls(profile, labels)[:, 2] > 0
    constraints = metrics.constraint_shares(
        recorded.steps["expert_constraint"][valid], braking, successful
    )

    summary = {
        "dataset": str(recorded.root),
        "study": settings["study"],
        "experiment": settings["experiment"],
        "expert": settings["expert"]["policy"],
        "action_profile_id": profile,
        "complete": recorded.complete,
        "preliminary": settings["preliminary"],
        "planned_episodes": len(settings["positions"]),
        "invalid_episodes": int(invalid_mask(episodes).sum()),
        **{k: v.item() if hasattr(v, "item") else v for k, v in total.items()},
        "braking_share": float(braking.mean()),
        "most_common_action_share": most_common,
        "simulator": settings["simulator"],
        "library": settings["library"],
    }
    # Part of a recording is not comparable: shards follow the library's order,
    # which lists one profile after another.
    if reference is not None and recorded.complete:
        difference, ours, theirs = metrics.success_difference(episodes, reference)
        summary["reference"] = {
            "success_dataset": ours,
            "success_reference": theirs,
            "difference": difference.point,
            "ci_low": difference.low,
            "ci_high": difference.high,
            "interval": difference.method,
        }
    tables = {"coverage": covered, "constraints": constraints, "actions": actions}
    return summary, tables


def _percent(number: float) -> str:
    return style.value("success", number, bare=True)


def _show_coverage(console: Console, covered: pd.DataFrame) -> None:
    style.section(console, "coverage", "valid episodes · success with Wilson 95% CI")
    body = covered.iloc[:-1]
    # Only the columns that tell rows apart, so the table fits a terminal.
    names = [c for c in ("suite", "family", "variant") if body[c].nunique() > 1]
    names.append("profile")
    table = style.detail_table(
        *[(name.capitalize(), "left") for name in names],
        ("Episodes", "right"),
        ("Decisions", "right"),
        ("Hours", "right"),
        ("Success %", "right"),
        ("Coll. %", "right"),
    )
    for index, (_, row) in enumerate(covered.iterrows()):
        last = index == len(body)
        if last:
            table.add_section()
            cells = ["[bold]total[/bold]"] + [""] * (len(names) - 1)
        else:
            cells = [row[name] or "[dim]—[/dim]" for name in names]
        success = style.interval(
            "success",
            row["success"],
            row["success_ci_low"],
            row["success_ci_high"],
            bare=True,
        )
        table.add_row(
            *cells,
            f"{row['episodes']:,}",
            f"{row['transitions']:,}",
            f"{row['hours']:.2f}",
            success,
            _percent(row["collision"]),
        )
    console.print(table)


def _show_constraints(console: Console, constraints: pd.DataFrame) -> None:
    style.section(console, "expert constraints", "% of decisions")
    table = style.detail_table(
        ("Constraint", "left"),
        ("Active", "right"),
        ("and brakes", "right"),
        ("Active, successful only", "right"),
        ("and brakes", "right"),
    )
    for row in constraints.itertuples():
        table.add_row(
            row.constraint,
            _percent(row.share),
            _percent(row.braking_share),
            _percent(row.share_successful),
            _percent(row.braking_share_successful),
        )
    console.print(table)


def _show_actions(console: Console, actions: pd.DataFrame) -> None:
    if "component" in actions:
        style.section(console, "expert actions", "% of decisions, per component")
        table = style.detail_table(
            ("Component", "left"),
            ("From", "right"),
            ("To", "right"),
            ("All", "right"),
            ("Successful only", "right"),
        )
        for row in actions.itertuples():
            table.add_row(
                row.component,
                f"{row.low:+.1f}",
                f"{row.high:+.1f}",
                _percent(row.share),
                _percent(row.share_successful),
            )
        console.print(table)
        return
    used = int((actions["decisions"] > 0).sum())
    style.section(
        console,
        "expert actions",
        f"% of decisions · {used} of {len(actions)} actions used",
    )
    table = style.detail_table(
        ("Action", "right"),
        ("Gas", "right"),
        ("Steer", "right"),
        ("Brake", "right"),
        ("All", "right"),
        ("Successful only", "right"),
    )
    ranked = actions.sort_values("decisions", ascending=False, kind="stable")
    for row in ranked.head(TOP_ACTIONS).itertuples():
        table.add_row(
            str(row.action),
            f"{row.gas:.1f}",
            f"{row.steer:+.1f}",
            f"{row.brake:.1f}",
            _percent(row.share),
            _percent(row.share_successful),
        )
    if rest := ranked.iloc[TOP_ACTIONS:].to_dict("records"):
        table.add_row(
            *("others", "", "", ""),
            _percent(sum(row["share"] for row in rest)),
            _percent(sum(row["share_successful"] for row in rest)),
        )
    console.print(table)


def _show(console: Console, summary: dict, tables: dict[str, pd.DataFrame]) -> None:
    lines = {
        "Dataset": summary["dataset"],
        "Recorded from": f"{summary['study']}/{summary['experiment']}, train split",
        "Expert": f"{summary['expert']} on {summary['action_profile_id']}",
        "Size": (
            f"{summary['episodes']:,} episodes  |  {summary['transitions']:,} "
            f"decisions  |  {summary['hours']:.2f} h  |  {summary['km']:.1f} km"
        ),
        "Successful only": (
            f"{summary['successful_episodes']:,} episodes  |  "
            f"{summary['successful_transitions']:,} decisions"
        ),
        "Expert brakes": f"{_percent(summary['braking_share'])}% of decisions",
    }
    if (share := summary["most_common_action_share"]) is not None:
        lines["Most common action"] = f"{_percent(share)}% of decisions"
    style.header(console, "CarlaBEV Data · Stats", lines)
    if not summary["complete"]:
        style.warning(
            console,
            f"still incomplete: {summary['episodes'] + summary['invalid_episodes']:,} "
            f"of {summary['planned_episodes']:,} episodes so far, in the library's "
            "order (profile by profile), so no share here is representative yet",
        )
    if summary["preliminary"]:
        style.warning(
            console, "preliminary: library not frozen, or simulator commit unknown"
        )
    if summary["invalid_episodes"]:
        style.warning(
            console, f"{summary['invalid_episodes']} invalid episode(s) left out"
        )
    if summary["scenes"] < summary["episodes"]:
        style.warning(
            console,
            f"{summary['episodes']:,} episodes of {summary['scenes']:,} scenes: "
            "repeats are not independent, so the intervals are too narrow",
        )
    _show_coverage(console, tables["coverage"])
    _show_constraints(console, tables["constraints"])
    _show_actions(console, tables["actions"])
    if reference := summary.get("reference"):
        style.section(console, "expert check", "success, mean over profiles")
        points = [100 * reference[k] for k in ("difference", "ci_low", "ci_high")]
        console.print(
            f"  dataset {_percent(reference['success_dataset'])}%  |  reference "
            f"{_percent(reference['success_reference'])}%  |  difference "
            f"{points[0]:+.1f} points [{points[1]:+.1f}, {points[2]:+.1f}]"
        )


def stats(argv: list[str]) -> None:
    args = parse(argv)
    if args.reference is not None and not args.reference.is_file():
        raise SystemExit(f"No episode file at {args.reference}")
    try:
        recorded = read_dataset(args.dataset, read_episodes, allow_incomplete=True)
        reference = read_episodes(args.reference) if args.reference else None
        summary, tables = dataset_statistics(recorded, reference)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    console = Console()
    _show(console, summary, tables)
    if reference is not None and not recorded.complete:
        style.warning(console, "--reference is compared once the recording finishes")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        written = []
        for name, table in tables.items():
            written.append(args.out / f"{name}.csv")
            table.to_csv(written[-1], index=False)
        written.append(args.out / "summary.json")
        written[-1].write_text(json.dumps(summary, indent=2) + "\n")
        style.saved(console, written)
