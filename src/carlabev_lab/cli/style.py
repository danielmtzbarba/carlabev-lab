"""Shared terminal style for report commands, matching `drl validate`."""

import math
from collections.abc import Mapping
from pathlib import Path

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

from carlabev_lab.metrics.aggregate import LOWER_IS_BETTER, PER_KM

LABELS = {
    "success": "Success",
    "infraction_free": "Infraction-free",
    "route_completed": "Route completed",
    "collision": "Collision",
    "timeout": "Timeout",
    "off_road": "Off-road",
    "out_of_bounds": "Out of bounds",
    "route_completion": "Route completion",
    "driving_score": "Driving Score",
    "comfortable": "Comfortable",
    "collisions_per_km": "Collisions / km",
    "collision_pedestrian_per_km": "  pedestrian / km",
    "collision_vehicle_per_km": "  vehicle / km",
    "collision_layout_per_km": "  layout / km",
}


SHORT = {
    "success": "Success",
    "infraction_free": "No infr.",
    "route_completed": "Completed",
    "collision": "Collision",
    "timeout": "Timeout",
    "off_road": "Off-road",
    "out_of_bounds": "OOB",
    "route_completion": "RC",
    "driving_score": "DS",
    "comfortable": "Comfort",
    "collisions_per_km": "Coll/km",
    "collision_pedestrian_per_km": "Ped/km",
    "collision_vehicle_per_km": "Veh/km",
    "collision_layout_per_km": "Layout/km",
}


def is_rate(metric: str) -> bool:
    return metric not in PER_KM and metric not in ("driving_score", "probability")


def column(metric: str, *, delta: bool = False, stacked: bool = False) -> str:
    """Compact header with the unit, for wide tables whose cells are bare numbers.

    ``stacked`` puts the unit and direction on a second header line.
    """
    unit = (" pp" if delta else " %") if is_rate(metric) else ""
    name = f"{'Δ ' if delta else ''}{SHORT.get(metric, metric)}"
    if stacked:
        return f"{name}\n{unit.strip() or ' '} {arrow(metric)}"
    return f"{name}{unit} {arrow(metric)}"


def label(metric: str) -> str:
    return LABELS.get(metric, metric)


def arrow(metric: str) -> str:
    return "[dim]↓[/dim]" if metric in LOWER_IS_BETTER else "[dim]↑[/dim]"


def value(
    metric: str, number: float, *, signed: bool = False, bare: bool = False
) -> str:
    """Percent for rates; three decimals for scores and probabilities; two per km.

    ``bare`` drops the % sign, for tables that put the unit in the header.
    """
    if number is None or (isinstance(number, float) and math.isnan(number)):
        return "[dim]n/a[/dim]"
    sign = "+" if signed else ""
    if metric in PER_KM:
        return f"{number:{sign}.2f}"
    if not is_rate(metric):
        return f"{number:{sign}.3f}"
    return f"{number * 100:{sign}.1f}{'' if bare else '%'}"


def mean_std(
    metric: str, row: Mapping, *, bare: bool = False, stacked: bool = False
) -> str:
    """``mean ± std``; ``stacked`` puts ``± std`` on a second line."""
    mean = value(metric, row["mean"], bare=bare)
    joint = "\n" if stacked else " "
    return f"{mean}{joint}[dim]± {value(metric, row['std'], bare=bare)}[/dim]"


def interval(
    metric: str,
    point: float,
    low: float,
    high: float,
    *,
    signed=False,
    bare=False,
    stacked=False,
):
    """``point [low, high]``, or the point alone if no interval could be
    computed; ``stacked`` puts the interval on a second line."""
    if math.isnan(point):
        return "[dim]n/a[/dim]"
    joint = "\n" if stacked else " "
    if math.isnan(low) or math.isnan(high):
        shown = value(metric, point, signed=signed, bare=bare)
        return f"{shown}{joint}[dim](no interval)[/dim]"
    inner = ", ".join(value(metric, x, bare=bare) for x in (low, high))
    return (
        f"{value(metric, point, signed=signed, bare=bare)}{joint}[dim][{inner}][/dim]"
    )


def mean_interval(
    metric: str,
    row: Mapping,
    *,
    signed: bool = False,
    bare: bool = False,
    stacked: bool = False,
) -> str:
    """``mean [low, high]``, keeping the mean when no interval could be computed."""
    point, low, high = row["mean"], row["ci_low"], row["ci_high"]
    if math.isnan(low) or math.isnan(high):
        joint = "\n" if stacked else " "
        shown = value(metric, point, signed=signed, bare=bare)
        return f"{shown}{joint}[dim](no interval)[/dim]"
    return interval(metric, point, low, high, signed=signed, bare=bare, stacked=stacked)


def header(console: Console, title: str, lines: Mapping[str, str]) -> None:
    body = "\n".join(f"[bold]{key}:[/bold] {text}" for key, text in lines.items())
    console.print(
        Panel.fit(body, title=f"[bold cyan]{title}[/bold cyan]", border_style="cyan")
    )


def section(console: Console, name: str, subtitle: str) -> None:
    console.print()
    console.rule(f"[bold cyan]{name}[/bold cyan] — {subtitle}", align="left")


def detail_table(*columns: tuple[str, str]) -> Table:
    """Columns as (title, justify); cells do not wrap."""
    table = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan")
    for title, justify in columns:
        table.add_column(title, justify=justify, no_wrap=True)
    return table


def keep_first_column(table: Table, width: int) -> None:
    """Stop the label column from being shrunk when the terminal is narrow."""
    table.columns[0].min_width = width


def summary_table(*columns: tuple[str, str]) -> Table:
    table = Table(box=box.ROUNDED, header_style="bold white", expand=False)
    for title, justify in columns:
        table.add_column(title, justify=justify)
    return table


def warning(console: Console, text: str) -> None:
    console.print(f"  [yellow]warning:[/yellow] {text}")


def saved(console: Console, paths: list[Path]) -> None:
    for path in paths:
        console.print(f"  [dim]Saved -> {path}[/dim]")


def fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


class _SpacedProgress(Progress):
    """Render one blank spacer line above live progress bars without splitting logs."""

    def get_renderable(self):
        return Group(Text(""), super().get_renderable())


def progress(console: Console, *, indent: str = "  ") -> Progress:
    """The live progress bar of every command (the `drl validate` layout)."""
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
