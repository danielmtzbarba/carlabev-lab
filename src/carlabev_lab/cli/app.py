"""Command table for the refactored CLI. Adding a command means adding a row."""

import importlib
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    help: str
    phase: int
    target: str | None = None


COMMANDS: dict[str, Command] = {
    "config list": Command(
        "List studies and experiments",
        1,
        "carlabev_lab.cli.config_commands:list_studies",
    ),
    "config show": Command(
        "Print a resolved run specification", 1, "carlabev_lab.cli.config_commands:show"
    ),
    "config validate": Command(
        "Validate every study against the simulator",
        1,
        "carlabev_lab.cli.config_commands:validate",
    ),
    "train": Command(
        "Train or resume one experiment and seed", 2, "carlabev_lab.cli.train:main"
    ),
    "eval": Command(
        "Evaluate a policy and write one row per episode",
        2,
        "carlabev_lab.cli.evaluate:main",
    ),
    "eval policy": Command(
        "Evaluate a policy without a checkpoint (autopilot)",
        2,
        "carlabev_lab.cli.evaluate:policy",
    ),
    "report aggregate": Command(
        "Statistics across seeds from episode files (own or external)",
        2,
        "carlabev_lab.cli.report:aggregate",
    ),
    "report tables": Command(
        "Per-family tables and paired variant differences",
        2,
        "carlabev_lab.cli.report:tables",
    ),
    "report curves": Command("Export learning curves and convergence", 3),
    "scene build": Command(
        "Build a scene library with splits", 3, "carlabev_lab.cli.scene:build"
    ),
    "scene merge": Command(
        "Merge scene-library shards and manifests", 3, "carlabev_lab.cli.scene:merge"
    ),
    "scene verify": Command(
        "Check split disjointness and replay", 3, "carlabev_lab.cli.scene:verify"
    ),
    "scene freeze": Command(
        "Version and lock a scene library", 3, "carlabev_lab.cli.scene:freeze"
    ),
    "data record": Command(
        "Record rollouts and reference actions",
        3,
        "carlabev_lab.cli.data:record",
    ),
    "data stats": Command(
        "Summarise a recorded dataset", 3, "carlabev_lab.cli.data_stats:stats"
    ),
    "tune run": Command(
        "Search hyperparameters on tuning seeds and scenes",
        3,
        "carlabev_lab.cli.tune:run",
    ),
    "tune freeze": Command(
        "Export the best trial's hyperparameters", 3, "carlabev_lab.cli.tune:freeze"
    ),
    "bench throughput": Command("Measure steps per second by level", 3),
    "validate": Command(
        "Run end-to-end validation checks (env, cache, vector, resume, eval, algo)",
        3,
        "carlabev_lab.cli.validate:main",
    ),
    "validate show": Command(
        "Render a saved validation_report.json in the terminal",
        3,
        "carlabev_lab.cli.validate:show",
    ),
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    rows = [
        f"  drl {name:<{width}}  {command.help}" for name, command in COMMANDS.items()
    ]
    return "Usage:\n" + "\n".join(rows)


def resolve(argv: list[str]) -> tuple[str, list[str]]:
    for size in (2, 1):
        name = " ".join(argv[:size])
        if len(argv) >= size and name in COMMANDS:
            return name, argv[size:]
    raise SystemExit(f"Unknown command: {' '.join(argv)}\n\n{usage()}")


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in {"-h", "--help"}:
        print(usage())
        return
    name, rest = resolve(args)
    command = COMMANDS[name]
    if command.target is None:
        raise SystemExit(f"drl {name}: not implemented yet (phase {command.phase})")
    module, function = command.target.split(":")
    # The installed script passes main's result to sys.exit, which takes any
    # object for a failure: what commands return is only for Python callers.
    getattr(importlib.import_module(module), function)(rest)


if __name__ == "__main__":
    main()
