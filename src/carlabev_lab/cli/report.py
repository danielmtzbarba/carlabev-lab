import argparse
from pathlib import Path

import pandas as pd

from carlabev_lab.evaluation.storage import read_episodes
from carlabev_lab.metrics.aggregate import (
    invalid_mask,
    probability_of_improvement,
    summarise,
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
    if not frames:
        raise SystemExit(f"No {name}.parquet or {name}.csv under {runs}")
    return pd.concat(frames, ignore_index=True)


def aggregate(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="drl report aggregate")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--name", default="eval")
    parser.add_argument("--reps", type=int, default=50_000)
    parser.add_argument("--out", type=Path, default=Path("results/summary.csv"))
    parser.add_argument(
        "--compare", nargs=2, metavar=("A", "B"), help="probability that A beats B"
    )
    args = parser.parse_args(argv)
    episodes = load_episodes(args.runs, args.name)
    invalid = episodes[invalid_mask(episodes)]
    if len(invalid):
        reasons = invalid["invalid_reason"].value_counts().to_dict()
        print(f"Warning: {len(invalid)} invalid episode(s) left out: {reasons}")
    table = summarise(episodes, reps=args.reps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False, float_format="%.3f"))
    if args.compare:
        point, low, high = probability_of_improvement(
            episodes, *args.compare, reps=args.reps
        )
        print(f"P({args.compare[0]} > {args.compare[1]}) success: ", end="")
        print(f"{point:.3f} [{low:.3f}, {high:.3f}]")
