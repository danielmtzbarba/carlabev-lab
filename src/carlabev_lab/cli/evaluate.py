import argparse
from pathlib import Path

import yaml

from carlabev_lab.cli.config_commands import DEFAULT_STUDIES
from carlabev_lab.cli.session import default_eval_count, evaluate_to_file, pick_device
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.spec import RunSpec
from carlabev_lab.policies.actor import load_policy


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl eval")
    parser.add_argument("run", type=Path, help="run folder, e.g. runs/s/exp_1/seed_0")
    parser.add_argument("--checkpoint", default="final.pt")
    parser.add_argument("--episodes", type=int, help="default: from the study")
    parser.add_argument("--num-envs", type=int, default=4)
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
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse(argv)
    saved = yaml.safe_load((args.run / "config.yaml").read_text())
    spec = RunSpec.model_validate(saved["spec"])
    if args.suite:
        study, experiment = args.suite.split("/")
        other = load_studies(args.studies)[study][experiment]
        traffic = {"traffic_enabled": other.env.traffic_enabled}
        spec = spec.model_copy(
            update={"env": spec.env.model_copy(update=traffic), "eval": other.eval}
        )
    policy, step = load_policy(
        args.run / "checkpoints" / args.checkpoint,
        device=pick_device(args.device),
        deterministic=spec.eval.policy_mode == "deterministic" and not args.stochastic,
    )
    evaluate_to_file(
        policy,
        spec,
        args.run / "episodes" / f"{args.name}.{args.format}",
        episodes=default_eval_count(spec, args.episodes),
        num_envs=args.num_envs,
        seed=saved["seed"],
        step=step,
        run_id=f"{spec.study_id}/{spec.experiment}/seed_{saved['seed']}",
    )
