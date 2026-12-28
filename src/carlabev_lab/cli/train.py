import argparse
import hashlib
from collections.abc import Callable
from contextlib import closing, nullcontext
from pathlib import Path

import torch
import yaml

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.cli.config_commands import DEFAULT_STUDIES
from carlabev_lab.cli.demonstrations import (
    describe,
    load_training_demonstrations,
    recorded_by_another_simulator,
)
from carlabev_lab.cli.session import default_eval_count, evaluate_to_file, pick_device
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.spec import RunSpec
from carlabev_lab.core.algorithm import FROM_DATASET, TrainContext
from carlabev_lab.envs.actions import final_action_space
from carlabev_lab.envs.factory import build_vector_env, replay_frame_stack
from carlabev_lab.envs.protocols import build_protocol
from carlabev_lab.metrics.aggregate import summarize_eval_records
from carlabev_lab.tracking.provenance import write_provenance
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.seeding import seed_everything, validate_seed
from carlabev_lab.tracking.sinks import JsonLines, JsonLinesTable, TensorBoard
from carlabev_lab.training.callbacks import Checkpoint, Evaluation, Logging
from carlabev_lab.training.runner import train


def override(spec: RunSpec, assignments: list[str]) -> RunSpec:
    """Apply `a.b.c=value` settings; the result is validated again."""
    data = spec.model_dump()
    for assignment in assignments:
        path, _, value = assignment.partition("=")
        *parents, leaf = path.split(".")
        target = data
        for key in parents:
            target = target[key]
        target[leaf] = yaml.safe_load(value)
    return RunSpec.model_validate(data)


def check_budget(algorithm_class, params, num_envs: int) -> None:
    """Refuse a budget the learner would round: compared learners given the
    same `total_timesteps` must train for exactly that many steps."""
    unit = algorithm_class.budget_unit(params, num_envs)
    total = params.total_timesteps
    if total % unit:
        lower, upper = total // unit * unit, (total // unit + 1) * unit
        raise SystemExit(
            f"total_timesteps={total:,} is not a multiple of {unit:,} environment "
            f"steps per update cycle with {num_envs} envs, so the run would stop "
            f"elsewhere. Use {lower:,} or {upper:,} "
            "(e.g. --set algorithm.params.total_timesteps=...)."
        )


def load_hparams(path: Path) -> dict:
    """A frozen hyperparameter file and its hash, for the run's record."""
    document = yaml.safe_load(path.read_text())
    return {
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "algorithm": document["algorithm"],
        "params": document["params"],
        "study": document.get("study"),
        "trial": document.get("trial"),
    }


def apply_hparams(spec: RunSpec, frozen: dict) -> RunSpec:
    """The study's run with the frozen parameters; the result is validated again."""
    if frozen["algorithm"] != spec.algorithm.name:
        raise SystemExit(
            f"{frozen['file']} holds {frozen['algorithm']} parameters; this "
            f"experiment trains {spec.algorithm.name}"
        )
    document = spec.model_dump()
    document["algorithm"]["params"] = {**spec.algorithm.params, **frozen["params"]}
    return RunSpec.model_validate(document)


def checkpoint_interval(
    requested: int | None, saved: dict | None, algorithm_class
) -> int:
    """Steps between checkpoints. Saving one restarts the episodes, so the
    interval is part of a run: a resumed run keeps the one it was created with."""
    recorded = (saved or {}).get("checkpoint_every")
    if recorded is not None:
        if requested is not None and requested != recorded:
            raise SystemExit(
                f"This run checkpoints every {recorded:,} steps; resuming with "
                f"{requested:,} would change it. Drop --checkpoint-every."
            )
        return recorded
    return requested if requested is not None else algorithm_class.checkpoint_every


KEPT_ON_RESUME = ("deterministic", "eval_every", "eval_episodes", "final_eval_episodes")


def run_options(
    args: argparse.Namespace, spec: RunSpec, algorithm_class, saved: dict | None
) -> dict:
    """The options a run is created with and keeps when resumed. Only the number
    of evaluation envs may change then, as it changes no result."""
    if saved is not None and "eval_every" in saved:
        for name in KEPT_ON_RESUME:
            given = getattr(args, name)
            if given is not None and given != saved[name]:
                flag = f"--{name.replace('_', '-')}"
                raise SystemExit(
                    f"This run was created with {name}={saved[name]}; resuming "
                    f"with {flag} would change it: resume it without that option"
                )
        options = {name: saved[name] for name in (*KEPT_ON_RESUME, "eval_envs")}
        if args.eval_envs is not None:
            options["eval_envs"] = args.eval_envs
        return options
    if saved is not None:
        print(
            "warning: this run does not record its evaluation options or "
            "--deterministic: give the ones it was started with"
        )
    periodic = default_eval_count(spec, args.eval_episodes)
    final = args.final_eval_episodes
    every = args.eval_every
    return {
        "deterministic": bool(args.deterministic),
        "eval_every": algorithm_class.eval_every if every is None else every,
        "eval_episodes": periodic,
        "final_eval_episodes": periodic if final is None else final,
        "eval_envs": 4 if args.eval_envs is None else args.eval_envs,
    }


def training_dataset(
    args: argparse.Namespace, spec: RunSpec, algorithm_class, saved: dict | None
):
    """The demonstrations the run learns from and what it records of them, or
    ``(None, None)`` for a learner that drives. Called before anything is created."""
    name = spec.algorithm.name
    if algorithm_class.learns_from != FROM_DATASET:
        if args.dataset is not None or args.dataset_episodes is not None:
            raise SystemExit(
                f"{name} learns by driving in training envs: it takes no --dataset"
            )
        return None, None
    kind, _ = final_action_space(spec.env)
    if kind not in algorithm_class.action_spaces:
        raise SystemExit(
            f"{name} needs a {' or '.join(algorithm_class.action_spaces)} action "
            f"space; this experiment's is {kind}"
        )
    earlier = (saved or {}).get("dataset")
    root, episodes = args.dataset, args.dataset_episodes
    if earlier is not None:
        root = root or Path(earlier["path"])  # it may have moved: --dataset says
        if episodes is not None and episodes != earlier["requested_episodes"]:
            raise SystemExit(
                "This run was created with another --dataset-episodes; resume it "
                "without that option"
            )
        episodes = earlier["requested_episodes"]
    if root is None:
        raise SystemExit(
            f"{name} learns from demonstrations: pass --dataset DIR (record one "
            f"with drl data record {spec.study_id} {spec.experiment} --out DIR)"
        )
    try:
        data = load_training_demonstrations(root, episodes=episodes, spec=spec)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    if earlier is not None and data.fingerprint != earlier["fingerprint"]:
        raise SystemExit(
            f"{root} is not the dataset this run learned from: resume it on the "
            "same demonstrations"
        )
    print(
        f"dataset {root}: {len(data.positions):,} successful episodes, "
        f"{len(data):,} decisions"
    )
    if data.settings["preliminary"]:
        print("warning: the dataset is preliminary (see its manifest)")
    if recorded_by_another_simulator(data):
        print(
            "warning: the dataset was recorded by another simulator source than "
            "the one installed, which evaluates the policy"
        )
    threads = torch.get_num_threads()
    if earlier is not None:
        if threads != saved["torch_threads"]:
            print(
                f"warning: resumed with {threads} torch threads, started with "
                f"{saved['torch_threads']}: on a CPU the weights will differ from "
                "an uninterrupted run's"
            )
        return data, earlier
    return data, describe(root, data, episodes)


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drl train")
    parser.add_argument("study")
    parser.add_argument("experiment")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-envs", type=int, help="default: 14; a resumed run keeps its own"
    )
    parser.add_argument(
        "--eval-envs", type=int, help="default: 4, or the resumed run's"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=None,
        help="deterministic torch operations; a resumed run keeps its setting",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--hparams",
        type=Path,
        help="frozen hyperparameters (drl tune freeze) merged into algorithm.params",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="demonstrations (drl data record) for a learner that learns from "
        "them, such as bc; refused for learners that drive",
    )
    parser.add_argument(
        "--dataset-episodes",
        type=int,
        help="learn from this many of the dataset's successful episodes, spread "
        "over its profiles (default: all of them)",
    )
    parser.add_argument("--name", help="suffix for the run folder, e.g. with --set")
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        help="steps between checkpoints (default: the learner's); "
        "recorded with the run, as checkpoints restart the episodes",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        help="steps between evaluations (default: 1,000,000 environment steps; "
        "bc: 10,000 gradient steps)",
    )
    parser.add_argument("--eval-episodes", type=int, help="default: from the study")
    parser.add_argument(
        "--final-eval-episodes", type=int, help="default: --eval-episodes"
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse(argv)
    spec = load_studies(args.studies)[args.study][args.experiment]
    if args.name:
        spec = spec.model_copy(update={"experiment": f"{spec.experiment}-{args.name}"})
    spec = override(spec, args.set)
    frozen = load_hparams(args.hparams) if args.hparams else None
    if frozen is not None:
        spec = apply_hparams(spec, frozen)
    # Checked before anything is created: the study fixes the seed range.
    validate_seed(args.seed, spec.seed_namespace)
    run = RunDirectory.for_run(args.runs, spec, args.seed)
    num_envs = 14 if args.num_envs is None else args.num_envs
    saved = None

    if args.resume:
        if not run.config.is_file():
            raise SystemExit(f"No run to resume at {run.root}")
        saved = yaml.safe_load(run.config.read_text())
        spec, num_envs = RunSpec.model_validate(saved["spec"]), saved["num_envs"]
        if args.set:
            asked = override(spec, args.set)
            if frozen is not None:
                asked = apply_hparams(asked, frozen)
            if asked != spec:
                raise SystemExit(
                    "--set would change this run: resume it without --set (its "
                    "settings are in its config.yaml), or start one with another "
                    "--name"
                )
        if args.num_envs is not None and args.num_envs != num_envs:
            # Not refused: the Slurm script passes the CPUs of each submission.
            print(f"resuming with the run's {num_envs} envs, not {args.num_envs}")
        recorded = (saved.get("hparams") or {}).get("sha256")
        if frozen is not None and frozen["sha256"] != recorded:
            raise SystemExit(
                "This run was created with other hyperparameters; resume it "
                "without --hparams (its parameters are in its config.yaml)"
            )
    elif args.set and not args.name:
        raise SystemExit("--set changes the experiment: give the run a --name")
    elif run.root.exists():
        raise SystemExit(
            f"{run.root} already exists: continue it with --resume, or give "
            "another --name"
        )

    device = pick_device(args.device)
    algorithm_class = ALGORITHMS.get(spec.algorithm.name)
    params = algorithm_class.Params.model_validate(spec.algorithm.params)
    checkpoint_every = checkpoint_interval(
        args.checkpoint_every, saved, algorithm_class
    )
    options = run_options(args, spec, algorithm_class, saved)
    if args.resume and run.finished:
        # Resubmitting a job array must not evaluate a finished run again: that
        # would replace its result, on the eval split for claim runs.
        print(
            f"{run.root} has already finished: nothing to do "
            "(drl eval --name NAME evaluates it again, into another file)"
        )
        return
    data, learned_from = training_dataset(args, spec, algorithm_class, saved)
    if not args.resume:
        check_budget(algorithm_class, params, num_envs)
        run.create(
            spec,
            args.seed,
            repo=Path.cwd(),
            num_envs=num_envs,
            checkpoint_every=checkpoint_every,
            **options,
            **({"hparams": frozen} if frozen is not None else {}),
            **(
                {"dataset": learned_from, "torch_threads": torch.get_num_threads()}
                if data is not None
                else {}
            ),
        )

    run_training(
        spec,
        args.seed,
        run,
        algorithm_class=algorithm_class,
        params=params,
        device=device,
        deterministic=options["deterministic"],
        num_envs=num_envs,
        eval_envs=options["eval_envs"],
        eval_every=options["eval_every"],
        periodic_episodes=options["eval_episodes"],
        final_episodes=options["final_eval_episodes"],
        checkpoint_every=checkpoint_every,
        resume=args.resume,
        dataset=data,
    )


def run_training(
    spec: RunSpec,
    seed: int,
    run: RunDirectory,
    *,
    algorithm_class,
    params,
    device: str,
    num_envs: int,
    eval_envs: int,
    eval_every: int,
    periodic_episodes: int | None,
    final_episodes: int | None,
    checkpoint_every: int,
    deterministic: bool = False,
    resume: bool = False,
    dataset=None,
    on_evaluation: Callable[[int, dict, bool], None] | None = None,
) -> dict[str, float]:
    """Train one run in ``run`` (created, or resumed) and return the summary of
    its final evaluation.

    A learner that learns from a ``dataset`` gets no training envs and no
    training protocol; evaluation is the same for every learner.

    ``on_evaluation(step, summary, finished)`` is called after every periodic
    and the final evaluation; hyperparameter tuning reports and prunes there.
    """
    rng = seed_everything(seed, deterministic=deterministic)
    final: dict[str, float] = {}
    envs = protocol = None
    if algorithm_class.learns_from != FROM_DATASET:
        envs = build_vector_env(spec.env, num_envs=num_envs, seed=seed)
        protocol = build_protocol(
            spec.train,
            seed=seed,
            key=f"{spec.study_id}:train",
            num_envs=num_envs,
        )
    with closing(envs) if envs is not None else nullcontext():
        context = TrainContext(
            rng,
            device,
            envs=envs,
            protocol=protocol,
            dataset=dataset,
            frame_stack=replay_frame_stack(spec.env),
        )
        algorithm = algorithm_class(params, context)
        episodes = JsonLinesTable(run.episodes / "train.jsonl")
        metrics_sink = JsonLines(run.root / "metrics.jsonl")
        if resume:
            # Loaded to the CPU: a replay memory of several GiB must not pass
            # through the GPU; `restore` puts each network on its device.
            last = run.checkpoints / "last.pt"
            if last.is_file():
                state = torch.load(last, map_location="cpu", weights_only=False)
                algorithm.restore(state)
            else:
                # Stopped before its first checkpoint: the same seed and saved
                # configuration give the run it would have been.
                print(f"{run.root} has no checkpoint yet: starting again from step 0")
            episodes.truncate(algorithm.global_step)
            metrics_sink.truncate(algorithm.global_step)
            write_provenance(
                run.root / f"provenance_resume_{algorithm.global_step}.json",
                Path.cwd(),
            )

        sinks = [
            metrics_sink,
            TensorBoard(run.root / "tensorboard"),
        ]

        def periodic_evaluation(learner):
            name = "eval" if learner.finished else f"eval_{learner.global_step}"
            records = evaluate_to_file(
                learner.policy(),
                spec,
                run.episodes / f"{name}.parquet",
                episodes=final_episodes if learner.finished else periodic_episodes,
                num_envs=eval_envs,
                seed=seed,
                step=learner.global_step,
                run_id=f"{spec.study_id}/{spec.experiment}/seed_{seed}",
            )
            summary = summarize_eval_records(records)
            if summary:
                for sink in sinks:
                    sink.log(summary, learner.global_step)
            if learner.finished:
                final.update(summary)
            if on_evaluation is not None:
                on_evaluation(learner.global_step, summary, learner.finished)

        start = algorithm.global_step
        try:
            train(
                algorithm,
                [
                    Logging(sinks, episodes),
                    Evaluation(periodic_evaluation, eval_every, start),
                    Checkpoint(run.checkpoints, checkpoint_every, start),
                ],
            )
        except BaseException:
            # A pruned trial or a crash skips Logging.on_end: close the sinks.
            for sink in sinks:
                sink.close()
            raise
    return final
