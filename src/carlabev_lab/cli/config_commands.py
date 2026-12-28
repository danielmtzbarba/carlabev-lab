import argparse
from itertools import product
from pathlib import Path

import yaml

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.core.algorithm import FROM_DATASET
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.spec import RunSpec
from carlabev_lab.envs.actions import final_action_space
from carlabev_lab.envs.factory import env_config
from carlabev_lab.envs.protocols import PROTOCOLS, build_protocol
from carlabev_lab.metrics.aggregate import tuning_objectives
from carlabev_lab.tracking.seeding import SEED_NAMESPACES

DEFAULT_STUDIES = Path("configs/studies")


def _parse(argv: list[str], prog: str, *positional: str):
    parser = argparse.ArgumentParser(prog=f"drl config {prog}")
    for name in positional:
        parser.add_argument(name)
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    args = parser.parse_args(argv)
    return args, load_studies(args.studies)


TUNING_CHECK_ENVS = 14
"""Environments the budget of a tuning study is checked for (the cluster's);
drl tune run checks again with the real number."""
MAX_BUDGET_COMBINATIONS = 10_000


def _values(search) -> list:
    """Values of a discrete range, or the bounds of a continuous one."""
    if search.type == "categorical":
        return list(search.choices)
    if search.type == "int":
        return list(range(search.low, search.high + 1))
    return [search.low, search.high]


def check_tuning(spec: RunSpec, algorithm, num_envs: int = TUNING_CHECK_ENVS) -> None:
    """Fail if a tuning block could propose a configuration the learner would
    reject, optimise an unknown metric, or miss its budget."""
    tuning = spec.tuning
    if algorithm.learns_from == FROM_DATASET:
        raise ValueError(
            f"drl tune does not support {spec.algorithm.name}, which learns from a "
            "dataset: fix its settings with pilot runs on tuning seeds"
        )
    objectives = tuning_objectives()
    if tuning.objective not in objectives:
        raise ValueError(
            f"tuning.objective {tuning.objective!r} is not a metric the evaluation "
            f"reports with a known direction; use one of {list(objectives)}"
        )
    if tuning.seeds_per_trial > len(SEED_NAMESPACES["tuning"]):
        raise ValueError("tuning.seeds_per_trial exceeds the tuning seed range")
    base = dict(spec.algorithm.params) | {"total_timesteps": tuning.budget}
    fields = algorithm.Params.model_fields
    for name, search in tuning.space.items():
        if name not in fields:
            raise ValueError(
                f"tuning.space: {spec.algorithm.name} has no parameter {name!r}"
            )
        for value in (
            (search.low, search.high)
            if search.type != "categorical"
            else search.choices
        ):
            try:
                algorithm.Params.model_validate(base | {name: value})
            except ValueError as error:
                raise ValueError(
                    f"tuning.space.{name}: {spec.algorithm.name} rejects {value!r}: {error}"
                ) from None
    # The budget must be exact whatever discrete values a trial draws.
    discrete = {n: _values(s) for n, s in tuning.space.items() if s.type != "float"}
    combinations = 1
    for values in discrete.values():
        combinations *= len(values)
    if combinations > MAX_BUDGET_COMBINATIONS:
        raise ValueError(
            f"{combinations:,} combinations of discrete values: too many to check "
            "the budget; use categorical choices for parameters that set the "
            "update cycle"
        )
    for combination in product(*discrete.values()):
        chosen = dict(zip(discrete, combination, strict=True))
        params = algorithm.Params.model_validate(base | chosen)
        unit = algorithm.budget_unit(params, num_envs)
        if tuning.budget % unit:
            raise ValueError(
                f"tuning.budget {tuning.budget:,} is not a multiple of {unit:,} "
                f"environment steps with {num_envs} envs for {chosen}"
            )


def check(spec: RunSpec, num_envs: int = TUNING_CHECK_ENVS) -> list[str]:
    """Fail if the simulator or a protocol would reject the specification.

    Returns the scene-library manifests that are not built here; their
    protocols are checked by parameters only.

    A tuning budget is checked for ``num_envs`` environments (the cluster's
    by default; drl tune run passes the number it runs with).
    """
    env_config(spec.env)
    algorithm = ALGORITHMS.get(spec.algorithm.name)
    params = algorithm.Params.model_validate(spec.algorithm.params)
    kind, size = final_action_space(spec.env)
    if kind not in algorithm.action_spaces:
        raise ValueError(
            f"{spec.algorithm.name} needs a {' or '.join(algorithm.action_spaces)} "
            f"action space; this one is {kind} ({size} after wrappers)"
        )
    if spec.tuning is not None:
        check_tuning(spec, algorithm, num_envs=num_envs)
    head = getattr(params, "continuous_head", None)
    if head is not None:
        if head == "beta" and kind != "continuous":
            raise ValueError("continuous_head=beta needs a continuous action space")
        if head == "squashed_gaussian" and kind == "continuous" and size != 3:
            raise ValueError(
                "continuous_head=squashed_gaussian is for (gas, steer, brake); "
                f"this action space has {size} dimensions: use continuous_head=beta"
            )
    unbuilt = []
    for ref in (spec.train, *spec.eval.protocols):
        manifest = ref.params.get("manifest") if ref.name == "library" else None
        if manifest is not None and not Path(manifest).is_file():
            # Scene libraries are built on the cluster; without one, check the
            # protocol's parameters only.
            PROTOCOLS.get(ref.name).Params.model_validate(ref.params)
            unbuilt.append(manifest)
            continue
        protocol = build_protocol(ref, seed=0, key=spec.study_id, num_envs=2)
        protocol.reset_args([True, True])
    return unbuilt


def list_studies(argv: list[str]) -> None:
    _, studies = _parse(argv, "list")
    for study_id, specs in studies.items():
        print(f"{study_id}: {', '.join(specs)}")


def show(argv: list[str]) -> None:
    args, studies = _parse(argv, "show", "study", "experiment")
    try:
        spec = studies[args.study][args.experiment]
    except KeyError:
        raise SystemExit(f"Unknown experiment {args.study}/{args.experiment}") from None
    print(yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False), end="")


def validate(argv: list[str]) -> None:
    _, studies = _parse(argv, "validate")
    failures, unbuilt = [], {}
    for study_id, specs in studies.items():
        for name, spec in specs.items():
            try:
                for manifest in set(check(spec)):
                    unbuilt.setdefault(manifest, []).append(f"{study_id}/{name}")
            except (ValueError, KeyError) as error:
                failures.append(f"{study_id}/{name}: {error}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{sum(map(len, studies.values()))} experiments valid")
    for manifest, names in unbuilt.items():
        print(
            f"  {len(names)} checked without their scene library "
            f"({manifest} is not built here)"
        )
