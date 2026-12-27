import argparse
from pathlib import Path

import yaml

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.spec import RunSpec
from carlabev_lab.envs.actions import final_action_space
from carlabev_lab.envs.factory import env_config
from carlabev_lab.envs.protocols import PROTOCOLS, build_protocol

DEFAULT_STUDIES = Path("configs/studies")


def _parse(argv: list[str], prog: str, *positional: str):
    parser = argparse.ArgumentParser(prog=f"drl config {prog}")
    for name in positional:
        parser.add_argument(name)
    parser.add_argument("--studies", type=Path, default=DEFAULT_STUDIES)
    args = parser.parse_args(argv)
    return args, load_studies(args.studies)


def check(spec: RunSpec) -> list[str]:
    """Fail if the simulator or a protocol would reject the specification.

    Returns the scene-library manifests that are not built here; their
    protocols are checked by parameters only.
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
