"""Pieces shared by the commands that run an agent."""

from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import torch

from carlabev_lab.config.spec import RunSpec
from carlabev_lab.core.policy import Policy
from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.envs.factory import build_vector_env
from carlabev_lab.evaluation.episodes import episode_list
from carlabev_lab.evaluation.evaluator import evaluate
from carlabev_lab.evaluation.storage import write_episodes


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_eval_count(spec: RunSpec, explicit: int | None) -> int | None:
    """Use every split entry once for library-only evals unless a count is given."""
    if explicit is not None:
        return explicit
    if spec.eval.protocols and all(p.name == "library" for p in spec.eval.protocols):
        return None
    return spec.eval.episodes


def evaluate_to_file(
    policy: Policy,
    spec: RunSpec,
    path: Path,
    *,
    episodes: int | None,
    num_envs: int,
    seed: int,
    step: int,
    run_id: str,
    quiet: bool = False,
    autopilot_info: bool = False,
    on_record: Callable[[EpisodeRecord, int, int], None] | None = None,
) -> list[EpisodeRecord]:
    """Envs are built per evaluation and closed after it, to keep memory low."""
    schedule = episode_list(spec.eval.protocols, count=episodes)
    total = len(schedule)
    num_envs = min(num_envs, total)
    envs = build_vector_env(
        spec.env,
        num_envs=num_envs,
        seed=seed,
        evaluation=True,
        autopilot_info=autopilot_info,
    )
    records: list[EpisodeRecord] = []
    with closing(envs):
        for idx, record in enumerate(
            evaluate(
                policy, envs, schedule, run_id=run_id, seed=seed, checkpoint_step=step
            ),
            start=1,
        ):
            records.append(record)
            if on_record is not None:
                on_record(record, idx, total)
        count = write_episodes(path, records)
    if not quiet:
        print(f"{count} episodes -> {path}")
    return records
