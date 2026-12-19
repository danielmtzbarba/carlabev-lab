"""Pieces shared by the commands that run an agent."""

from contextlib import closing
from pathlib import Path

import torch

from carlabev_lab.config.spec import RunSpec
from carlabev_lab.core.policy import Policy
from carlabev_lab.envs.factory import build_vector_env
from carlabev_lab.evaluation.episodes import episode_list
from carlabev_lab.evaluation.evaluator import evaluate
from carlabev_lab.evaluation.storage import write_episodes


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def evaluate_to_file(
    policy: Policy,
    spec: RunSpec,
    path: Path,
    *,
    episodes: int,
    num_envs: int,
    seed: int,
    step: int,
    run_id: str,
) -> None:
    """Envs are built per evaluation and closed after it, to keep memory low."""
    schedule = episode_list(spec.eval.protocols, count=episodes)
    num_envs = min(num_envs, len(schedule))
    envs = build_vector_env(spec.env, num_envs=num_envs, seed=seed, evaluation=True)
    with closing(envs):
        records = evaluate(
            policy, envs, schedule, run_id=run_id, seed=seed, checkpoint_step=step
        )
        count = write_episodes(path, records)
    print(f"{count} episodes -> {path}")
