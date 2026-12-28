"""Behaviour cloning on the autopilot's real demonstrations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from carlabev_lab.algorithms import bc
from carlabev_lab.cli import app
from carlabev_lab.cli.demonstrations import load_training_demonstrations
from carlabev_lab.config.loader import load_studies
from carlabev_lab.core.algorithm import TrainContext
from carlabev_lab.tracking.run import RunDirectory
from carlabev_lab.tracking.seeding import seed_everything
from carlabev_lab.training.callbacks import Checkpoint
from carlabev_lab.training.runner import train

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [pytest.mark.integration, pytest.mark.envdep]
SUITE = """
suite_id: tiny_bc
version: "1"
env: {map_name: Town01, size: 128, fps: 60, traffic_enabled: true}
splits:
  train: {episodes_per_profile: 3}
  tuning: {episodes_per_profile: 1}
  eval: {episodes_per_profile: 1}
profiles:
  - {id: easy, family: navigation, difficulty_preset_id: easy}
  - {id: no_traffic, family: navigation, difficulty_preset_id: no_traffic}
"""


def library(split):
    return {
        "name": "library",
        "params": {"manifest": "tiny.manifest.json", "split": split},
    }


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("bc")
    (root / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    (root / "tiny.yaml").write_text(SUITE)
    (root / "studies").mkdir()
    env = {
        "action_profile_id": "discrete30_v1",
        "vector": "sync",
        "scene_library": {"enabled": True, "path": "tiny.db"},
    }
    study = {
        "study_id": "clone",
        "base": {
            "seed_namespace": "tuning",
            "env": env,
            "algorithm": {"name": "bc", "params": {"total_timesteps": 2}},
            "train": library("train"),
            "eval": {"protocols": [library("tuning")]},
        },
        "experiments": {"e": {}},
    }
    (root / "studies" / "clone.yaml").write_text(yaml.safe_dump(study))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setenv("SDL_VIDEODRIVER", "dummy")
        app.main(["scene", "build", "--suite", "tiny.yaml", "--out", "tiny.db"])
        app.main(
            [
                *("data", "record", "clone", "e", "--studies", "studies"),
                *("--out", "demos", "--num-envs", "3", "--quiet"),
            ]
        )
        # One episode marked failed, to see that it is not trained on.
        path = next((root / "demos" / "shards").glob("*/episodes.parquet"))
        rows = pd.read_parquet(path)
        shortest = rows["length"].idxmin()
        rows.loc[shortest, "termination"] = "collision"
        rows.to_parquet(path, index=False)
        (root / "failed").write_text(str(rows.loc[shortest, "episode"]))
    return root


class Fixed256:
    """256 decisions of a dataset, each in every batch."""

    def __init__(self, demos):
        self.rows = np.random.default_rng(0).choice(len(demos), 256, replace=False)
        self.demos = demos
        self.fingerprint = demos.fingerprint
        self.observation_space = demos.observation_space
        self.action_space = demos.action_space
        self.expert_actions = demos.expert_actions[self.rows]

    def sample(self, batch_size, rng, *, packed=False):
        return self.demos.batch(self.rows, packed=packed)


def test_only_successful_episodes_are_trained_on(workspace):
    demos = load_training_demonstrations(workspace / "demos")
    failed = int((workspace / "failed").read_text())
    assert failed not in demos.positions
    assert failed not in demos.steps["episode"]
    assert len(demos.positions) >= 3
    fewer = load_training_demonstrations(workspace / "demos", episodes=2)
    assert set(fewer.positions) < set(demos.positions)
    assert fewer.fingerprint != demos.fingerprint
    again = load_training_demonstrations(workspace / "demos")
    assert again.fingerprint == demos.fingerprint


@pytest.mark.slow
def test_256_recorded_transitions_reach_99_percent_with_ppo_s_network(workspace):
    data = Fixed256(load_training_demonstrations(workspace / "demos"))
    rng = seed_everything(0, deterministic=False)
    params = bc.Params(total_timesteps=400, steps_per_iteration=20)
    cloned = bc.BC(params, TrainContext(rng, "cpu", dataset=data))
    obs = data.demos.batch(data.rows)["obs"]
    best = 0.0
    while not cloned.finished and best < 0.99:
        cloned.step()
        best = (cloned.policy().act(obs, {}) == data.expert_actions).mean()
    assert best >= 0.99
    assert cloned.majority_accuracy < 0.7


def test_its_checkpoint_runs_through_drl_eval_unchanged(
    workspace, monkeypatch, tmp_path
):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = load_studies(Path("studies"))["clone"]["e"]
    spec = spec.model_copy(
        update={"env": spec.env.model_copy(update={"max_episode_duration_s": 2})}
    )
    run = RunDirectory.for_run(tmp_path, spec, 10_000)
    run.create(spec, 10_000, repo=ROOT)

    rng = seed_everything(10_000, deterministic=False)
    data = load_training_demonstrations(Path("demos"))
    params = bc.Params(**spec.algorithm.params, batch_size=8)
    train(
        bc.BC(params, TrainContext(rng, "cpu", dataset=data)),
        [Checkpoint(run.checkpoints, 1000)],
    )
    app.main(["eval", str(run.root), "--device", "cpu", "--num-envs", "2", "--quiet"])

    rows = pd.read_parquet(run.episodes / "eval.parquet")
    assert len(rows) == 2
    assert set(rows["split"]) == {"tuning"}
    assert set(rows["policy_mode"]) == {"deterministic"}
    assert set(rows["checkpoint_step"]) == {2}


def test_the_dataset_s_spaces_are_the_env_s(workspace, monkeypatch):
    from carlabev_lab.envs.factory import build_vector_env

    monkeypatch.chdir(workspace)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = load_studies(Path("studies"))["clone"]["e"]
    envs = build_vector_env(spec.env, num_envs=1, seed=0)
    observed, acted = envs.single_observation_space, envs.single_action_space
    envs.close()
    data = load_training_demonstrations(Path("demos"))
    assert data.observation_space == observed
    assert data.action_space == acted
    assert torch.as_tensor(data.batch(np.arange(2))["obs"]).shape[1:] == observed.shape
