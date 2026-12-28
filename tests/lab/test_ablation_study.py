"""The action-space and trainer ablation study and its generator."""

import importlib.util
from itertools import product
from pathlib import Path

import pytest
import yaml

from carlabev_lab.algorithms.ppo import PPO
from carlabev_lab.cli.config_commands import check
from carlabev_lab.config.loader import load_study
from carlabev_lab.envs.actions import final_action_space

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "configs" / "studies" / "action_trainer_ablation.yaml"


def generator():
    path = ROOT / "tools" / "action_trainer_ablation.py"
    spec = importlib.util.spec_from_file_location("action_trainer_ablation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def specs():
    return load_study(STUDY)


@pytest.mark.unit
def test_study_file_is_the_generator_output():
    assert STUDY.read_text(encoding="utf-8") == generator().render(), (
        "Regenerate with: uv run --locked python tools/action_trainer_ablation.py"
    )


def action_space(spec):
    subset = [w.params.get("subset") for w in spec.env.wrappers]
    return (final_action_space(spec.env), tuple(subset))


@pytest.mark.unit
def test_study_is_the_full_cross_once(specs):
    assert len(specs) == 48
    cells = set()
    for spec in specs.values():
        params = PPO.Params.model_validate(spec.algorithm.params)
        cells.add(
            (
                action_space(spec),
                params.reward,
                params.normalize_returns,
                (params.ent_decay, params.ent_decay_factor),
            )
        )
    spaces = {
        (("discrete", 30), ()),
        (("discrete", 16), ("discrete30_sub16_v1",)),
        (("discrete", 10), ("discrete30_sub10_v1",)),
        (("continuous", 2), (None,)),
    }
    schedules = {("cosine", 0.2), ("cosine", 0.5)}
    # A constant schedule ignores the factor; it keeps the default.
    constant = ("constant", PPO.Params().ent_decay_factor)
    expected = set(
        product(spaces, ("clip", "normalize"), (False, True), [*schedules, constant])
    )
    assert cells == expected


@pytest.mark.unit
def test_every_experiment_has_the_fixed_settings(specs, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name, spec in specs.items():
        params = PPO.Params.model_validate(spec.algorithm.params)
        assert spec.seed_namespace == "tuning", name
        assert params.total_timesteps == 999_936, name  # 279 rollouts of 14 x 256
        assert params.ent_coef == 0.015, name
        assert spec.train.name == "library" and spec.train.params["split"] == "train"
        (evaluation,) = spec.eval.protocols
        assert evaluation.name == "library" and evaluation.params["split"] == "tuning"
        assert spec.eval.policy_mode == "deterministic"
        lib = spec.env.scene_library
        assert lib.enabled and lib.read_only and lib.require_hit
        continuous = final_action_space(spec.env)[0] == "continuous"
        assert (params.continuous_head == "beta") is continuous, name
        assert check(spec) == [evaluation.params["manifest"]] * 2  # not built here


@pytest.mark.integration
@pytest.mark.envdep
def test_each_action_space_trains_and_evaluates_end_to_end(tmp_path, monkeypatch):
    """Short `drl train` runs of the four action spaces on the real simulator.

    Random-navigation scenes stand in for the scene library, which is built on
    the cluster.
    """
    from carlabev_lab.cli import train
    from carlabev_lab.evaluation.storage import read_episodes

    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    document = yaml.safe_load(generator().render())
    base = document["base"]
    base["env"].pop("scene_library")
    base["env"]["max_episode_duration_s"] = 1.0
    protocol = {"name": "random_navigation", "params": {"difficulty": "medium"}}
    base["train"] = protocol
    base["eval"]["protocols"] = [protocol]
    base["algorithm"]["params"] |= {"total_timesteps": 256, "num_steps": 64}
    chosen = {
        name: experiment
        for name, experiment in document["experiments"].items()
        if name.endswith("_clip_rn-off_ent-cos0.2")
    }
    assert len(chosen) == 4
    document["experiments"] = chosen
    studies = tmp_path / "studies"
    studies.mkdir()
    (studies / "ablation.yaml").write_text(yaml.safe_dump(document))

    for name in chosen:
        train.main(
            ["action_trainer_ablation", name, "--seed", "10000", "--device", "cpu"]
            + ["--num-envs", "2", "--eval-envs", "1", "--eval-episodes", "2"]
            + ["--studies", str(studies)]
        )
        run = tmp_path / "runs" / "action_trainer_ablation" / name / "seed_10000"
        episodes = read_episodes(run / "episodes" / "eval.parquet")
        assert len(episodes) == 2, name
        assert set(episodes["policy_mode"]) == {"deterministic"}, name


@pytest.mark.unit
def test_names_for_the_slurm_array_match_the_study(specs):
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "action_trainer_ablation.py"), "--names"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == list(specs)  # the array index order of train_array.sh
