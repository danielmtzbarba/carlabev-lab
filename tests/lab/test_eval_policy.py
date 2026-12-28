"""`drl eval policy` through the command table, on a small scene library."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from carlabev_lab.cli import app
from carlabev_lab.cli.session import evaluate_to_file
from carlabev_lab.config.loader import load_studies

ROOT = Path(__file__).resolve().parents[2]
SUITE = """
suite_id: tiny_nav
version: "1"
env: {map_name: Town01, size: 128, fps: 60, traffic_enabled: true}
splits:
  train: {episodes_per_profile: 1}
  tuning: {episodes_per_profile: 2}
  eval: {episodes_per_profile: 3}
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
    root = tmp_path_factory.mktemp("eval_policy")
    (root / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    (root / "tiny.yaml").write_text(SUITE)
    (root / "studies").mkdir()
    env = {
        "action_profile_id": "discrete30_v1",
        "vector": "sync",
        "max_episode_duration_s": 4,
        "scene_library": {"enabled": True, "path": "tiny.db"},
    }
    subset = {
        "target": "carlabev_lab.envs.actions:DiscreteSubset",
        "params": {"subset": "discrete30_sub16_v1"},
    }
    two_d = {"target": "carlabev_lab.envs.actions:Continuous2D"}
    claims = {
        "study_id": "claims",
        "base": {
            "env": env,
            "algorithm": {"name": "ppo"},
            "train": library("train"),
            "eval": {"protocols": [library("eval")]},
        },
        "experiments": {
            "d30": {},
            "c2": {
                "env": {"action_profile_id": "continuous_gsb_v1", "wrappers": [two_d]}
            },
            "d16": {"env": {"wrappers": [subset]}},
        },
    }
    search = {
        "study_id": "search",
        "base": {
            **claims["base"],
            "seed_namespace": "tuning",
            "eval": {"protocols": [library("tuning")]},
        },
        "experiments": {"d30": {}},
    }
    for document in (claims, search):
        path = root / "studies" / f"{document['study_id']}.yaml"
        path.write_text(yaml.safe_dump(document))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setenv("SDL_VIDEODRIVER", "dummy")
        app.main(["scene", "build", "--suite", "tiny.yaml", "--out", "tiny.db"])
    return root


@pytest.fixture
def command(workspace, monkeypatch, tmp_path):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    runs = tmp_path / "runs"

    def run(study, experiment, *extra):
        app.main(
            [
                *("eval", "policy", study, experiment, "--policy", "autopilot"),
                *("--studies", "studies", "--runs", str(runs), "--num-envs", "2"),
                *("--quiet", *extra),
            ]
        )
        return runs

    return run


@pytest.mark.unit
def test_eval_policy_does_not_shadow_eval():
    assert app.resolve(["eval", "policy", "s", "e"]) == ("eval policy", ["s", "e"])
    assert app.resolve(["eval", "runs/s/e/seed_0"]) == ("eval", ["runs/s/e/seed_0"])


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("experiment", ["d30", "c2"])
def test_a_whole_split_is_exported_like_a_learner_s(command, experiment):
    runs = command("claims", experiment)
    run = runs / "claims" / f"{experiment}-autopilot" / "seed_0"
    rows = pd.read_parquet(run / "episodes" / "eval.parquet")
    assert rows["profile"].value_counts().to_dict() == {"easy": 3, "no_traffic": 3}
    assert set(rows["policy_id"]) == {"autopilot"}
    assert set(rows["policy_mode"]) == {"rule_based"}
    assert set(rows["checkpoint_step"]) == {0}
    assert set(rows["run_id"]) == {f"claims/{experiment}-autopilot/seed_0"}

    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["policy"] == "autopilot"
    assert saved["autopilot"]["use_signals"] is True
    assert (run / "provenance.json").is_file()
    assert not list((run / "checkpoints").iterdir())


@pytest.mark.integration
@pytest.mark.envdep
def test_the_columns_are_those_of_a_checkpoint_s_evaluation(command, tmp_path):
    from carlabev_lab.models.actor_critic import build_actor_critic, model_config
    from carlabev_lab.policies.actor import ActorPolicy
    from carlabev_lab.envs.factory import build_vector_env

    runs = command("claims", "d30")
    spec = load_studies(Path("studies"))["claims"]["d30"]
    envs = build_vector_env(spec.env, num_envs=1, seed=0)
    config = model_config(
        envs.single_observation_space,
        envs.single_action_space,
        channels=[8, 16, 16],
        features=32,
        continuous_head="squashed_gaussian",
    )
    envs.close()
    learner = ActorPolicy(build_actor_critic(config), "ppo@0")
    path = tmp_path / "learner.parquet"
    evaluate_to_file(
        learner, spec, path, episodes=None, num_envs=2, seed=0, step=0, run_id="l"
    )
    theirs = pd.read_parquet(path)
    ours = pd.read_parquet(runs / "claims/d30-autopilot/seed_0/episodes/eval.parquet")

    def fixed(frame):  # infraction columns exist only for types that occurred
        return [c for c in frame.columns if not c.startswith("infraction/")]

    assert fixed(ours) == fixed(theirs)
    # The same episodes, so the two can be compared scene by scene.
    assert list(ours["scene_key"]) == list(theirs["scene_key"])


@pytest.mark.integration
@pytest.mark.envdep
def test_another_name_and_suite_join_the_same_run(command):
    runs = command("claims", "d30")
    run = runs / "claims" / "d30-autopilot" / "seed_0"
    before = (run / "config.yaml").read_text()
    command("claims", "d30", "--suite", "search/d30", "--name", "other_suite")
    other = pd.read_parquet(run / "episodes" / "other_suite.parquet")
    assert set(other["split"]) == {"tuning"} and len(other) == 4
    assert set(other["run_id"]) == {"claims/d30-autopilot/seed_0"}
    # The run records the experiment, not the suite it was also evaluated on.
    assert (run / "config.yaml").read_text() == before


@pytest.mark.integration
@pytest.mark.envdep
def test_a_tuning_study_s_run_is_named_by_a_tuning_seed(command):
    runs = command("search", "d30")
    rows = pd.read_parquet(
        runs / "search/d30-autopilot/seed_10000/episodes/eval.parquet"
    )
    assert set(rows["split"]) == {"tuning"}


@pytest.mark.unit
def test_a_refused_action_space_creates_nothing(command, tmp_path):
    with pytest.raises(SystemExit, match="cannot drive through DiscreteSubset"):
        command("claims", "d16")
    assert not (tmp_path / "runs").exists()


@pytest.mark.unit
def test_another_run_s_folder_is_never_reused(command, tmp_path):
    folder = tmp_path / "runs" / "claims" / "d30-autopilot" / "seed_0"
    folder.mkdir(parents=True)
    (folder / "config.yaml").write_text("seed: 0\nspec: {}\n")
    with pytest.raises(SystemExit, match="holds another run"):
        command("claims", "d30")


@pytest.mark.unit
def test_an_unknown_experiment_is_named(command):
    with pytest.raises(SystemExit, match="Unknown experiment claims/nope"):
        command("claims", "nope")
