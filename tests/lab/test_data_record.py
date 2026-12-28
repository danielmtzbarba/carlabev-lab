"""`drl data record` on the simulator and a small scene library."""

import json
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import yaml

from carlabev_lab.cli import app, data
from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.scenes import load_manifest
from carlabev_lab.config.spec import ProtocolRef
from carlabev_lab.core.frames import FrameCodec, stack_rows
from carlabev_lab.envs.actions import to_continuous2d
from carlabev_lab.envs.factory import build_vector_env
from carlabev_lab.tracking.fingerprint import simulator_fingerprint
from carlabev_lab.evaluation.episodes import episode_list
from carlabev_lab.evaluation.evaluator import evaluate
from carlabev_lab.policies.autopilot import AutopilotPolicy

ROOT = Path(__file__).resolve().parents[2]
SUITE = """
suite_id: tiny_data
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


def library(split, **params):
    return {
        "name": "library",
        "params": {"manifest": "tiny.manifest.json", "split": split, **params},
    }


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("data_record")
    (root / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    (root / "tiny.yaml").write_text(SUITE)
    (root / "studies").mkdir()
    subset = {
        "target": "carlabev_lab.envs.actions:DiscreteSubset",
        "params": {"subset": "discrete30_sub16_v1"},
    }
    two_d = {"target": "carlabev_lab.envs.actions:Continuous2D"}
    study = {
        "study_id": "demo",
        "base": {
            "env": {
                "action_profile_id": "discrete30_v1",
                "vector": "sync",
                "max_episode_duration_s": 3,
                "scene_library": {"enabled": True, "path": "tiny.db"},
            },
            "algorithm": {"name": "ppo"},
            "train": library("train", order="shuffled"),
            "eval": {"protocols": [library("eval")]},
        },
        "experiments": {
            "d30": {},
            "c2": {
                "env": {"action_profile_id": "continuous_gsb_v1", "wrappers": [two_d]}
            },
            "d16": {"env": {"wrappers": [subset]}},
            "varied": {"train": {"params": {"vary": True}}},
            "weighted": {"env": {"temporal_fusion_mode": "vehicle_weighted"}},
            "loose": {
                "env": {"scene_library": {"require_hit": False}},
                "tags": ["exploratory"],
            },
            "no_library": {
                "train": {
                    "name": "random_navigation",
                    "params": {"difficulty": "easy"},
                }
            },
        },
    }
    # A study file merges dicts, so another protocol needs its own base.
    other = {**study, "study_id": "other", "base": dict(study["base"])}
    other["base"]["train"] = study["experiments"].pop("no_library")["train"]
    other["experiments"] = {"no_library": {}}
    for document in (study, other):
        path = root / "studies" / f"{document['study_id']}.yaml"
        path.write_text(yaml.safe_dump(document))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setenv("SDL_VIDEODRIVER", "dummy")
        app.main(["scene", "build", "--suite", "tiny.yaml", "--out", "tiny.db"])
    return root


@pytest.fixture
def record(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def run(out, *extra, experiment="d30", study="demo"):
        app.main(
            [
                *("data", "record", study, experiment, "--studies", "studies"),
                *("--out", str(out), "--num-envs", "2", "--shard-episodes", "2"),
                *("--quiet", *extra),
            ]
        )
        return out

    return run


def shards(out):
    return {
        str(path.relative_to(out)): path.read_bytes()
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "provenance.json"
    }


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("experiment", ["d30", "c2"])
def test_a_recording_is_the_env_s_own_observations_and_actions(
    record, tmp_path, experiment
):
    out = record(tmp_path / "d", experiment=experiment)

    spec = load_studies(Path("studies"))["demo"][experiment]
    train = ProtocolRef(**library("train", order="sequential"))
    episodes = episode_list([train], count=None, seed=0, namespace="train")
    seen = {episode.index: [] for episode in episodes}

    def observer(playing, obs, info, actions):
        for slot, episode in enumerate(playing):
            if episode is not None:
                seen[episode.index].append((obs[slot].copy(), np.array(actions[slot])))

    convert = to_continuous2d if experiment == "c2" else None
    envs = build_vector_env(
        spec.env, num_envs=1, seed=0, evaluation=True, autopilot_info=True
    )
    with closing(envs):
        codec = FrameCodec(envs.single_observation_space, spec.env.frame_stack)
        list(
            evaluate(
                AutopilotPolicy(convert),
                envs,
                episodes,
                run_id="r",
                seed=0,
                checkpoint_step=0,
                observer=observer,
            )
        )

    checked = 0
    for shard in sorted((out / "shards").iterdir()):
        steps = np.load(shard / "steps.npz", allow_pickle=False)
        rows = np.arange(len(steps["step"]))
        stacks = stack_rows(rows, rows - steps["step"], spec.env.frame_stack)
        rebuilt = codec.decode(steps["frames"][stacks]).astype(np.float32)
        for row in rows:
            obs, action = seen[int(steps["episode"][row])][int(steps["step"][row])]
            np.testing.assert_array_equal(rebuilt[row], obs)
            np.testing.assert_array_equal(steps["executed_action"][row], action)
            checked += 1
        np.testing.assert_array_equal(steps["executed_action"], steps["expert_action"])
    assert checked == sum(map(len, seen.values()))


@pytest.mark.integration
@pytest.mark.envdep
def test_only_train_scenes_each_once_with_their_outcome(record, tmp_path):
    out = record(tmp_path / "d")
    rows = pd.concat(
        pd.read_parquet(shard / "episodes.parquet")
        for shard in sorted((out / "shards").iterdir())
    )
    splits = load_manifest(Path("tiny.manifest.json")).splits
    assert sorted(rows["scene_key"]) == sorted(e.scene_key for e in splits["train"])
    assert set(rows["policy_mode"]) == {"rule_based"}
    assert rows["termination"].notna().all()

    document = json.loads((out / "manifest.json").read_text())
    settings, progress = document["settings"], document["progress"]
    assert progress["complete"] and progress["transitions"] == rows["length"].sum()
    assert settings["observation"]["frame_bytes"] == 14_336
    assert settings["simulator"]["source_sha256"] == simulator_fingerprint()
    assert settings["preliminary"] is True  # this library is not frozen
    assert settings["seed"] == 0


@pytest.mark.integration
@pytest.mark.envdep
def test_no_tuning_or_eval_scene_is_ever_reset(record, tmp_path, monkeypatch):
    reset_scenes = []
    build = data.build_vector_env

    class Watched(gym.vector.VectorWrapper):
        def reset(self, *, seed=None, options=None):
            mask = options["reset_mask"].copy()
            obs, info = self.env.reset(seed=seed, options=options)
            reset_scenes.extend(info["scene_descriptor"]["scene_key"][mask])
            return obs, info

    monkeypatch.setattr(
        data, "build_vector_env", lambda *args, **kw: Watched(build(*args, **kw))
    )
    record(tmp_path / "d")
    splits = load_manifest(Path("tiny.manifest.json")).splits
    assert set(reset_scenes) == {entry.scene_key for entry in splits["train"]}


@pytest.mark.integration
@pytest.mark.envdep
def test_the_files_depend_on_neither_the_envs_nor_an_interruption(
    record, tmp_path, monkeypatch
):
    whole = record(tmp_path / "whole")
    assert shards(record(tmp_path / "one", "--num-envs", "1")) == shards(whole)
    parallel = record(tmp_path / "async", "--num-envs", "3", "--vector", "async")
    assert shards(parallel) == shards(whole)

    finish, ended = data.Recorder.finish, []

    def stop_after_three(self, episode):
        if len(ended) == 3:
            raise KeyboardInterrupt
        ended.append(episode.episode)
        finish(self, episode)

    with monkeypatch.context() as patch:
        patch.setattr(data.Recorder, "finish", stop_after_three)
        with pytest.raises(KeyboardInterrupt):
            record(tmp_path / "part")
    partly = json.loads((tmp_path / "part" / "manifest.json").read_text())
    assert not partly["progress"]["complete"]
    assert shards(record(tmp_path / "part")) == shards(whole)

    # A finished dataset plays nothing more.
    monkeypatch.setattr(data, "_play", lambda *args: pytest.fail("played again"))
    assert shards(record(tmp_path / "part")) == shards(whole)


@pytest.mark.integration
@pytest.mark.envdep
def test_fewer_episodes_cover_every_profile(record, tmp_path):
    out = record(tmp_path / "d", "--episodes", "2")
    rows = pd.read_parquet(out / "shards" / "00000" / "episodes.parquet")
    assert sorted(rows["profile"]) == ["easy", "no_traffic"]


@pytest.mark.integration
@pytest.mark.envdep
def test_vary_follows_the_experiment_and_may_repeat_scenes(record, tmp_path):
    out = record(tmp_path / "d", "--episodes", "8", experiment="varied")
    document = json.loads((out / "manifest.json").read_text())
    assert document["settings"]["train_protocol"]["vary"] is True
    assert document["progress"]["episodes"] == 8


@pytest.mark.integration
@pytest.mark.envdep
def test_a_changed_simulator_does_not_resume(record, tmp_path, monkeypatch):
    out = record(tmp_path / "d", "--episodes", "2")
    before = shards(out)
    monkeypatch.setattr(data, "simulator_fingerprint", lambda: "patched")
    with pytest.raises(SystemExit, match="simulator.source_sha256"):
        record(out, "--episodes", "2")
    assert shards(out) == before


@pytest.mark.unit
@pytest.mark.parametrize(
    ("where", "extra", "message"),
    [
        ({"experiment": "d16"}, (), "cannot drive through DiscreteSubset"),
        ({"experiment": "loose"}, (), "require_hit"),
        ({"study": "other", "experiment": "no_library"}, (), "train split"),
        ({"experiment": "nope"}, (), "Unknown experiment"),
        ({"experiment": "weighted"}, (), "not binary"),
        ({}, ("--episodes", "7"), "exact copies"),
        ({}, ("--episodes", "0"), "at least 1"),
        ({}, ("--library", "absent.db"), "No scene library"),
    ],
)
def test_refusals_create_nothing(record, tmp_path, where, extra, message):
    with pytest.raises(SystemExit, match=message):
        record(tmp_path / "d", *extra, **where)
    assert not (tmp_path / "d").exists()


@pytest.mark.unit
@pytest.mark.parametrize("broken", ["stale", "overlapping"])
def test_a_library_that_cannot_be_trusted_is_refused(
    record, workspace, tmp_path, broken
):
    document = json.loads((workspace / "tiny.manifest.json").read_text())
    if broken == "stale":
        document["library_sha256"] = "0" * 64
    else:
        document["splits"]["eval"].append(document["splits"]["train"][0])
    (tmp_path / "copy.db").write_bytes((workspace / "tiny.db").read_bytes())
    (tmp_path / "copy.manifest.json").write_text(json.dumps(document))
    message = "SHA-256" if broken == "stale" else "also in the tuning or"
    with pytest.raises(SystemExit, match=message):
        record(tmp_path / "d", "--library", str(tmp_path / "copy.db"))
    assert not (tmp_path / "d").exists()


@pytest.mark.integration
@pytest.mark.envdep
def test_the_lab_s_commit_is_recorded_from_any_working_directory(record, tmp_path):
    out = record(tmp_path / "d", "--episodes", "2")  # the cwd is not a repository
    lab = json.loads((out / "manifest.json").read_text())["settings"]["lab"]
    assert len(lab["commit"]) == 40


@pytest.mark.unit
def test_the_simulator_fingerprint_follows_the_source(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from carlabev_lab.tracking import fingerprint

    source = tmp_path / "scene.py"
    source.write_text("goal = 1\n")
    fake = SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    monkeypatch.setattr(fingerprint, "find_spec", lambda name: fake)
    first = fingerprint.simulator_fingerprint()
    source.write_text("goal = 2\n")
    assert fingerprint.simulator_fingerprint() != first
