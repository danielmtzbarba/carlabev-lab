"""`drl train` for a learner that learns from a dataset."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.cli import app, train
from carlabev_lab.cli.config_commands import check
from carlabev_lab.config.loader import load_studies
from carlabev_lab.core.algorithm import FROM_DATASET, FROM_ENVS

ROOT = Path(__file__).resolve().parents[2]
SUITE = """
suite_id: tiny_bc_train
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
SMALL = {
    "batch_size": 8,
    "steps_per_iteration": 4,
    "channels": [8, 16, 16],
    "fc_size": 32,
}


def library(split):
    return {
        "name": "library",
        "params": {"manifest": "tiny.manifest.json", "split": split},
    }


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("bc_train")
    (root / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    (root / "tiny.yaml").write_text(SUITE)
    (root / "studies").mkdir()
    two_d = {"target": "carlabev_lab.envs.actions:Continuous2D"}
    base = {
        "seed_namespace": "tuning",
        "env": {
            "action_profile_id": "discrete30_v1",
            "vector": "sync",
            "scene_library": {"enabled": True, "path": "tiny.db"},
        },
        "algorithm": {"name": "bc", "params": {"total_timesteps": 12, **SMALL}},
        "train": library("train"),
        "eval": {"protocols": [library("tuning")]},
    }
    experiments = {
        "pilot": {},
        "claims": {
            "seed_namespace": "train",
            "eval": {"protocols": [library("eval")]},
        },
        "masked": {"env": {"fov_masked": False}},
        "stack2": {"env": {"frame_stack": 2}},
        "quiet": {"env": {"traffic_enabled": False}},
        "d13": {"env": {"action_profile_id": "discrete13_v1"}},
        "long": {"algorithm": {"params": {"total_timesteps": 600}}},
        "other_reward": {"env": {"reward_profile_id": "shaping_base_v1"}},
        "c2": {"env": {"action_profile_id": "continuous_gsb_v1", "wrappers": [two_d]}},
    }
    document = {"study_id": "clone", "base": base, "experiments": experiments}
    (root / "studies" / "clone.yaml").write_text(yaml.safe_dump(document))
    # A study file merges dicts, so another learner needs its own base.
    ppo = {
        "study_id": "driver",
        "base": base | {"algorithm": {"name": "ppo"}},
        "experiments": {"ppo": {}},
    }
    (root / "studies" / "driver.yaml").write_text(yaml.safe_dump(ppo))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setenv("SDL_VIDEODRIVER", "dummy")
        app.main(["scene", "build", "--suite", "tiny.yaml", "--out", "tiny.db"])
        app.main(
            [
                *("data", "record", "clone", "pilot", "--studies", "studies"),
                *("--out", "demos", "--num-envs", "3", "--quiet"),
            ]
        )
    return root


@pytest.fixture
def drl_train(workspace, monkeypatch, tmp_path):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def run(*extra, experiment="pilot", study="clone", seed=10_000, dataset="demos"):
        argv = [
            *(study, experiment, "--studies", "studies", "--seed", str(seed)),
            *("--runs", str(tmp_path / "runs"), "--device", "cpu"),
            *("--eval-envs", "2", "--eval-episodes", "2"),
            *extra,
        ]
        if dataset is not None:
            argv += ["--dataset", str(dataset)]
        train.main(argv)
        return tmp_path / "runs" / study / experiment / f"seed_{seed}"

    return run


@pytest.mark.unit
def test_each_learner_says_what_it_learns_from():
    sources = {name: ALGORITHMS.get(name).learns_from for name in ALGORITHMS.names()}
    assert sources.pop("bc") == FROM_DATASET
    assert set(sources.values()) == {FROM_ENVS}


@pytest.mark.integration
@pytest.mark.envdep
def test_it_trains_without_training_envs_and_is_evaluated_like_the_others(
    drl_train, monkeypatch
):
    monkeypatch.setattr(
        train, "build_vector_env", lambda *a, **k: pytest.fail("built training envs")
    )
    monkeypatch.setattr(
        train, "build_protocol", lambda *a, **k: pytest.fail("built a train protocol")
    )
    run = drl_train()

    saved = yaml.safe_load((run / "config.yaml").read_text())
    recorded = saved["dataset"]
    manifest = json.loads(Path("demos/manifest.json").read_text())
    assert recorded["selection"] == "successful"
    assert len(recorded["fingerprint"]) == len(recorded["manifest_sha256"]) == 64
    assert recorded["simulator"] == manifest["settings"]["simulator"]
    assert 0 < recorded["decisions"] <= manifest["progress"]["transitions"]

    rows = pd.read_parquet(run / "episodes" / "eval.parquet")
    assert set(rows["split"]) == {"tuning"} and len(rows) == 2
    assert set(rows["checkpoint_step"]) == {12}  # the final checkpoint's
    assert (run / "checkpoints" / "final.pt").is_file()


@pytest.mark.integration
@pytest.mark.envdep
def test_a_claim_run_is_evaluated_on_the_eval_split_only(drl_train):
    run = drl_train(experiment="claims", seed=3)
    assert set(pd.read_parquet(run / "episodes" / "eval.parquet")["split"]) == {"eval"}


@pytest.mark.integration
@pytest.mark.envdep
def test_fewer_episodes_for_the_size_pilot(drl_train):
    run = drl_train("--dataset-episodes", "2")
    saved = yaml.safe_load((run / "config.yaml").read_text())["dataset"]
    assert (saved["requested_episodes"], saved["episodes"]) == (2, 2)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("experiment", "named"),
    [
        ("masked", "env.fov_masked"),
        ("stack2", "env.frame_stack"),
        ("quiet", "env.traffic_enabled"),
        ("d13", "env.action_profile_id"),
        ("c2", "discrete action space"),
    ],
)
def test_a_dataset_unlike_the_experiment_is_refused(
    drl_train, tmp_path, experiment, named
):
    with pytest.raises(SystemExit, match=named):
        drl_train(experiment=experiment)
    assert not (tmp_path / "runs").exists()


@pytest.mark.unit
def test_settings_that_change_nothing_seen_or_done_may_differ(workspace, monkeypatch):
    from carlabev_lab.cli.demonstrations import differing_settings

    monkeypatch.chdir(workspace)
    settings = json.loads(Path("demos/manifest.json").read_text())["settings"]
    specs = load_studies(Path("studies"))["clone"]
    for name in ("pilot", "claims", "other_reward"):
        assert differing_settings(settings, specs[name]) == [], name
    # The generator version selects the traffic policy: it is not bookkeeping.
    version = settings["env"]["scene_library_generator_version"]
    settings["env"]["scene_library_generator_version"] = "another_traffic"
    assert differing_settings(settings, specs["pilot"]) == [
        "env.scene_library_generator_version"
    ]
    settings["env"]["scene_library_generator_version"] = version
    # A setting this simulator does not know is a difference, not a default.
    settings["env"]["a_setting_of_another_version"] = True
    assert differing_settings(settings, specs["pilot"]) == [
        "env.a_setting_of_another_version"
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("extra", "where", "message"),
    [
        ((), {"dataset": None}, "pass --dataset"),
        ((), {"dataset": "nowhere"}, "not a dataset"),
        (("--dataset-episodes", "99"), {}, "cannot take 99"),
        ((), {"study": "driver", "experiment": "ppo"}, "takes no --dataset"),
        (
            ("--dataset-episodes", "2"),
            {"study": "driver", "experiment": "ppo", "dataset": None},
            "takes no --dataset",
        ),
    ],
)
def test_refusals_create_nothing(drl_train, tmp_path, extra, where, message):
    with pytest.raises(SystemExit, match=message):
        drl_train(*extra, **where)
    assert not (tmp_path / "runs").exists()


@pytest.mark.unit
def test_an_unfinished_dataset_is_refused(drl_train, workspace, tmp_path):
    partial = tmp_path / "partial"
    shutil.copytree(workspace / "demos", partial)
    document = json.loads((partial / "manifest.json").read_text())
    document["settings"]["positions"].append(999)
    document["settings"]["shard_episodes"] = len(document["settings"]["positions"]) - 1
    (partial / "manifest.json").write_text(json.dumps(document))
    with pytest.raises(SystemExit, match="incomplete"):
        drl_train(dataset=partial)


@pytest.mark.unit
def test_a_dataset_with_an_evaluation_scene_is_refused(drl_train, workspace, tmp_path):
    leaky = tmp_path / "leaky"
    shutil.copytree(workspace / "demos", leaky)
    manifest = json.loads((workspace / "tiny.manifest.json").read_text())
    held_out = manifest["splits"]["tuning"][0]["scene_key"]
    path = next((leaky / "shards").glob("*/episodes.parquet"))
    rows = pd.read_parquet(path)
    rows.loc[rows.index[0], "scene_key"] = held_out
    rows.to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="tuning or eval split"):
        drl_train(dataset=leaky)
    assert not (tmp_path / "runs").exists()


@pytest.mark.unit
def test_drl_tune_refuses_a_learner_that_learns_from_a_dataset(workspace, monkeypatch):
    from carlabev_lab.config.spec import RunSpec

    monkeypatch.chdir(workspace)
    document = load_studies(Path("studies"))["clone"]["pilot"].model_dump()
    document["tuning"] = {
        "trials": 2,
        "budget": 128,
        "eval_every": 64,
        "pruner": {"kind": "none"},
        "space": {"learning_rate": {"type": "float", "low": 1e-4, "high": 1e-3}},
    }
    with pytest.raises(ValueError, match="drl tune does not support bc"):
        check(RunSpec.model_validate(document))


@pytest.mark.unit
def test_evaluation_defaults_follow_the_unit_each_learner_counts_in():
    defaults = {name: ALGORITHMS.get(name).eval_every for name in ALGORITHMS.names()}
    assert defaults.pop("bc") == 10_000
    assert set(defaults.values()) == {1_000_000}


@pytest.mark.integration
@pytest.mark.envdep
def test_evaluation_checkpoints_and_console_count_gradient_steps(drl_train, capsys):
    run = drl_train("--eval-every", "8", "--checkpoint-every", "4")
    lines = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("step")
    ]
    assert [int(line.split("|")[0].split()[1]) for line in lines] == [4, 8, 12]
    assert all("grad steps/s" in line and "majority" in line for line in lines)
    assert "nan" not in " ".join(lines)
    evaluated = pd.read_parquet(run / "episodes" / "eval_8.parquet")
    assert set(evaluated["checkpoint_step"]) == {8}


@pytest.mark.integration
@pytest.mark.envdep
def test_resuming_refuses_other_demonstrations(drl_train, workspace, tmp_path):
    run = drl_train("--dataset-episodes", "2")
    (run / "checkpoints" / "final.pt").unlink()  # killed in its final evaluation
    with pytest.raises(SystemExit, match="another --dataset-episodes"):
        drl_train("--resume", "--dataset-episodes", "3")
    other = tmp_path / "other"
    shutil.copytree(workspace / "demos", other)
    paths = list((other / "shards").glob("*/steps.npz"))
    assert paths
    for path in paths:
        with np.load(path) as archive:
            steps = dict(archive)
        steps["expert_action"] = np.zeros_like(steps["expert_action"])
        np.savez(path, **steps)
    before = (run / "checkpoints" / "last.pt").read_bytes()
    with pytest.raises(SystemExit, match="not the dataset this run learned from"):
        drl_train("--resume", dataset=other)
    assert (run / "checkpoints" / "last.pt").read_bytes() == before


def _same(left, right) -> bool:
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left
        )
    if isinstance(left, list | tuple):
        return len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    return bool((left == right).all()) if hasattr(left, "shape") else left == right


@pytest.mark.integration
@pytest.mark.envdep
def test_a_killed_run_resumed_equals_an_uninterrupted_one(workspace, tmp_path):
    environment = {**os.environ, "SDL_VIDEODRIVER": "dummy", "OMP_NUM_THREADS": "2"}
    options = [
        *("--studies", "studies", "--seed", "10000", "--device", "cpu"),
        *("--eval-every", "200", "--checkpoint-every", "100"),
        *("--eval-envs", "2", "--eval-episodes", "2"),
    ]

    def start(runs, *extra):
        command = "import sys; from carlabev_lab.cli import app; app.main(sys.argv[1:])"
        return subprocess.Popen(
            [
                *(sys.executable, "-c", command, "train", "clone", "long"),
                *(*options, "--runs", str(runs), *extra),
            ],
            cwd=workspace,
            env=environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    whole, killed = tmp_path / "whole", tmp_path / "killed"
    assert start(whole, "--dataset", "demos").wait(timeout=180) == 0

    process = start(killed, "--dataset", "demos")
    run = killed / "clone" / "long" / "seed_10000"
    deadline = time.monotonic() + 120
    while not (run / "episodes" / "eval_200.parquet").is_file():
        assert process.poll() is None, "finished or failed before it could be killed"
        assert time.monotonic() < deadline, "never reached its first evaluation"
        time.sleep(0.02)
    os.killpg(process.pid, signal.SIGKILL)
    assert process.wait() == -signal.SIGKILL
    assert not (run / "checkpoints" / "final.pt").exists()
    # The recorded dataset path is enough to resume.
    assert start(killed, "--resume").wait(timeout=180) == 0

    expected = whole / "clone" / "long" / "seed_10000"
    final = [
        torch.load(
            root / "checkpoints" / "final.pt", map_location="cpu", weights_only=False
        )
        for root in (expected, run)
    ]
    assert _same(*final)

    def losses(root):
        rows = [json.loads(row) for row in (root / "metrics.jsonl").open()]
        return [
            (row["step"], row["loss/cross_entropy"])
            for row in rows
            if "loss/cross_entropy" in row
        ]

    assert losses(run) == losses(expected)
    for name in ("eval_200", "eval_400", "eval"):
        left, right = (
            pd.read_parquet(root / "episodes" / f"{name}.parquet")
            for root in (expected, run)
        )
        pd.testing.assert_frame_equal(left, right)


@pytest.mark.unit
def test_the_baseline_study_keeps_the_pilot_off_the_eval_split():
    study = load_studies(ROOT / "configs" / "studies")["bc_baseline"]
    off_policy = load_studies(ROOT / "configs" / "studies")["off_policy_baselines"]
    pilot, claims = study["pilot"], study["bc"]
    assert (pilot.seed_namespace, claims.seed_namespace) == ("tuning", "train")
    splits = [
        [ref.params["split"] for ref in spec.eval.protocols] for spec in (pilot, claims)
    ]
    assert splits == [["tuning"], ["eval"]]
    # The pilot's step count, and the scenes and observations of the agents
    # behaviour cloning is compared with.
    assert pilot.algorithm == claims.algorithm
    assert pilot.env == claims.env == off_policy["dqn"].env
    assert pilot.train == claims.train == off_policy["dqn"].train
    check(pilot)
    check(claims)


@pytest.mark.integration
@pytest.mark.envdep
def test_the_baseline_study_records_trains_and_is_evaluated(
    workspace, monkeypatch, tmp_path
):
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    text = (ROOT / "configs" / "studies" / "bc_baseline.yaml").read_text()
    document = yaml.safe_load(text.replace("libs/navigation_v2", "tiny"))
    document["base"]["env"]["vector"] = "sync"
    document["base"]["algorithm"]["params"] = {"total_timesteps": 8, **SMALL}
    studies, out, runs = tmp_path / "studies", tmp_path / "demos", tmp_path / "runs"
    studies.mkdir()
    (studies / "bc_baseline.yaml").write_text(yaml.safe_dump(document))

    experiment = ("bc_baseline", "pilot", "--studies", str(studies))
    app.main(
        [
            *("data", "record", *experiment, "--out", str(out)),
            *("--num-envs", "3", "--quiet"),
        ]
    )
    train.main(
        [
            *(*experiment, "--seed", "10000", "--dataset", str(out)),
            *("--runs", str(runs), "--device", "cpu"),
            *("--eval-envs", "2", "--eval-episodes", "2"),
        ]
    )
    run = runs / "bc_baseline" / "pilot" / "seed_10000"
    app.main(["eval", str(run), "--episodes", "2", "--name", "check", "--quiet"])
    for name in ("eval", "check"):
        rows = pd.read_parquet(run / "episodes" / f"{name}.parquet")
        assert set(rows["split"]) == {"tuning"} and len(rows) == 2
