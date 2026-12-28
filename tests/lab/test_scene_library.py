import json
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from CarlaBEV.src.managers.scene_library import SceneLibraryMissError

from carlabev_lab.cli import scene as scene_cli
from carlabev_lab.config.scenes import (
    ProfileSpec,
    SplitBudget,
    SuiteEnvSpec,
    SuiteSpec,
    default_manifest_path,
    load_manifest,
    load_suites,
    plan_suite,
    save_manifest,
)
from carlabev_lab.config.spec import (
    AlgorithmSpec,
    EnvSpec,
    EvalSpec,
    ProtocolRef,
    RunSpec,
    SceneLibrarySpec,
)
from carlabev_lab.data.scenes import (
    ego_route_problem,
    ShardConflictError,
    merge_shards,
    verify_library,
)
from carlabev_lab.envs.factory import build_vector_env, env_config
from carlabev_lab.envs.protocols import build_protocol
from carlabev_lab.evaluation.episodes import episode_list
from carlabev_lab.evaluation.evaluator import evaluate
from carlabev_lab.models.actor_critic import build_actor_critic, model_config
from carlabev_lab.policies.actor import ActorPolicy
from carlabev_lab.tracking.run import RunDirectory

ROOT = Path(__file__).resolve().parents[2]
SUITES = ROOT / "configs" / "suites"


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


def tiny_suite_yaml(path: Path) -> Path:
    path.write_text(
        """
suite_id: tiny_nav
version: "1"
env:
  map_name: Town01
  size: 128
  fps: 60
  traffic_enabled: true
splits:
  train:
    episodes_per_profile: 1
  tuning:
    episodes_per_profile: 1
  eval:
    episodes_per_profile: 1
profiles:
  - id: easy
    family: navigation
    difficulty_preset_id: easy
  - id: no_traffic
    family: navigation
    difficulty_preset_id: no_traffic
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return path


def _make_run_spec(
    *,
    db_path: Path,
    manifest_path: Path,
    read_only: bool = True,
    require_hit: bool = True,
    enabled: bool = True,
    tags: list[str] | None = None,
) -> RunSpec:
    return RunSpec(
        study_id="scene_test",
        experiment="exp_1",
        env=EnvSpec(
            action_profile_id="discrete9_v1",
            max_episode_duration_s=1.0,
            scene_library=SceneLibrarySpec(
                enabled=enabled,
                path=str(db_path) if enabled else None,
                read_only=read_only,
                require_hit=require_hit,
            ),
        ),
        algorithm=AlgorithmSpec(name="ppo"),
        train=ProtocolRef(
            name="library",
            params={
                "manifest": str(manifest_path),
                "split": "train",
                "order": "shuffled",
            },
        ),
        eval=EvalSpec(
            protocols=[
                ProtocolRef(
                    name="library",
                    params={
                        "manifest": str(manifest_path),
                        "split": "eval",
                        "order": "sequential",
                    },
                )
            ],
            episodes=2,
        ),
        tags=tags or [],
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("agent", "problem"),
    [
        ({"route_x": [0.0, 3.0, 3.0], "route_y": [0.0, 4.0, 8.0]}, None),
        (None, "no ego agent"),
        ({"route_x": [1.0, 2.0], "route_y": [1.0]}, "malformed ego route"),
        ({"route_x": [1.0], "route_y": [1.0]}, "ego route has 1 point(s)"),
        ({"route_x": [], "route_y": []}, "ego route has 0 point(s)"),
        ({"route_x": [5.0, 5.0], "route_y": [2.0, 2.0]}, "zero-length ego route"),
    ],
)
def test_ego_route_problem(agent, problem):
    actors = {} if agent is None else {"agent": agent}
    assert ego_route_problem(actors) == problem


@pytest.mark.unit
def test_env_config_forwards_all_scene_library_fields():
    default_cfg = env_config(EnvSpec(action_profile_id="discrete9_v1"))
    assert default_cfg.scene_library_enabled is False
    assert default_cfg.scene_library_read_only is True
    assert default_cfg.scene_library_require_hit is False
    assert default_cfg.scene_library_generator_version == "role_traffic_v3"

    custom = env_config(
        EnvSpec(
            action_profile_id="discrete9_v1",
            scene_library=SceneLibrarySpec(
                enabled=True,
                path="libs/nav.db",
                read_only=True,
                require_hit=True,
                generator_version="custom_gen_v9",
            ),
        )
    )
    assert custom.scene_library_enabled is True
    assert custom.scene_library_path == "libs/nav.db"
    assert custom.scene_library_read_only is True
    assert custom.scene_library_require_hit is True
    assert custom.scene_library_generator_version == "custom_gen_v9"


@pytest.mark.unit
def test_run_spec_enforces_strict_mode_for_library_protocols(tmp_path):
    db, manifest = tmp_path / "lib.db", tmp_path / "lib.manifest.json"
    with pytest.raises(ValueError, match="scene_library.enabled"):
        _make_run_spec(db_path=db, manifest_path=manifest, enabled=False)
    with pytest.raises(ValueError, match="require_hit"):
        _make_run_spec(db_path=db, manifest_path=manifest, require_hit=False)
    # Exploratory tag explicitly permits unstrict replay.
    spec = _make_run_spec(
        db_path=db,
        manifest_path=manifest,
        require_hit=False,
        tags=["exploratory"],
    )
    assert spec.env.scene_library.require_hit is False


@pytest.mark.unit
def test_suite_configs_load_and_shards_partition_disjointly():
    suites = load_suites(SUITES)
    assert "navigation_v2" in suites
    nav = suites["navigation_v2"]
    assert nav.env.signals_enabled
    assert set(nav.splits) == {"train", "tuning", "eval"}

    suite = SuiteSpec(
        suite_id="part_test",
        version="1",
        env=SuiteEnvSpec(),
        splits={
            "train": SplitBudget(episodes_per_profile=3),
            "tuning": SplitBudget(episodes_per_profile=2),
            "eval": SplitBudget(episodes_per_profile=2),
        },
        profiles=[
            ProfileSpec(id="easy", difficulty_preset_id="easy"),
            ProfileSpec(id="hard", difficulty_preset_id="hard"),
        ],
    )
    full = plan_suite(suite)
    shards = [plan_suite(suite, shard_index=i, num_shards=3) for i in range(3)]
    flattened = [item for shard in shards for item in shard]
    assert len(flattened) == len(full) == 14
    assert {
        (x.split, x.profile.id, x.episode_index, x.scene_seed) for x in flattened
    } == {(x.split, x.profile.id, x.episode_index, x.scene_seed) for x in full}
    # All component scene seeds across splits/profiles are unique.
    assert len({x.scene_seed for x in full}) == len(full)


@pytest.mark.integration
@pytest.mark.envdep
def test_build_verify_strict_runtime_hits_and_freeze(tmp_path):
    suite_file = tiny_suite_yaml(tmp_path / "tiny_nav.yaml")
    db_path = tmp_path / "tiny_nav.db"
    manifest_path = default_manifest_path(db_path)

    scene_cli.build(["--suite", str(suite_file), "--out", str(db_path)])
    assert db_path.is_file() and manifest_path.is_file()

    manifest = load_manifest(manifest_path)
    assert set(manifest.splits) == {"train", "tuning", "eval"}
    assert all(len(entries) == 2 for entries in manifest.splits.values())
    assert manifest.generator_version == "role_traffic_v3"

    # Verify with content check and strict replay sampling.
    scene_cli.verify(
        [
            "--library",
            str(db_path),
            "--content-check",
            "--replay-sample",
            "2",
        ]
    )

    # Runtime reset via LibraryProtocol in strict read_only + require_hit mode: 100% hits.
    run_spec = _make_run_spec(db_path=db_path, manifest_path=manifest_path)
    with closing(build_vector_env(run_spec.env, num_envs=2, seed=7)) as envs:
        for split, order in (
            ("train", "shuffled"),
            ("tuning", "sequential"),
            ("eval", "sequential"),
        ):
            protocol = build_protocol(
                ProtocolRef(
                    name="library",
                    params={
                        "manifest": str(manifest_path),
                        "split": split,
                        "order": order,
                    },
                ),
                seed=7,
                key=f"test:{split}",
                num_envs=2,
            )
            seeds, options = protocol.reset_args(np.array([True, True]))
            _, info = envs.reset(seed=seeds, options=options)
            cache = info["scene_cache"]
            assert list(cache["hit"]) == [True, True]
            expected_keys = {e.scene_key for e in manifest.splits[split]}
            assert set(cache["scene_key"]).issubset(expected_keys)

        # Uncached random reset must fail in strict require_hit mode.
        with pytest.raises(SceneLibraryMissError):
            envs.reset(
                seed=[99999, 99998],
                options={
                    "reset_mask": np.array([True, True]),
                    "per_slot": [
                        {
                            "scene": "rdm",
                            "difficulty_preset_id": "hard",
                            "scene_seed": 999999,
                        },
                        {
                            "scene": "rdm",
                            "difficulty_preset_id": "hard",
                            "scene_seed": 999998,
                        },
                    ],
                },
            )

    # Evaluation list is identical regardless of training seed and runs cleanly.
    ep_a = episode_list(run_spec.eval.protocols, count=None)
    ep_b = episode_list(run_spec.eval.protocols, count=None)
    assert len(ep_a) == 2 and ep_a == ep_b
    assert all(e.split == "eval" for e in ep_a)

    with closing(
        build_vector_env(run_spec.env, num_envs=2, seed=0, evaluation=True)
    ) as eval_envs:
        model = build_actor_critic(
            model_config(
                eval_envs.single_observation_space,
                eval_envs.single_action_space,
                channels=[8, 16, 16],
                features=16,
            )
        )
        records = list(
            evaluate(
                ActorPolicy(model, "ppo@0"),
                eval_envs,
                ep_a,
                run_id="r",
                seed=0,
                checkpoint_step=0,
            )
        )
    assert len(records) == 2
    assert all(r.split == "eval" for r in records)
    assert {r.scene_key for r in records} == {
        e.scene_key for e in manifest.splits["eval"]
    }

    # Provenance captures library and manifest hashes.
    run_dir = RunDirectory.for_run(tmp_path / "runs", run_spec, seed=0)
    run_dir.create(run_spec, 0, repo=ROOT)
    prov = json.loads(run_dir.provenance.read_text(encoding="utf-8"))
    assert prov["files"]["scene_library"] == manifest.library_sha256
    assert prov["files"]["manifest:train"] is not None
    assert prov["files"]["manifest:eval"] is not None

    # A scene whose stored ego route cannot be measured fails verify and freeze.
    broken_db = tmp_path / "broken.db"
    broken_db.write_bytes(db_path.read_bytes())
    broken_key = manifest.splits["eval"][0].scene_key
    with sqlite3.connect(broken_db) as conn:
        (actors_json,) = conn.execute(
            "SELECT actors_json FROM scenes WHERE scene_key = ?", (broken_key,)
        ).fetchone()
        actors = json.loads(actors_json)
        x, y = actors["agent"]["route_x"][0], actors["agent"]["route_y"][0]
        actors["agent"]["route_x"], actors["agent"]["route_y"] = [x, x], [y, y]
        conn.execute(
            "UPDATE scenes SET actors_json = ? WHERE scene_key = ?",
            (json.dumps(actors), broken_key),
        )
        conn.commit()
    report = verify_library(broken_db, manifest_path, check_hash=False)
    assert not report.ok
    assert f"Invalid scene {broken_key} (split 'eval'): zero-length ego route" in (
        report.errors
    )

    # Freeze locks both files read-only; strict replay still works afterwards.
    scene_cli.freeze(["--library", str(db_path)])
    frozen = load_manifest(manifest_path)
    assert frozen.frozen is True
    assert not os.access(db_path, os.W_OK)
    assert not os.access(manifest_path, os.W_OK)
    scene_cli.verify(["--library", str(db_path), "--replay-sample", "1"])

    # Restore write bit so pytest tmp_path cleanup succeeds cleanly.
    for path in (db_path, manifest_path):
        path.chmod(path.stat().st_mode | stat.S_IWUSR)


@pytest.mark.integration
@pytest.mark.envdep
def test_sharded_merge_idempotency_conflict_and_cross_split_detection(tmp_path):
    suite_file = tiny_suite_yaml(tmp_path / "tiny_nav.yaml")
    shard0 = tmp_path / "shard_0.db"
    shard1 = tmp_path / "shard_1.db"
    merged_db = tmp_path / "merged.db"

    scene_cli.build(
        [
            "--suite",
            str(suite_file),
            "--shards",
            "2",
            "--shard-index",
            "0",
            "--out",
            str(shard0),
        ]
    )
    scene_cli.build(
        [
            "--suite",
            str(suite_file),
            "--shards",
            "2",
            "--shard-index",
            "1",
            "--out",
            str(shard1),
        ]
    )

    scene_cli.merge(["--out", str(merged_db), "--inputs", str(shard0), str(shard1)])
    scene_cli.verify(["--library", str(merged_db), "--replay-sample", "2"])

    # Merging an overlapping identical shard is idempotent.
    second = merge_shards(merged_db, [shard0])
    assert second.scenes_inserted == 0
    assert second.scenes_skipped > 0

    # Conflicting row in a duplicate shard must fail loudly.
    bad_shard = tmp_path / "bad_shard.db"
    bad_shard.write_bytes(shard0.read_bytes())
    with sqlite3.connect(bad_shard) as conn:
        conn.execute("UPDATE scenes SET generator_version = 'tampered_v0'")
        conn.commit()
    with pytest.raises(ShardConflictError):
        merge_shards(merged_db, [bad_shard])

    # Cross-split duplicate detection in verify_library.
    mpath = default_manifest_path(merged_db)
    manifest = load_manifest(mpath)
    leaked = manifest.model_copy(
        update={
            "splits": {
                **manifest.splits,
                "eval": [*manifest.splits["eval"], manifest.splits["train"][0]],
            }
        }
    )
    leaked_path = tmp_path / "leaked.manifest.json"
    save_manifest(leaked, leaked_path)
    report = verify_library(merged_db, leaked_path)
    assert not report.ok
    assert any("Cross-split duplicate" in err for err in report.errors)


@pytest.mark.integration
@pytest.mark.envdep
def test_parallel_sharded_build_auto_merges_and_replays(tmp_path):
    suite = load_suites(SUITES)["navigation_v2"]
    out_db = tmp_path / "parallel.db"

    scene_cli.build(
        [
            "--suite",
            suite.suite_id,
            "--episodes-per-profile",
            "1",
            "--shards",
            "2",
            "--out",
            str(out_db),
        ]
    )
    scene_cli.verify(["--library", str(out_db), "--replay-sample", "2"])
    manifest = load_manifest(default_manifest_path(out_db))
    assert manifest.env.signals_enabled
    assert sum(map(len, manifest.splits.values())) == 3 * len(suite.profiles)
    with closing(sqlite3.connect(out_db)) as db:
        for entries in manifest.splits.values():
            assert {entry.profile for entry in entries} == {
                p.id for p in suite.profiles
            }
            for entry in entries:
                assert entry.options["signals_enabled"] is True
                (actors,) = db.execute(
                    "SELECT actors_json FROM scenes WHERE scene_key = ?",
                    (entry.scene_key,),
                ).fetchone()
                assert len(json.loads(actors)["signals"]) == 36

        # A stale cache with a valid route but missing lights must fail verification.
        payload = json.loads(actors)
        payload["signals"] = []
        db.execute(
            "UPDATE scenes SET actors_json = ? WHERE scene_key = ?",
            (json.dumps(payload), entry.scene_key),
        )
        db.commit()
    assert any(
        "Missing traffic lights" in error
        for error in verify_library(out_db, check_hash=False).errors
    )
