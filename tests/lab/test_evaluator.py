"""The evaluator copies the simulator's episode metrics (ENV-01 schema v1) into records."""

import json
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

from carlabev_lab.envs.slots import SlotOptions
from carlabev_lab.evaluation.episodes import Episode
from carlabev_lab.evaluation.evaluator import _section, evaluate
from carlabev_lab.evaluation.external import read_external_records
from carlabev_lab.evaluation.storage import read_episodes, write_episodes


def metrics(
    termination="success", infractions=(), min_ttc_s=None, version=1, length=80.0
):
    ttc = {"time_below_ttc_s": {"1.0": 0.2, "2.0": 0.9}}
    if min_ttc_s is not None:
        # The simulator leaves keys out instead of reporting None.
        ttc |= {"min_ttc_s": min_ttc_s, "min_ttc_t_s": 4.5, "min_ttc_npc_id": "p:1"}
    return {
        "metrics_schema_version": version,
        "outcome": {
            "termination": termination,
            "truncated": termination == "max_actions",
            "duration_s": 12.5,
        },
        "progress": {
            "route_length_m": length,
            "route_progress_m": 60.0,
            "route_completion": 0.75,
            "distance_driven_m": 64.0,
            "distance_offroad_m": 3.0,
        },
        "infractions": [
            {
                "type": kind,
                "t_s": 1.0,
                "step": 10,
                "ego_speed_mps": 5.0,
                "ego_pos_m": [0.0, 0.0],
            }
            for kind in infractions
        ],
        "ttc": ttc,
        "comfort": {
            "lon_accel_min": -3.0,
            "lon_accel_max": 2.0,
            "abs_lat_accel_max": 1.0,
            "abs_yaw_rate_max": 0.3,
            "abs_yaw_accel_max": 0.5,
            "abs_lon_jerk_max": 2.0,
            "abs_jerk_mag_max": 2.5,
        },
    }


def script(steps, episode_metrics, hazard=None, scene_key="k", descriptor=None):
    summary = {
        "termination": episode_metrics["outcome"]["termination"],
        "return": 1.5,
        "length": steps,
        "metrics": episode_metrics,
        "scene_descriptor": {
            "scene_key": scene_key,
            "scene_seed": 11,
            "route_seed": 12,
            "traffic_seed": 13,
            **(descriptor or {}),
        },
    }
    if hazard is not None:
        summary["hazard"] = hazard
    truncated = episode_metrics["outcome"]["truncated"]
    return {
        "scene": "jaywalk",
        "script": {"steps": steps, "truncated": truncated, "summary": summary},
    }


class ScriptedEnv(gym.Env):
    """Plays episodes whose length and final `episode_info` come from reset options."""

    observation_space = gym.spaces.Box(0.0, 1.0, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        idle = {"steps": 1, "truncated": True, "summary": {}}
        self.script = (options or {}).get("script", idle)
        self.t = 0
        key = self.script["summary"].get("scene_descriptor", {}).get("scene_key", "")
        return np.zeros(1, np.float32), {"scene_descriptor": {"scene_key": key}}

    def step(self, action):
        self.t += 1
        if self.t < self.script["steps"]:
            return np.zeros(1, np.float32), 0.0, False, False, {}
        truncated = self.script["truncated"]
        info = {"episode_info": self.script["summary"]}
        return np.zeros(1, np.float32), 0.0, not truncated, truncated, info


class Idle:
    policy_id = "idle"
    mode = "deterministic"

    def reset(self, mask):
        pass

    def act(self, obs, info):
        return np.zeros(len(obs), dtype=np.int64)


def vector(num_envs):
    return gym.vector.SyncVectorEnv(
        [lambda i=i: SlotOptions(ScriptedEnv(), i) for i in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )


def run(episodes, num_envs=2):
    with closing(vector(num_envs)) as envs:
        records = evaluate(
            Idle(), envs, episodes, run_id="r", seed=0, checkpoint_step=100
        )
        return sorted(records, key=lambda r: r.episode)


def episode(index, options, variant=""):
    return Episode(index, "0:catalog", seed=index, options=options, variant=variant)


HAZARD = {
    "npc_id": "p:1",
    "trigger_mode": "reactive",
    "fired": True,
    "trigger_t_s": 3.5,
}


@pytest.mark.unit
def test_records_copy_simulator_metrics():
    episodes = [
        episode(0, script(3, metrics(), hazard=HAZARD, scene_key="a")),
        episode(
            1,
            script(
                5,
                metrics(
                    "collision",
                    infractions=["red_light", "red_light", "collision_pedestrian"],
                    min_ttc_s=0.4,
                ),
                scene_key="b",
            ),
            variant="non_reactive",
        ),
        episode(2, script(2, metrics("max_actions"), scene_key="c")),
    ]

    first, second, third = run(episodes)

    assert first.termination == "success" and first.terminated and not first.truncated
    assert first.route_length_m == 80.0
    assert first.route_completion == 0.75
    assert first.route_progress_m == 60.0
    assert first.distance_driven_m == 64.0
    assert first.distance_offroad_m == 3.0
    assert first.duration_s == 12.5
    assert first.metrics_schema_version == 1
    assert first.infractions == {}
    assert first.comfort["lon_accel_min"] == -3.0
    assert first.ttc == {
        "min_ttc_s": None,
        "min_ttc_t_s": None,
        "time_below_1.0s": 0.2,
        "time_below_2.0s": 0.9,
    }
    assert first.hazard == {
        "npc_id": "p:1",
        "trigger_mode": "reactive",
        "fired": True,
        "trigger_t_s": 3.5,
    }
    assert first.variant == "reactive"
    assert first.seeds == {
        "scene_seed": 11,
        "route_seed": 12,
        "traffic_seed": 13,
        "variation_seed": None,
    }
    assert first.scene_key == "a" and first.scenario == "jaywalk"

    assert second.infractions == {"red_light": 2, "collision_pedestrian": 1}
    assert second.ttc["min_ttc_s"] == 0.4
    assert second.hazard == {}
    assert second.variant == "non_reactive"

    assert third.termination == "max_actions" and third.truncated


@pytest.mark.unit
def test_family_profile_and_variant_come_from_the_simulator():
    jaywalk = {"scene": "jaywalk", "trigger_mode": "reactive"}
    navigation = {"scene": "rdm", "difficulty_preset_id": "medium"}
    library = {"scene": "rdm", "scene_profile_id": "easy"}
    first, second, third = run(
        [
            episode(0, script(2, metrics(), descriptor=jaywalk), variant="reactive"),
            episode(1, script(2, metrics(), descriptor=navigation)),
            episode(2, script(2, metrics(), descriptor=library)),
        ]
    )
    assert (first.family, first.profile, first.variant) == ("jaywalk", "", "reactive")
    assert (second.family, second.profile, second.variant) == ("rdm", "medium", "")
    assert (third.family, third.profile) == ("rdm", "easy")
    assert first.source == "carlabev" and first.extra == {}


@pytest.mark.unit
def test_variant_the_simulator_did_not_run_is_an_error():
    ran = {"scene": "jaywalk", "trigger_mode": "non_reactive"}
    with pytest.raises(ValueError, match="requested variant 'reactive'"):
        run(
            [episode(0, script(2, metrics(), descriptor=ran), variant="reactive")],
            num_envs=1,
        )


@pytest.mark.unit
def test_zero_length_route_is_marked_invalid_and_evaluation_continues():
    first, second = run(
        [
            episode(0, script(2, metrics(length=0.0))),
            episode(1, script(3, metrics())),
        ]
    )
    assert first.invalid_reason == "zero_length_route"
    assert second.invalid_reason == ""


@pytest.mark.unit
def test_missing_or_unknown_metrics_schema_is_an_error():
    with pytest.raises(ValueError, match="schema 2"):
        run([episode(0, script(1, metrics(version=2)))], num_envs=1)

    no_metrics = script(1, metrics())
    del no_metrics["script"]["summary"]["metrics"]
    with pytest.raises(ValueError, match="schema None"):
        run([episode(0, no_metrics)], num_envs=1)


@pytest.mark.unit
def test_new_fields_round_trip_through_parquet(tmp_path):
    records = run(
        [
            episode(0, script(2, metrics(), hazard=HAZARD)),
            episode(1, script(3, metrics("collision", ["collision_vehicle"], 0.4))),
        ]
    )
    path = tmp_path / "eval.parquet"
    write_episodes(path, records)
    frame = read_episodes(path)

    assert frame["infraction/collision_vehicle"].tolist() == [0, 1]
    assert frame["distance_offroad_m"].tolist() == [3.0, 3.0]
    assert frame["hazard/fired"].tolist()[0] is True
    assert frame["seeds/scene_seed"].tolist() == [11, 11]
    assert np.isnan(frame["ttc/min_ttc_s"].tolist()[0])
    assert frame["ttc/min_ttc_s"].tolist()[1] == 0.4


def jsonable(value):
    if isinstance(value, dict):
        return {
            str(k): jsonable(v) for k, v in value.items() if not str(k).startswith("_")
        }
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class Recording(gym.vector.VectorWrapper):
    """Keeps the raw `episode_info` of every slot that finishes."""

    def __init__(self, env):
        super().__init__(env)
        self.finished = []

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        for slot in np.flatnonzero(np.asarray(terminated) | np.asarray(truncated)):
            self.finished.append(_section(info, "episode_info", slot))
        return obs, reward, terminated, truncated, info


@pytest.mark.integration
@pytest.mark.envdep
def test_records_equal_what_the_simulator_reports(monkeypatch, tmp_path):
    from typing import get_args

    from CarlaBEV.contracts.info import InfractionType

    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.factory import build_vector_env
    from carlabev_lab.evaluation.episodes import episode_list
    from carlabev_lab.metrics.driving_score import PENALTIES_V1, PENALTIES_V2

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "assets").symlink_to(root / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = load_studies(root / "configs" / "studies")["high_risk"]["exp_4"]
    env = spec.env.model_copy(update={"vector": "sync", "max_episode_duration_s": 3.0})
    episodes = episode_list(spec.eval.protocols, count=4)

    with closing(
        Recording(build_vector_env(env, num_envs=2, seed=0, evaluation=True))
    ) as envs:
        records = list(
            evaluate(Idle(), envs, episodes, run_id="r", seed=0, checkpoint_step=0)
        )
        raw = envs.finished

    assert len(records) == len(raw) == 4
    for record, summary in zip(records, raw, strict=True):
        metrics = summary["metrics"]
        assert record.termination == metrics["outcome"]["termination"]
        assert record.duration_s == metrics["outcome"]["duration_s"]
        assert record.family == summary["scene_descriptor"]["scene"]
        assert record.variant == summary["scene_descriptor"]["trigger_mode"]
        for name in (
            "route_length_m",
            "route_progress_m",
            "route_completion",
            "distance_driven_m",
            "distance_offroad_m",
        ):
            assert getattr(record, name) == metrics["progress"][name]
        assert record.comfort == metrics["comfort"]
        assert sum(record.infractions.values()) == len(metrics["infractions"])
    for table in (PENALTIES_V1, PENALTIES_V2):
        assert table.names == set(get_args(InfractionType))

    # The same episodes written as external JSONL (as a CARLA harness would) and
    # read back give identical records; real simulator output passes the contract.
    path = tmp_path / "external.jsonl"
    with path.open("w") as handle:
        for record, summary in zip(records, raw, strict=True):
            line = {
                "source": "carlabev",
                "run_id": "r",
                "episode": record.episode,
                "seed": 0,
                "checkpoint_step": 0,
                "policy_id": "idle",
                "policy_mode": "deterministic",
                "suite": record.suite,
                "scenario": record.scenario,
                "split": record.split,
                "terminated": record.terminated,
                "truncated": record.truncated,
                "scene_key": record.scene_key,
                "episode_info": summary,
            }
            handle.write(json.dumps(jsonable(line)) + "\n")
    assert read_external_records(path) == records


@pytest.mark.unit
def test_external_record_with_bad_metrics_names_its_line(tmp_path):
    path = tmp_path / "external.jsonl"
    good = {
        "source": "carla",
        "run_id": "r",
        "episode": 0,
        "seed": 0,
        "checkpoint_step": 0,
        "policy_id": "p",
        "policy_mode": "deterministic",
        "suite": "s",
        "scenario": "a",
        "split": "eval",
        "terminated": True,
        "truncated": False,
        "episode_info": {"return": 1.0, "length": 3, "metrics": metrics()},
        "extra": {"carla_version": "1.0", "collision_sensor_hits": 0},
    }
    bad = json.loads(json.dumps(good))
    del bad["episode_info"]["metrics"]["progress"]
    path.write_text(json.dumps(good) + "\n\n" + json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match=r"external.jsonl:3"):
        read_external_records(path)

    null_return = json.loads(json.dumps(good))
    null_return["episode_info"]["return"] = None
    path.write_text(json.dumps(good) + "\n" + json.dumps(null_return) + "\n")
    with pytest.raises(ValueError, match=r"external.jsonl:2"):
        read_external_records(path)

    path.write_text(json.dumps(good) + "\n")
    (record,) = read_external_records(path)
    assert record.source == "carla"
    assert record.extra == {"carla_version": "1.0", "collision_sensor_hits": 0}
    assert record.route_completion == 0.75


@pytest.mark.integration
@pytest.mark.envdep
def test_both_trigger_modes_flow_through_records_and_paired_differences(
    monkeypatch, tmp_path
):
    """Authored scenes requested in each mode (the suite will come from ENV-03)."""
    from CarlaBEV.config import AuthoredSceneReset, build_authored_scene_options

    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.factory import build_vector_env
    from carlabev_lab.evaluation.storage import episodes_frame
    from carlabev_lab.metrics.aggregate import variant_differences

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "assets").symlink_to(root / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = load_studies(root / "configs" / "studies")["high_risk"]["exp_4"]
    env = spec.env.model_copy(update={"vector": "sync", "max_episode_duration_s": 3.0})

    episodes = []
    for scene in ("jaywalk-01.01", "leadbrake-01.01"):
        for mode in ("non_reactive", "reactive"):
            options = build_authored_scene_options(
                AuthoredSceneReset(
                    config_file=f"assets/scenes/{scene}.json", trigger_mode=mode
                )
            )
            episodes.append(
                Episode(len(episodes), "0:catalog", 7, options, variant=mode)
            )

    records = []
    with closing(build_vector_env(env, num_envs=2, seed=0, evaluation=True)) as envs:
        for seed in (0, 1):  # two "training seeds" of the same policy
            records += evaluate(
                Idle(), envs, episodes, run_id="r", seed=seed, checkpoint_step=0
            )

    assert len(records) == 8
    for record in records:
        assert record.variant == episodes[record.episode].variant
        assert record.family in {"jaywalk", "lead_brake"}
        assert record.hazard["trigger_mode"] == record.variant
    frame = episodes_frame(records).assign(group="idle")
    table = variant_differences(frame, metric_names=["route_completion"], reps=100)
    assert set(table["family"]) == {"jaywalk", "lead_brake", "mean"}


@pytest.mark.unit
def test_csv_and_parquet_agree_on_missing_values(tmp_path):
    records = run(
        [
            episode(0, script(2, metrics(), hazard=HAZARD)),
            episode(1, script(3, metrics("collision", ["collision_vehicle"], 0.4))),
        ]
    )
    frames = []
    for name in ("eval.parquet", "eval.csv"):
        write_episodes(tmp_path / name, records)
        frames.append(read_episodes(tmp_path / name))
    parquet, csv = frames

    # Episode 1 has no hazard: empty, not 0 (which would read as "did not fire").
    for frame in frames:
        assert pd.isna(frame.loc[1, "hazard/fired"])
        assert pd.isna(frame.loc[1, "hazard/trigger_mode"])
        assert pd.isna(frame.loc[0, "ttc/min_ttc_s"])
        assert frame["infraction/collision_vehicle"].tolist() == [0, 1]
    assert list(parquet.columns) == list(csv.columns)


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("suffix", ["parquet", "csv"])
def test_episode_file_schema(monkeypatch, tmp_path, suffix):
    """LAB-03: required columns and types, nothing missing, one row per episode."""
    from pandas.api import types

    from carlabev_lab.cli.session import evaluate_to_file
    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.evaluation.storage import EPISODE_COLUMNS
    from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "assets").symlink_to(root / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = load_studies(root / "configs" / "studies")["high_risk"]["exp_4"]
    env = spec.env.model_copy(update={"vector": "sync", "max_episode_duration_s": 2.0})
    spec = spec.model_copy(update={"env": env})

    path = tmp_path / f"eval.{suffix}"
    records = evaluate_to_file(
        Idle(),
        spec,
        path,
        episodes=9,
        num_envs=2,
        seed=0,
        step=0,
        run_id="r",
        quiet=True,
    )
    frame = read_episodes(path)

    # One row per listed episode, each exactly once.
    assert len(frame) == len(records) == 9
    assert sorted(frame["episode"]) == list(range(9))

    comfort = [f"comfort/{name}" for name in NUPLAN_COMFORT_V1.extrema]
    required = [*EPISODE_COLUMNS, *comfort]
    assert set(required) <= set(frame.columns)
    assert not frame[required].isna().any().any()

    checks = {
        str: lambda c: frame[c].map(type).eq(str).all(),
        int: lambda c: types.is_integer_dtype(frame[c]),
        float: lambda c: types.is_float_dtype(frame[c]),
        bool: lambda c: types.is_bool_dtype(frame[c]),
    }
    for name, kind in EPISODE_COLUMNS.items():
        assert checks[kind](name), f"{name} should be {kind.__name__}"
    for name in comfort:
        assert types.is_float_dtype(frame[name]), name
    for name in (c for c in frame.columns if c.startswith("infraction/")):
        assert types.is_integer_dtype(frame[name]), name


class RandomPolicy:
    policy_id, mode = "random", "stochastic"

    def __init__(self, envs):
        self.rng = np.random.default_rng(0)
        self.actions = envs.single_action_space.n

    def reset(self, mask):
        pass

    def act(self, obs, info):
        return self.rng.integers(self.actions, size=len(obs))


class AutopilotPolicy:
    """The simulator's rule-based driver; needs a single sync env."""

    policy_id, mode = "autopilot", "rule_based"

    def __init__(self, envs):
        from CarlaBEV.src.control.autopilot import Autopilot

        self.env = envs.unwrapped.envs[0].unwrapped
        self.pilot = Autopilot()

    def reset(self, mask):
        self.pilot.reset(self.env)

    def act(self, obs, info):
        return np.asarray([self.pilot.act(self.env)])


@pytest.mark.integration
@pytest.mark.envdep
def test_exported_termination_counts_equal_the_simulators(monkeypatch, tmp_path):
    """LAB-03: counts per termination cause in the file equal the simulator's."""
    from collections import Counter

    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.factory import build_vector_env
    from carlabev_lab.evaluation.episodes import episode_list
    from carlabev_lab.metrics.aggregate import TERMINATIONS, episode_scores

    root = Path(__file__).resolve().parents[2]
    (tmp_path / "assets").symlink_to(root / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    studies = load_studies(root / "configs" / "studies")
    runs = [  # policies chosen to reach every termination cause
        ("navigation", "exp_1", 60.0, 3, AutopilotPolicy),  # success, timeout
        ("navigation", "exp_1", 20.0, 8, RandomPolicy),  # collision, off_road
        ("navigation_difficulty", "exp_3", 20.0, 12, RandomPolicy),  # out_of_bounds
        ("navigation", "exp_1", 1.0, 2, lambda envs: Idle()),  # timeout
    ]
    records, raw = [], []
    for study, experiment, cap, count, make in runs:
        spec = studies[study][experiment]
        env = spec.env.model_copy(
            update={"vector": "sync", "max_episode_duration_s": cap}
        )
        episodes = episode_list(spec.eval.protocols, count=count)
        # One env: no idle slot can finish an unlisted episode.
        with closing(
            Recording(build_vector_env(env, num_envs=1, seed=0, evaluation=True))
        ) as envs:
            records += evaluate(
                make(envs), envs, episodes, run_id="r", seed=0, checkpoint_step=0
            )
            raw += envs.finished

    # The simulator reports the cause twice; both agree.
    for summary in raw:
        assert summary["termination"] == summary["metrics"]["outcome"]["termination"]
    reported = Counter(str(summary["termination"]) for summary in raw)
    assert set(reported) == set(TERMINATIONS.values())  # every cause reached

    path = tmp_path / "eval.parquet"
    write_episodes(path, records)
    frame = read_episodes(path)
    assert Counter(frame["termination"]) == reported
    scores = episode_scores(frame)
    for name, cause in TERMINATIONS.items():
        assert scores[name].sum() == reported[cause], name
