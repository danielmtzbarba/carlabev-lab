"""Statistics of demonstration datasets."""

import json

import numpy as np
import pandas as pd
import pytest

from carlabev_lab.cli import data_stats
from carlabev_lab.data.demonstrations import RecordedDataset
from carlabev_lab.envs.actions import action_table, played_controls
from carlabev_lab.metrics import demonstrations as metrics
from carlabev_lab.metrics.comfort import NUPLAN_COMFORT_V1
from carlabev_lab.metrics.single_run import wilson

pytestmark = pytest.mark.unit

# position: profile, decisions, termination, infractions, invalid
EPISODES = {
    0: ("easy", 4, "success", 0, ""),
    1: ("easy", 2, "collision", 1, ""),
    2: ("hard", 6, "success", 0, ""),
    3: ("hard", 3, "success", 1, ""),  # completed, but with an infraction
    4: ("hard", 5, "success", 0, "zero_length_route"),
}


def episodes(spec=EPISODES, mode="rule_based"):
    rows = []
    for position, (profile, length, termination, hits, invalid) in spec.items():
        rows.append(
            {
                "episode": position,
                "suite": "0:library",
                "family": "rdm",
                "profile": profile,
                "variant": "",
                "policy_mode": mode,
                "scene_key": f"scene-{position}",
                "termination": termination,
                "length": length,
                "duration_s": length * 0.1,
                "invalid_reason": invalid,
                "route_length_m": 100.0,
                "route_progress_m": 100.0,
                "route_completion": 1.0,
                "distance_driven_m": 10.0 * length,
                "distance_offroad_m": 0.0,
                "infraction/collision_vehicle": hits,
                **{f"comfort/{name}": 0.0 for name in NUPLAN_COMFORT_V1.extrema},
            }
        )
    return pd.DataFrame(rows)


def test_selection_uses_the_evaluation_s_success():
    assert metrics.select_episodes(episodes(), "all") == [0, 1, 2, 3]
    assert metrics.select_episodes(episodes(), "successful") == [0, 2]
    with pytest.raises(ValueError, match="select must be"):
        metrics.select_episodes(episodes(), "best")


def test_coverage_per_profile_and_in_total():
    table = metrics.coverage(episodes()).set_index("profile")
    easy, hard = table.loc["easy"], table.loc["hard"]
    assert (easy["episodes"], easy["transitions"]) == (2, 6)
    assert (hard["episodes"], hard["transitions"]) == (2, 9)
    assert (easy["success"], hard["success"]) == (0.5, 0.5)
    total = table[table["suite"] == "total"].iloc[0]
    assert (total["episodes"], total["transitions"]) == (4, 15)
    assert total["hours"] == pytest.approx(1.5 / 3600)
    assert total["km"] == pytest.approx(0.15)
    assert (total["success_ci_low"], total["success_ci_high"]) == wilson(0.5, 4)
    assert (total["successful_episodes"], total["successful_transitions"]) == (2, 10)


def test_repeated_scenes_are_counted():
    frame = episodes()
    frame["scene_key"] = "same"
    assert metrics.coverage(frame).iloc[-1]["scenes"] == 1


def test_no_valid_episode_is_an_error():
    frame = episodes()
    frame["invalid_reason"] = "zero_length_route"
    with pytest.raises(ValueError, match="no valid episode"):
        metrics.coverage(frame)


def test_a_constraint_being_active_is_not_braking_for_it():
    names = np.array(["lead", "lead", "lead", "free", "emergency", "new"])
    braking = np.array([True, False, False, False, True, False])
    successful = np.array([False, True, True, True, False, False])
    table = metrics.constraint_shares(names, braking, successful).set_index(
        "constraint"
    )
    lead = table.loc["lead"]
    assert (lead["share"], lead["braking_share"]) == (0.5, 1 / 6)
    assert (lead["share_successful"], lead["braking_share_successful"]) == (2 / 3, 0.0)
    assert table.loc["signal", "share"] == 0.0  # listed although there is none
    assert table.loc["new", "share"] == 1 / 6  # and never dropped
    assert table["share"].sum() == pytest.approx(1.0)


def test_shares_of_no_successful_episode_are_undefined():
    table = metrics.constraint_shares(
        np.array(["free"]), np.array([False]), np.array([False])
    )
    assert table["share_successful"].isna().all()


def test_the_action_histogram():
    table = np.array([[0, 0, 1], [0.3, 0, 0], [0.7, 0.5, 0]])
    actions = np.array([1, 1, 1, 0])
    successful = np.array([True, True, False, False])
    out = metrics.action_shares(actions, table, successful)
    assert out["share"].tolist() == [0.25, 0.75, 0.0]
    assert out["share_successful"].tolist() == [0.0, 1.0, 0.0]
    with pytest.raises(ValueError, match="outside"):
        metrics.action_shares(np.array([3]), table, np.array([True]))


def test_continuous_bins_hold_every_decision():
    actions = np.array([[-1.0], [-0.999], [0.0], [1.0]], np.float32)
    out = metrics.action_bins(actions, [("steer", -1.0, 1.0)], np.ones(4, bool), bins=4)
    assert out["decisions"].tolist() == [2, 0, 1, 1]


def test_controls_of_each_kind_of_action_space():
    table = action_table("discrete30_v1")
    assert table.shape == (30, 3)
    played = played_controls("discrete30_v1", np.array([0, 15]))
    np.testing.assert_allclose(played, [[0, 0, 1], [0.3, 0, 0]])
    two_d = played_controls("continuous_gsb_v1", np.array([[0.2, -0.5], [0.1, 0.4]]))
    np.testing.assert_allclose(two_d, [[0, 0.2, 0.5], [0.4, 0.1, 0]])
    gsb = np.array([[0.1, 0.2, 0.0]])
    np.testing.assert_array_equal(played_controls("continuous_gsb_v1", gsb), gsb)


def outcomes(successes, n, profile, first=0):
    return {
        first + i: (profile, 3, "success" if i < successes else "max_actions", 0, "")
        for i in range(n)
    }


def test_the_expert_check_averages_over_profiles():
    ours = episodes(outcomes(80, 80, "easy") | outcomes(10, 20, "hard", 100))
    theirs = episodes(outcomes(18, 20, "easy") | outcomes(18, 20, "hard", 100))
    difference, dataset, reference = metrics.success_difference(ours, theirs)
    assert (dataset, reference) == pytest.approx((0.75, 0.9))
    assert difference.point == pytest.approx(-0.15)
    assert difference.low < -0.15 < difference.high
    assert difference.method == "newcombe"


def test_the_expert_check_refuses_what_it_cannot_compare():
    ours = episodes(outcomes(3, 4, "easy"))
    with pytest.raises(ValueError, match="rule-based"):
        metrics.success_difference(ours, episodes(mode="deterministic"))
    with pytest.raises(ValueError, match="different profiles"):
        metrics.success_difference(ours, episodes(outcomes(3, 4, "hard")))


def recorded(tmp_path, *, complete=True, continuous=False):
    positions = [p for p, spec in EPISODES.items() for _ in range(spec[1])]
    n = len(positions)
    if continuous:
        actions = np.tile(np.float32([0.1, -0.5]), (n, 1))
        space = {"kind": "continuous", "size": 2}
        profile = "continuous_gsb_v1"
    else:
        actions = np.resize([0, 15, 15, 25], n)
        space, profile = {"kind": "discrete", "size": 30}, "discrete30_v1"
    settings = {
        "study": "s",
        "experiment": "e",
        "expert": {"policy": "autopilot"},
        "env": {"action_profile_id": profile},
        "action_space": space,
        "positions": list(EPISODES),
        "preliminary": True,
        "simulator": {"commit": None},
        "library": {"frozen": False},
    }
    return RecordedDataset(
        root=tmp_path / "d",
        settings=settings,
        complete=complete,
        episodes=episodes(),
        steps={
            "episode": np.array(positions),
            "expert_action": actions,
            "expert_constraint": np.resize(["free", "lead"], n),
        },
        shards=[],
    )


@pytest.mark.parametrize("continuous", [False, True])
def test_the_command_prints_and_writes_the_statistics(
    tmp_path, monkeypatch, capsys, continuous
):
    dataset = recorded(tmp_path, complete=False, continuous=continuous)
    monkeypatch.setattr(data_stats, "read_dataset", lambda *a, **k: dataset)
    out = tmp_path / "out"
    data_stats.stats([str(tmp_path / "d"), "--out", str(out)])
    printed = capsys.readouterr().out
    for text in ("incomplete", "preliminary", "1 invalid", "signal", "coverage"):
        assert text in printed

    summary = json.loads((out / "summary.json").read_text())
    assert (summary["episodes"], summary["transitions"]) == (4, 15)
    assert summary["invalid_episodes"] == 1
    constraints = pd.read_csv(out / "constraints.csv")
    assert constraints["decisions"].sum() == 15  # the invalid episode's left out
    actions = pd.read_csv(out / "actions.csv")
    if continuous:
        assert summary["braking_share"] == 1.0
        assert summary["most_common_action_share"] is None
        assert actions.groupby("component")["decisions"].sum().tolist() == [15, 15]
    else:
        assert actions["decisions"].sum() == 15
        assert summary["most_common_action_share"] == actions["share"].max()
    assert len(pd.read_csv(out / "coverage.csv")) == 3


def test_part_of_a_recording_is_not_compared_with_a_reference(
    tmp_path, monkeypatch, capsys
):
    dataset = recorded(tmp_path, complete=False)
    monkeypatch.setattr(data_stats, "read_dataset", lambda *a, **k: dataset)
    reference = tmp_path / "eval.parquet"
    episodes(outcomes(2, 2, "another_profile")).to_parquet(reference, index=False)
    data_stats.stats([str(tmp_path / "d"), "--reference", str(reference)])
    printed = capsys.readouterr().out
    assert "compared once the recording finishes" in printed
    assert "profile by profile" in " ".join(printed.split())


def test_a_changed_action_table_is_refused(tmp_path):
    dataset = recorded(tmp_path)
    dataset.settings["action_space"] = {"kind": "discrete", "size": 29}
    with pytest.raises(ValueError, match="30 actions"):
        data_stats.dataset_statistics(dataset)


def test_what_is_missing_is_named(tmp_path):
    with pytest.raises(SystemExit, match="not a dataset"):
        data_stats.stats([str(tmp_path)])
    with pytest.raises(SystemExit, match="No episode file"):
        data_stats.stats([str(tmp_path), "--reference", str(tmp_path / "no.parquet")])


def test_the_command_is_registered():
    from carlabev_lab.cli import app

    assert app.resolve(["data", "stats", "d"]) == ("data stats", ["d"])
    assert app.COMMANDS["data stats"].target
