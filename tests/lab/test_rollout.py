import numpy as np
import pytest

from carlabev_lab.algorithms.rollout import WINDOW, EpisodeTracker, slot_value


class Envs:
    """Two slots; reset reports a cache hit and a scene key only for slot 0."""

    num_envs = 2

    def __init__(self):
        self.calls = []

    def reset(self, seed=None, options=None):
        self.calls.append((seed, options))
        info = {
            "scene_cache": {
                "hit": np.array([True, False]),
                "_hit": np.array([True, False]),
            },
            "scene_descriptor": {
                "scene_key": np.array(["k0", ""], dtype=object),
                "_scene_key": np.array([True, False]),
            },
        }
        return np.zeros((2, 1), np.float32), info


class Protocol:
    def reset_args(self, mask):
        return [7 if m else None for m in mask], {"mask": list(mask)}


def finished(returns, terminations, progress=None):
    episode = {
        "return": np.array(returns, dtype=float),
        "length": np.array([10, 20]),
        "termination": np.array(terminations, dtype=object),
    }
    if progress is not None:
        episode["final_progress"] = np.array(progress, dtype=float)
        episode["_final_progress"] = np.array([True, True])
    return {"episode_info": episode}


@pytest.mark.unit
def test_slot_value_respects_the_reported_mask():
    info = {"x": np.array([1, 2]), "_x": np.array([False, True])}
    assert slot_value(info, "x", 0, "missing") == "missing"
    assert slot_value(info, "x", 1) == 2
    assert slot_value({"x": [5]}, "x", 0) == 5  # no mask: every slot reported
    assert slot_value(None, "x", 0, 3) == 3
    assert slot_value({}, "x", 0) is None


@pytest.mark.unit
def test_reset_passes_protocol_arguments_and_counts_cache_hits():
    envs, tracker = Envs(), EpisodeTracker(2)
    tracker.reset(envs, Protocol(), np.array([True, True]))

    assert envs.calls == [([7, 7], {"mask": [True, True]})]
    assert tracker.slot_scene_keys == ["k0", None]
    assert tracker.slot_cache_hits == [True, None]
    assert tracker.metrics() == {"cache/resets": 2.0, "cache/hit_rate": 1.0}

    tracker.begin_iteration()
    assert tracker.metrics() == {}


@pytest.mark.unit
def test_record_writes_one_row_per_finished_slot_with_scene_metadata():
    tracker = EpisodeTracker(2)
    tracker.reset(Envs(), Protocol(), np.array([True, True]))
    tracker.record(
        finished([1.5, -2.0], ["success", "collision"], progress=[1.2, 0.4]),
        done=np.array([True, True]),
        terminated=np.array([True, True]),
        truncated=np.array([False, False]),
        step=64,
    )

    rows = tracker.pop()
    assert rows == [
        {
            "step": 64,
            "return": 1.5,
            "length": 10,
            "termination": "success",
            "terminated": True,
            "truncated": False,
            "route_completion": 1.0,  # clipped to [0, 1]
            "scene_key": "k0",
            "cache_hit": True,
        },
        {
            "step": 64,
            "return": -2.0,
            "length": 20,
            "termination": "collision",
            "terminated": True,
            "truncated": False,
            "route_completion": 0.4,
        },
    ]
    assert tracker.pop() == []
    metrics = tracker.metrics()
    assert metrics["episode/return"] == pytest.approx(-0.25)
    assert metrics["episode/success_rate"] == 0.5
    assert metrics["episode/collision_rate"] == 0.5
    assert metrics["episode/timeout_rate"] == 0.0
    assert metrics["episode/route_completion"] == pytest.approx(0.7)


@pytest.mark.unit
def test_only_finished_slots_are_recorded():
    tracker = EpisodeTracker(2)
    tracker.record(
        finished([1.0, 9.0], ["max_actions", "x"]),
        done=np.array([True, False]),
        terminated=np.array([False, False]),
        truncated=np.array([True, False]),
        step=2,
    )
    (row,) = tracker.pop()
    assert row["return"] == 1.0 and row["truncated"] and "route_completion" not in row
    assert tracker.metrics()["episode/timeout_rate"] == 1.0


@pytest.mark.unit
def test_rolling_windows_round_trip_and_old_checkpoints_load():
    tracker = EpisodeTracker(2)
    for i in range(WINDOW + 5):
        tracker.record(
            finished([float(i), 0.0], ["success", "x"]),
            done=np.array([True, False]),
            terminated=np.array([True, False]),
            truncated=np.array([False, False]),
            step=i,
        )
    state = tracker.state_dict()
    assert set(state) == {
        "returns",
        "lengths",
        "successes",
        "collisions",
        "timeouts",
        "route_completions",
    }
    assert len(state["returns"]) == WINDOW and state["returns"][0] == 5.0

    restored = EpisodeTracker(2)
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert restored.metrics() == tracker.metrics()


@pytest.mark.unit
def test_a_checkpoint_with_only_some_windows_reports_what_it_has():
    """Checkpoints written before the other windows existed hold only `returns`."""
    old = EpisodeTracker(2)
    old.load_state_dict({"returns": [1.0, 3.0]})
    assert old.mean_return() == 2.0
    assert old.metrics() == {"episode/return": 2.0}
