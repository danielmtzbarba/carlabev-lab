"""The dataset writer: lossless, atomic, and never two recordings in one folder."""

import json
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from carlabev_lab.core.frames import FrameCodec, stack_rows
from carlabev_lab.data.recorder import Dataset, Recorder

pytestmark = pytest.mark.unit
SHAPE = (8, 6, 5)
STACK = 4
LENGTHS = {3: 6, 5: 1, 8: 4, 9: 3, 12: 5}
SETTINGS = {"experiment": "s/e", "env": {"signals": False}}


def observations(position, length):
    rng = np.random.default_rng(position)
    frames = [rng.integers(0, 2, (2, 6, 5)).astype(np.float32) for _ in range(length)]
    held, out = [frames[0]] * STACK, []
    for frame in frames:
        held = [*held[1:], frame]
        out.append(np.concatenate(held))
    return np.stack(out)


class Labeller:
    policy_id, mode = "expert", "rule_based"

    def act(self, obs, info):
        return info["autopilot"]["action"]


def write_episodes(path, records):
    path.write_text(json.dumps([r.episode for r in records]))


def recorder(dataset, write=write_episodes, beta=1.0):
    space = gym.spaces.Box(0.0, 1.0, SHAPE, np.float32)
    keys = {position: f"scene-{position}" for position in LENGTHS}
    return Recorder(
        dataset, FrameCodec(space, STACK), Labeller(), write, scene_keys=keys, beta=beta
    )


def play(writer, positions, slots=2, corrupt=None):
    """A vector evaluation: slots take the episodes in order and idle at the end."""
    waiting, playing = list(positions), [None] * slots
    while True:
        for slot in range(slots):
            if playing[slot] is None and waiting:
                playing[slot] = (waiting.pop(0), 0)
        if not any(playing):
            return
        obs = np.full((slots, *SHAPE), 0.5, np.float32)  # an idle slot's is garbage
        labels, continuous = np.zeros(slots, np.int64), np.empty(slots, object)
        constraint = np.empty(slots, object)
        for slot, item in enumerate(playing):
            continuous[slot], constraint[slot] = [0.0, 0.0, 0.0], "free"
            if item:
                position, t = item
                obs[slot] = observations(position, LENGTHS[position])[t]
                labels[slot] = (position + t) % 30
                continuous[slot] = [0.1 * t, -0.5, 0.0]
                constraint[slot] = "emergency" if t % 2 else "free"
                if corrupt:
                    corrupt(position, t, obs[slot])
        info = {
            "autopilot": {
                "action": labels,
                "action_continuous": continuous,
                "constraint": constraint,
            }
        }
        who = [SimpleNamespace(index=item[0]) if item else None for item in playing]
        executed = (labels + 1) % 30 if writer.beta < 1 else labels
        writer.observe(tuple(who), obs, info, executed)
        for slot, item in enumerate(playing):
            if not item:
                continue
            position, t = item
            playing[slot] = (position, t + 1)
            if t + 1 == LENGTHS[position]:
                writer.finish(
                    SimpleNamespace(
                        episode=position,
                        length=LENGTHS[position],
                        scene_key=f"scene-{position}",
                    )
                )
                playing[slot] = None


def contents(root):
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def record(root, slots=2, **kwargs):
    dataset = Dataset(root, SETTINGS, list(LENGTHS), 2)
    play(recorder(dataset, **kwargs), dataset.missing(), slots)
    return dataset


def test_every_observation_is_rebuilt_exactly(tmp_path):
    record(tmp_path / "d")
    seen = []
    for shard in sorted((tmp_path / "d" / "shards").iterdir()):
        steps = np.load(shard / "steps.npz", allow_pickle=False)
        rows = np.arange(len(steps["step"]))
        stacks = stack_rows(rows, rows - steps["step"], STACK)
        codec = FrameCodec(gym.spaces.Box(0.0, 1.0, SHAPE, np.float32), STACK)
        rebuilt = codec.decode(steps["frames"][stacks])
        for position in dict.fromkeys(steps["episode"].tolist()):
            mine = steps["episode"] == position
            expected = observations(position, LENGTHS[position])
            np.testing.assert_array_equal(rebuilt[mine], expected)
            assert steps["step"][mine].tolist() == list(range(LENGTHS[position]))
            labels = [(position + t) % 30 for t in range(LENGTHS[position])]
            assert steps["expert_action"][mine].tolist() == labels
            seen.append(position)
        assert steps["expert_action_continuous"].shape == (len(rows), 3)
        assert set(steps["expert_constraint"]) <= {"free", "emergency"}
    assert seen == sorted(LENGTHS)


@pytest.mark.parametrize("beta", [1.0, 0.0])
def test_the_executed_and_the_expert_s_action_are_kept_apart(tmp_path, beta):
    record(tmp_path / "d", beta=beta)
    for shard in (tmp_path / "d" / "shards").iterdir():
        steps = np.load(shard / "steps.npz", allow_pickle=False)
        same = steps["executed_action"] == steps["expert_action"]
        assert same.all() if beta == 1 else not same.any()
        assert set(steps["beta"]) == {beta}


@pytest.mark.parametrize("slots", [1, 3, 5, 7])
def test_the_files_do_not_depend_on_the_number_of_envs(tmp_path, slots):
    record(tmp_path / "reference", slots=2)
    record(tmp_path / "other", slots=slots)
    assert contents(tmp_path / "other") == contents(tmp_path / "reference")


def test_the_manifest_counts_what_is_written(tmp_path):
    dataset = record(tmp_path / "d")
    progress = json.loads((dataset.root / "manifest.json").read_text())["progress"]
    assert progress == {
        "complete": True,
        "shards": 3,
        "episodes": len(LENGTHS),
        "transitions": sum(LENGTHS.values()),
    }
    assert dataset.missing() == []


def test_an_interrupted_recording_resumes_to_the_same_files(tmp_path):
    record(tmp_path / "whole")
    dataset = Dataset(tmp_path / "part", SETTINGS, list(LENGTHS), 2)
    play(recorder(dataset), dataset.missing()[:3])  # shard 0, and half of shard 1
    assert dataset.written(0) and not dataset.written(1)

    resumed = Dataset(tmp_path / "part", SETTINGS, list(LENGTHS), 2)
    assert resumed.missing() == [8, 9, 12]
    play(recorder(resumed), resumed.missing())
    assert contents(tmp_path / "part") == contents(tmp_path / "whole")


def test_a_failed_write_leaves_no_shard(tmp_path):
    def fail(path, records):
        raise OSError("disk full")

    dataset = Dataset(tmp_path / "d", SETTINGS, list(LENGTHS), 2)
    with pytest.raises(OSError, match="disk full"):
        play(recorder(dataset, write=fail), dataset.missing())
    assert list((dataset.root / "shards").iterdir()) == []


def test_a_killed_write_leaves_no_shard_and_resumes(tmp_path):
    script = f"""
import os, signal, sys
sys.path.insert(0, {os.path.dirname(__file__)!r})
from pathlib import Path
import test_recorder as t
def killed(path, records):
    os.kill(os.getpid(), signal.SIGKILL)
dataset = t.Dataset(Path({str(tmp_path / "d")!r}), t.SETTINGS, list(t.LENGTHS), 2)
t.play(t.recorder(dataset, write=killed), dataset.missing())
"""
    env = os.environ | {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    child = subprocess.run([sys.executable, "-c", script], env=env, check=False)
    assert child.returncode == -signal.SIGKILL
    left = list((tmp_path / "d" / "shards").iterdir())
    assert left and all(path.name.startswith(".partial-") for path in left)

    record(tmp_path / "d")
    record(tmp_path / "whole")
    assert contents(tmp_path / "d") == contents(tmp_path / "whole")


@pytest.mark.parametrize(
    ("settings", "size", "named"),
    [
        ({**SETTINGS, "env": {"signals": True}}, 2, "env.signals"),
        ({**SETTINGS, "simulator": "patched"}, 2, "simulator"),
        (SETTINGS, 3, "shard_episodes"),
    ],
)
def test_two_recordings_never_share_a_folder(tmp_path, settings, size, named):
    record(tmp_path / "d")
    before = contents(tmp_path / "d")
    with pytest.raises(ValueError, match=named):
        Dataset(tmp_path / "d", settings, list(LENGTHS), size)
    assert contents(tmp_path / "d") == before


def test_a_folder_that_is_not_a_dataset_is_left_alone(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="not a dataset"):
        Dataset(tmp_path, SETTINGS, list(LENGTHS), 2)
    assert [path.name for path in tmp_path.iterdir()] == ["notes.txt"]


def not_binary(position, t, obs):
    if (position, t) == (3, 2):
        obs[-1, 0, 0] = 0.5


def not_shifted(position, t, obs):
    if (position, t) == (3, 2):
        obs[0] = 1 - obs[0]


def not_padded(position, t, obs):
    if (position, t) == (3, 0):
        obs[0] = 1 - obs[0]


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (not_binary, "not binary"),
        (not_shifted, "not a plain frame stack"),
        (not_padded, "not padded"),
    ],
)
def test_an_observation_that_would_lose_information_stops_it(
    tmp_path, corrupt, message
):
    dataset = Dataset(tmp_path / "d", SETTINGS, list(LENGTHS), 2)
    with pytest.raises(ValueError, match=message):
        play(recorder(dataset), dataset.missing(), corrupt=corrupt)
    assert list((dataset.root / "shards").iterdir()) == []


@pytest.mark.parametrize(
    ("scene", "length", "message"),
    [
        ("scene-of-eval", 1, "train split"),
        ("scene-5", 2, "1 decisions recorded"),
    ],
)
def test_a_wrong_scene_or_length_is_never_written(tmp_path, scene, length, message):
    writer = recorder(Dataset(tmp_path / "d", SETTINGS, [5], 1))
    info = {
        "autopilot": {
            "action": np.array([1]),
            "action_continuous": np.array([[0.3, 0.0, 0.0]]),
            "constraint": np.array(["free"], object),
        }
    }
    obs = observations(5, 1)
    writer.observe((SimpleNamespace(index=5),), obs, info, np.array([1]))
    with pytest.raises(ValueError, match=message):
        writer.finish(SimpleNamespace(episode=5, length=length, scene_key=scene))
    assert list((tmp_path / "d" / "shards").iterdir()) == []


def test_a_second_process_is_kept_out_until_the_first_ends(tmp_path):
    script = f"""
import sys, time
sys.path.insert(0, {os.path.dirname(__file__)!r})
from pathlib import Path
import test_recorder as t
dataset = t.Dataset(Path({str(tmp_path / "d")!r}), t.SETTINGS, list(t.LENGTHS), 2)
(dataset.root / "shards" / ".partial-in-progress").mkdir()
print("locked", flush=True)
time.sleep(60)
"""
    env = os.environ | {"PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    first = subprocess.Popen(
        [sys.executable, "-c", script], env=env, stdout=subprocess.PIPE, text=True
    )
    try:
        assert first.stdout.readline().strip() == "locked"
        with pytest.raises(ValueError, match="another process"):
            Dataset(tmp_path / "d", SETTINGS, list(LENGTHS), 2)
        # What the first process is writing was not cleaned up under it.
        assert (tmp_path / "d" / "shards" / ".partial-in-progress").is_dir()
    finally:
        first.kill()  # SIGKILL: the lock must not outlive the process
        first.communicate()
    with Dataset(tmp_path / "d", SETTINGS, list(LENGTHS), 2) as dataset:
        assert len(dataset.missing()) == len(LENGTHS)
    assert not (tmp_path / "d" / "shards" / ".partial-in-progress").exists()
