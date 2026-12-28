"""Reading datasets: exact observations, checked shards, no silent choices."""

import json
import shutil
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch

from carlabev_lab.algorithms.off_policy import unpack_observations
from carlabev_lab.core.frames import FrameCodec
from carlabev_lab.data.demonstrations import (
    Demonstrations,
    nested_subset,
    read_dataset,
)
from carlabev_lab.data.recorder import Dataset, Recorder

pytestmark = pytest.mark.unit
LENGTHS = {0: 6, 2: 1, 3: 4, 4: 3, 7: 5, 8: 2, 9: 7}
PROFILE = {0: "easy", 2: "easy", 3: "easy", 4: "hard", 7: "hard", 8: "hard", 9: "none"}


class Labeller:
    policy_id, mode = "expert", "rule_based"

    def act(self, obs, info):
        return info["autopilot"]["action"]


def observations(position, stack, image):
    rng = np.random.default_rng(position)
    high, dtype = (256, np.uint8) if image else (2, np.float32)
    frames = [
        rng.integers(0, high, (2, 5, 6)).astype(dtype) for _ in range(LENGTHS[position])
    ]
    held, out = [frames[0]] * stack, []
    for frame in frames:
        held = [*held[1:], frame]
        out.append(np.concatenate(held))
    return np.stack(out)


def write_episodes(path, records):
    rows = [vars(record).copy() for record in records]
    for row in rows:
        if row["episode"] >= 8:
            row["infraction/collision_vehicle"] = 1  # a column only some shards have
    pd.DataFrame(rows).to_parquet(path, index=False)


def write_dataset(root, stack=4, image=False, until=None):
    shape = (stack * 2, 5, 6)
    if image:
        space = gym.spaces.Box(0, 255, shape, np.uint8)
    else:
        space = gym.spaces.Box(0.0, 1.0, shape, np.float32)
    codec = FrameCodec(space, stack)
    settings = {
        "observation": {
            "shape": list(shape),
            "frame_stack": stack,
            "encoding": codec.encoding,
            "frame_bytes": codec.frame_bytes,
        }
    }
    keys = {position: str(position) for position in LENGTHS}
    with Dataset(root, settings, list(LENGTHS), 3) as dataset:
        writer = Recorder(dataset, codec, Labeller(), write_episodes, scene_keys=keys)
        for position in list(LENGTHS)[:until]:
            for t, obs in enumerate(observations(position, stack, image)):
                label = np.array([(position * 10 + t) % 30])
                info = {
                    "autopilot": {
                        "action": label,
                        "action_continuous": np.array([[0.3, 0.0, 0.0]]),
                        "constraint": np.array(["free" if t else "emergency"], object),
                    }
                }
                who = (SimpleNamespace(index=position),)
                writer.observe(who, obs[None], info, label)
            writer.finish(
                SimpleNamespace(
                    episode=position,
                    length=LENGTHS[position],
                    scene_key=str(position),
                    family="navigation",
                    profile=PROFILE[position],
                    variant="",
                )
            )
    return root


def read(root, **options):
    return read_dataset(root, pd.read_parquet, **options)


@pytest.mark.parametrize("image", [False, True], ids=["masks", "image"])
@pytest.mark.parametrize("stack", [1, 2, 4])
@pytest.mark.parametrize(
    "chosen",
    [list(LENGTHS), [9], [2, 4, 8], [9, 0, 3]],
    ids=["all", "last", "middles", "unordered"],
)
def test_batches_are_the_recorded_observations(tmp_path, image, stack, chosen):
    recorded = read(write_dataset(tmp_path / "d", stack, image))
    demos = Demonstrations(recorded, chosen)
    kept = sorted(chosen)
    expected = np.concatenate([observations(p, stack, image) for p in kept])
    labels = [(p * 10 + t) % 30 for p in kept for t in range(LENGTHS[p])]

    assert len(demos) == len(labels)
    rows = np.random.default_rng(0).permutation(len(demos))
    batch = demos.batch(rows)
    assert batch["obs"].dtype == np.uint8
    np.testing.assert_array_equal(batch["obs"], expected[rows])
    assert batch["expert_action"].tolist() == [labels[row] for row in rows]
    assert demos.observation_space.shape == expected.shape[1:]


def test_encoded_batches_decode_on_the_device_like_the_replay_s(tmp_path):
    demos = Demonstrations(read(write_dataset(tmp_path / "d")), list(LENGTHS))
    rows = np.arange(len(demos))
    encoded = demos.batch(rows, packed=True)["obs"]
    decoded = unpack_observations(torch.as_tensor(encoded), demos)
    np.testing.assert_array_equal(decoded.numpy(), demos.batch(rows)["obs"])


def test_sampling_is_seeded_and_reaches_every_decision(tmp_path):
    demos = Demonstrations(read(write_dataset(tmp_path / "d")), list(LENGTHS))

    def draw(seed, size=64):
        return demos.sample(size, np.random.default_rng(seed))["expert_action"]

    np.testing.assert_array_equal(draw(1), draw(1))
    assert set(draw(2, 2000)) == set(demos.steps["expert_action"])
    with pytest.raises(IndexError):
        demos.batch(np.array([len(demos)]))
    with pytest.raises(IndexError):
        demos.batch(np.array([-1]))


def test_labels_and_episodes_are_read_without_frames(tmp_path, monkeypatch):
    root = write_dataset(tmp_path / "d")
    opened, getitem = [], np.lib.npyio.NpzFile.__getitem__

    def spy(self, key):
        opened.append(key)
        return getitem(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", spy)
    recorded = read(root)
    assert opened and "frames" not in opened
    assert recorded.complete
    assert recorded.episodes["episode"].tolist() == sorted(LENGTHS)
    assert recorded.episodes["infraction/collision_vehicle"].fillna(0).sum() == 2


def test_an_unfinished_recording_is_read_only_when_allowed(tmp_path):
    root = write_dataset(tmp_path / "d", until=4)
    with pytest.raises(ValueError, match="incomplete"):
        read(root)
    partly = read(root, allow_incomplete=True)
    assert not partly.complete
    assert partly.episodes["episode"].tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="has no episodes"):
        Demonstrations(partly, [4])


def test_what_is_not_a_dataset_is_named(tmp_path):
    with pytest.raises(ValueError, match="not a dataset"):
        read(tmp_path)
    with pytest.raises(ValueError, match="no finished shard"):
        read(write_dataset(tmp_path / "d", until=1), allow_incomplete=True)


def test_another_format_is_refused(tmp_path):
    root = write_dataset(tmp_path / "d")
    document = json.loads((root / "manifest.json").read_text())
    document["settings"]["format_version"] = 2
    (root / "manifest.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="format 2"):
        read(root)


def rewrite(shard, change):
    steps = dict(np.load(shard / "steps.npz"))
    change(steps)
    np.savez_compressed(shard / "steps.npz", **steps)


def reorder(steps):
    steps["step"] = steps["step"][::-1].copy()


def regroup(steps):
    steps["episode"] = steps["episode"][::-1].copy()


def shorten(steps):
    steps["expert_action"] = steps["expert_action"][:-1]


def unlabel(steps):
    del steps["expert_action"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (reorder, "steps are not"),
        (regroup, "grouped by episode"),
        (shorten, "expert_action has"),
        (unlabel, "damaged"),
    ],
)
def test_damaged_labels_are_refused(tmp_path, change, message):
    root = write_dataset(tmp_path / "d")
    rewrite(root / "shards" / "00001", change)
    with pytest.raises(ValueError, match=message):
        read(root)


def test_a_truncated_file_is_refused(tmp_path):
    root = write_dataset(tmp_path / "d")
    path = root / "shards" / "00001" / "steps.npz"
    path.write_bytes(path.read_bytes()[:-40])
    with pytest.raises(ValueError, match="damaged"):
        read(root)


def test_a_shard_in_another_s_place_is_refused(tmp_path):
    root = write_dataset(tmp_path / "d")
    shutil.rmtree(root / "shards" / "00001")
    shutil.copytree(root / "shards" / "00000", root / "shards" / "00001")
    with pytest.raises(ValueError, match="manifest plans"):
        read(root)


def test_damaged_frames_are_refused_when_loaded(tmp_path):
    root = write_dataset(tmp_path / "d")

    def cut(steps):
        steps["frames"] = steps["frames"][:, :-1]

    rewrite(root / "shards" / "00000", cut)
    recorded = read(root)
    with pytest.raises(ValueError, match="frames have shape"):
        Demonstrations(recorded, list(LENGTHS))


def test_subsets_are_nested_and_cover_the_profiles(tmp_path):
    recorded = read(write_dataset(tmp_path / "d"))
    everyone = list(LENGTHS)
    subsets = [nested_subset(recorded.episodes, everyone, n) for n in range(1, 8)]
    for small, large in zip(subsets, subsets[1:], strict=False):
        assert set(small) < set(large)
    assert {PROFILE[p] for p in subsets[2]} == {"easy", "hard", "none"}
    assert subsets[-1] == sorted(LENGTHS)
    # Never outside the positions given, e.g. the successful episodes.
    assert set(nested_subset(recorded.episodes, [2, 8, 9], 2)) <= {2, 8, 9}
    for count in (0, 4):
        with pytest.raises(ValueError, match="cannot take"):
            nested_subset(recorded.episodes, [2, 8, 9], count)


def test_no_episodes_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no episodes"):
        Demonstrations(read(write_dataset(tmp_path / "d")), [])
