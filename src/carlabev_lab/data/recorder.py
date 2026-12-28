"""Demonstration datasets: what a driver saw, did and was told to do.

A dataset is a folder::

    manifest.json            what defines it ("settings") and how far it is
    shards/00000/steps.npz   one row per decision, by episode and step
    shards/00000/episodes.parquet   the episodes' records, as `drl eval` writes
    shards/00000/shard.json  the shard's episodes and number of transitions

``steps.npz`` holds, per decision:

- ``frames``: the newest frame, encoded by `core.frames.FrameCodec`. The stack
  of row ``i`` is rebuilt with ``stack_rows(i, i - step[i], frame_stack)``;
- ``episode``, ``step``: the episode's position in its episode list, and the
  decision's index in the episode;
- ``executed_action``, ``expert_action``, and ``beta``, the probability with
  which the expert's action was executed (1 when it drives alone);
- ``expert_action_continuous`` (gas, steer, brake) and ``expert_constraint``.

A shard holds a fixed range of the episode list and appears atomically once
all of them ended, so its content does not depend on the number of envs, and
an interrupted recording resumes by playing only the missing shards. One
process writes a dataset at a time: it holds a lock on ``.lock``, which the
system releases when the process ends, however it ends.
"""

import fcntl
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from carlabev_lab.core.frames import FrameCodec
from carlabev_lab.core.policy import Policy
from carlabev_lab.core.records import EpisodeRecord

FORMAT_VERSION = 1
MANIFEST = "manifest.json"
SHARDS = "shards"
STEPS = "steps.npz"
EPISODES = "episodes.parquet"
SHARD = "shard.json"
PARTIAL = ".partial-"
LOCK = ".lock"


def partition(positions: Iterable[int], shard_episodes: int) -> list[list[int]]:
    """The episode positions of each shard."""
    ordered = sorted(positions)
    return [
        ordered[start : start + shard_episodes]
        for start in range(0, len(ordered), shard_episodes)
    ]


def _write_json(path: Path, document: dict) -> None:
    partial = path.with_name(f"{path.name}.tmp")
    partial.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    os.replace(partial, path)


def _differences(old: Any, new: Any, at: str = "") -> list[str]:
    """Dotted names of the values that differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [
            name
            for key in sorted({*old, *new})
            for name in _differences(old.get(key), new.get(key), f"{at}.{key}")
        ]
    return [] if old == new else [at.lstrip(".")]


class Dataset:
    """A dataset folder and the episodes it still lacks, locked until `close`."""

    def __init__(
        self, root: Path, settings: dict, positions: Sequence[int], shard_episodes: int
    ):
        """Create the dataset, or reopen it if ``settings`` are those it has.

        ``positions`` are the episodes' positions in their list; each
        ``shard_episodes`` of them, in order, make a shard.
        """
        if shard_episodes < 1:
            raise ValueError(f"a shard holds at least 1 episode, not {shard_episodes}")
        self.root = root
        self.settings = json.loads(
            json.dumps(
                {
                    **settings,
                    "format_version": FORMAT_VERSION,
                    "shard_episodes": shard_episodes,
                    "positions": [int(position) for position in positions],
                }
            )
        )
        self.shards = partition(self.settings["positions"], shard_episodes)
        manifest = root / MANIFEST
        if not manifest.is_file() and root.exists():
            if any(path.name != LOCK for path in root.iterdir()):
                raise ValueError(f"{root} is not empty and is not a dataset")
        root.mkdir(parents=True, exist_ok=True)
        self._lock = (root / LOCK).open("a")
        try:
            self._acquire()
            self._open(manifest)
        except BaseException:
            self.close()
            raise

    def _acquire(self) -> None:
        try:
            fcntl.lockf(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(
                f"cannot lock {self.root}, probably because another process is "
                f"recording into it ({error.strerror})"
            ) from None

    def _open(self, manifest: Path) -> None:
        root = self.root
        if manifest.is_file():
            recorded = json.loads(manifest.read_text())["settings"]
            if changed := _differences(recorded, self.settings):
                raise ValueError(
                    f"{root} was recorded with other settings (differs in: "
                    f"{', '.join(changed)}): use another folder, a dataset never "
                    "mixes two recordings"
                )
        (root / SHARDS).mkdir(exist_ok=True)
        for leftover in (root / SHARDS).glob(f"{PARTIAL}*"):
            shutil.rmtree(leftover)  # of a recording that was killed while writing
        self.update_manifest()

    def __enter__(self) -> "Dataset":
        return self

    def __exit__(self, *error) -> None:
        self.close()

    def close(self) -> None:
        """Let another process record into the folder."""
        self._lock.close()

    def shard_path(self, number: int) -> Path:
        return self.root / SHARDS / f"{number:05d}"

    def written(self, number: int) -> bool:
        return (self.shard_path(number) / SHARD).is_file()

    def missing(self) -> list[int]:
        """Positions of the episodes still to record."""
        return [
            position
            for number, shard in enumerate(self.shards)
            if not self.written(number)
            for position in shard
        ]

    def update_manifest(self) -> dict:
        done = [
            json.loads((self.shard_path(number) / SHARD).read_text())
            for number in range(len(self.shards))
            if self.written(number)
        ]
        progress = {
            "complete": len(done) == len(self.shards),
            "shards": len(done),
            "episodes": sum(len(shard["positions"]) for shard in done),
            "transitions": sum(shard["transitions"] for shard in done),
        }
        _write_json(
            self.root / MANIFEST, {"settings": self.settings, "progress": progress}
        )
        return progress


class Recorder:
    """Collects the decisions of the episodes being played and writes their shards.

    Pass `observe` to the evaluator and every record it yields to `finish`.
    ``labeller`` gives the expert's action for each observation; it may differ
    from the policy that drives (then ``beta`` is below 1).
    """

    def __init__(
        self,
        dataset: Dataset,
        codec: FrameCodec,
        labeller: Policy,
        write_episodes: Callable[[Path, Iterable[EpisodeRecord]], int],
        *,
        scene_keys: dict[int, str],
        beta: float = 1.0,
    ):
        """``scene_keys`` names the scene each position must play."""
        self.dataset = dataset
        self.codec = codec
        self.labeller = labeller
        self.write_episodes = write_episodes
        self.scene_keys = scene_keys
        self.beta = beta
        self.shard_of = {
            position: number
            for number, shard in enumerate(dataset.shards)
            for position in shard
        }
        self.steps: dict[int, list[dict]] = {}
        self.ended: dict[int, dict[int, tuple[dict, EpisodeRecord]]] = {}
        self._before: np.ndarray | None = None

    def observe(
        self, playing: Sequence[Any], obs: np.ndarray, info: dict, actions: np.ndarray
    ) -> None:
        """One vector step, before it is executed. ``playing`` has an item with
        an ``index`` (the position) per slot, or None for an idle slot."""
        slots = np.array(
            [slot for slot, item in enumerate(playing) if item is not None], int
        )
        if not len(slots):
            return
        obs = np.asarray(obs)
        active = obs[slots]
        starts = np.array([playing[slot].index not in self.steps for slot in slots])
        self.codec.check_values(active, "obs")
        self.codec.check_padding(obs, slots[starts])
        if not starts.all():
            self.codec.check_follows(self._before, obs, slots[~starts], "obs")

        expert = np.asarray(self.labeller.act(obs, info))
        reported = info["autopilot"]
        frames = self.codec.encode_newest(active)
        for row, slot in enumerate(slots):
            self.steps.setdefault(playing[slot].index, []).append(
                {
                    "frames": frames[row],
                    "executed_action": np.array(actions[slot]),
                    "expert_action": np.array(expert[slot]),
                    "expert_action_continuous": np.array(
                        reported["action_continuous"][slot], dtype=np.float32
                    ),
                    "expert_constraint": str(reported["constraint"][slot]),
                }
            )
        self._before = obs.copy()

    def finish(self, record: EpisodeRecord) -> None:
        """An episode ended; its shard is written once all its episodes did."""
        position = record.episode
        steps = self.steps.pop(position, [])
        if len(steps) != record.length:
            raise ValueError(
                f"episode {position}: {len(steps)} decisions recorded, but it "
                f"lasted {record.length} steps"
            )
        expected = self.scene_keys[position]
        if record.scene_key != expected:
            raise ValueError(
                f"episode {position} played scene {record.scene_key!r}, but the "
                f"manifest's train split has {expected!r} there"
            )
        columns = {name: np.array([s[name] for s in steps]) for name in steps[0]}
        columns["episode"] = np.full(len(steps), position, np.int64)
        columns["step"] = np.arange(len(steps), dtype=np.int32)
        columns["beta"] = np.full(len(steps), self.beta, np.float32)

        number = self.shard_of[position]
        ended = self.ended.setdefault(number, {})
        ended[position] = (columns, record)
        if len(ended) == len(self.dataset.shards[number]):
            self._write(number, self.ended.pop(number))

    def _write(self, number: int, ended: dict[int, tuple[dict, EpisodeRecord]]) -> None:
        positions = self.dataset.shards[number]
        parts = [ended[position][0] for position in positions]
        steps = {
            name: np.concatenate([part[name] for part in parts])
            for name in sorted(parts[0])
        }
        partial = Path(tempfile.mkdtemp(prefix=PARTIAL, dir=self.dataset.root / SHARDS))
        try:
            np.savez_compressed(partial / STEPS, **steps)
            self.write_episodes(
                partial / EPISODES, [ended[position][1] for position in positions]
            )
            transitions = len(steps["step"])
            _write_json(
                partial / SHARD, {"positions": positions, "transitions": transitions}
            )
            # mkdtemp is private to the user; a dataset is as readable as a run.
            partial.chmod((self.dataset.root / SHARDS).stat().st_mode)
            os.replace(partial, self.dataset.shard_path(number))
        finally:
            shutil.rmtree(partial, ignore_errors=True)
        self.dataset.update_manifest()
