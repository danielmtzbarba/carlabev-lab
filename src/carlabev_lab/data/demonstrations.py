"""Reading the datasets `data.recorder` writes.

`read_dataset` reads and checks everything but the frames, which is all that
statistics need and is fast. `Demonstrations` then loads the frames of the
episodes it is given into memory, encoded, and rebuilds the observations of a
batch exactly as the simulator gave them.

Which episodes to learn from is the caller's choice: there is no default.
"""

import hashlib
import json
import zipfile
import zlib
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from carlabev_lab.config.scenes import balanced_positions
from carlabev_lab.core.frames import FrameCodec, stack_rows
from carlabev_lab.data.recorder import (
    EPISODES,
    FORMAT_VERSION,
    MANIFEST,
    SHARD,
    SHARDS,
    STEPS,
    partition,
)

LABELS = (
    "episode",
    "step",
    "executed_action",
    "expert_action",
    "beta",
    "expert_action_continuous",
    "expert_constraint",
)
UNREADABLE = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error)


@dataclass(frozen=True)
class RecordedDataset:
    """A dataset without its frames."""

    root: Path
    settings: dict
    complete: bool
    episodes: pd.DataFrame
    """One row per episode, by position, with the columns `drl eval` writes."""
    steps: dict[str, np.ndarray]
    """One row per decision, by episode and step (`LABELS`)."""
    shards: list[tuple[Path, int]]
    """Each shard read, with its number of decisions."""


def _check_shard(
    path: Path, planned: list[int], episodes: pd.DataFrame, steps: dict
) -> None:
    """Every decision of every planned episode is there once, in order."""

    def broken(what: str) -> ValueError:
        return ValueError(f"{path} is damaged: {what}")

    if episodes["episode"].tolist() != planned:
        raise broken("its episodes are not the ones the manifest plans")
    lengths = episodes["length"].to_numpy(np.int64)
    total = int(lengths.sum())
    for name, values in steps.items():
        if len(values) != total:
            raise broken(f"{name} has {len(values)} rows for {total} decisions")
    if not np.array_equal(steps["episode"], np.repeat(planned, lengths)):
        raise broken("decisions are not grouped by episode")
    counted = np.concatenate([np.arange(length) for length in lengths])
    if not np.array_equal(steps["step"], counted):
        raise broken("an episode's steps are not 0, 1, 2, ...")


def read_dataset(
    root: Path,
    read_episodes: Callable[[Path], pd.DataFrame],
    *,
    allow_incomplete: bool = False,
) -> RecordedDataset:
    """A dataset's settings, episodes and labels, after checking its shards.

    ``read_episodes`` reads an episode file (`evaluation.storage.read_episodes`).
    A recording that has not finished is refused unless ``allow_incomplete``,
    which reads the shards it has so far.
    """
    manifest = root / MANIFEST
    if not manifest.is_file():
        raise ValueError(f"{root} is not a dataset: it has no {MANIFEST}")
    settings = json.loads(manifest.read_text())["settings"]
    if settings.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{root} has dataset format {settings.get('format_version')}; this "
            f"lab reads format {FORMAT_VERSION}"
        )
    plan = partition(settings["positions"], settings["shard_episodes"])
    paths = [root / SHARDS / f"{number:05d}" for number in range(len(plan))]
    # A shard's folder appears whole, so this is right while recording runs too.
    written = [
        (path, planned)
        for path, planned in zip(paths, plan, strict=True)
        if (path / SHARD).is_file()
    ]
    complete = len(written) == len(plan)
    if not written:
        raise ValueError(f"{root} has no finished shard yet")
    if not complete and not allow_incomplete:
        raise ValueError(
            f"{root} is incomplete ({len(written)} of {len(plan)} shards): finish "
            "it by running its drl data record command again"
        )

    frames, labels, shards = [], [], []
    for path, planned in written:
        try:
            episodes = read_episodes(path / EPISODES).sort_values("episode")
            with np.load(path / STEPS, allow_pickle=False) as archive:
                steps = {name: archive[name] for name in LABELS}
        except UNREADABLE as error:
            raise ValueError(f"{path} is damaged or unreadable: {error!r}") from error
        _check_shard(path, planned, episodes, steps)
        frames.append(episodes)
        labels.append(steps)
        shards.append((path, len(steps["step"])))
    return RecordedDataset(
        root=root,
        settings=settings,
        complete=complete,
        episodes=_concatenate(frames),
        steps={name: np.concatenate([s[name] for s in labels]) for name in LABELS},
        shards=shards,
    )


def _concatenate(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """One table; a column that only some shards have is missing in the others."""
    columns = list(dict.fromkeys(name for frame in frames for name in frame.columns))
    filled = [frame.dropna(axis="columns", how="all") for frame in frames]
    return pd.concat(filled, ignore_index=True).reindex(columns=columns)


def nested_subset(
    episodes: pd.DataFrame, positions: Iterable[int], count: int
) -> list[int]:
    """``count`` of the episodes at ``positions``, spread evenly over family,
    profile and variant. A smaller subset of the same positions is inside a
    larger one, so dataset sizes can be compared without adding other scenes."""
    pool = episodes[episodes["episode"].isin(list(positions))].sort_values("episode")
    if not 1 <= count <= len(pool):
        raise ValueError(f"cannot take {count} of {len(pool)} episodes")
    strata = list(
        pool[["family", "profile", "variant"]].fillna("").itertuples(index=False)
    )
    ordered = pool["episode"].to_numpy()
    return [int(ordered[row]) for row in balanced_positions(strata, count)]


class Demonstrations:
    """The chosen episodes of a dataset in memory, frames encoded."""

    def __init__(self, recorded: RecordedDataset, positions: Collection[int]):
        """``positions`` are the episodes to learn from, e.g. from
        `metrics.demonstrations.select_episodes` and `nested_subset`."""
        wanted = np.unique(np.asarray(list(positions), np.int64))
        if not len(wanted):
            raise ValueError("no episodes to learn from")
        absent = np.setdiff1d(wanted, recorded.episodes["episode"])
        if len(absent):
            raise ValueError(
                f"{recorded.root} has no episodes {absent[:5].tolist()} "
                f"({len(absent)} missing)"
            )
        self.positions = wanted
        self.settings = recorded.settings

        observation = recorded.settings["observation"]
        shape = tuple(observation["shape"])
        if observation["encoding"] == "bits":
            space = gym.spaces.Box(0.0, 1.0, shape, np.float32)
        else:
            space = gym.spaces.Box(0, 255, shape, np.uint8)
        self.observation_space = space
        self.codec = FrameCodec(space, observation["frame_stack"])
        if self.codec.frame_bytes != observation["frame_bytes"]:
            raise ValueError(
                f"{recorded.root}: frames of {observation['frame_bytes']} bytes do "
                f"not fit observations of shape {shape}"
            )
        self.obs_shape = self.codec.obs_shape
        self.frame_stack = self.codec.frame_stack
        self.frame_size = self.codec.frame_size
        self.encoding = self.codec.encoding

        keep = np.isin(recorded.steps["episode"], wanted)
        self.steps = {name: values[keep] for name, values in recorded.steps.items()}
        self.episode_start = np.arange(len(self)) - self.steps["step"]
        self.frames = self._load(recorded.shards, keep)
        self.fingerprint = self._fingerprint()

    def _load(self, shards: list[tuple[Path, int]], keep: np.ndarray) -> np.ndarray:
        # Filled shard by shard, so the peak is one shard above the final size.
        frames = np.empty((int(keep.sum()), self.codec.frame_bytes), np.uint8)
        done = offset = 0
        for path, size in shards:
            chosen = keep[offset : offset + size]
            offset += size
            if not chosen.any():
                continue
            try:
                with np.load(path / STEPS, allow_pickle=False) as archive:
                    stored = archive["frames"]
            except UNREADABLE as error:
                raise ValueError(
                    f"{path} is damaged or unreadable: {error!r}"
                ) from error
            if stored.shape != (size, self.codec.frame_bytes):
                raise ValueError(
                    f"{path} is damaged: frames have shape {stored.shape}, expected "
                    f"{(size, self.codec.frame_bytes)}"
                )
            count = int(chosen.sum())
            frames[done : done + count] = stored[chosen]
            done += count
        return frames

    def _fingerprint(self) -> str:
        """Identifies what is learned from: the recording, the chosen episodes
        and their labels. A resumed learner checks it."""
        digest = hashlib.sha256(json.dumps(self.settings, sort_keys=True).encode())
        digest.update(self.positions.tobytes())
        digest.update(self.steps["expert_action"].tobytes())
        return digest.hexdigest()

    @property
    def action_space(self) -> gym.Space:
        """The action space the expert drove in, as a learner needs it."""
        space = self.settings["action_space"]
        if space["kind"] == "discrete":
            return gym.spaces.Discrete(space["size"])
        # (gas, steer, brake), or (steer, acceleration) on Continuous2D.
        low = [0.0, -1.0, 0.0] if space["size"] == 3 else [-1.0, -1.0]
        return gym.spaces.Box(np.float32(low), np.ones(space["size"], np.float32))

    @property
    def expert_actions(self) -> np.ndarray:
        """The label of every decision in memory."""
        return self.steps["expert_action"]

    def __len__(self) -> int:
        """Decisions in memory."""
        return len(self.steps["step"])

    @property
    def nbytes(self) -> int:
        arrays = (self.frames, self.episode_start, *self.steps.values())
        return sum(array.nbytes for array in arrays)

    def batch(self, rows: np.ndarray, *, packed: bool = False) -> dict[str, np.ndarray]:
        """Observations and expert actions at ``rows``.

        Observations are ``uint8`` as from the replay memory. With
        ``packed=True`` they stay encoded, ``(B, frame_stack, frame_bytes)``,
        to decode on the learner's device.
        """
        rows = np.asarray(rows, np.int64)
        if len(rows) and (rows.min() < 0 or rows.max() >= len(self)):
            raise IndexError(f"rows outside 0..{len(self) - 1}")
        stacks = stack_rows(rows, self.episode_start[rows], self.frame_stack)
        encoded = self.frames[stacks]
        return {
            "obs": encoded if packed else self.codec.decode(encoded),
            "expert_action": self.steps["expert_action"][rows],
        }

    def sample(
        self, batch_size: int, rng: np.random.Generator, *, packed: bool = False
    ) -> dict[str, np.ndarray]:
        """A batch drawn uniformly over decisions, with replacement."""
        return self.batch(rng.integers(0, len(self), batch_size), packed=packed)
