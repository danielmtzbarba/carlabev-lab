"""Lossless, compact storage of frame-stacked observations.

Shared by the replay memory and recorded datasets. An observation is
``frame_stack`` frames of ``C`` channels, oldest first, flattened to
``(frame_stack * C, ...)``; at an episode start every frame is a copy of the
reset frame. So only the newest frame of each step has to be kept, bit-packed
when it is binary (semantic masks) or as bytes when it is ``uint8`` (images),
and the stacks are rebuilt with `stack_rows`.

The checks raise on whatever would make that storage lossy: values that are
not binary, stacks that do not shift by one frame, starts that are not padded.
"""

from typing import Literal

import numpy as np

Encoding = Literal["bits", "uint8"]


def observation_encoding(space) -> Encoding:
    """How frames of an observation space are stored losslessly."""
    dtype = np.dtype(space.dtype)
    if dtype == np.uint8:
        return "uint8"
    if (
        np.issubdtype(dtype, np.floating)
        and space.low.min() >= 0
        and space.high.max() <= 1
    ):
        return "bits"
    raise ValueError(
        f"Only binary or uint8 observations are stored losslessly; got {dtype} "
        f"in [{space.low.min()}, {space.high.max()}]"
    )


def stack_rows(rows: np.ndarray, start: np.ndarray, frame_stack: int) -> np.ndarray:
    """Rows ``(B, frame_stack)`` of the frames, oldest first, of the stacks whose
    newest frame is at ``rows``. They never reach before the episode's ``start``:
    the first frame is repeated, as the simulator pads a reset."""
    offsets = np.arange(frame_stack - 1, -1, -1)
    return np.maximum(rows[:, None] - offsets[None, :], start[:, None])


class FrameCodec:
    """Encodes, decodes and checks the observations of one space."""

    def __init__(self, observation_space, frame_stack: int):
        obs_shape = tuple(observation_space.shape)
        if frame_stack < 1 or obs_shape[0] % frame_stack:
            raise ValueError(
                f"{obs_shape[0]} observation channels do not split into "
                f"{frame_stack} frames; use frame_stack=1 for observations that "
                "are not plain frame stacks"
            )
        self.obs_shape = obs_shape
        self.frame_stack = frame_stack
        self.frame_shape = (obs_shape[0] // frame_stack, *obs_shape[1:])
        self.frame_size = int(np.prod(self.frame_shape))
        self.encoding = observation_encoding(observation_space)
        self.frame_bytes = (
            -(-self.frame_size // 8) if self.encoding == "bits" else self.frame_size
        )

    def encode_newest(self, obs: np.ndarray) -> np.ndarray:
        """The newest frame of each observation, ``(B, frame_bytes)``."""
        channels = self.frame_shape[0]
        frames = obs[:, -channels:].reshape(len(obs), self.frame_size)
        if self.encoding == "bits":
            return np.packbits(frames.astype(bool), axis=-1)
        return frames.astype(np.uint8, copy=False)

    def decode(self, packed: np.ndarray) -> np.ndarray:
        """Observations ``(B, *obs_shape)`` from encoded stacks ``(B, frame_stack,
        frame_bytes)``, as ``uint8`` with the stored values (0/1 for masks)."""
        if self.encoding == "bits":
            packed = np.unpackbits(packed, axis=-1, count=self.frame_size)
        return packed.reshape(len(packed), *self.obs_shape)

    # --- checks ------------------------------------------------------------

    # Only the newest frame's values are checked: with the shift and padding
    # checks, every older frame of a stack is a frame already checked.

    def check_values(self, obs: np.ndarray, name: str) -> None:
        if obs.shape[1:] != self.obs_shape:
            raise ValueError(
                f"{name} has shape {obs.shape[1:]}, expected {self.obs_shape}"
            )
        newest = obs[:, -self.frame_shape[0] :]
        if self.encoding == "bits" and not np.all((newest == 0) | (newest == 1)):
            raise ValueError(f"{name} is not binary: bit-packing would lose values")

    def check_follows(
        self, before: np.ndarray, after: np.ndarray, slots, name: str
    ) -> None:
        """``after`` must be ``before`` shifted by one frame, for each slot."""
        if self.frame_stack == 1 or len(slots) == 0:
            return
        channels = self.frame_shape[0]
        old, new = before[slots, channels:], after[slots, :-channels]
        same = (old == new).reshape(len(slots), -1).all(axis=1)
        if not same.all():
            raise ValueError(
                f"{name} of slot {slots[np.argmin(same)]} is not the previous "
                "observation shifted by one frame: not a plain frame stack "
                "(use frame_stack=1)"
            )

    def check_padding(self, obs: np.ndarray, slots) -> None:
        """At an episode start every frame repeats the reset frame."""
        if self.frame_stack == 1 or len(slots) == 0:
            return
        stacks = obs[slots].reshape(len(slots), self.frame_stack, *self.frame_shape)
        same = (stacks == stacks[:, :1]).reshape(len(slots), -1).all(axis=1)
        if not same.all():
            raise ValueError(
                f"Episode start of slot {slots[np.argmin(same)]} is not padded "
                "with its reset frame"
            )
