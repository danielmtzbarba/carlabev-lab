"""Compact, lossless replay memory for the off-policy learners.

Observations arrive as frame stacks: ``frame_stack`` frames of ``C`` channels,
oldest first, flattened to ``(frame_stack * C, ...)``; at an episode start every
frame is a copy of the reset frame. Only the newest frame of each step is kept,
bit-packed when the observation is binary (semantic masks) or as raw bytes when
it is ``uint8`` (images). Stacks are rebuilt on sampling and never reach across
an episode boundary.

Storage is a ring of rows, one row per vector step with one column per env
slot. The final observation of an episode is kept separately, because the next
row of that slot already belongs to the next episode.

For its first ``verify_steps`` vector steps (``None``: always) every insert
checks what makes the storage lossless (binary values, one-frame shifts within
an episode, reset padding) and raises if the observation is not such a frame
stack. These properties come from the simulator's wrapper chain, so a wrong
configuration fails on the first steps; the check costs several times the
insert itself, so it stops after them. Observations built differently (e.g.
fused temporal channels) are stored whole with ``frame_stack=1``.

Sampled observations come back as ``uint8`` with the stored values (0/1 for
masks, 0-255 for images), a quarter of the float32 size; the CNN encoder
converts them to float.

The buffer draws from the generator it is given and does not save it: the
learner that owns the generator saves its state.
"""

import numpy as np
import torch

from carlabev_lab.core.frames import FrameCodec, stack_rows

STATE_VERSION = 1
_ARRAYS = (
    "frames",
    "actions",
    "rewards",
    "terminated",
    "truncated",
    "boundary",
    "episode_start",
)


def _numpy(value) -> np.ndarray:
    """A saved array as numpy, whether it was stored as a tensor (on any
    device) or as an array."""
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


class ReplayBuffer:
    """Transitions of ``num_envs`` slots; ``capacity`` counts stored frames."""

    def __init__(
        self,
        capacity: int,
        num_envs: int,
        observation_space,
        action_space,
        *,
        frame_stack: int,
        rng: np.random.Generator,
        verify_steps: int | None = 1_000,
    ):
        self.codec = FrameCodec(observation_space, frame_stack)
        self.rows = capacity // num_envs
        if self.rows < 2:
            raise ValueError(
                f"capacity {capacity} is below two rows of {num_envs} envs"
            )
        self.capacity = self.rows * num_envs
        self.num_envs = num_envs
        self.frame_stack = frame_stack
        self.obs_shape = self.codec.obs_shape
        self.frame_shape = self.codec.frame_shape
        self.frame_size = self.codec.frame_size
        self.encoding = self.codec.encoding
        self.frame_bytes = self.codec.frame_bytes
        self.rng = rng
        self.verify_steps = verify_steps

        shape = (self.rows, num_envs)
        self.frames = np.zeros((*shape, self.frame_bytes), np.uint8)
        self.actions = np.zeros(
            (*shape, *action_space.shape), np.dtype(action_space.dtype)
        )
        self.rewards = np.zeros(shape, np.float32)
        self.terminated = np.zeros(shape, bool)
        self.truncated = np.zeros(shape, bool)
        self.boundary = np.zeros(shape, bool)
        """The slot's episode ended (or was cut) after this step."""
        self.episode_start = np.zeros(shape, np.int64)
        """Absolute row at which the step's episode started."""
        self.finals: dict[int, np.ndarray] = {}
        """Encoded final frame after a boundary, keyed by absolute row and slot."""
        self.written = 0
        """Rows written since the buffer was created (absolute row counter)."""
        self._reset_slots()

    def _reset_slots(self) -> None:
        self._fresh = np.ones(self.num_envs, bool)
        self._start = np.zeros(self.num_envs, np.int64)
        self._previous: np.ndarray | None = None

    @property
    def verifying(self) -> bool:
        """Whether the next insert is checked."""
        return self.verify_steps is None or self.written < self.verify_steps

    # --- sizes -------------------------------------------------------------

    def __len__(self) -> int:
        """Frames stored (at most ``capacity``)."""
        return min(self.written, self.rows) * self.num_envs

    @property
    def nbytes(self) -> int:
        arrays = sum(getattr(self, name).nbytes for name in _ARRAYS)
        return arrays + len(self.finals) * self.frame_bytes

    def _key(self, row: int, slot: int) -> int:
        return row * self.num_envs + slot

    # --- writing -----------------------------------------------------------

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        next_obs: np.ndarray,
    ) -> None:
        """Store one vector step.

        ``obs`` is what the actions were taken on; ``next_obs`` is what the step
        returned, kept only where the episode ended (elsewhere the next call's
        ``obs`` continues the episode).
        """
        obs, next_obs = np.asarray(obs), np.asarray(next_obs)
        terminated = np.asarray(terminated, bool)
        truncated = np.asarray(truncated, bool)
        done = terminated | truncated
        ended = np.flatnonzero(done)
        checking = self.verifying
        if checking:
            self.codec.check_values(obs, "obs")
            self.codec.check_padding(obs, np.flatnonzero(self._fresh))
            if self._previous is not None:
                self.codec.check_follows(
                    self._previous, obs, np.flatnonzero(~self._fresh), "obs"
                )
            if len(ended):
                self.codec.check_values(next_obs[ended], "final obs")
                self.codec.check_follows(obs, next_obs, ended, "final obs")

        absolute = self.written
        row = absolute % self.rows
        if absolute >= self.rows:
            for slot in range(self.num_envs):
                self.finals.pop(self._key(absolute - self.rows, slot), None)

        self._start = np.where(self._fresh, absolute, self._start)
        self.frames[row] = self.codec.encode_newest(obs)
        self.actions[row] = action
        self.rewards[row] = reward
        self.terminated[row] = terminated
        self.truncated[row] = truncated
        self.boundary[row] = done
        self.episode_start[row] = self._start
        if len(ended):
            finals = self.codec.encode_newest(next_obs[ended])
            for slot, frame in zip(ended, finals, strict=True):
                self.finals[self._key(absolute, int(slot))] = frame

        self._fresh = done.copy()
        self._previous = obs.copy() if checking else None
        self.written += 1

    def cut(self, next_obs: np.ndarray) -> None:
        """End every running episode here, without termination.

        For a learner that restarts its environments (e.g. when it saves a
        checkpoint): the last step of each running slot bootstraps from
        ``next_obs`` and the next ``add`` starts new episodes.
        """
        next_obs = np.asarray(next_obs)
        running = np.flatnonzero(~self._fresh)
        if self.written and len(running):
            if self.verifying and self._previous is not None:
                self.codec.check_values(next_obs[running], "cut obs")
                self.codec.check_follows(self._previous, next_obs, running, "cut obs")
            absolute = self.written - 1
            row = absolute % self.rows
            finals = self.codec.encode_newest(next_obs[running])
            for slot, frame in zip(running, finals, strict=True):
                self.boundary[row, slot] = True
                self.finals[self._key(absolute, int(slot))] = frame
        self._reset_slots()

    # --- reading -----------------------------------------------------------

    def _oldest(self) -> int:
        return max(0, self.written - self.rows)

    def valid(self, rows: np.ndarray, slots: np.ndarray) -> np.ndarray:
        """Transitions (absolute row, slot) that are stored whole."""
        rows, slots = np.asarray(rows, np.int64), np.asarray(slots, np.int64)
        inside = (rows >= self._oldest()) & (rows < self.written)
        ring = rows % self.rows
        complete = self.boundary[ring, slots] | (rows + 1 < self.written)
        start = self.episode_start[ring, slots]
        history = np.maximum(start, rows - self.frame_stack + 1) >= self._oldest()
        return inside & complete & history

    def _gather(self, rows, slots, start, final=None) -> np.ndarray:
        """Encoded frames ``(B, frame_stack, frame_bytes)`` of the stacks whose
        newest frame is at ``rows`` (or is ``final``), oldest first."""
        frame_rows = stack_rows(rows, start, self.frame_stack)
        packed = self.frames[frame_rows % self.rows, slots[:, None]]
        if final is not None:
            packed[:, -1] = final
        return packed

    def decode(self, packed: np.ndarray) -> np.ndarray:
        """Observations ``(B, *obs_shape)`` as ``uint8`` from gathered frames."""
        return self.codec.decode(packed)

    def get(
        self, rows: np.ndarray, slots: np.ndarray, *, packed: bool = False
    ) -> dict[str, np.ndarray]:
        """The transitions at absolute ``rows`` of ``slots``; they must be valid.

        With ``packed=True`` the observations stay encoded,
        ``(B, frame_stack, frame_bytes)``, for decoding elsewhere (e.g. on the
        learner's device): about 8x less data to move for binary masks.
        """
        rows, slots = np.asarray(rows, np.int64), np.asarray(slots, np.int64)
        if not self.valid(rows, slots).all():
            raise IndexError("Some requested transitions are not stored whole")
        ring = rows % self.rows
        start = self.episode_start[ring, slots]
        boundary = self.boundary[ring, slots]
        # The next stack ends at the next row of the same episode or, after a
        # boundary, at the stored final frame.
        next_packed = self._gather(rows + 1, slots, start)
        ends = np.flatnonzero(boundary)
        for i in ends:
            next_packed[i, -1] = self.finals[self._key(int(rows[i]), int(slots[i]))]
        obs_packed = self._gather(rows, slots, start)
        decode = (lambda x: x) if packed else self.decode
        return {
            "obs": decode(obs_packed),
            "actions": self.actions[ring, slots],
            "rewards": self.rewards[ring, slots],
            "terminated": self.terminated[ring, slots],
            "truncated": self.truncated[ring, slots],
            "next_obs": decode(next_packed),
            "rows": rows,
            "slots": slots,
        }

    def sample(self, batch_size: int, *, packed: bool = False) -> dict[str, np.ndarray]:
        """Uniform over the stored whole transitions (rejection sampling)."""
        if self.written == 0:
            raise ValueError("The replay buffer is empty")
        rows, slots = np.empty(0, np.int64), np.empty(0, np.int64)
        checked_any = False
        while len(rows) < batch_size:
            draw = 2 * batch_size
            candidate_rows = self.rng.integers(self._oldest(), self.written, size=draw)
            candidate_slots = self.rng.integers(0, self.num_envs, size=draw)
            keep = self.valid(candidate_rows, candidate_slots)
            if not keep.any() and not checked_any:
                checked_any = True
                every_row = np.repeat(
                    np.arange(self._oldest(), self.written), self.num_envs
                )
                every_slot = np.tile(
                    np.arange(self.num_envs), len(every_row) // self.num_envs
                )
                if not self.valid(every_row, every_slot).any():
                    raise ValueError("No complete transition is stored yet")
            rows = np.concatenate([rows, candidate_rows[keep]])
            slots = np.concatenate([slots, candidate_slots[keep]])
        return self.get(rows[:batch_size], slots[:batch_size], packed=packed)

    # --- resume ------------------------------------------------------------

    def _config(self) -> dict:
        return {
            "rows": self.rows,
            "num_envs": self.num_envs,
            "frame_stack": self.frame_stack,
            "obs_shape": self.obs_shape,
            "encoding": self.encoding,
            "frame_bytes": self.frame_bytes,
        }

    def state_dict(self) -> dict:
        """The stored transitions; every episode must have been ``cut`` first.

        Arrays are returned as CPU tensors sharing the buffer's memory (no copy
        of several GiB): `torch.save` writes tensors directly, while a numpy
        array over 4 GiB cannot be pickled with its default protocol. Save the
        state before the buffer changes again.
        """
        if not self._fresh.all():
            raise RuntimeError(
                "Cut the running episodes before saving the replay buffer: a saved "
                "step without its successor cannot be completed after a restart"
            )
        filled = min(self.written, self.rows)
        keys = np.fromiter(self.finals, np.int64, len(self.finals))
        return {
            "version": STATE_VERSION,
            "config": self._config(),
            "written": self.written,
            **{
                name: torch.from_numpy(getattr(self, name)[:filled]) for name in _ARRAYS
            },
            "final_keys": torch.from_numpy(keys),
            "final_frames": torch.from_numpy(
                np.stack([self.finals[int(k)] for k in keys])
                if len(keys)
                else np.zeros((0, self.frame_bytes), np.uint8)
            ),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["version"] != STATE_VERSION:
            raise ValueError(
                f"Replay state version {state['version']} is not supported"
            )
        if state["config"] != self._config():
            raise ValueError(
                f"Replay state was saved for {state['config']}, "
                f"this buffer is {self._config()}"
            )
        filled = min(state["written"], self.rows)
        for name in _ARRAYS:
            getattr(self, name)[:filled] = _numpy(state[name])
        self.written = int(state["written"])
        self.finals = {
            int(key): frame.copy()
            for key, frame in zip(
                _numpy(state["final_keys"]), _numpy(state["final_frames"]), strict=True
            )
        }
        self._reset_slots()
