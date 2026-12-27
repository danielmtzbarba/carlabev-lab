import os
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from carlabev_lab.algorithms.replay import ReplayBuffer

ROOT = Path(__file__).resolve().parents[2]


class Stream:
    """Frame stacks built as the simulator builds them (oldest frame first,
    padded with the reset frame), with random frames and episode ends."""

    def __init__(self, num_envs, frame_stack, frame_shape, seed, *, uint8=False):
        self.rng = np.random.default_rng(seed)
        self.num_envs, self.k, self.frame_shape, self.uint8 = (
            num_envs,
            frame_stack,
            frame_shape,
            uint8,
        )
        self.stacks = [None] * num_envs
        for slot in range(num_envs):
            self.reset(slot)

    def space(self):
        shape = (self.k * self.frame_shape[0], *self.frame_shape[1:])
        if self.uint8:
            return gym.spaces.Box(0, 255, shape, np.uint8)
        return gym.spaces.Box(0.0, 1.0, shape, np.float32)

    def frame(self):
        if self.uint8:
            return self.rng.integers(0, 256, self.frame_shape, dtype=np.uint8)
        return self.rng.integers(0, 2, self.frame_shape).astype(np.float32)

    def reset(self, slot):
        self.stacks[slot] = [self.frame()] * self.k

    def obs(self):
        return np.stack([np.concatenate(stack) for stack in self.stacks])

    def step(self):
        for slot in range(self.num_envs):
            self.stacks[slot] = [*self.stacks[slot][1:], self.frame()]
        return self.obs()


def fill(buffer, stream, steps, *, end=0.15, seed=0):
    """Drive ``buffer`` like a learner; return the true transitions by (row, slot)."""
    rng = np.random.default_rng(seed)
    truth, obs = {}, stream.obs()
    for _ in range(steps):
        row = buffer.written
        action = rng.integers(0, 5, stream.num_envs)
        reward = rng.normal(size=stream.num_envs).astype(np.float32)
        terminated = rng.random(stream.num_envs) < end / 2
        truncated = ~terminated & (rng.random(stream.num_envs) < end / 2)
        next_obs = stream.step()
        buffer.add(obs, action, reward, terminated, truncated, next_obs)
        for slot in range(stream.num_envs):
            truth[(row, slot)] = {
                "obs": obs[slot],
                "actions": action[slot],
                "rewards": reward[slot],
                "terminated": terminated[slot],
                "truncated": truncated[slot],
                "next_obs": next_obs[slot],
            }
        for slot in np.flatnonzero(terminated | truncated):
            stream.reset(slot)
        obs = stream.obs()
    return truth, obs


def buffer_for(stream, capacity, seed=0, **kwargs):
    return ReplayBuffer(
        capacity,
        stream.num_envs,
        stream.space(),
        gym.spaces.Discrete(5),
        frame_stack=stream.k,
        rng=np.random.default_rng(seed),
        **kwargs,
    )


def stored(buffer):
    rows = np.repeat(np.arange(buffer.written), buffer.num_envs)
    slots = np.tile(np.arange(buffer.num_envs), buffer.written)
    keep = buffer.valid(rows, slots)
    return rows[keep], slots[keep]


def assert_matches(batch, truth):
    for i, (row, slot) in enumerate(zip(batch["rows"], batch["slots"], strict=True)):
        expected = truth[(int(row), int(slot))]
        for name, value in expected.items():
            assert np.array_equal(batch[name][i], value), (name, row, slot)


@pytest.mark.unit
@pytest.mark.parametrize("uint8", [False, True], ids=["binary", "uint8"])
def test_every_stored_transition_round_trips_exactly(uint8):
    # 2 x 5 x 5 = 50 values per frame: not a multiple of 8 bits.
    stream = Stream(3, 3, (2, 5, 5), seed=1, uint8=uint8)
    buffer = buffer_for(stream, capacity=3 * 500)
    truth, _ = fill(buffer, stream, 200)

    rows, slots = stored(buffer)
    batch = buffer.get(rows, slots)
    assert_matches(batch, truth)
    # Same values as the env's, a quarter of the float32 size.
    assert batch["obs"].dtype == batch["next_obs"].dtype == np.uint8
    # Everything is kept except the newest step of slots still running.
    running = ~buffer.boundary[(buffer.written - 1) % buffer.rows]
    assert len(rows) == 200 * 3 - running.sum()
    assert buffer.encoding == ("uint8" if uint8 else "bits")
    assert buffer.frame_bytes == (50 if uint8 else 7)


@pytest.mark.unit
def test_the_ring_overwrites_old_steps_and_never_rebuilds_lost_history():
    stream = Stream(2, 4, (3, 4, 4), seed=2)
    buffer = buffer_for(stream, capacity=2 * 12)
    truth, _ = fill(buffer, stream, 300, end=0.05)

    rows, slots = stored(buffer)
    assert rows.min() >= buffer.written - buffer.rows
    assert_matches(buffer.get(rows, slots), truth)
    # A step whose stack reaches before the oldest kept row is not stored whole.
    oldest = buffer.written - buffer.rows
    start = buffer.episode_start[oldest % buffer.rows]
    lost = start < oldest
    assert not buffer.valid(np.full(2, oldest), np.arange(2))[lost].any()
    # Final frames of overwritten rows are dropped with them.
    assert all(key // 2 >= oldest for key in buffer.finals)


@pytest.mark.unit
def test_stacks_never_cross_an_episode_boundary():
    stream = Stream(1, 4, (1, 3, 3), seed=3)
    buffer = buffer_for(stream, capacity=100)
    truth, _ = fill(buffer, stream, 80, end=0.4)
    rows, slots = stored(buffer)
    starts = np.flatnonzero(buffer.episode_start[rows % buffer.rows, slots] == rows)
    assert len(starts) > 5  # many short episodes
    batch = buffer.get(rows, slots)
    assert_matches(batch, truth)
    for i in starts:  # the first step of an episode is its reset frame, repeated
        blocks = batch["obs"][i].reshape(4, 1, 3, 3)
        assert all(np.array_equal(blocks[0], blocks[j]) for j in range(4))


@pytest.mark.unit
def test_frame_stack_one_stores_whole_observations_that_are_not_stacks():
    rng = np.random.default_rng(4)
    space = gym.spaces.Box(0.0, 1.0, (9, 4, 4), np.float32)  # like fused channels
    buffer = ReplayBuffer(40, 2, space, gym.spaces.Discrete(3), frame_stack=1, rng=rng)
    observations = [
        rng.integers(0, 2, (2, 9, 4, 4)).astype(np.float32) for _ in range(6)
    ]
    for t in range(5):
        buffer.add(
            observations[t],
            [0, 1],
            [0.0, 0.0],
            [False, False],
            [False, False],
            observations[t + 1],
        )
    batch = buffer.get(np.arange(4).repeat(2), np.tile([0, 1], 4))
    expected = np.stack(observations[:4]).reshape(8, 9, 4, 4)
    assert np.array_equal(batch["obs"], expected)
    assert np.array_equal(
        batch["next_obs"], np.stack(observations[1:5]).reshape(8, 9, 4, 4)
    )


@pytest.mark.unit
def test_observations_that_would_not_round_trip_are_refused():
    stream = Stream(2, 4, (2, 3, 3), seed=5)
    space, actions = stream.space(), gym.spaces.Discrete(5)
    with pytest.raises(ValueError, match="do not split into 3 frames"):
        ReplayBuffer(10, 2, space, actions, frame_stack=3, rng=np.random.default_rng())
    with pytest.raises(ValueError, match="binary or uint8"):
        ReplayBuffer(
            10,
            2,
            gym.spaces.Box(-1, 1, (8, 3, 3), np.float32),
            actions,
            frame_stack=4,
            rng=np.random.default_rng(),
        )

    def add(buffer, obs, next_obs):
        zeros = np.zeros(2, bool)
        buffer.add(obs, [0, 0], [0.0, 0.0], zeros, zeros, next_obs)

    buffer = buffer_for(stream, 20)
    half = stream.obs() * 0.5
    with pytest.raises(ValueError, match="not binary"):
        add(buffer, half, half)

    buffer = buffer_for(stream, 20)
    unpadded = np.random.default_rng(0).integers(0, 2, (2, 8, 3, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="not padded"):
        add(buffer, unpadded, unpadded)

    buffer = buffer_for(stream, 20)
    first = stream.obs()
    add(buffer, first, stream.step())
    with pytest.raises(ValueError, match="not a plain frame stack"):
        add(buffer, Stream(2, 4, (2, 3, 3), seed=6).step(), first)


@pytest.mark.unit
def test_cut_ends_running_episodes_without_termination():
    stream = Stream(2, 3, (1, 3, 3), seed=7)
    buffer = buffer_for(stream, 100)
    truth, obs = fill(buffer, stream, 10, end=0.0)
    last = buffer.written - 1
    assert not buffer.valid([last, last], [0, 1]).any()  # successors unknown

    # The observation the next action would have been taken on.
    cut_obs = obs
    buffer.cut(cut_obs)
    batch = buffer.get([last, last], [0, 1])
    assert np.array_equal(batch["next_obs"], cut_obs)
    assert not batch["terminated"].any() and not batch["truncated"].any()

    # The next step starts new episodes: a reset obs is accepted, a continuation is not.
    for slot in range(2):
        stream.reset(slot)
    fresh = stream.obs()
    buffer.add(fresh, [0, 0], [0.0, 0.0], [False, False], [False, False], stream.step())
    assert (buffer.episode_start[(last + 1) % buffer.rows] == last + 1).all()


@pytest.mark.unit
def test_sampling_is_reproducible_and_returns_only_stored_transitions():
    samples = []
    for _ in range(2):
        stream = Stream(3, 4, (2, 4, 4), seed=8)
        buffer = buffer_for(stream, capacity=3 * 40, seed=123)
        truth, _ = fill(buffer, stream, 120)
        samples.append(buffer.sample(256))
        assert_matches(samples[-1], truth)
    for name in samples[0]:
        assert np.array_equal(samples[0][name], samples[1][name])

    empty = buffer_for(Stream(1, 2, (1, 2, 2), seed=0), 10)
    with pytest.raises(ValueError, match="empty"):
        empty.sample(1)
    stream = Stream(1, 2, (1, 2, 2), seed=0)
    one = buffer_for(stream, 10)
    fill(one, stream, 1, end=0.0)
    with pytest.raises(ValueError, match="No complete transition"):
        one.sample(1)


@pytest.mark.unit
def test_state_round_trips_and_resumes_identically():
    stream = Stream(2, 3, (2, 3, 3), seed=9)
    buffer = buffer_for(stream, capacity=2 * 30, seed=5)
    _, obs = fill(buffer, stream, 50)
    with pytest.raises(RuntimeError, match="Cut the running episodes"):
        buffer.state_dict()
    buffer.cut(obs)
    state = buffer.state_dict()

    restored = buffer_for(Stream(2, 3, (2, 3, 3), seed=0), capacity=2 * 30, seed=5)
    restored.load_state_dict(state)
    for name in ("frames", "actions", "rewards", "boundary", "episode_start"):
        assert np.array_equal(getattr(restored, name), getattr(buffer, name))
    assert restored.finals.keys() == buffer.finals.keys()

    # Same generator state and same further steps: same samples.
    for target in (buffer, restored):
        target.rng = np.random.default_rng(77)
        continuation = Stream(2, 3, (2, 3, 3), seed=10)
        fill(target, continuation, 20, seed=3)
    a, b = buffer.sample(64), restored.sample(64)
    for name in a:
        assert np.array_equal(a[name], b[name])

    other = buffer_for(Stream(2, 3, (2, 3, 3), seed=0), capacity=2 * 31)
    with pytest.raises(ValueError, match="was saved for"):
        other.load_state_dict(state)


@pytest.mark.unit
def test_paper_observation_sizes():
    space = gym.spaces.Box(0.0, 1.0, (28, 128, 128), np.float32)  # 4 x 7-class
    buffer = ReplayBuffer(
        14 * 10,
        14,
        space,
        gym.spaces.Discrete(30),
        frame_stack=4,
        rng=np.random.default_rng(),
    )
    assert buffer.frame_shape == (7, 128, 128)
    assert buffer.frame_bytes == 7 * 128 * 128 // 8  # 14,336 bytes per frame
    assert buffer.capacity == 140 and len(buffer) == 0


@pytest.fixture
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


@pytest.mark.integration
@pytest.mark.envdep
def test_rebuilt_observations_equal_the_simulator_observations(headless):
    from carlabev_lab.algorithms.rollout import EpisodeTracker
    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.envs.factory import build_vector_env
    from carlabev_lab.envs.protocols import build_protocol

    spec = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    env = spec.env.model_copy(update={"max_episode_duration_s": 1.0, "vector": "sync"})
    envs = build_vector_env(env, num_envs=2, seed=0)
    protocol = build_protocol(spec.train, seed=0, key="t", num_envs=2)
    tracker = EpisodeTracker(2)
    buffer = ReplayBuffer(
        2 * 200,
        2,
        envs.single_observation_space,
        envs.single_action_space,
        frame_stack=env.frame_stack,
        rng=np.random.default_rng(0),
    )
    envs.action_space.seed(0)
    truth = {}
    try:
        obs = tracker.reset(envs, protocol, np.ones(2, bool))
        for _ in range(60):
            row = buffer.written
            action = envs.action_space.sample()
            next_obs, reward, terminated, truncated, _ = envs.step(action)
            buffer.add(obs, action, reward, terminated, truncated, next_obs)
            for slot in range(2):
                truth[(row, slot)] = {
                    "obs": obs[slot],
                    "actions": action[slot],
                    "terminated": terminated[slot],
                    "truncated": truncated[slot],
                    "next_obs": next_obs[slot],
                }
            done = np.asarray(terminated) | np.asarray(truncated)
            obs = tracker.reset(envs, protocol, done) if done.any() else next_obs
    finally:
        envs.close()

    rows, slots = stored(buffer)
    assert buffer.boundary.sum() >= 4  # several episodes ended
    assert_matches(buffer.get(rows, slots), truth)


@pytest.mark.unit
def test_verification_covers_the_first_steps_only_unless_asked_for_always():
    def run(verify_steps):
        stream = Stream(1, 2, (1, 2, 2), seed=11)
        buffer = buffer_for(stream, 100, verify_steps=verify_steps)
        fill(buffer, stream, 5, end=0.0)
        bad = stream.obs() * 0.5  # not binary, and not a shift of the last obs
        buffer.add(bad, [0], [0.0], [False], [False], bad)

    run(verify_steps=5)  # the sixth step is no longer checked
    for steps in (6, None):
        with pytest.raises(ValueError):
            run(verify_steps=steps)


@pytest.mark.unit
def test_saved_state_is_tensors_sharing_memory_and_round_trips_through_torch_save(
    tmp_path,
):
    """Tensors serialize without pickling their bytes: a numpy array over 4 GiB
    cannot be pickled with torch.save's default protocol."""
    import torch

    stream = Stream(2, 3, (2, 3, 3), seed=12)
    buffer = buffer_for(stream, capacity=2 * 30)
    _, obs = fill(buffer, stream, 40)
    buffer.cut(obs)
    state = buffer.state_dict()
    arrays = {
        k: v for k, v in state.items() if k not in ("version", "config", "written")
    }
    assert all(torch.is_tensor(v) and v.device.type == "cpu" for v in arrays.values())
    # Views, not copies: checkpoints do not duplicate the buffer in memory.
    assert state["frames"].data_ptr() == buffer.frames.__array_interface__["data"][0]

    torch.save({"replay": state}, tmp_path / "last.pt")
    loaded = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    restored = buffer_for(Stream(2, 3, (2, 3, 3), seed=0), capacity=2 * 30)
    restored.load_state_dict(loaded["replay"])
    for name in (
        "frames",
        "actions",
        "rewards",
        "terminated",
        "boundary",
        "episode_start",
    ):
        assert np.array_equal(getattr(restored, name), getattr(buffer, name))
    assert restored.finals.keys() == buffer.finals.keys()

    as_arrays = {k: v.numpy() if torch.is_tensor(v) else v for k, v in state.items()}
    again = buffer_for(Stream(2, 3, (2, 3, 3), seed=0), capacity=2 * 30)
    again.load_state_dict(as_arrays)  # numpy arrays are accepted too
    assert np.array_equal(again.frames, buffer.frames)


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("LAB_LARGE_TESTS") != "1",
    reason="needs ~13 GiB of RAM and ~5 GiB of disk; set LAB_LARGE_TESTS=1",
)
def test_a_replay_over_4_gib_checkpoints_and_restores(tmp_path):
    """300k frames at 7 x 128 x 128 bits: 4.01 GiB of frames, past the size at
    which a pickled numpy array fails."""
    import torch

    from carlabev_lab.training.callbacks import _save

    space = gym.spaces.Box(0.0, 1.0, (28, 128, 128), np.float32)

    def buffer():
        return ReplayBuffer(
            300_000,
            14,
            space,
            gym.spaces.Discrete(30),
            frame_stack=4,
            rng=np.random.default_rng(0),
            verify_steps=0,
        )

    full = buffer()
    full.frames[:] = np.random.default_rng(0).integers(
        0, 256, full.frame_bytes, dtype=np.uint8
    )
    full.written = full.rows  # a full ring, as after 300k environment steps
    assert full.frames.nbytes > 4 * 2**30
    _save({"replay": full.state_dict()}, tmp_path / "last.pt")

    restored = buffer()
    restored.load_state_dict(
        torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)[
            "replay"
        ]
    )
    assert np.array_equal(restored.frames, full.frames)
    assert restored.written == full.written
