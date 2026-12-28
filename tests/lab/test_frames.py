"""Frame storage shared by the replay memory and recorded datasets."""

import gymnasium as gym
import numpy as np
import pytest

from carlabev_lab.core.frames import FrameCodec, stack_rows

pytestmark = pytest.mark.unit


def space(shape, *, image=False):
    if image:
        return gym.spaces.Box(0, 255, shape, np.uint8)
    return gym.spaces.Box(0.0, 1.0, shape, np.float32)


@pytest.mark.parametrize("image", [False, True], ids=["masks", "image"])
@pytest.mark.parametrize("stack", [1, 2, 4])
def test_an_episode_is_rebuilt_exactly_from_its_newest_frames(stack, image):
    rng = np.random.default_rng(stack)
    high, dtype = (256, np.uint8) if image else (2, np.float32)
    frames = [rng.integers(0, high, (3, 5, 6)).astype(dtype) for _ in range(9)]
    held = [frames[0]] * stack
    episode = []
    for frame in frames:
        held = [*held[1:], frame]
        episode.append(np.concatenate(held))
    episode = np.stack(episode)

    codec = FrameCodec(space(episode.shape[1:], image=image), stack)
    packed = codec.encode_newest(episode)
    assert packed.shape == (9, codec.frame_bytes)
    rows = stack_rows(np.arange(9), np.zeros(9, int), stack)
    np.testing.assert_array_equal(codec.decode(packed[rows]), episode)


def test_stacks_stop_at_their_episode_s_start():
    rows = stack_rows(np.array([5, 5, 5]), np.array([0, 4, 5]), 4)
    assert rows.tolist() == [[2, 3, 4, 5], [4, 4, 4, 5], [5, 5, 5, 5]]


def test_a_native_semantic_frame_takes_14_336_bytes():
    assert FrameCodec(space((28, 128, 128)), 4).frame_bytes == 14_336


def test_what_would_lose_information_is_refused():
    codec = FrameCodec(space((4, 3, 3)), 2)
    with pytest.raises(ValueError, match="not binary"):
        codec.check_values(np.full((1, 4, 3, 3), 0.5), "obs")
    unpadded = np.zeros((1, 4, 3, 3))
    unpadded[0, 0] = 1
    with pytest.raises(ValueError, match="not padded"):
        codec.check_padding(unpadded, np.array([0]))
    with pytest.raises(ValueError, match="not a plain frame stack"):
        codec.check_follows(
            np.ones((1, 4, 3, 3)), np.zeros((1, 4, 3, 3)), np.array([0]), "obs"
        )
    with pytest.raises(ValueError, match="binary or uint8"):
        FrameCodec(gym.spaces.Box(-1.0, 1.0, (4, 3, 3), np.float32), 2)
