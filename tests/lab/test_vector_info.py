"""`replace_slots` agrees with gymnasium's own batching of per-slot infos."""

import random

import gymnasium as gym
import numpy as np
import pytest

from carlabev_lab.core.vector_info import replace_slots


def batch(infos):
    envs = gym.vector.VectorEnv()
    envs.num_envs = len(infos)
    out = {}
    for slot, info in enumerate(infos):
        if info is not None:
            out = envs._add_info(out, info, slot)
    return out


def slot_view(info, slot):
    view = {}
    for key, value in info.items():
        if key.startswith("_") or not info[f"_{key}"][slot]:
            continue
        if isinstance(value, dict):
            view[key] = slot_view(value, slot)
        else:
            item = value[slot]
            view[key] = item.tolist() if isinstance(item, np.ndarray) else item
    return view


def random_info(rng):
    makers = {
        "count": lambda: rng.randrange(100),
        "speed": rng.random,
        "flag": lambda: rng.random() < 0.5,
        "name": lambda: rng.choice(["free", "signal", "emergency"]),
        "gsb": lambda: [rng.random() for _ in range(3)],
        "vector": lambda: np.array([rng.random(), rng.random()]),
        "nested": lambda: {"a": rng.randrange(9), "deeper": {"b": rng.random()}},
    }
    return {key: make() for key, make in makers.items() if rng.random() < 0.6}


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(200))
def test_replace_slots_matches_batching_the_slots_directly(seed):
    rng = random.Random(seed)
    size = rng.randint(1, 6)
    mask = np.array([rng.random() < 0.5 for _ in range(size)])
    old = [random_info(rng) for _ in range(size)]
    new = [random_info(rng) if reset else None for reset in mask]
    current, update = batch(old), batch(new)
    before = [slot_view(current, slot) for slot in range(size)]

    merged = replace_slots(current, update, mask)

    expected = batch([new[i] if mask[i] else old[i] for i in range(size)])
    for slot in range(size):
        assert slot_view(merged, slot) == slot_view(expected, slot)
        assert slot_view(current, slot) == before[slot], "the input was modified"
