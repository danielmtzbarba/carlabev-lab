import numpy as np
import pytest

from carlabev_lab.config.spec import ProtocolRef
from carlabev_lab.envs.protocols import build_protocol

NAVIGATION = ProtocolRef(name="random_navigation", params={"difficulty": "easy"})


def protocol(ref=NAVIGATION, seed=0, num_envs=3):
    return build_protocol(ref, seed=seed, key="test", num_envs=num_envs)


@pytest.mark.envdep
def test_a_slot_schedule_does_not_depend_on_other_slots():
    together, alone = protocol(), protocol()

    first = [together.reset_args([True, True, True])[0] for _ in range(2)]
    alone.reset_args([True, False, False])
    seeds, options = alone.reset_args([True, True, False])

    assert seeds[0] == first[1][0]
    assert seeds[1] == first[0][1]
    assert options["per_slot"][2] == {}


@pytest.mark.envdep
def test_saved_state_continues_the_schedule():
    original = protocol()
    original.reset_args([True, True, False])
    restored = protocol()
    restored.load_state_dict(original.state_dict())

    mask = np.array([True, True, True])
    assert restored.reset_args(mask)[0] == original.reset_args(mask)[0]
    assert protocol(seed=1).reset_args(mask)[0] != protocol().reset_args(mask)[0]


@pytest.mark.envdep
@pytest.mark.parametrize(
    "params",
    [{}, {"num_vehicles": 1}, {"difficulty": "easy", "num_vehicles": 1}],
)
def test_navigation_needs_exactly_one_definition(params):
    with pytest.raises(ValueError):
        protocol(ProtocolRef(name="random_navigation", params=params))
