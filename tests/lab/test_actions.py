"""Action-space wrappers: subsets of discrete30_v1 and 2D continuous control."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from CarlaBEV.config.action_profiles import get_action_profile_spec

from carlabev_lab.envs.actions import (
    DISCRETE_SUBSETS,
    Continuous2D,
    DiscreteSubset,
    subset_indices,
)

ROOT = Path(__file__).resolve().parents[2]


class FakeEnv(gym.Env):
    """Stands in for the simulator: a configured profile and its action space."""

    observation_space = gym.spaces.Box(0.0, 1.0, (1,), np.float32)

    def __init__(self, profile, action_space):
        self.cfg = SimpleNamespace(action_profile_id=profile)
        self.action_space = action_space


def discrete30():
    return FakeEnv("discrete30_v1", gym.spaces.Discrete(30))


def gsb():
    return FakeEnv(
        "continuous_gsb_v1",
        gym.spaces.Box(np.array([0, -1, 0]), np.array([1, 1, 1]), dtype=np.float32),
    )


@pytest.mark.unit
@pytest.mark.parametrize("subset", sorted(DISCRETE_SUBSETS))
def test_subsets_are_entries_of_discrete30(subset):
    table = get_action_profile_spec("discrete30_v1").discrete_actions
    played = [tuple(table[i]) for i in subset_indices(subset)]
    assert played == [tuple(a) for a in DISCRETE_SUBSETS[subset]]
    assert len(set(played)) == len(played)


@pytest.mark.unit
def test_subsets_keep_brake_straight_driving_and_sharpest_turns():
    for subset, actions in DISCRETE_SUBSETS.items():
        assert (0.0, 0.0, 1.0) in actions, subset
        for gas in (0.7, 0.3, 0.0):
            steers = [steer for g, steer, brake in actions if g == gas and not brake]
            assert 0.0 in steers, (subset, gas)
            assert min(steers) == -max(steers), (subset, gas)  # symmetric
    sizes = {subset: len(actions) for subset, actions in DISCRETE_SUBSETS.items()}
    assert sizes == {"discrete30_sub16_v1": 16, "discrete30_sub10_v1": 10}
    # Sharpest coast turns are kept in both sets.
    for actions in DISCRETE_SUBSETS.values():
        assert {(0.0, -1.0, 0.0), (0.0, 1.0, 0.0)} <= set(actions)


@pytest.mark.unit
def test_discrete_subset_maps_to_base_indices():
    env = DiscreteSubset(discrete30(), "discrete30_sub10_v1")
    assert env.action_space == gym.spaces.Discrete(10)
    assert [env.action(i) for i in range(10)] == subset_indices("discrete30_sub10_v1")
    with pytest.raises(ValueError, match="Unknown subset"):
        DiscreteSubset(discrete30(), "discrete30_sub7_v1")
    with pytest.raises(ValueError, match="needs action_profile_id='discrete30_v1'"):
        DiscreteSubset(
            FakeEnv("discrete9_v1", gym.spaces.Discrete(9)), "discrete30_sub10_v1"
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("action", "played"),
    [
        ((0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.3, 0.5), (0.5, 0.3, 0.0)),  # throttle
        ((-0.2, -0.8), (0.0, -0.2, 0.8)),  # brake
        ((2.0, -3.0), (0.0, 1.0, 1.0)),  # clipped to the bounds
    ],
)
def test_continuous_2d_maps_acceleration_to_gas_or_brake(action, played):
    env = Continuous2D(gsb())
    assert env.action_space == gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    np.testing.assert_allclose(env.action(np.asarray(action)), played)


@pytest.mark.unit
def test_continuous_2d_needs_the_gsb_profile():
    with pytest.raises(ValueError, match="needs action_profile_id='continuous_gsb_v1'"):
        Continuous2D(discrete30())


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize(
    ("profile", "wrapper", "space"),
    [
        ("discrete30_v1", ("DiscreteSubset", {"subset": "discrete30_sub16_v1"}), 16),
        ("discrete30_v1", ("DiscreteSubset", {"subset": "discrete30_sub10_v1"}), 10),
        ("continuous_gsb_v1", ("Continuous2D", {}), (2,)),
    ],
)
def test_wrappers_drive_the_simulator_through_the_study_hook(
    monkeypatch, tmp_path, profile, wrapper, space
):
    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.config.spec import WrapperRef
    from carlabev_lab.envs.factory import build_vector_env

    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    name, params = wrapper
    env = spec.env.model_copy(
        update={
            "vector": "sync",
            "action_profile_id": profile,
            "max_episode_duration_s": 1.0,
            "wrappers": [
                WrapperRef(target=f"carlabev_lab.envs.actions:{name}", params=params)
            ],
        }
    )
    with closing(build_vector_env(env, num_envs=2, seed=0)) as envs:
        single = envs.single_action_space
        assert (single.n if isinstance(space, int) else single.shape) == space
        envs.reset(seed=[0, 1])
        for _ in range(5):
            envs.step(envs.action_space.sample())


@pytest.mark.unit
def test_config_check_pairs_heads_with_the_final_action_space():
    from carlabev_lab.cli.config_commands import check
    from carlabev_lab.config.loader import load_studies
    from carlabev_lab.config.spec import WrapperRef
    from carlabev_lab.envs.actions import final_action_space

    base = load_studies(ROOT / "configs" / "studies")["navigation_difficulty"]["exp_3"]
    two_d = WrapperRef(target="carlabev_lab.envs.actions:Continuous2D")
    sub10 = WrapperRef(
        target="carlabev_lab.envs.actions:DiscreteSubset",
        params={"subset": "discrete30_sub10_v1"},
    )

    def spec(profile, wrappers, head):
        env = base.env.model_copy(
            update={"action_profile_id": profile, "wrappers": wrappers}
        )
        algorithm = base.algorithm.model_copy(
            update={"params": {**base.algorithm.params, "continuous_head": head}}
        )
        return base.model_copy(update={"env": env, "algorithm": algorithm})

    assert final_action_space(spec("discrete30_v1", [], "x").env) == ("discrete", 30)
    assert final_action_space(spec("discrete30_v1", [sub10], "x").env) == (
        "discrete",
        10,
    )
    assert final_action_space(spec("continuous_gsb_v1", [], "x").env) == (
        "continuous",
        3,
    )
    assert final_action_space(spec("continuous_gsb_v1", [two_d], "x").env) == (
        "continuous",
        2,
    )

    check(spec("continuous_gsb_v1", [two_d], "beta"))
    check(spec("continuous_gsb_v1", [], "squashed_gaussian"))
    check(spec("discrete30_v1", [sub10], "squashed_gaussian"))  # the default
    with pytest.raises(ValueError, match="beta needs a continuous action space"):
        check(spec("discrete30_v1", [sub10], "beta"))
    with pytest.raises(ValueError, match="has 2 dimensions: use continuous_head=beta"):
        check(spec("continuous_gsb_v1", [two_d], "squashed_gaussian"))
