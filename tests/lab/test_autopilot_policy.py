"""The autopilot policy plays, in every slot, the simulator's own action."""

from contextlib import closing

import gymnasium as gym
import numpy as np
import pytest

from carlabev_lab.config.spec import EnvSpec, WrapperRef
from carlabev_lab.envs.actions import (
    Continuous2D,
    autopilot_conversion,
    to_continuous2d,
)
from carlabev_lab.envs.factory import build_vector_env
from carlabev_lab.evaluation.episodes import Episode
from carlabev_lab.evaluation.evaluator import evaluate
from carlabev_lab.policies.autopilot import AutopilotPolicy

ACTIONS = "carlabev_lab.envs.actions"
TWO_D = WrapperRef(target=f"{ACTIONS}:Continuous2D")
EPISODES = [
    Episode(i, "s", seed, {"scene": "rdm", "difficulty_preset_id": preset})
    for i, (seed, preset) in enumerate(
        [(3, "hard"), (4, "no_traffic"), (5, "medium"), (6, "easy")]
    )
]


class AnyAction(gym.ActionWrapper):
    def action(self, action):
        return action


class AnyObservation(gym.ObservationWrapper):
    def observation(self, observation):
        return observation


@pytest.mark.unit
@pytest.mark.parametrize(
    "profile",
    ["discrete9_v1", "discrete13_v1", "discrete30_v1", "continuous_gsb_v1"],
)
def test_every_simulator_profile_needs_no_conversion(profile):
    assert autopilot_conversion(EnvSpec(action_profile_id=profile)) is None
    watched = EnvSpec(
        action_profile_id=profile,
        wrappers=[WrapperRef(target=f"{__name__}:AnyObservation")],
    )
    assert autopilot_conversion(watched) is None


@pytest.mark.unit
def test_continuous2d_is_converted():
    spec = EnvSpec(action_profile_id="continuous_gsb_v1", wrappers=[TWO_D])
    assert autopilot_conversion(spec) is to_continuous2d


@pytest.mark.unit
@pytest.mark.parametrize(
    "wrappers",
    [
        [
            WrapperRef(
                target=f"{ACTIONS}:DiscreteSubset",
                params={"subset": "discrete30_sub16_v1"},
            )
        ],
        [
            WrapperRef(
                target=f"{ACTIONS}:DiscreteSubset",
                params={"subset": "discrete30_sub10_v1"},
            )
        ],
        [WrapperRef(target=f"{__name__}:AnyAction")],
        [TWO_D, WrapperRef(target=f"{__name__}:AnyAction")],
    ],
    ids=["sub16", "sub10", "unknown", "2d-then-unknown"],
)
def test_action_spaces_the_simulator_does_not_know_are_refused(wrappers):
    spec = EnvSpec(action_profile_id="discrete30_v1", wrappers=wrappers)
    with pytest.raises(ValueError, match="autopilot cannot drive through"):
        autopilot_conversion(spec)


@pytest.mark.unit
def test_the_conversion_is_the_inverse_of_the_wrapper():
    rng = np.random.default_rng(0)
    pedal = rng.uniform(-1, 1, 1000)
    steer = rng.uniform(-1, 1, 1000)
    gsb = np.stack([np.maximum(pedal, 0), steer, np.maximum(-pedal, 0)], 1)
    gsb = gsb.astype(np.float32)
    played = [Continuous2D.action(None, action) for action in to_continuous2d(gsb)]
    np.testing.assert_array_equal(np.stack(played), gsb)
    with pytest.raises(ValueError, match="gas and brake"):
        to_continuous2d(np.array([[0.5, 0.0, 0.5]]))


@pytest.mark.unit
def test_actions_come_out_per_slot_with_the_space_s_type():
    yes = np.ones(2, bool)
    discrete = {"action": np.array([7, 25]), "_action": yes}
    out = AutopilotPolicy().act(None, {"autopilot": discrete, "_autopilot": yes})
    assert out.dtype == np.int64 and out.tolist() == [7, 25]

    lists = np.empty(2, dtype=object)
    lists[0], lists[1] = [0.5, 0.1, 0.0], [0.0, -1.0, 1.0]
    continuous = {"action": lists, "_action": yes}
    info = {"autopilot": continuous, "_autopilot": yes}
    out = AutopilotPolicy().act(None, info)
    assert out.dtype == np.float32 and out.shape == (2, 3)
    out = AutopilotPolicy(to_continuous2d).act(None, info)
    np.testing.assert_array_equal(out, np.float32([[0.1, 0.5], [-1.0, -1.0]]))


@pytest.mark.unit
def test_a_missing_action_is_an_error_never_a_default():
    with pytest.raises(RuntimeError, match="autopilot_info=True"):
        AutopilotPolicy().act(None, {})
    some = np.array([True, False])
    info = {
        "autopilot": {"action": np.array([7, 0]), "_action": some},
        "_autopilot": some,
    }
    with pytest.raises(RuntimeError, match=r"slots \[1\]"):
        AutopilotPolicy().act(None, info)


class Checked(AutopilotPolicy):
    """Compares each action with the simulator's driver read directly from the env."""

    def __init__(self, envs):
        super().__init__()
        self.envs = [env.unwrapped for env in envs.envs]
        self.checked = 0

    def reset(self, mask):
        from CarlaBEV.policies import Autopilot

        if not hasattr(self, "pilots"):
            self.pilots = [Autopilot() for _ in self.envs]
        for slot in np.flatnonzero(mask):
            self.pilots[slot].reset(self.envs[slot])

    def act(self, obs, info):
        actions = super().act(obs, info)
        direct = [p.act(e) for p, e in zip(self.pilots, self.envs, strict=True)]
        np.testing.assert_array_equal(actions, np.asarray(direct))
        self.checked += 1
        return actions


def drive(spec, num_envs, make_policy):
    envs = build_vector_env(
        spec, num_envs=num_envs, seed=0, evaluation=True, autopilot_info=True
    )
    with closing(envs):
        policy = make_policy(envs)
        records = evaluate(
            policy, envs, EPISODES, run_id="r", seed=0, checkpoint_step=0
        )
        return sorted(records, key=lambda record: record.episode), policy


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize(
    "profile",
    ["discrete9_v1", "discrete13_v1", "discrete30_v1", "continuous_gsb_v1"],
)
def test_each_slot_plays_the_simulator_s_action_sync_and_async(monkeypatch, profile):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = EnvSpec(action_profile_id=profile, vector="sync", max_episode_duration_s=6)
    # Two slots and four episodes, so slots also restart mid-evaluation.
    synced, policy = drive(spec, 2, Checked)
    assert policy.checked > 10
    parallel = spec.model_copy(update={"vector": "async"})
    assert drive(parallel, 2, lambda envs: AutopilotPolicy())[0] == synced


@pytest.mark.integration
@pytest.mark.envdep
def test_continuous2d_drives_exactly_as_native_continuous(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    native = EnvSpec(
        action_profile_id="continuous_gsb_v1", vector="sync", max_episode_duration_s=8
    )
    two_d = native.model_copy(update={"wrappers": [TWO_D]})
    direct = drive(native, 2, lambda envs: AutopilotPolicy())[0]
    converted = drive(
        two_d, 2, lambda envs: AutopilotPolicy(autopilot_conversion(two_d))
    )[0]
    assert converted == direct
