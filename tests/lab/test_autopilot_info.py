"""The simulator's reference action is opt-in and changes nothing else."""

from contextlib import closing

import numpy as np
import pytest

from carlabev_lab.config.spec import EnvSpec
from carlabev_lab.envs.factory import build_vector_env, env_config


@pytest.mark.unit
def test_autopilot_info_is_off_unless_asked_for():
    spec = EnvSpec(action_profile_id="discrete30_v1")
    assert env_config(spec).autopilot_info is False
    assert env_config(spec, autopilot_info=True).autopilot_info is True


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("profile", ["discrete30_v1", "continuous_gsb_v1"])
def test_asking_for_it_changes_neither_observations_nor_rewards(monkeypatch, profile):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    spec = EnvSpec(action_profile_id=profile, vector="sync", max_episode_duration_s=5)
    options = {"scene": "rdm", "difficulty_preset_id": "hard"}

    def drive(autopilot_info):
        envs = build_vector_env(
            spec, num_envs=2, seed=0, autopilot_info=autopilot_info, evaluation=True
        )
        rng, seen = np.random.default_rng(1), []
        with closing(envs):
            mask = np.ones(2, bool)
            obs, info = envs.reset(
                seed=[3, 4], options={"reset_mask": mask, "per_slot": [options] * 2}
            )
            assert ("autopilot" in info) is autopilot_info
            seen.append(obs.copy())
            for _ in range(50):
                if profile.startswith("discrete"):
                    actions = rng.integers(30, size=2)
                else:
                    actions = rng.uniform([0, -1, 0], 1, (2, 3)).astype(np.float32)
                obs, reward, terminated, truncated, info = envs.step(actions)
                assert ("autopilot" in info) is autopilot_info
                seen += [obs.copy(), reward.copy(), terminated.copy()]
                if (terminated | truncated).any():
                    break
        return seen

    off, on = drive(False), drive(True)
    assert len(off) == len(on)
    assert all(np.array_equal(a, b) for a, b in zip(off, on, strict=True))
