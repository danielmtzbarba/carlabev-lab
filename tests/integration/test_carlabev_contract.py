from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from CarlaBEV.config import EnvConfig, RunConfig
from gymnasium.spaces import Discrete

from src.config.base_config import ArgsCarlaBEV, to_carlabev_run_config
from src.config.experiment_loader import apply_experiment_config
from src.config.reset_protocol import build_train_protocol_sampler
from src.config.studies.registry import list_study_ids
from src.utils.vector_env import make_env


@pytest.fixture(autouse=True)
def headless(monkeypatch, tmp_path):
    lab_assets = Path(__file__).resolve().parents[2] / "assets"
    (tmp_path / "assets").symlink_to(lab_assets, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setenv("PYGAME_HIDE_SUPPORT_PROMPT", "1")


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("study_id", list_study_ids())
def test_registered_study_resets_and_steps_on_pinned_simulator(study_id, tmp_path):
    assert version("carlabev") == "0.9.0"
    args = apply_experiment_config(ArgsCarlaBEV(), 1, study_id=study_id)
    args.num_envs = 1
    args.capture_video = False
    args.env.render_mode = "rgb_array"
    args.env.max_actions = 1
    sampler = build_train_protocol_sampler(args)

    with closing(make_env(to_carlabev_run_config(args))) as envs:
        obs, info = envs.reset(
            seed=sampler.initial_reset_seeds(1), options=sampler.initial_options(1)
        )
        assert envs.observation_space.contains(obs)
        assert isinstance(envs.single_action_space, Discrete)
        expected_info = (
            "scenario" if study_id == "EDGE_CASE_SCENARIOS" else "scene_descriptor"
        )
        assert expected_info in info

        obs, rewards, terminated, truncated, info = envs.step(np.array([0]))
        assert envs.observation_space.contains(obs)
        assert rewards.shape == (1,)
        assert np.isfinite(rewards).all()
        assert (terminated | truncated).tolist() == [True]
        assert np.isfinite(info["episode_info"]["return"][0])
        assert info["episode_info"]["length"][0] == 1

    assert not (tmp_path / "CarlaBEV").exists(), "scene library written implicitly"


@pytest.mark.integration
@pytest.mark.envdep
def test_partial_vector_reset_keeps_other_slot_and_replays_scene():
    # Build the simulator directly so the test can run independently of lab config conversion.
    cfg = RunConfig(
        num_envs=2, env=EnvConfig(render_mode="rgb_array", scene_library_enabled=False)
    )
    mask = np.array([True, False])

    def run_schedule():
        sampler = build_train_protocol_sampler(
            ArgsCarlaBEV(train_protocol_id="random_nav_train")
        )
        with closing(make_env(cfg)) as envs:
            _, initial_info = envs.reset(
                seed=sampler.initial_reset_seeds(2), options=sampler.initial_options(2)
            )
            previous_obs, _, terminated, truncated, _ = envs.step(np.array([0, 0]))
            assert not (terminated | truncated).any()
            untouched_obs = previous_obs[1].copy()

            seeds = sampler.next_reset_seeds(mask)
            obs, info = envs.reset(seed=seeds, options=sampler.next_options(mask))

            np.testing.assert_array_equal(obs[1], untouched_obs)
            assert info["_scene_descriptor"].tolist() == [True, False]
            assert sampler.next_reset_seeds(~mask)[1] == seeds[1]

            initial_keys = initial_info["scene_descriptor"]["scene_key"].tolist()
            reset_key = info["scene_descriptor"]["scene_key"][0]
            assert reset_key != initial_keys[0]
            return initial_keys, reset_key, obs.copy()

    initial, reset, obs = run_schedule()
    replay_initial, replay_reset, replay_obs = run_schedule()
    assert (initial, reset) == (replay_initial, replay_reset)
    np.testing.assert_array_equal(obs, replay_obs)
