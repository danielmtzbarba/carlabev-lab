from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from CarlaBEV.envs import make_env

from carlabev_lab.config.loader import load_studies
from carlabev_lab.envs.factory import build_vector_env, run_config
from carlabev_lab.envs.protocols import build_protocol

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


def specs():
    return load_studies(ROOT / "configs" / "studies")


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize(
    ("study", "experiment"),
    [("navigation_difficulty", "exp_3"), ("high_risk", "exp_4")],
)
def test_observations_match_the_simulator_factory(study, experiment):
    spec = specs()[study][experiment]
    cfg = run_config(spec.env, num_envs=2, seed=0)
    protocols = [
        build_protocol(spec.train, seed=0, key="t", num_envs=2) for _ in range(2)
    ]
    reference = make_env(cfg)
    built = build_vector_env(spec.env, num_envs=2, seed=0)

    with closing(reference), closing(built):
        # The simulator factory takes one options dict, so compare slot by slot.
        seeds, options = protocols[0].reset_args([True, True])
        obs, _ = built.reset(seed=seeds, options=options)
        for slot, env in enumerate(reference.envs):
            expected, _ = env.reset(seed=seeds[slot], options=options["per_slot"][slot])
            np.testing.assert_array_equal(obs[slot], expected)
        for _ in range(5):
            obs = built.step(np.array([1, 1]))[0]
            for slot, env in enumerate(reference.envs):
                np.testing.assert_array_equal(obs[slot], env.step(1)[0])


@pytest.mark.integration
@pytest.mark.envdep
def test_one_vector_reset_takes_different_options_per_slot():
    spec = specs()["high_risk"]["exp_4"]
    with closing(build_vector_env(spec.env, num_envs=2, seed=0)) as envs:
        protocol = build_protocol(spec.train, seed=0, key="t", num_envs=2)
        seeds, options = protocol.reset_args([True, True])
        options["per_slot"] = [
            {
                **options["per_slot"][0],
                "config_file": "assets/scenes/jaywalk-01.01.json",
            },
            {
                **options["per_slot"][1],
                "config_file": "assets/scenes/leadbrake-01.01.json",
            },
        ]

        first, _ = envs.reset(seed=seeds, options=options)

        assert not np.array_equal(first[0], first[1])


def test_route_progress_starts_at_the_beginning_of_the_route():
    spec = specs()["navigation_difficulty"]["exp_3"]
    with closing(build_vector_env(spec.env, num_envs=2, seed=0)) as envs:
        for seed in range(5):
            _, info = envs.reset(seed=seed)
            best = info["route_progress"]
            assert np.all(best < 0.1)
            for _ in range(30):
                info = envs.step(envs.action_space.sample())[-1]
                assert np.all(info["route_progress"] >= best)
                best = info["route_progress"]


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("study", sorted(specs()))
def test_study_resets_and_steps_on_the_pinned_simulator(study, tmp_path):
    spec = next(iter(specs()[study].values()))
    protocol = build_protocol(spec.train, seed=0, key="t", num_envs=1)
    with closing(build_vector_env(spec.env, num_envs=1, seed=0)) as envs:
        seeds, options = protocol.reset_args([True])
        obs, _ = envs.reset(seed=seeds, options=options)
        assert envs.observation_space.contains(obs)

        action = np.zeros_like(envs.action_space.sample())
        obs, rewards, *_ = envs.step(action)
        assert envs.observation_space.contains(obs)
        assert np.isfinite(rewards).all()

    assert not (tmp_path / "CarlaBEV").exists(), "scene library written implicitly"
