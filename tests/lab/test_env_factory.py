from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import yaml
from CarlaBEV.envs import make_env

from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.spec import EnvSpec, RunSpec, WrapperRef
from carlabev_lab.envs.factory import build_vector_env, run_config
from carlabev_lab.envs.protocols import build_protocol

ROOT = Path(__file__).resolve().parents[2]


class AppendZeroChannel(gym.ObservationWrapper):
    """Test wrapper that appends one constant channel to a CHW observation."""

    def __init__(self, env: gym.Env, value: float = 0.0):
        super().__init__(env)
        self.value = float(value)
        c, h, w = env.observation_space.shape
        low = np.concatenate(
            [
                env.observation_space.low,
                np.full((1, h, w), self.value, dtype=env.observation_space.dtype),
            ],
            axis=0,
        )
        high = np.concatenate(
            [
                env.observation_space.high,
                np.full((1, h, w), self.value, dtype=env.observation_space.dtype),
            ],
            axis=0,
        )
        self.observation_space = gym.spaces.Box(
            low=low, high=high, shape=(c + 1, h, w), dtype=env.observation_space.dtype
        )

    def observation(self, observation):
        _, h, w = observation.shape
        extra = np.full((1, h, w), self.value, dtype=observation.dtype)
        return np.concatenate([observation, extra], axis=0)


@pytest.fixture(autouse=True)
def headless(monkeypatch, tmp_path):
    (tmp_path / "assets").symlink_to(ROOT / "assets", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


def specs():
    return load_studies(ROOT / "configs" / "studies")


@pytest.mark.unit
def test_default_observation_size_is_the_simulators():
    from CarlaBEV.config import EnvConfig

    assert EnvSpec.model_fields["obs_size"].default == tuple(
        EnvConfig.model_fields["obs_size"].default
    )


# Experiments that change the observation size on purpose (none so far).
OTHER_OBSERVATION_SIZES: set[tuple[str, str]] = set()


@pytest.mark.unit
def test_every_study_observes_the_native_raster_unless_listed():
    native = tuple(EnvSpec.model_fields["obs_size"].default)
    other = {
        (study, name)
        for study, experiments in specs().items()
        for name, spec in experiments.items()
        if tuple(spec.env.obs_size) != native
    }
    assert other == OTHER_OBSERVATION_SIZES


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


# Where library-backed studies are trained end to end without their library.
TRAINED_IN = {
    "action_trainer_ablation": "test_ablation_study",
    "off_policy_baselines": "test_off_policy_cli",
    "bc_baseline": "test_bc_train",
    "baseline_tuning": "test_tune_cli (tuning on a random-navigation study)",
}


@pytest.mark.integration
@pytest.mark.envdep
@pytest.mark.parametrize("study", sorted(specs()))
def test_study_resets_and_steps_on_the_pinned_simulator(study, tmp_path):
    spec = next(iter(specs()[study].values()))
    manifest = (
        spec.train.params.get("manifest") if spec.train.name == "library" else None
    )
    if manifest is not None and not Path(manifest).is_file():
        pytest.skip(
            f"{study} needs the scene library {manifest}, built with drl scene build; "
            f"its experiments are trained end to end in {TRAINED_IN.get(study, '?')}"
        )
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


@pytest.mark.integration
@pytest.mark.envdep
def test_wrapper_hooks_transform_observation_space_and_round_trip_yaml():
    base = specs()["navigation_difficulty"]["exp_3"]
    wrapper = WrapperRef(
        target=f"{AppendZeroChannel.__module__}:{AppendZeroChannel.__qualname__}",
        params={"value": 0.5},
    )
    updated = base.model_copy(
        update={"env": base.env.model_copy(update={"wrappers": [wrapper]})}
    )
    restored = RunSpec.model_validate(
        yaml.safe_load(yaml.safe_dump(updated.model_dump()))
    )
    assert restored.env.wrappers == [wrapper]

    protocol = build_protocol(restored.train, seed=0, key="t", num_envs=1)
    with closing(build_vector_env(base.env, num_envs=1, seed=0)) as plain:
        base_channels = plain.single_observation_space.shape[0]
    with closing(build_vector_env(restored.env, num_envs=1, seed=0)) as wrapped:
        assert wrapped.single_observation_space.shape[0] == base_channels + 1
        seeds, options = protocol.reset_args([True])
        obs, _ = wrapped.reset(seed=seeds, options=options)
        assert wrapped.observation_space.contains(obs)
        np.testing.assert_allclose(obs[0, -1], 0.5)


@pytest.mark.integration
@pytest.mark.envdep
def test_async_vector_env_matches_sync_observations():
    base = specs()["navigation_difficulty"]["exp_3"]
    async_env_spec = base.env.model_copy(update={"vector": "async"})
    restored = RunSpec.model_validate(
        yaml.safe_load(
            yaml.safe_dump(base.model_copy(update={"env": async_env_spec}).model_dump())
        )
    )
    assert restored.env.vector == "async"

    protocol = build_protocol(base.train, seed=0, key="t", num_envs=2)
    seeds, options = protocol.reset_args([True, True])
    with (
        closing(build_vector_env(base.env, num_envs=2, seed=0)) as sync_envs,
        closing(build_vector_env(restored.env, num_envs=2, seed=0)) as async_envs,
    ):
        assert isinstance(async_envs, gym.vector.AsyncVectorEnv)
        sync_obs, _ = sync_envs.reset(seed=seeds, options=options)
        async_obs, _ = async_envs.reset(seed=seeds, options=options)
        np.testing.assert_array_equal(async_obs, sync_obs)
        for _ in range(3):
            action = np.array([1, 1])
            sync_obs, sync_rew, sync_term, sync_trunc, _ = sync_envs.step(action)
            async_obs, async_rew, async_term, async_trunc, _ = async_envs.step(action)
            np.testing.assert_array_equal(async_obs, sync_obs)
            np.testing.assert_allclose(async_rew, sync_rew)
            np.testing.assert_array_equal(async_term, sync_term)
            np.testing.assert_array_equal(async_trunc, sync_trunc)
