import pytest

from src.config.base_config import ArgsCarlaBEV, to_carlabev_run_config
from src.config.experiment_loader import apply_experiment_config
from src.config.reset_protocol import (
    DIFFICULTY_PRESETS,
    build_eval_protocol_samplers,
    build_train_protocol_sampler,
)
from src.config.studies.registry import get_study_config, list_study_ids

EXPERIMENTS = [
    (study_id, exp_id)
    for study_id in list_study_ids()
    for exp_id in get_study_config(study_id).experiments
]


@pytest.mark.envdep
@pytest.mark.parametrize(("study_id", "exp_id"), EXPERIMENTS)
def test_every_experiment_converts_to_the_simulator_config(study_id, exp_id):
    args = apply_experiment_config(ArgsCarlaBEV(), exp_id, study_id=study_id)

    env = to_carlabev_run_config(args).env
    assert not env.scene_library_enabled

    samplers = [
        build_train_protocol_sampler(args),
        *build_eval_protocol_samplers(args, args.eval_protocol_ids).values(),
    ]
    for sampler in samplers:
        assert sampler.initial_options(2)


@pytest.mark.envdep
@pytest.mark.parametrize(("difficulty_id", "preset"), DIFFICULTY_PRESETS.items())
def test_difficulty_id_reaches_the_reset_as_a_preset(difficulty_id, preset):
    args = apply_experiment_config(
        ArgsCarlaBEV(), 1, study_id="PPO_NAVIGATION_DIFFICULTY"
    )
    args.env.difficulty_id = difficulty_id

    options = build_train_protocol_sampler(args).initial_options(1)

    assert preset in str(options)
