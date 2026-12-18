"""YAML studies must reproduce the legacy studies. Delete with the legacy tree."""

from pathlib import Path

import pytest

from carlabev_lab.config.loader import load_studies
from carlabev_lab.envs.factory import env_config
from carlabev_lab.envs.protocols import build_protocol
from src.config.base_config import ArgsCarlaBEV, to_carlabev_env_config
from src.config.experiment_loader import apply_experiment_config
from src.config.reset_protocol import build_train_protocol_sampler
from src.config.studies.registry import get_study_config
from src.trainers.utils import CurriculumState

STUDIES = load_studies(Path(__file__).resolve().parents[2] / "configs" / "studies")
LEGACY_IDS = {
    "high_risk": "EDGE_CASE_SCENARIOS",
    "navigation": "PPO_NAVIGATION",
    "navigation_difficulty": "PPO_NAVIGATION_DIFFICULTY",
    "navigation_medium_fov_anchor": "PPO_NAVIGATION_MEDIUM_FOV_ANCHOR",
    "navigation_medium_semantic_classes": "PPO_NAVIGATION_MEDIUM_SEMANTIC_CLASSES",
    "navigation_medium_temporal_fusion": "PPO_NAVIGATION_MEDIUM_TEMPORAL_FUSION",
}
CASES = [(study, name) for study, specs in STUDIES.items() for name in specs]


def legacy(study, name):
    exp_id = int(name.removeprefix("exp_"))
    return apply_experiment_config(ArgsCarlaBEV(), exp_id, LEGACY_IDS[study])


@pytest.mark.envdep
def test_every_legacy_experiment_was_converted():
    for study, legacy_id in LEGACY_IDS.items():
        experiments = get_study_config(legacy_id).experiments
        assert set(STUDIES[study]) == {f"exp_{i}" for i in experiments}


@pytest.mark.envdep
@pytest.mark.parametrize(("study", "name"), CASES)
def test_simulator_config_matches_legacy(study, name):
    old = to_carlabev_env_config(legacy(study, name).env).model_dump()
    new = env_config(STUDIES[study][name].env).model_dump()

    assert new == old


@pytest.mark.envdep
@pytest.mark.parametrize(
    ("study", "name"),
    [(s, n) for s, n in CASES if STUDIES[s][n].train.name != "scenario_catalog"],
)
def test_training_reset_options_match_legacy(study, name):
    args = legacy(study, name)
    sampler = build_train_protocol_sampler(args)
    state = CurriculumState(args.env)
    protocol = build_protocol(STUDIES[study][name].train, seed=0, key="t", num_envs=1)

    # The first reset uses the initial values when a curriculum adapts them.
    if STUDIES[study][name].train.params.get("curriculum", "off") != "off":
        old, new = sampler.next_options([True]), protocol.reset_args([True])[1]
        assert_same_options(old, new["per_slot"][0])
    for mean_return in [0.0, 20.0, 45.0, 60.0, 60.0, 10.0, 33.0] * 3:
        old = sampler.next_options([True], mean_return, curriculum_state=state)
        protocol.update(mean_return)
        assert_same_options(old, protocol.reset_args([True])[1]["per_slot"][0])


def assert_same_options(old, new):
    assert new == {k: v for k, v in old.items() if k in new}
    assert set(old) - set(new) == {"reset_mask", "protocol_id", "protocol_mode"}
