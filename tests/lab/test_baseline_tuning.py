"""The baselines' tuning study: fair, checkable, and centred on the defaults."""

from pathlib import Path

import pytest

from carlabev_lab.algorithms import ALGORITHMS
from carlabev_lab.cli.config_commands import check
from carlabev_lab.config.loader import load_studies
from carlabev_lab.envs.actions import final_action_space

ROOT = Path(__file__).resolve().parents[2]
STUDIES = load_studies(ROOT / "configs" / "studies")
# Settings that fix each trial's compute; the compute plan sets them, not the search.
COMPUTE = {
    "total_timesteps",
    "train_every_env_steps",
    "gradient_steps",
    "batch_size",
    "buffer_frames",
}


def tuned():
    return {
        (study, name): spec
        for study, experiments in STUDIES.items()
        for name, spec in experiments.items()
        if spec.tuning is not None
    }


@pytest.mark.unit
def test_the_baseline_study_tunes_each_learner_on_tuning_data():
    study = STUDIES["baseline_tuning"]
    assert {name: spec.algorithm.name for name, spec in study.items()} == {
        "ppo": "ppo",
        "dqn": "dqn",
        "sac_discrete": "sac_discrete",
        "sac": "sac",
    }
    assert final_action_space(study["sac"].env) == ("continuous", 2)
    for spec in study.values():
        assert spec.seed_namespace == "tuning"
        assert spec.train.params["split"] == "train"
        assert {r.params["split"] for r in spec.eval.protocols} == {"tuning"}
        assert spec.tuning.objective == "driving_score"
        check(spec)  # every range, choice and budget, at 14 envs


@pytest.mark.unit
def test_every_learner_in_a_study_gets_the_same_tuning_budget():
    budgets = {}
    for (study, name), spec in tuned().items():
        t = spec.tuning
        budgets.setdefault(study, {})[name] = (t.trials, t.seeds_per_trial, t.budget)
    assert "baseline_tuning" in budgets
    for study, by_experiment in budgets.items():
        assert len(set(by_experiment.values())) == 1, (study, by_experiment)


@pytest.mark.unit
def test_settings_that_fix_compute_are_never_searched():
    for key, spec in tuned().items():
        assert not COMPUTE & set(spec.tuning.space), key


@pytest.mark.unit
def test_every_range_contains_the_learners_current_default():
    for key, spec in tuned().items():
        defaults = ALGORITHMS.get(spec.algorithm.name).Params()
        for name, search in spec.tuning.space.items():
            default = getattr(defaults, name)
            if search.type == "categorical":
                assert default in search.choices, (key, name, default)
            else:
                assert search.low <= default <= search.high, (key, name, default)
