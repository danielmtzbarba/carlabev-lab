"""The tuning block of a study: what is searched, on what, and how."""

import copy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from carlabev_lab.cli.config_commands import check
from carlabev_lab.config.loader import load_study
from carlabev_lab.metrics.aggregate import higher_is_better, tuning_objectives

ROOT = Path(__file__).resolve().parents[2]
TUNING = {
    "objective": "driving_score",
    "trials": 8,
    "seeds_per_trial": 3,
    "budget": 999_936,  # 279 rollouts of 14 x 256
    "eval_every": 142_848,  # 999,936 / 7
    "space": {
        "learning_rate": {"type": "float", "low": 1.0e-5, "high": 1.0e-3, "log": True},
        "ent_decay": {
            "type": "categorical",
            "choices": ["cosine", "linear", "constant"],
        },
    },
}


def study(
    tmp_path, tuning=None, *, namespace="tuning", algorithm="ppo", experiments=None
):
    """A random-navigation study (no scene library) with a tuning block."""
    source = ROOT / "configs" / "studies" / "navigation_difficulty.yaml"
    document = yaml.safe_load(source.read_text())
    document["study_id"] = "search"
    document["base"]["seed_namespace"] = namespace
    document["base"]["algorithm"] = {"name": algorithm}
    if tuning is not None:
        document["base"]["tuning"] = tuning
    document["experiments"] = experiments or {"exp_1": {}}
    path = tmp_path / "search.yaml"
    path.write_text(yaml.safe_dump(document))
    return load_study(path)


def with_tuning(**changes):
    tuning = copy.deepcopy(TUNING)
    for key, value in changes.items():
        tuning[key] = value
    return tuning


@pytest.mark.unit
def test_a_valid_tuning_block_loads_with_its_defaults(tmp_path):
    spec = study(tmp_path, TUNING)["exp_1"]
    tuning = spec.tuning
    assert tuning.objective == "driving_score" and tuning.seeds_per_trial == 3
    assert tuning.pruner.kind == "median" and tuning.pruner.warmup_fraction == 0.2
    assert tuning.sampler.kind == "tpe" and tuning.sampler.seed == 0
    assert tuning.space["learning_rate"].log is True
    assert tuning.space["ent_decay"].choices == ["cosine", "linear", "constant"]
    check(spec)


@pytest.mark.unit
def test_experiments_inherit_the_block_and_override_parts_of_it(tmp_path):
    experiments = {
        "shared": {},
        "wider": {
            "tuning": {
                "trials": 20,
                "space": {"ent_coef": {"type": "float", "low": 0.001, "high": 0.05}},
            }
        },
    }
    specs = study(tmp_path, TUNING, experiments=experiments)
    assert specs["shared"].tuning.trials == 8
    wider = specs["wider"].tuning
    assert wider.trials == 20 and wider.budget == TUNING["budget"]
    assert set(wider.space) == {"learning_rate", "ent_decay", "ent_coef"}


@pytest.mark.unit
def test_only_studies_on_tuning_seeds_may_tune(tmp_path):
    with pytest.raises(
        ValidationError, match="a tuning block needs seed_namespace: tuning"
    ):
        study(tmp_path, TUNING, namespace="train")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"eval_every": 100_000}, "must divide budget"),
        ({"pruner": {"warmup_fraction": 0.9}}, "nothing could be pruned"),
        (
            {"space": {"total_timesteps": {"type": "int", "low": 1, "high": 2}}},
            "the budget is tuning.budget",
        ),
        (
            {
                "space": {
                    "learning_rate": {
                        "type": "float",
                        "low": 0.0,
                        "high": 1.0,
                        "log": True,
                    }
                }
            },
            "log-scaled range needs low > 0",
        ),
        (
            {"space": {"learning_rate": {"type": "float", "low": 0.1, "high": 0.01}}},
            "must be below high",
        ),
        (
            {"space": {"reward": {"type": "categorical", "choices": []}}},
            "at least 1 item",
        ),
        ({"space": {"reward": {"type": "uniform", "low": 0, "high": 1}}}, "type"),
        ({"space": {}}, "at least 1 item"),
    ],
)
def test_inconsistent_blocks_are_refused_when_loaded(tmp_path, changes, message):
    with pytest.raises(ValidationError, match=message):
        study(tmp_path, with_tuning(**changes))


@pytest.mark.unit
def test_a_pruner_can_be_switched_off(tmp_path):
    # With no pruner, a late warm-up is not a problem.
    tuning = with_tuning(pruner={"kind": "none", "warmup_fraction": 0.9})
    check(study(tmp_path, tuning)["exp_1"])


@pytest.mark.unit
def test_the_objective_is_a_reported_metric_with_a_known_direction(tmp_path):
    assert (
        "driving_score" in tuning_objectives() and "return" not in tuning_objectives()
    )
    assert higher_is_better("driving_score") and not higher_is_better("collision")
    for objective in ("return", "score", "objective_value"):
        spec = study(tmp_path, with_tuning(objective=objective))["exp_1"]
        with pytest.raises(ValueError, match="is not a metric the evaluation reports"):
            check(spec)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("algorithm", "space", "message"),
    [
        (
            "ppo",
            {"no_such": {"type": "float", "low": 0.1, "high": 0.2}},
            "ppo has no parameter 'no_such'",
        ),
        (
            "ppo",
            {"reward": {"type": "categorical", "choices": ["clip", "bogus"]}},
            "ppo rejects 'bogus'",
        ),
        (
            "dqn",
            {"learning_rate": {"type": "float", "low": 0.0, "high": 0.1}},
            "dqn rejects 0.0",
        ),
        (
            "dqn",
            {"eps_end": {"type": "float", "low": 0.01, "high": 1.5}},
            "dqn rejects 1.5",
        ),
    ],
)
def test_every_searched_value_must_be_accepted_by_the_learner(
    tmp_path, algorithm, space, message
):
    spec = study(tmp_path, with_tuning(space=space), algorithm=algorithm)["exp_1"]
    with pytest.raises(ValueError, match=message):
        check(spec)


@pytest.mark.unit
def test_the_budget_must_be_exact_for_every_discrete_choice(tmp_path):
    # 999,936 = 279 x 14 x 256 = 558 x 14 x 128: exact for both rollout lengths.
    exact = with_tuning(
        space={"num_steps": {"type": "categorical", "choices": [128, 256]}}
    )
    check(study(tmp_path, exact)["exp_1"])
    # With 100-step rollouts PPO would stop at 999,600 instead.
    inexact = with_tuning(
        space={"num_steps": {"type": "categorical", "choices": [256, 100]}}
    )
    with pytest.raises(
        ValueError, match=r"not a multiple of 1,400 .* \{'num_steps': 100\}"
    ):
        check(study(tmp_path, inexact)["exp_1"])
    # An integer range is checked value by value.
    ranged = with_tuning(space={"num_steps": {"type": "int", "low": 255, "high": 256}})
    with pytest.raises(ValueError, match=r"\{'num_steps': 255\}"):
        check(study(tmp_path, ranged)["exp_1"])


@pytest.mark.unit
def test_off_policy_budgets_are_checked_with_their_own_unit(tmp_path):
    # Off-policy learners advance by one vector step (14 env steps).
    tuning = with_tuning(
        budget=999_936,
        space={"target_entropy_ratio": {"type": "float", "low": 0.3, "high": 0.98}},
    )
    check(study(tmp_path, tuning, algorithm="sac_discrete")["exp_1"])
    odd = with_tuning(budget=1_000_000, eval_every=100_000, space=tuning["space"])
    with pytest.raises(ValueError, match="not a multiple of 14"):
        check(study(tmp_path, odd, algorithm="sac_discrete")["exp_1"])
