"""Tuning and evaluation never share seeds or scenes (library splits)."""

import copy
from pathlib import Path

import pytest
from pydantic import ValidationError

from carlabev_lab.config.loader import load_studies
from carlabev_lab.config.spec import RunSpec

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "configs" / "studies"


def library_spec(namespace: str, train_split: str, eval_split: str) -> dict:
    document = load_studies(STUDIES)["off_policy_baselines"]["dqn"].model_dump()
    document = copy.deepcopy(document)
    document["seed_namespace"] = namespace
    document["train"]["params"]["split"] = train_split
    document["eval"]["protocols"][0]["params"]["split"] = eval_split
    return document


@pytest.mark.unit
@pytest.mark.parametrize(
    ("namespace", "eval_split"),
    [("train", "eval"), ("train", "train"), ("tuning", "tuning"), ("tuning", "train")],
)
def test_allowed_combinations_load(namespace, eval_split):
    RunSpec.model_validate(library_spec(namespace, "train", eval_split))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("namespace", "eval_split"), [("train", "tuning"), ("tuning", "eval")]
)
def test_a_namespace_never_evaluates_on_the_other_purposes_split(namespace, eval_split):
    with pytest.raises(
        ValidationError, match=f"must not evaluate on the library's {eval_split}"
    ):
        RunSpec.model_validate(library_spec(namespace, "train", eval_split))


@pytest.mark.unit
@pytest.mark.parametrize("namespace", ["train", "tuning"])
@pytest.mark.parametrize("train_split", ["tuning", "eval"])
def test_training_always_draws_from_the_train_split(namespace, train_split):
    eval_split = "eval" if namespace == "train" else "tuning"
    with pytest.raises(
        ValidationError, match="training draws from the library's train split"
    ):
        RunSpec.model_validate(library_spec(namespace, train_split, eval_split))


@pytest.mark.unit
def test_every_study_keeps_tuning_and_evaluation_apart():
    """Loading validates every experiment; the library-backed ones are checked
    for what they actually declare."""
    library = {
        (study, name): (
            spec.seed_namespace,
            [r.params["split"] for r in spec.eval.protocols],
        )
        for study, experiments in load_studies(STUDIES).items()
        for name, spec in experiments.items()
        if spec.train.name == "library"
    }
    assert library
    for (study, _), (namespace, splits) in library.items():
        assert (
            ("tuning" not in splits) if namespace == "train" else ("eval" not in splits)
        ), study
    assert {library[k][0] for k in library if k[0] == "off_policy_baselines"} == {
        "train"
    }
    assert {library[k][0] for k in library if k[0] == "action_trainer_ablation"} == {
        "tuning"
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("study", "experiment", "namespace"),
    [
        ("off_policy_baselines", "dqn", "tuning"),
        ("action_trainer_ablation", None, "train"),
    ],
)
def test_drl_train_refuses_a_switched_namespace_before_creating_anything(
    tmp_path, monkeypatch, study, experiment, namespace
):
    from carlabev_lab.cli import train

    monkeypatch.chdir(tmp_path)
    experiment = experiment or next(iter(load_studies(STUDIES)[study]))
    seed = "0" if namespace == "train" else "10000"
    with pytest.raises(ValidationError, match="must not evaluate on the library's"):
        train.main(
            [study, experiment, "--studies", str(STUDIES), "--device", "cpu"]
            + [
                "--name",
                "switched",
                "--seed",
                seed,
                f"--set=seed_namespace={namespace}",
            ]
        )
    assert not (tmp_path / "runs").exists()
