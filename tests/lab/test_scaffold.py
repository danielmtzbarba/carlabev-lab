from pathlib import Path

import pytest

from carlabev_lab.cli.app import resolve
from carlabev_lab.config.loader import load_studies
from carlabev_lab.core.registry import Registry

STUDIES = Path(__file__).resolve().parents[2] / "configs" / "studies"


@pytest.mark.unit
def test_experiments_override_the_base():
    specs = load_studies(STUDIES)["navigation_difficulty"]
    assert specs["exp_1"].env.traffic_enabled is False
    assert specs["exp_2"].env.traffic_enabled
    assert specs["exp_2"].train.params == {"difficulty": "easy"}
    assert specs["exp_2"].env.action_profile_id == "discrete9_v1"


@pytest.mark.unit
def test_registry_rejects_duplicates_and_unknown_names():
    registry: Registry[int] = Registry("thing")
    registry.register("a")(1)
    with pytest.raises(ValueError):
        registry.register("a")(2)
    with pytest.raises(KeyError):
        registry.get("b")


@pytest.mark.unit
def test_cli_resolves_one_and_two_word_commands():
    assert resolve(["train", "--seed", "1"]) == ("train", ["--seed", "1"])
    assert resolve(["scene", "build"]) == ("scene build", [])
