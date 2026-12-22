import re
from pathlib import Path

import pytest

from carlabev_lab.cli.app import resolve
from carlabev_lab.config.loader import load_studies
from carlabev_lab.core.registry import Registry

ROOT = Path(__file__).resolve().parents[2]
STUDIES = ROOT / "configs" / "studies"


@pytest.mark.unit
def test_experiments_override_the_base():
    specs = load_studies(STUDIES)["navigation_difficulty"]
    assert specs["exp_1"].env.traffic_enabled is False
    assert specs["exp_2"].env.traffic_enabled
    assert specs["exp_2"].train.params == {"difficulty": "easy"}
    assert specs["exp_2"].env.action_profile_id == "discrete30_v1"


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


@pytest.mark.unit
def test_agents_doc_references_existing_paths():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    paths = [
        token
        for token in re.findall(r"`([^`]+)`", text)
        if ("/" in token or token.endswith((".md", ".toml", ".py")))
        and " " not in token
        and "*" not in token
    ]
    assert paths
    for rel in paths:
        target = ROOT / rel
        if not target.exists():
            target = ROOT / "src" / "carlabev_lab" / rel
        assert target.exists(), f"Missing path referenced in AGENTS.md: {rel}"
