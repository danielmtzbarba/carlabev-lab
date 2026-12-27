import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src" / "carlabev_lab"
PACKAGES = (
    "core",
    "config",
    "envs",
    "algorithms",
    "training",
    "evaluation",
    "tracking",
    "data",
    "models",
    "policies",
    "metrics",
    "tuning",
)
ALLOWED = {
    "core": {"core"},
    "config": {"core", "config"},
    "envs": {"core", "config", "envs"},
    "algorithms": {"core", "config", "algorithms", "models", "policies"},
    "training": {"core", "config", "training"},
    "evaluation": {"core", "config", "envs", "evaluation", "tracking"},
    "tracking": {"core", "config", "tracking"},
    "data": {"core", "config", "data"},
    "models": {"core", "models"},
    "policies": {"core", "models", "policies"},
    "metrics": {"core", "metrics"},
    "tuning": {"core", "config", "tuning"},
}


def imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


@pytest.mark.unit
@pytest.mark.parametrize("package", PACKAGES)
def test_layer_dependencies(package):
    for path in (ROOT / package).rglob("*.py"):
        for module in imports(path):
            parts = module.split(".")
            assert parts[0] != "src", f"{path.name} imports the legacy tree: {module}"
            if parts[0] == "carlabev_lab":
                assert parts[1] in ALLOWED[package], f"{path.name} imports {module}"
            if parts[0] == "CarlaBEV":
                assert package == "envs", f"{path.name} imports the simulator"


RETIRED_SCORE = re.compile(
    r"\b(?!legacy_)\w*(normalized_score|compute_eval_score|objective_metric)\w*"
)


@pytest.mark.unit
def test_the_old_composite_score_is_gone():
    """The retired hand-weighted composite score and its Optuna objective are
    not used again (only a `legacy_` name may refer to them)."""
    repo = ROOT.parents[1]
    suffixes = {".py", ".yaml", ".yml", ".sh", ".toml"}
    found = []
    for folder in ("src", "configs", "tools", "infra"):
        for path in sorted((repo / folder).rglob("*")):
            if path.suffix not in suffixes or not path.is_file():
                continue
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if RETIRED_SCORE.search(line):
                    found.append(f"{path.relative_to(repo)}:{number}: {line.strip()}")
    assert not found, "\n".join(found)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("line", "retired"),
    [
        ("score = compute_eval_score(stats)", True),
        ('row["normalized_score"] = 1.0', True),
        ("final_normalized_score = x", True),
        ("objective_metric: eval/score", True),
        ("legacy_normalized_score = old", False),
        ("scoring one here is an error", False),
    ],
)
def test_retired_score_pattern(line, retired):
    assert bool(RETIRED_SCORE.search(line)) is retired
