import ast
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
