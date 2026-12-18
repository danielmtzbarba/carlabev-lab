"""A study file is a `base` mapping plus per-experiment overrides."""

from pathlib import Path
from typing import Any

import yaml

from carlabev_lab.config.spec import RunSpec


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_study(path: Path) -> dict[str, RunSpec]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        name: RunSpec.model_validate(
            _merge(document["base"], override or {})
            | {"study_id": document["study_id"], "experiment": name}
        )
        for name, override in document["experiments"].items()
    }


def load_studies(directory: Path) -> dict[str, dict[str, RunSpec]]:
    studies: dict[str, dict[str, RunSpec]] = {}
    for path in sorted(directory.glob("*.yaml")):
        specs = load_study(path)
        study_id = next(iter(specs.values())).study_id
        if study_id in studies:
            raise ValueError(f"Duplicate study id {study_id!r} in {path}")
        studies[study_id] = specs
    return studies
