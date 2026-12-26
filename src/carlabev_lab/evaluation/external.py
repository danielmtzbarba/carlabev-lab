"""Episode records produced outside the lab's evaluator, e.g. by a CARLA harness.

One JSON object per line (external record v1):

- identity: ``run_id``, ``episode``, ``seed``, ``checkpoint_step``, ``policy_id``,
  ``policy_mode``, ``suite``, ``scenario``, ``split``, ``terminated``,
  ``truncated``, optional ``variant`` (requested) and ``scene_key``;
- ``source``: where the episode ran (e.g. ``"carla"``);
- ``episode_info``: one episode's ``episode_info`` as the simulator defines it,
  with ``metrics`` in the simulator's episode metrics schema, ``return``,
  ``length`` and, when available, ``scene_descriptor`` and ``hazard``;
- ``extra``: optional flat scalars kept as ``extra/<key>`` columns.

Records go through the same builder as the lab's own evaluation, so the same
episode gives the same record and the same metrics.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from carlabev_lab.core.records import EpisodeRecord
from carlabev_lab.envs.contracts import validate_episode_metrics, validate_hazard
from carlabev_lab.evaluation.evaluator import episode_record

Scalar = str | int | float | bool | None


class ExternalEpisode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_version: Literal[1] = 1
    source: str
    run_id: str
    episode: int
    seed: int
    checkpoint_step: int
    policy_id: str
    policy_mode: str
    suite: str
    scenario: str
    split: str
    terminated: bool
    truncated: bool
    variant: str = ""
    scene_key: str | None = None
    episode_info: dict
    extra: dict[str, Scalar] = Field(default_factory=dict)


def external_record(line: dict) -> EpisodeRecord:
    entry = ExternalEpisode.model_validate(line)
    info = entry.episode_info
    validate_episode_metrics(info.get("metrics") or {})
    if info.get("hazard"):
        validate_hazard(info["hazard"])
    identity = entry.model_dump(
        exclude={"record_version", "episode_info", "scene_key", "variant"}
    )
    if entry.scene_key is not None:
        identity["scene_key"] = entry.scene_key
    return episode_record(info, variant=entry.variant, **identity)


def read_external_records(path: Path) -> list[EpisodeRecord]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(external_record(json.loads(line)))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    return records
