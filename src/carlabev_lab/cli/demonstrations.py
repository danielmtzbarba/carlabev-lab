"""The demonstrations a learner trains on."""

import json
from pathlib import Path

from carlabev_lab.config.scenes import load_manifest
from carlabev_lab.config.spec import RunSpec
from carlabev_lab.data.demonstrations import (
    Demonstrations,
    RecordedDataset,
    nested_subset,
    read_dataset,
)
from carlabev_lab.data.recorder import MANIFEST
from carlabev_lab.data.scenes import file_sha256
from carlabev_lab.envs.actions import final_action_space
from carlabev_lab.envs.factory import env_config
from carlabev_lab.envs.fingerprint import simulator_fingerprint
from carlabev_lab.evaluation.storage import read_episodes
from carlabev_lab.metrics.demonstrations import select_episodes

TRAIN_ON = "successful"
"""Behaviour cloning learns from the expert's successful episodes only: a few
failures (e.g. a deadlock) would supply most of the braking labels."""

IRRELEVANT_SETTINGS = frozenset(
    {
        # who drove while recording
        "autopilot",
        "autopilot_info",
        # where scenes come from: checked by scene, not by path
        "scene_library_enabled",
        "scene_library_path",
        "scene_library_read_only",
        "scene_library_require_hit",
        "scene_library_generator_version",
        "scenes_path",
        # reward, episode length and bookkeeping
        "reward_mode",
        "reward_profile_id",
        "reward_type",
        "max_actions",
        "max_episode_duration_s",
        "metrics_route_deviation_m",
        "metrics_trace",
        "metrics_ttc_thresholds_s",
        "route_direction_metrics_enabled",
        "npc_map_contact_metrics_enabled",
        # display
        "display_fps",
        "render_mode",
        "window_size",
        "env_id",
        "seed",
    }
)
"""Simulator settings that change neither what a policy sees nor what its
actions do. Every other one, known today or added later, must be equal."""


def differing_settings(recorded: dict, spec: RunSpec) -> list[str]:
    """What the dataset and the experiment disagree on, among what decides
    observations, actions and the traffic in them."""
    env = env_config(spec.env).model_dump(mode="json")
    ours = json.loads(json.dumps(env))
    theirs = recorded["env"]
    missing = object()
    changed = [
        f"env.{name}"
        for name in sorted((ours.keys() | theirs.keys()) - IRRELEVANT_SETTINGS)
        if ours.get(name, missing) != theirs.get(name, missing)
    ]
    wrappers = [ref.model_dump(mode="json") for ref in spec.env.wrappers]
    if json.loads(json.dumps(wrappers)) != recorded["wrappers"]:
        changed.append("env.wrappers")
    kind, size = final_action_space(spec.env)
    if {"kind": kind, "size": size} != recorded["action_space"]:
        changed.append("action_space")
    return changed


def check_for_experiment(recorded: RecordedDataset, spec: RunSpec) -> None:
    """Raise unless the dataset suits the experiment: the same observations and
    actions as the agents it is compared with, and no scene it is evaluated on."""
    if changed := differing_settings(recorded.settings, spec):
        raise ValueError(
            f"{recorded.root} does not match {spec.study_id}/{spec.experiment} "
            f"(differs in: {', '.join(changed)}): record a dataset from this "
            "experiment, with this simulator"
        )
    held_out: set[str] = set()
    for ref in spec.eval.protocols:
        if ref.name != "library":
            continue
        path = Path(ref.params["manifest"])
        if not path.is_file():
            raise ValueError(f"No scene-library manifest at {path}")
        for split, entries in load_manifest(path).splits.items():
            if split != "train":
                held_out.update(entry.scene_key for entry in entries)
    if shared := held_out & set(recorded.episodes["scene_key"]):
        raise ValueError(
            f"{recorded.root} holds {len(shared)} scene(s) of the tuning or eval "
            f"split that {spec.study_id}/{spec.experiment} is evaluated on"
        )


def describe(root: Path, data: Demonstrations, requested: int | None) -> dict:
    """What a run records of the demonstrations it learned from."""
    settings = data.settings
    return {
        "path": str(root.resolve()),
        "manifest_sha256": file_sha256(root / MANIFEST),
        "fingerprint": data.fingerprint,
        "selection": TRAIN_ON,
        "requested_episodes": requested,
        "episodes": len(data.positions),
        "decisions": len(data),
        "preliminary": settings["preliminary"],
        "library_sha256": settings["library"]["sha256"],
        "simulator": settings["simulator"],
    }


def recorded_by_another_simulator(data: Demonstrations) -> bool:
    """Whether the installed simulator's source differs from the recording's."""
    return data.settings["simulator"]["source_sha256"] != simulator_fingerprint()


def load_training_demonstrations(
    root: Path, *, episodes: int | None = None, spec: RunSpec | None = None
) -> Demonstrations:
    """The successful episodes of a finished dataset, or ``episodes`` of them
    spread over its profiles (smaller counts are nested in larger ones).

    With ``spec``, the dataset must suit that experiment (`check_for_experiment`);
    that is checked before any frame is loaded.
    """
    recorded = read_dataset(root, read_episodes)
    if spec is not None:
        check_for_experiment(recorded, spec)
    positions = select_episodes(recorded.episodes, TRAIN_ON)
    if episodes is not None:
        positions = nested_subset(recorded.episodes, positions, episodes)
    return Demonstrations(recorded, positions)
