"""The demonstrations a learner trains on."""

from pathlib import Path

from carlabev_lab.data.demonstrations import Demonstrations, nested_subset, read_dataset
from carlabev_lab.evaluation.storage import read_episodes
from carlabev_lab.metrics.demonstrations import select_episodes

TRAIN_ON = "successful"
"""Behaviour cloning learns from the expert's successful episodes only: a few
failures (e.g. a deadlock) would supply most of the braking labels."""


def load_training_demonstrations(
    root: Path, *, episodes: int | None = None
) -> Demonstrations:
    """The successful episodes of a finished dataset, or ``episodes`` of them
    spread over its profiles (smaller counts are nested in larger ones)."""
    recorded = read_dataset(root, read_episodes)
    positions = select_episodes(recorded.episodes, TRAIN_ON)
    if episodes is not None:
        positions = nested_subset(recorded.episodes, positions, episodes)
    return Demonstrations(recorded, positions)
