"""Validation against the simulator's published ``info`` contracts."""

from CarlaBEV.contracts.info import EpisodeMetricsInfo, HazardInfo


def validate_episode_metrics(metrics: dict) -> None:
    """Raise if ``metrics`` does not match the simulator's episode metrics schema."""
    EpisodeMetricsInfo.model_validate(metrics)


def validate_hazard(hazard: dict) -> None:
    HazardInfo.model_validate(hazard)
