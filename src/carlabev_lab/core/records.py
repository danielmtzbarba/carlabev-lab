from dataclasses import dataclass, field


@dataclass(frozen=True)
class EpisodeRecord:
    """One evaluated episode: the only input to metrics and reports."""

    run_id: str
    episode: int
    seed: int
    checkpoint_step: int
    policy_id: str
    policy_mode: str
    suite: str
    scenario: str
    variant: str
    split: str
    scene_key: str
    termination: str
    terminated: bool
    truncated: bool
    episode_return: float
    length: int
    route_length_m: float
    route_completion: float
    infractions: dict[str, int] = field(default_factory=dict)
    comfort: dict[str, float] = field(default_factory=dict)
