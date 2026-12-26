from dataclasses import dataclass, field


@dataclass(frozen=True)
class EpisodeRecord:
    """One evaluated episode: the only input to metrics and reports.

    Outcome, progress, infraction, TTC and comfort values are copied from the
    simulator's ``episode_info["metrics"]`` (schema v1), never recomputed.
    """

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
    route_progress_m: float = 0.0
    distance_driven_m: float = 0.0
    distance_offroad_m: float = 0.0
    duration_s: float = 0.0
    metrics_schema_version: int = 1
    # Counts per simulator infraction type, e.g. {"collision_vehicle": 1}.
    infractions: dict[str, int] = field(default_factory=dict)
    comfort: dict[str, float] = field(default_factory=dict)
    ttc: dict[str, float | None] = field(default_factory=dict)
    # Present only for scenario episodes with a hazard actor.
    hazard: dict[str, str | bool | float | None] = field(default_factory=dict)
    # Component seeds from the scene descriptor (scene, route, traffic, variation).
    seeds: dict[str, int | None] = field(default_factory=dict)
    # Empty for a valid episode. Invalid episodes are exported but left out of
    # every metric, and counted in reports.
    invalid_reason: str = ""
    # Reported by the simulator's scene descriptor: the scenario family
    # ("jaywalk", "lead_brake", "red_light_runner", "rdm") and, for navigation,
    # the scene or difficulty profile.
    family: str = ""
    profile: str = ""
    # "carlabev" for the lab's own evaluator; external records name their source.
    source: str = "carlabev"
    # Flat scalar columns from an external source (e.g. CARLA cross-checks).
    extra: dict[str, str | int | float | bool | None] = field(default_factory=dict)
