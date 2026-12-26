"""CARLA Leaderboard style: route completion times a penalty per infraction.

Infraction names are the simulator's ``InfractionType`` values. Leaving the
route and an off-road termination carry no coefficient: they end the episode,
which already caps route completion. A time limit is an outcome, not an
infraction.
"""

PENALTIES_V1 = {
    "collision_pedestrian": 0.50,
    "collision_vehicle": 0.60,
    "collision_layout": 0.65,
    "red_light": 0.70,
}
NOT_PENALISED = {"route_deviation", "offroad_termination"}


def driving_score(
    route_completion: float, infractions: dict[str, int], penalties=PENALTIES_V1
) -> float:
    unmapped = set(infractions) - set(penalties) - NOT_PENALISED
    if unmapped:
        raise ValueError(f"Unmapped infractions: {sorted(unmapped)}")
    score = route_completion
    for name, count in infractions.items():
        score *= penalties.get(name, 1.0) ** count
    return score
