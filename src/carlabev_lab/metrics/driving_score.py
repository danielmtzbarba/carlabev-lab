"""Driving Score, CARLA Leaderboard style: route completion times infraction penalties.

Definition (ADR 0014; coefficients for route deviation and sustained off-road
added 2026-12-26 as ``penalties_v2``):

- Route completion ``RC = max(0, (route_progress_m - distance_offroad_m) / route_length_m)``,
  from the simulator's ``metrics.progress``. Distance driven off the road does not
  count as progress, so only an episode that completes its route without leaving
  the road has ``RC = 1``. A zero-length route cannot be measured: the evaluator
  marks such episodes invalid and reports leave them out, and scoring one here
  is an error.
- Penalty: the product over infractions of ``coefficient ** count``.
- ``DS = RC * penalty``.

Infraction names are the simulator's ``InfractionType`` values. A time limit is
an outcome, not an infraction. A name the table does not list is an error, never
a silent 1.0.

Tables:

- ``penalties_v1`` (ADR 0014): pedestrian 0.50, vehicle 0.60, layout 0.65, red
  light 0.70; ``route_deviation`` and ``offroad_termination`` without a
  coefficient, on the assumption that they end the episode like in CARLA
  Leaderboard 2.0. The simulator does not end the episode on route deviation,
  nor on sustained off-road under the CaRL reward, so this assumption fails.
- ``penalties_v2`` (default): v1 plus ``route_deviation`` 0.70 and
  ``offroad_termination`` 0.70 (the Leaderboard's value for non-collision rule
  breaks), applied per event. Off-road distance is still deducted from RC.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from carlabev_lab.core.records import EpisodeRecord


@dataclass(frozen=True)
class InfractionTable:
    """Versioned mapping from simulator infraction types to penalty coefficients."""

    version: str
    penalties: Mapping[str, float]
    not_penalised: frozenset[str]

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self.penalties) | self.not_penalised

    def penalty(self, infractions: Mapping[str, int]) -> float:
        unmapped = set(infractions) - self.names
        if unmapped:
            raise ValueError(
                f"Unmapped infractions for {self.version}: {sorted(unmapped)}"
            )
        factor = 1.0
        for name, count in infractions.items():
            factor *= self.penalties.get(name, 1.0) ** count
        return factor


PENALTIES_V1 = InfractionTable(
    version="penalties_v1",
    penalties={
        "collision_pedestrian": 0.50,
        "collision_vehicle": 0.60,
        "collision_layout": 0.65,
        "red_light": 0.70,
    },
    not_penalised=frozenset({"route_deviation", "offroad_termination"}),
)

PENALTIES_V2 = InfractionTable(
    version="penalties_v2",
    penalties={
        **PENALTIES_V1.penalties,
        "route_deviation": 0.70,
        "offroad_termination": 0.70,
    },
    not_penalised=frozenset(),
)

DEFAULT_PENALTIES = PENALTIES_V2


@dataclass(frozen=True)
class DrivingScore:
    route_completion: float
    penalty: float
    score: float


def route_completion(
    *, route_length_m: float, route_progress_m: float, distance_offroad_m: float
) -> float:
    """Route completion with distance driven off the road deducted."""
    if route_length_m <= 0.0:
        raise ValueError(
            "Zero-length route: the episode is invalid and must be left out"
        )
    return max(0.0, (route_progress_m - distance_offroad_m) / route_length_m)


def driving_score(
    *,
    route_length_m: float,
    route_progress_m: float,
    distance_offroad_m: float,
    infractions: Mapping[str, int],
    table: InfractionTable = DEFAULT_PENALTIES,
) -> DrivingScore:
    completion = route_completion(
        route_length_m=route_length_m,
        route_progress_m=route_progress_m,
        distance_offroad_m=distance_offroad_m,
    )
    penalty = table.penalty(infractions)
    return DrivingScore(completion, penalty, completion * penalty)


def score_record(
    record: EpisodeRecord, table: InfractionTable = DEFAULT_PENALTIES
) -> DrivingScore:
    return driving_score(
        route_length_m=record.route_length_m,
        route_progress_m=record.route_progress_m,
        distance_offroad_m=record.distance_offroad_m,
        infractions=record.infractions,
        table=table,
    )
