"""Comfort: nuPlan thresholds applied to the simulator's per-episode comfort extrema.

The simulator reports extrema only (``metrics.comfort``, schema v1); the thresholds
live here (ADR 0014). An episode is comfortable when every check passes.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ComfortCheck:
    name: str
    extremum: str  # key in the simulator's metrics.comfort
    low: float = -math.inf
    high: float = math.inf

    def passes(self, value: float) -> bool:
        return self.low <= value <= self.high


@dataclass(frozen=True)
class ComfortTable:
    version: str
    checks: tuple[ComfortCheck, ...]

    @property
    def extrema(self) -> tuple[str, ...]:
        return tuple(check.extremum for check in self.checks)

    def evaluate(self, comfort: Mapping[str, float]) -> dict[str, bool]:
        missing = [name for name in self.extrema if name not in comfort]
        if missing:
            raise ValueError(f"Comfort extrema missing for {self.version}: {missing}")
        return {c.name: c.passes(float(comfort[c.extremum])) for c in self.checks}


NUPLAN_COMFORT_V1 = ComfortTable(
    version="nuplan_comfort_v1",
    checks=(
        ComfortCheck("lon_accel_min", "lon_accel_min", low=-4.05),
        ComfortCheck("lon_accel_max", "lon_accel_max", high=2.40),
        ComfortCheck("lat_accel", "abs_lat_accel_max", high=4.89),
        ComfortCheck("yaw_rate", "abs_yaw_rate_max", high=0.95),
        ComfortCheck("yaw_accel", "abs_yaw_accel_max", high=1.93),
        ComfortCheck("lon_jerk", "abs_lon_jerk_max", high=4.13),
        ComfortCheck("jerk_magnitude", "abs_jerk_mag_max", high=8.37),
    ),
)
