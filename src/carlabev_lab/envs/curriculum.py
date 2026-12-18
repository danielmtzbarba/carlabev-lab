"""Return-driven schedule for traffic density and route length."""

import numpy as np

START_RETURN, TARGET_RETURN = 15, 50
MIN_ROUTE, MAX_ROUTE = 30, 1000
START_WIDTH, TARGET_WIDTH = 100, 400


class Curriculum:
    def __init__(self, mode: str, max_vehicles: int):
        self.mode = mode
        self.max_vehicles = max_vehicles
        self.vehicles = 0
        self.route_min = MIN_ROUTE
        self.width = START_WIDTH

    def step(self, mean_return: float) -> tuple[int, tuple[int, int]]:
        progress = np.clip(
            (mean_return - START_RETURN) / (TARGET_RETURN - START_RETURN), 0.0, 1.0
        )
        return self._vehicle_count(progress), self._route_range(progress)

    def _vehicle_count(self, progress) -> int:
        if self.mode not in ("vehicles", "both"):
            return self.max_vehicles
        target = int(progress * self.max_vehicles)
        # Ramp up slowly and back off quickly.
        change = 1 if target > self.vehicles else -3 if target < self.vehicles else 0
        self.vehicles = int(np.clip(self.vehicles + change, 0, self.max_vehicles))
        return self.vehicles

    def _route_range(self, progress) -> tuple[int, int]:
        if self.mode not in ("route", "both"):
            return MIN_ROUTE, MAX_ROUTE
        target_min = int(MIN_ROUTE + progress * (MAX_ROUTE - MIN_ROUTE))
        target_width = int(START_WIDTH + progress * (TARGET_WIDTH - START_WIDTH))
        self.route_min += 10 * int(np.sign(target_min - self.route_min))
        self.width += 10 * int(np.sign(target_width - self.width))
        self.route_min = int(np.clip(self.route_min, MIN_ROUTE, MAX_ROUTE))
        self.width = min(self.width, MAX_ROUTE - self.route_min)
        return self.route_min, self.route_min + self.width

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("vehicles", "route_min", "width")}

    def load_state_dict(self, state: dict) -> None:
        self.__dict__.update(state)
