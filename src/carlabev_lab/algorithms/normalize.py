import numpy as np


class RunningStats:
    def __init__(self):
        self.count, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64).ravel()
        total = self.count + values.size
        delta = values.mean() - self.mean
        self.mean += delta * values.size / total
        self.m2 += (
            values.var() * values.size + delta**2 * self.count * values.size / total
        )
        self.count = total

    @property
    def std(self) -> float:
        return float(np.sqrt(self.m2 / self.count)) if self.count > 1 else 1.0

    def state_dict(self) -> dict:
        return dict(self.__dict__)

    def load_state_dict(self, state: dict) -> None:
        self.__dict__.update(state)
