import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol


class MetricSink(Protocol):
    def log(self, metrics: Mapping[str, float], step: int) -> None: ...

    def close(self) -> None: ...


class CsvTable:
    """Append rows with a `step` column; `truncate` drops rows from an abandoned run."""

    def __init__(self, path: Path):
        self.path = path

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def _write(self, rows: list[dict]) -> None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with self.path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            writer.writerows(rows)

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header = None
        if self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as handle:
                header = next(csv.reader(handle), None)
        if header is None or any(set(row) - set(header) for row in rows):
            self._write(self.rows() + rows)
            return
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, header).writerows(rows)

    def truncate(self, step: int) -> None:
        if self.path.exists():
            self._write([row for row in self.rows() if int(row["step"]) <= step])


class JsonLines:
    def __init__(self, path: Path):
        self.path = path

    def log(self, metrics, step):
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, **metrics}) + "\n")

    def close(self):
        pass


class TensorBoard:
    def __init__(self, directory: Path):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(directory)

    def log(self, metrics, step):
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, step)

    def close(self):
        self.writer.close()
