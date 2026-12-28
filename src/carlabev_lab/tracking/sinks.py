import csv
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol


class MetricSink(Protocol):
    def log(self, metrics: Mapping[str, float], step: int) -> None: ...

    def close(self) -> None: ...


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def _rows_up_to(path: Path, step: int) -> list[dict]:
    """The rows up to ``step``. A killed process can leave its last line half
    written: that one is dropped; any other unreadable line is an error."""
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if line.endswith("\n"):
                raise
            break
        if int(row["step"]) <= step:
            kept.append(row)
    return kept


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


class JsonLinesTable:
    """Append-only JSONL episode log with atomic truncation on resume."""

    def __init__(self, path: Path):
        self.path = path

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def append(self, rows: list[dict]) -> None:
        if not rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def truncate(self, step: int) -> None:
        if not self.path.exists():
            return
        kept = _rows_up_to(self.path, step)
        payload = "".join(json.dumps(row) + "\n" for row in kept)
        _atomic_write_text(self.path, payload)


class JsonLines:
    def __init__(self, path: Path):
        self.path = path

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def log(self, metrics, step):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, **metrics}) + "\n")

    def truncate(self, step: int) -> None:
        if not self.path.exists():
            return
        kept = _rows_up_to(self.path, step)
        payload = "".join(json.dumps(row) + "\n" for row in kept)
        _atomic_write_text(self.path, payload)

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
