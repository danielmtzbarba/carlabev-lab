import csv
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from carlabev_lab.core.records import EpisodeRecord

NESTED = {"infractions": "infraction/", "comfort": "comfort/"}


def flatten(record: EpisodeRecord) -> dict:
    row = asdict(record)
    for field, prefix in NESTED.items():
        row |= {prefix + key: value for key, value in row.pop(field).items()}
    return row


def write_episodes(path: Path, records: Iterable[EpisodeRecord]) -> int:
    rows = sorted(map(flatten, records), key=lambda r: (r["suite"], r["episode"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, restval=0)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
