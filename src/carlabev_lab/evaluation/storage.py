import csv
import os
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from carlabev_lab.core.records import EpisodeRecord

NESTED = {
    "infractions": "infraction/",
    "comfort": "comfort/",
    "ttc": "ttc/",
    "hazard": "hazard/",
    "seeds": "seeds/",
    "extra": "extra/",
}


def flatten(record: EpisodeRecord) -> dict:
    row = asdict(record)
    for field, prefix in NESTED.items():
        row |= {prefix + key: value for key, value in row.pop(field).items()}
    return row


def episodes_frame(records: Iterable[EpisodeRecord]) -> pd.DataFrame:
    rows = sorted(map(flatten, records), key=lambda r: (r["suite"], r["episode"]))
    columns = list(dict.fromkeys(key for row in rows for key in row))
    frame = pd.DataFrame(rows, columns=columns)
    for col in frame.columns:
        if col.startswith("infraction/"):
            frame[col] = frame[col].fillna(0).astype("int64")
    return frame


def write_episodes(path: Path, records: Iterable[EpisodeRecord]) -> int:
    rows = sorted(map(flatten, records), key=lambda r: (r["suite"], r["episode"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    if path.suffix == ".parquet":
        columns = list(dict.fromkeys(key for row in rows for key in row))
        frame = pd.DataFrame(rows, columns=columns)
        for col in frame.columns:
            if col.startswith("infraction/"):
                frame[col] = frame[col].fillna(0).astype("int64")
        frame.to_parquet(partial, index=False, engine="pyarrow")
        os.replace(partial, path)
        return len(rows)

    columns = list(dict.fromkeys(key for row in rows for key in row))
    with partial.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, restval=0)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, path)
    return len(rows)


def read_episodes(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path, engine="pyarrow")
    return pd.read_csv(path)
