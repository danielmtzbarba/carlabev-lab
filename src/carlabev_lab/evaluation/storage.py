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
    """Atomic write as Parquet, or CSV for any other suffix.

    Infraction counts missing from a record are 0; any other missing value
    (e.g. no hazard on a navigation episode) stays empty in both formats.
    """
    frame = episodes_frame(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(partial, index=False, engine="pyarrow")
    else:
        frame.to_csv(partial, index=False)
    os.replace(partial, path)
    return len(frame)


def read_episodes(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path, engine="pyarrow")
    return pd.read_csv(path)
