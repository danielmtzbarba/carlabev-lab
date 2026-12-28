"""The info dicts of gymnasium vector environments.

Each ``key`` comes with a boolean mask ``_key`` of the slots that reported it;
nested dicts follow the same rule.
"""

import numpy as np


def replace_slots(current: dict, update: dict, mask: np.ndarray) -> dict:
    """A new info with the masked slots taken from ``update``, the others from
    ``current``.

    After a partial reset this is the info of the observations now held. A key
    the update does not report is cleared for the masked slots. Neither input
    is modified.
    """
    mask = np.asarray(mask, dtype=bool)
    merged: dict = {}
    for key in {**current, **update}:
        if key.startswith("_"):
            continue
        sources = []
        for info, slots in ((current, ~mask), (update, mask)):
            if key in info:
                used = slots & np.asarray(info.get(f"_{key}", True), dtype=bool)
                if used.any():
                    sources.append((info[key], used))
        if not sources:
            continue
        if all(isinstance(value, dict) for value, _ in sources):
            merged[key] = replace_slots(current.get(key, {}), update.get(key, {}), mask)
        else:
            merged[key] = _combine(sources, len(mask))
        merged[f"_{key}"] = np.logical_or.reduce([used for _, used in sources])
    return merged


def _combine(sources: list[tuple], size: int) -> np.ndarray:
    arrays = [(np.asarray(value), used) for value, used in sources]
    shapes = {array.shape[1:] for array, _ in arrays}
    dtypes = {array.dtype for array, _ in arrays}
    if len(shapes) == 1 and len(dtypes) == 1 and object not in dtypes:
        out = np.zeros((size, *shapes.pop()), dtypes.pop())
        for array, used in arrays:
            out[used] = array[used]
        return out
    out = np.full(size, None, dtype=object)
    for array, used in arrays:
        for slot in np.flatnonzero(used):
            out[slot] = array[slot]
    return out
