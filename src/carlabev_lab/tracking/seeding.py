import os
import random

import numpy as np
import torch

# Disjoint ranges, so a tuning run can never repeat a training or evaluation schedule.
SEED_NAMESPACES = {
    "train": range(0, 10_000),
    "tuning": range(10_000, 20_000),
    "evaluation": range(20_000, 30_000),
}


def validate_seed(seed: int, namespace: str) -> int:
    allowed = SEED_NAMESPACES[namespace]
    if seed not in allowed:
        raise ValueError(
            f"{namespace} seeds are {allowed.start}-{allowed.stop - 1}, got {seed}"
        )
    return seed


def seed_everything(seed: int, *, deterministic: bool) -> np.random.Generator:
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    return np.random.default_rng(seed)
