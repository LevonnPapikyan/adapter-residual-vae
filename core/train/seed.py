"""Seeding a run."""

from __future__ import annotations

import numpy as np
import torch


def seed_run(*, seed: int) -> np.random.Generator:
    """Seed torch's global generators and return the numpy generator that shuffles the data."""

    torch.manual_seed(seed)
    return np.random.default_rng(seed)
