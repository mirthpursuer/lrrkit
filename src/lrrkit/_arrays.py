"""Helpers shared by the result types."""

from __future__ import annotations

import numpy as np


def freeze_arrays(obj: object) -> None:
    """Make every array stored on ``obj`` read-only, so a frozen result stays frozen."""
    for value in vars(obj).values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
