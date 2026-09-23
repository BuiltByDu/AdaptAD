"""The TSB-AD period estimate (`find_length_rank`, rank 1): the VUS window of the metrics, and the series period
AdaptAD reports to the agent. A detected period below 3 or above 300 falls back to 125 (TSB-AD 1.2)."""

from __future__ import annotations

import numpy as np


def eval_window(values: np.ndarray) -> int:
    from ._vendor.utils.slidingWindows import find_length_rank

    return int(find_length_rank(np.asarray(values, dtype=np.float64).reshape(-1), 1))
