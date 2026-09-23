"""Evidence-linked score refinement: the agent's decisions applied to the screener score.

Every proposed region is multiplied by the factor of its level; other points keep their score (a product keeps
the order inside a region and creates no ties). Two rules:
(1) inside a candidate that also holds a raised sub-region, a lowering of the same candidate counts as keep;
(2) raised points outside every candidate get a floor -- `strong_up` the highest candidate score, `up` half of it
    -- because a multiplier alone cannot lift a low screener score to the level of the candidates. Without a
    screener (all-zero score) the floor is the confidence itself: 1.0 / 0.5.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def fuse(score: np.ndarray, proposals: list[dict[str, Any]], candidates: list[tuple[int, int]]) -> np.ndarray:
    out = np.array(score, dtype=np.float64, copy=True)
    boosted = [(p["start"], p["end"]) for p in proposals if float(p["factor"]) > 1]
    in_cand = np.zeros(out.shape[0], dtype=bool)
    for cs, ce in candidates:
        in_cand[cs:ce] = True
    ref = float(np.max(score[in_cand])) if in_cand.any() else float(np.max(score))
    if ref <= 0:
        ref = 1.0
    for p in proposals:
        f = float(p["factor"])
        s, e = p["start"], p["end"]
        if f < 1 and any(cs < e and s < ce and any(cs < be and bs < ce for bs, be in boosted) for cs, ce in candidates):
            f = 1.0
        out[s:e] *= f
        if f > 1:
            floor = ref * (1.0 if f >= 4 else 0.5)
            outside = ~in_cand[s:e]
            out[s:e][outside] = np.maximum(out[s:e][outside], floor)
    return out
