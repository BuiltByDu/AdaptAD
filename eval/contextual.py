"""Window-wise contextual F1 (the VLM4TS / Orion protocol) and the Gaussian interval rule it uses.

A detected interval that overlaps a true anomaly is a hit: TP counts, for every detected interval, the true
intervals it overlaps; FP counts detected intervals that overlap none; FN counts true intervals that no
detection touches. `window_wise_metrics` and the thresholding in `gauss_intervals` follow VLM4TS
(https://github.com/ZLHe0/VLM4TS, MIT: src/evaluate.py and `compute_detection_intervals` with its defaults).
All intervals here are closed index ranges [start, end].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

ALPHAS = (0.1, 0.01, 0.001)  # the threshold grid of VLM4TS (k = 1.28 / 2.33 / 3.09)


def gauss_intervals(score: np.ndarray, alpha: float) -> list[tuple[int, int]]:
    """EWMA-smooth the score (span 1 % of its length), flag points above mean + z(1-alpha) * std, and
    return the maximal flagged runs."""
    s = np.array(score, dtype=float)
    s = np.asarray(pd.Series(s).ewm(span=max(1, int(len(s) * 0.01))).mean(), dtype=float)
    flags = s > s.mean() + norm.ppf(1 - alpha) * s.std()
    return runs(flags)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True as closed intervals."""
    d = np.diff(np.concatenate([[0], np.asarray(mask).astype(int), [0]]))
    return [(int(s), int(e - 1)) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0])]


def window_wise_metrics(true_intervals, detected_intervals) -> dict[str, int]:
    def overlap(a, b):
        return not (a[1] < b[0] or b[1] < a[0])

    tp = fp = 0
    for d in detected_intervals:
        hits = sum(1 for a in true_intervals if overlap(d, a))
        if hits:
            tp += hits
        else:
            fp += 1
    fn = sum(1 for a in true_intervals if not any(overlap(a, d) for d in detected_intervals))
    return {"TP": tp, "FP": fp, "FN": fn}


def f1(tp: float, fp: float, fn: float) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def f1_of(labels: np.ndarray, detected: list[tuple[int, int]]) -> dict[str, float]:
    m = window_wise_metrics(runs(labels), detected)
    return {"ctx_F1": f1(m["TP"], m["FP"], m["FN"]), "ctx_TP": m["TP"], "ctx_FP": m["FP"], "ctx_FN": m["FN"]}


def f1_max(labels: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Contextual F1 of a continuous score, maximised over ALPHAS for this file."""
    best: dict[str, float] = {}
    for al in ALPHAS:
        m = f1_of(labels, gauss_intervals(score, al))
        if not best or m["ctx_F1"] > best["ctx_F1max"]:
            best = {"ctx_F1max": m["ctx_F1"], "ctx_alpha": al, **{k: m[k] for k in ("ctx_TP", "ctx_FP", "ctx_FN")}}
    return best
