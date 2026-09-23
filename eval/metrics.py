"""TSB-AD metrics through the vendored TSB-AD 1.2 code (never reimplemented).

Score path: the call sequence of TSB-AD 1.2 `get_metrics` (oracle thresholds for the F1 family).
Pred path: TSB-AD HEAD `get_metrics_pred` for a binary prediction (interval output).
With `cache_dir`, results are cached on disk by content (labels, window, array): the VUS metrics of a long
series take minutes, and a resumed run never recomputes them.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np

SCORE_METRICS = ("AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC", "Standard-F1", "PA-F1", "Event-based-F1",
                 "R-based-F1", "Affiliation-F")
PRED_METRICS = ("Standard-F1", "PA-F1", "Event-based-F1", "R-based-F1", "Affiliation-F",
                "VUS-Recall", "VUS-Precision", "VUS-F")

# The F1 family sweeps thresholds; the highest ones predict nothing and sklearn warns once per threshold.
warnings.filterwarnings("ignore", message="Precision is ill-defined")
warnings.filterwarnings("ignore", message="Recall is ill-defined")


def _score_metrics(labels: np.ndarray, score: np.ndarray, window: int) -> dict[str, float]:
    from ._vendor.evaluation.basic_metrics import basic_metricor, generate_curve

    g = basic_metricor()
    _, _, _, _, _, _, vus_roc, vus_pr = generate_curve(labels, score, window, "opt", 250)
    out = {"AUC-PR": g.metric_PR(labels, score), "AUC-ROC": g.metric_ROC(labels, score),
           "VUS-PR": vus_pr, "VUS-ROC": vus_roc,
           "Standard-F1": g.metric_PointF1(labels, score, preds=None),
           "PA-F1": g.metric_PointF1PA(labels, score, preds=None),
           "Event-based-F1": g.metric_EventF1PA(labels, score, preds=None),
           "R-based-F1": g.metric_RF1(labels, score, preds=None),
           "Affiliation-F": g.metric_Affiliation(labels, score, preds=None)}
    return {k: float(out[k]) for k in SCORE_METRICS}


def _pred_metrics(labels: np.ndarray, pred: np.ndarray, window: int) -> dict[str, float]:
    from ._vendor.head.pred_metrics import basic_metricor_pred

    g = basic_metricor_pred()
    score = pred.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):  # an empty prediction has precision 0/0 = NaN (upstream)
        vus_r, vus_p, vus_f = g.metric_VUS_pred(labels, preds=pred, windowSize=window)
    out = {"Standard-F1": g.metric_PointF1(labels, score, preds=pred),
           "PA-F1": g.metric_PointF1PA(labels, score, preds=pred),
           "Event-based-F1": g.metric_EventF1PA(labels, score, preds=pred),
           "R-based-F1": g.metric_RF1(labels, score, preds=pred),
           "Affiliation-F": g.metric_Affiliation(labels, score, preds=pred),
           "VUS-Recall": vus_r, "VUS-Precision": vus_p, "VUS-F": vus_f}
    return {k: float(out[k]) for k in PRED_METRICS}


def _cached(kind: str, labels: np.ndarray, window: int, arr: np.ndarray, compute,
            cache_dir: Path | None) -> dict[str, float]:
    if cache_dir is None:
        return compute()
    h = hashlib.sha256()
    for part in (labels.tobytes(), str(window).encode(), kind.encode(), np.ascontiguousarray(arr).tobytes(),
                 str(arr.dtype).encode()):
        h.update(part)
    path = Path(cache_dir) / f"{h.hexdigest()[:24]}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def evaluate_score(labels: np.ndarray, score: np.ndarray, window: int,
                   cache_dir: Path | None = None) -> dict[str, float]:
    """The nine TSB-AD score metrics of a continuous anomaly score (higher = more anomalous)."""
    labels = np.asarray(labels, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    if not np.isfinite(score).all():
        raise ValueError("score contains NaN or inf")
    return _cached("score", labels, window, score, lambda: _score_metrics(labels, score, window), cache_dir)


def evaluate_pred(labels: np.ndarray, pred: np.ndarray, window: int,
                  cache_dir: Path | None = None) -> dict[str, float]:
    """VUS-PR of the 0/1 prediction used as a score, plus the pred-path metrics (prefixed `pred:`)."""
    labels = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)

    def compute():
        from ._vendor.evaluation.basic_metrics import generate_curve

        vus_pr = generate_curve(labels, pred.astype(np.float64), window, "opt", 250)[7]
        return {"VUS-PR": float(vus_pr), **{f"pred:{k}": v for k, v in _pred_metrics(labels, pred, window).items()}}

    return _cached("pred", labels, window, pred.astype(np.int8), compute, cache_dir)


def evaluate_mask(labels: np.ndarray, mask: np.ndarray, window: int,
                  cache_dir: Path | None = None) -> dict[str, float]:
    """Metrics of a method that outputs intervals (a 0/1 mask): the ranking metrics (AUC, VUS) of the mask used as
    a score, and the F1 family of the pred path (a mask has no threshold to optimise)."""
    mask = (np.asarray(mask) > 0).astype(np.int8)
    s = evaluate_score(labels, mask.astype(np.float64), window, cache_dir)
    p = evaluate_pred(labels, mask, window, cache_dir)
    return {**{k: s[k] for k in ("AUC-PR", "AUC-ROC", "VUS-PR", "VUS-ROC")},
            **{k: p[f"pred:{k}"] for k in ("Standard-F1", "PA-F1", "Event-based-F1", "R-based-F1", "Affiliation-F")}}
