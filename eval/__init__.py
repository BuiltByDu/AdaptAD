"""Evaluation: the TSB-AD metrics (vendored TSB-AD code, never reimplemented) and the VLM4TS contextual F1.

A leaf package: it imports nothing from the rest of the project.
"""

from .contextual import ALPHAS, f1_max, f1_of, gauss_intervals, runs
from .metrics import PRED_METRICS, SCORE_METRICS, evaluate_mask, evaluate_pred, evaluate_score
from .window import eval_window

__all__ = ["ALPHAS", "PRED_METRICS", "SCORE_METRICS", "eval_window", "evaluate_mask", "evaluate_pred", "evaluate_score", "f1_max",
           "f1_of", "gauss_intervals", "runs"]
