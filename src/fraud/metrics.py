"""Metrics that make sense when fraud is ~0.17% of traffic. No accuracy here."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def threshold_for_recall(y: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Highest threshold whose recall on (y, scores) is still >= target.

    Chosen on validation only; applied unchanged to test.
    """
    p, r, t = precision_recall_curve(y, scores)
    ok = r[:-1] >= target
    if not ok.any():
        return float(t.min())
    return float(t[ok][-1])


def at_threshold(y: np.ndarray, scores: np.ndarray, thr: float) -> dict:
    flag = scores >= thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    n = len(y)
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        # Business framing, per 10,000 transactions.
        "frauds_caught_per_10k": 10_000 * tp / n,
        "frauds_missed_per_10k": 10_000 * fn / n,
        "good_customers_flagged_per_10k": 10_000 * fp / n,
    }
