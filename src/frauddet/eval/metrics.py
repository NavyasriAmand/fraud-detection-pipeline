"""Evaluation metrics for imbalanced fraud classification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def summarize(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if len(scores) != len(labels):
        raise ValueError("scores and labels must align")
    if len(np.unique(labels)) < 2:
        raise ValueError("labels must contain both classes")
    return {
        "pr_auc": round(float(average_precision_score(labels, scores)), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "positive_rate": round(float(np.mean(labels)), 4),
    }
