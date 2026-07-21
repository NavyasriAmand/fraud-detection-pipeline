"""Dollar-denominated threshold selection: the core idea of this repo.

Standard practice picks the threshold maximizing F1, which silently assumes
a false positive and a false negative cost the same. In fraud they do not:

- A false positive costs a fixed analyst review (review_cost_usd) plus
  customer friction, roughly constant per case.
- A false negative costs the transaction amount itself: the dollars lost.
- A true positive still costs a review, but recovers the amount.

So the expected cost of operating at threshold t on a scored set is

    cost(t) = review_cost * n_flagged(t) + sum(amount of missed fraud at t)

and the optimizer simply evaluates this on a threshold grid and returns the
argmin. Because false negative cost is per-transaction (the actual amount),
a $900 account takeover influences the optimum more than a $3 card test,
which is exactly how the fraud-operations ledger sees it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ThresholdReport:
    threshold: float
    total_cost_usd: float
    review_cost_usd: float
    missed_fraud_usd: float
    n_flagged: int
    n_false_positives: int
    n_missed_fraud: int
    precision: float
    recall: float

    def to_dict(self) -> dict:
        return asdict(self)


def cost_at_threshold(scores: np.ndarray, labels: np.ndarray, amounts: np.ndarray,
                      threshold: float, review_cost: float) -> ThresholdReport:
    if not (len(scores) == len(labels) == len(amounts)):
        raise ValueError("scores, labels, amounts must align")
    flagged = scores >= threshold
    missed = (~flagged) & (labels == 1)
    fp = flagged & (labels == 0)
    tp = flagged & (labels == 1)
    review_total = review_cost * int(flagged.sum())
    missed_total = float(amounts[missed].sum())
    n_flagged = int(flagged.sum())
    precision = float(tp.sum() / n_flagged) if n_flagged else 0.0
    recall = float(tp.sum() / max(int((labels == 1).sum()), 1))
    return ThresholdReport(
        threshold=float(threshold),
        total_cost_usd=round(review_total + missed_total, 2),
        review_cost_usd=round(review_total, 2),
        missed_fraud_usd=round(missed_total, 2),
        n_flagged=n_flagged,
        n_false_positives=int(fp.sum()),
        n_missed_fraud=int(missed.sum()),
        precision=round(precision, 4),
        recall=round(recall, 4),
    )


def optimize(scores: np.ndarray, labels: np.ndarray, amounts: np.ndarray,
             review_cost: float, grid_points: int = 199) -> tuple[ThresholdReport, list[dict]]:
    """Return the cost-optimal report and the full cost curve for plotting."""
    if grid_points < 3:
        raise ValueError("grid_points must be at least 3")
    grid = np.linspace(0.005, 0.995, grid_points)
    curve = [cost_at_threshold(scores, labels, amounts, t, review_cost) for t in grid]
    best = min(curve, key=lambda r: r.total_cost_usd)
    logger.info("cost-optimal threshold %.3f total_cost=%.2f", best.threshold,
                best.total_cost_usd)
    return best, [r.to_dict() for r in curve]


def f1_optimal_threshold(scores: np.ndarray, labels: np.ndarray,
                         grid_points: int = 199) -> float:
    grid = np.linspace(0.005, 0.995, grid_points)
    f1s = [f1_score(labels, scores >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])
