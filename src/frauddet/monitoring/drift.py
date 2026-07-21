"""Population Stability Index drift monitoring, built from scratch.

Why from scratch instead of Evidently (docs/adr/0002): the pipeline needs
exactly one statistic (PSI per feature plus PSI on the model score), custom
dollar-weighted context, and zero heavyweight dependencies in the scoring
image. Fifty lines of transparent math beat an opaque report object here.

PSI between a reference distribution and a current window:

    PSI = sum_over_bins (cur_pct - ref_pct) * ln(cur_pct / ref_pct)

Bins are decile edges computed on the reference window, except for
low-cardinality features, which are compared as exact-value categories;
quantile edges collapse on binaries and the first version scored a ten
point card-present shift as PSI 0.0 (see psi() below). Proportions are
floored at a small epsilon so a bin with zero current share cannot send
the log term to infinity.

Conventional thresholds: PSI < 0.1 stable, 0.1 to 0.25 warning, > 0.25 action.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """PSI with reference-quantile bins and epsilon-floored proportions.

    Low-cardinality features (binaries, small counts) are compared as
    categories on exact values. The first version binned everything by
    reference quantiles; for a binary feature the collapsed edges put all
    mass in one bin and PSI came out exactly 0.0 while is_card_present had
    shifted ten points. Exact-value proportions fix that class of miss.
    """
    if len(reference) < n_bins or len(current) == 0:
        raise ValueError("need at least n_bins reference points and non-empty current")

    ref_values = np.unique(reference)
    if len(ref_values) <= n_bins:
        values = np.unique(np.concatenate([ref_values, np.unique(current)]))
        ref_pct = np.array([(reference == v).mean() for v in values])
        cur_pct = np.array([(current == v).mean() for v in values])
    else:
        edges = np.quantile(reference, np.linspace(0, 1, n_bins + 1))
        edges = np.unique(edges)
        edges[0], edges[-1] = -np.inf, np.inf
        ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
        cur_pct = np.histogram(current, bins=edges)[0] / len(current)

    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


@dataclass(frozen=True)
class DriftReport:
    window_label: str
    n_reference: int
    n_current: int
    feature_psi: dict[str, float]
    score_psi: float
    ref_flag_rate: float
    cur_flag_rate: float
    flag_rate_rel_change: float
    status: str
    triggered_features: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def check_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str],
                ref_scores: np.ndarray, cur_scores: np.ndarray, threshold: float,
                warn: float = 0.1, alert: float = 0.25, n_bins: int = 10,
                flag_shift_warn: float = 0.15, flag_shift_alert: float = 0.30,
                window_label: str = "current") -> DriftReport:
    """Two complementary detectors, because they see different failures:

    1. Per-feature and score PSI catches covariate drift, shifts in the
       whole population (a seasonal category mix change, a card-present
       decline). It is structurally blind to concept drift confined to the
       fraud minority: 1.4% of rows cannot move a population histogram.
    2. The flag rate is the label-free canary for exactly that blind spot.
       When fraudsters adapt and their scores fall, the share of traffic
       crossing the operating threshold drops well before labels arrive.
    """
    feature_psi = {c: round(psi(reference[c].to_numpy(dtype=float),
                                current[c].to_numpy(dtype=float), n_bins), 4)
                   for c in columns}
    score_drift = round(psi(ref_scores, cur_scores, n_bins), 4)

    ref_flag = float((ref_scores >= threshold).mean())
    cur_flag = float((cur_scores >= threshold).mean())
    rel = (cur_flag - ref_flag) / ref_flag if ref_flag > 0 else 0.0

    worst_psi = max(list(feature_psi.values()) + [score_drift])
    psi_status = "stable" if worst_psi < warn else ("warning" if worst_psi < alert else "action")
    flag_status = ("stable" if abs(rel) < flag_shift_warn
                   else ("warning" if abs(rel) < flag_shift_alert else "action"))
    order = {"stable": 0, "warning": 1, "action": 2}
    status = max(psi_status, flag_status, key=lambda s: order[s])

    triggered = sorted([c for c, v in feature_psi.items() if v >= warn]
                       + (["model_score"] if score_drift >= warn else [])
                       + (["flag_rate"] if abs(rel) >= flag_shift_warn else []))
    report = DriftReport(window_label=window_label, n_reference=len(reference),
                         n_current=len(current), feature_psi=feature_psi,
                         score_psi=score_drift,
                         ref_flag_rate=round(ref_flag, 5),
                         cur_flag_rate=round(cur_flag, 5),
                         flag_rate_rel_change=round(rel, 4),
                         status=status, triggered_features=triggered)
    logger.info("drift check", extra={"extra_fields": {
        "window": window_label, "status": status, "score_psi": score_drift,
        "flag_rate_rel_change": round(rel, 4), "triggered": triggered}})
    return report


def write_report(report: DriftReport, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"drift_{report.window_label}.json"
    path.write_text(json.dumps(report.to_dict(), indent=2))
    return path
