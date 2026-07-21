"""Leakage-safe feature engineering.

The three rules this module enforces:

1. Velocity features use strictly-past windows. For a transaction at time t,
   counts and sums cover (t - w, t), never including the transaction itself
   or anything after it. Implemented with a per-customer merge_asof style
   cumulative approach on sorted timestamps.
2. Category risk encoding is fitted on the training window only and applied
   everywhere, with smoothing toward the global prior so rare categories do
   not memorize their few labels.
3. The split is temporal by day. No random shuffles: fraud patterns evolve,
   and a random split would leak future behavior into training.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE_FEATURES = [
    "amount_log", "hour_sin", "hour_cos", "is_card_present", "device_change",
    "geo_distance_km", "cat_risk",
]


@dataclass(frozen=True)
class FeatureParams:
    velocity_windows_hours: tuple[int, ...] = (1, 24)
    target_encode_smoothing: float = 20.0


def velocity_features(frame: pd.DataFrame, windows_hours: tuple[int, ...]) -> pd.DataFrame:
    """Per-customer strictly-past rolling counts and amount sums.

    For each window w, adds:
        vel_cnt_{w}h:  number of this customer's transactions in (t - w, t)
        vel_amt_{w}h:  sum of their amounts in (t - w, t)
    Plus mins_since_prev: minutes since the customer's previous transaction
    (capped at 7 days for numerical stability; first transaction gets the cap).
    """
    frame = frame.sort_values(["customer_id", "ts"], kind="stable").copy()
    out_cols: dict[str, np.ndarray] = {}

    grouped = frame.groupby("customer_id", sort=False)
    prev_ts = grouped["ts"].shift(1)
    mins = (frame["ts"] - prev_ts).dt.total_seconds() / 60.0
    cap = 7 * 24 * 60.0
    out_cols["mins_since_prev"] = mins.fillna(cap).clip(upper=cap).to_numpy()

    for w in windows_hours:
        delta = pd.Timedelta(hours=w)
        cnts = np.zeros(len(frame), dtype=np.int64)
        amts = np.zeros(len(frame), dtype=np.float64)
        pos = 0
        for _, grp in grouped:
            ts = grp["ts"].to_numpy()
            am = grp["amount"].to_numpy()
            n = len(grp)
            left = 0
            csum = np.concatenate([[0.0], np.cumsum(am)])
            # First index of each timestamp's tie group: the window is the
            # strictly past interval (t - w, t). Rows sharing this row's
            # exact timestamp are concurrent, not past, and counting them
            # would depend on sort order, which a distributed engine does
            # not guarantee. The Spark job's rangeBetween(-(w-1), -1) has
            # the same semantics; the parity test pins them together.
            first_eq = np.searchsorted(ts, ts, side="left")
            for i in range(n):
                lo = ts[i] - delta.to_numpy()
                while ts[left] <= lo:
                    left += 1
                cnts[pos + i] = first_eq[i] - left
                amts[pos + i] = csum[first_eq[i]] - csum[left]
            pos += n
        out_cols[f"vel_cnt_{w}h"] = cnts
        out_cols[f"vel_amt_{w}h"] = amts

    for name, values in out_cols.items():
        frame[name] = values
    return frame.sort_values("ts", kind="stable").reset_index(drop=True)


def fit_category_risk(train: pd.DataFrame, smoothing: float) -> tuple[dict[int, float], float]:
    """Smoothed fraud-rate encoding per category, fitted on train only."""
    prior = float(train["is_fraud"].mean())
    stats = train.groupby("category_id")["is_fraud"].agg(["sum", "count"])
    risk = ((stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)).to_dict()
    return {int(k): float(v) for k, v in risk.items()}, prior


def apply_features(frame: pd.DataFrame, cat_risk: dict[int, float], prior: float) -> pd.DataFrame:
    frame = frame.copy()
    frame["amount_log"] = np.log1p(frame["amount"])
    frame["hour_sin"] = np.sin(2 * np.pi * frame["hour"] / 24.0)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["hour"] / 24.0)
    frame["cat_risk"] = frame["category_id"].map(cat_risk).fillna(prior)
    frame["is_card_present"] = frame["is_card_present"].astype(np.int8)
    frame["device_change"] = frame["device_change"].astype(np.int8)
    return frame


def feature_columns(windows_hours: tuple[int, ...]) -> list[str]:
    cols = list(BASE_FEATURES) + ["mins_since_prev"]
    for w in windows_hours:
        cols += [f"vel_cnt_{w}h", f"vel_amt_{w}h"]
    return cols


def split_by_day(frame: pd.DataFrame, train_end: int, valid_end: int,
                 test_end: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Temporal split: train, valid (threshold tuning), test, drift window."""
    if not train_end < valid_end < test_end:
        raise ValueError("split days must be strictly increasing")
    train = frame[frame["day"] <= train_end]
    valid = frame[(frame["day"] > train_end) & (frame["day"] <= valid_end)]
    test = frame[(frame["day"] > valid_end) & (frame["day"] <= test_end)]
    drift = frame[frame["day"] > test_end]
    logger.info("split rows train=%d valid=%d test=%d drift=%d",
                len(train), len(valid), len(test), len(drift))
    return (train.reset_index(drop=True), valid.reset_index(drop=True),
            test.reset_index(drop=True), drift.reset_index(drop=True))
