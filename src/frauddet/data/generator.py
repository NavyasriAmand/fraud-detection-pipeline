"""Synthetic card-transaction stream with labeled fraud and a drift window.

Design goals (see docs/adr/0002 in the recommender repo for the general
argument for synthetic data; here the drift window is the addition):

- Legit behavior: each customer has a home merchant-category mix, lognormal
  amounts per category, mostly daytime activity, and low geo distance.
- Fraud is a mixture of three archetypes with distinct signatures:
    card_testing:      bursts of small online amounts at night, high velocity
    account_takeover:  device change, large geo distance, large amounts
    limit_probing:     amounts clustered just under a round authorization limit
- Drift: from `drift_start_day`, fraudsters adapt (smaller amounts, more
  card-present, category shift) and legit volume inflates slightly. The
  monitoring module must catch this without labels.

Everything is seeded and deterministic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CATEGORIES = [
    "grocery", "fuel", "restaurant", "online_retail", "electronics",
    "travel", "entertainment", "pharmacy", "utilities", "apparel",
    "digital_goods", "jewelry",
]

FRAUD_ARCHETYPES = ("card_testing", "account_takeover", "limit_probing")


@dataclass(frozen=True)
class GeneratorParams:
    n_customers: int
    n_days: int
    txns_per_day: int
    fraud_rate: float
    drift_start_day: int
    seed: int

    def validate(self) -> None:
        if self.n_customers <= 0 or self.n_days <= 0 or self.txns_per_day <= 0:
            raise ValueError("n_customers, n_days, txns_per_day must be positive")
        if not 0.0 < self.fraud_rate < 0.5:
            raise ValueError("fraud_rate must be in (0, 0.5)")
        if not 0 < self.drift_start_day <= self.n_days:
            raise ValueError("drift_start_day must fall inside the simulated range")


def _legit_day(rng: np.random.Generator, day: int, n: int, n_customers: int,
               cust_cat_pref: np.ndarray, drifted: bool) -> pd.DataFrame:
    """Legitimate traffic with realistic overlap against fraud signatures:
    travelers (large geo distance, device changes), night-shift activity,
    and cheap digital subscriptions. Without these segments the classes
    were linearly separable and every model scored a perfect ROC-AUC,
    which is a data bug, not a modeling win."""
    customers = rng.integers(0, n_customers, size=n)
    cats = np.array([rng.choice(len(CATEGORIES), p=cust_cat_pref[c]) for c in customers])
    if drifted:
        # Seasonal shift: part of legit volume moves to online holiday
        # categories. This is the population-level drift the monitor must see.
        holiday = np.array([CATEGORIES.index(c)
                            for c in ("online_retail", "apparel", "electronics")])
        shift = rng.random(n) < 0.25
        cats[shift] = rng.choice(holiday, size=int(shift.sum()))

    amount = rng.lognormal(mean=3.4, sigma=0.85, size=n)
    digital = cats == CATEGORIES.index("digital_goods")
    cheap_sub = digital & (rng.random(n) < 0.6)
    amount[cheap_sub] = rng.uniform(0.99, 15.0, size=int(cheap_sub.sum()))
    if drifted:
        amount *= 1.06

    hours = np.clip(rng.normal(loc=14, scale=4.2, size=n), 0, 23)
    night_owl = rng.random(n) < 0.06
    hours[night_owl] = np.abs(rng.normal(loc=3, scale=2, size=int(night_owl.sum()))) % 24
    hours = hours.astype(int)

    geo = np.abs(rng.exponential(scale=8.0, size=n))
    device_change = rng.random(n) < 0.03
    traveler = rng.random(n) < 0.07
    geo[traveler] = rng.uniform(300, 9000, size=int(traveler.sum()))
    device_change[traveler] = rng.random(int(traveler.sum())) < 0.30

    card_present_rate = 0.62 if not drifted else 0.52
    return pd.DataFrame({
        "day": day,
        "hour": hours,
        "customer_id": customers,
        "category_id": cats,
        "amount": np.round(amount, 2),
        "is_card_present": rng.random(n) < card_present_rate,
        "device_change": device_change,
        "geo_distance_km": np.round(geo, 1),
        "minute": rng.integers(0, 60, size=n),
        "is_fraud": 0,
        "fraud_archetype": "none",
    })


def _fraud_day(rng: np.random.Generator, day: int, n: int, n_customers: int,
               cust_cat_pref: np.ndarray, drifted: bool) -> pd.DataFrame:
    """Fraud with deliberate camouflage overlapping legitimate behavior.
    card_testing stays a per-card burst (velocity is its true signature)
    but is no longer confined to night hours or one category. Takeovers
    are sometimes local and on familiar devices. Probing amounts spread
    out below limits instead of clustering in a giveaway band."""
    p = [0.45, 0.35, 0.20] if not drifted else [0.30, 0.30, 0.40]
    rows: list[dict] = []
    budget = n
    while budget > 0:
        a = FRAUD_ARCHETYPES[int(rng.choice(3, p=p))]
        if a == "card_testing":
            burst = int(min(budget, rng.integers(4, 9)))
            victim = int(rng.integers(0, n_customers))
            night = rng.random() < 0.6
            hour = int(rng.choice([0, 1, 2, 3, 4, 23]) if night else rng.integers(8, 22))
            start_min = int(rng.integers(0, 45))
            dev = bool(rng.random() < 0.35)
            geo = round(float(rng.exponential(200)), 1)
            if rng.random() < 0.3:
                cat = int(np.argmax(cust_cat_pref[victim]))
            else:
                cat = CATEGORIES.index("digital_goods" if not drifted else "online_retail")
            for j in range(burst):
                rows.append({
                    "day": day, "hour": hour, "customer_id": victim,
                    "category_id": cat,
                    "amount": round(float(rng.uniform(0.5, 25.0)), 2),
                    "is_card_present": False, "device_change": dev,
                    "geo_distance_km": geo,
                    "minute": min(start_min + j * int(rng.integers(1, 3)), 59),
                    "is_fraud": 1, "fraud_archetype": "card_testing",
                })
            budget -= burst
        elif a == "account_takeover":
            amt = float(rng.lognormal(5.3, 0.9))
            if drifted:
                amt *= 0.40  # adapted: stay well under the review radar
            local = rng.random() < (0.35 if not drifted else 0.55)
            cats = (["electronics", "jewelry", "travel", "online_retail"]
                    if not drifted else
                    ["online_retail", "grocery", "restaurant", "apparel"])
            rows.append({
                "day": day, "hour": int(rng.integers(0, 24)),
                "customer_id": int(rng.integers(0, n_customers)),
                "category_id": CATEGORIES.index(str(rng.choice(cats))),
                "amount": round(amt, 2),
                "is_card_present": bool(rng.random() < (0.15 if not drifted else 0.50)),
                "device_change": bool(rng.random() < (0.55 if not drifted else 0.35)),
                "geo_distance_km": round(float(
                    rng.exponential(30) if local else rng.uniform(300, 9000)), 1),
                "minute": int(rng.integers(0, 60)),
                "is_fraud": 1, "fraud_archetype": "account_takeover",
            })
            budget -= 1
        else:  # limit_probing
            limit = float(rng.choice([200, 500, 1000] if not drifted
                                     else [350, 750, 900]))
            spread = 40.0 if not drifted else 120.0
            rows.append({
                "day": day, "hour": int(rng.integers(8, 22)),
                "customer_id": int(rng.integers(0, n_customers)),
                "category_id": CATEGORIES.index(
                    str(rng.choice(["electronics", "apparel", "online_retail"]))),
                "amount": round(limit - float(rng.uniform(0.5, spread)), 2),
                "is_card_present": bool(rng.random() < 0.4),
                "device_change": bool(rng.random() < 0.15),
                "geo_distance_km": round(float(rng.exponential(60)), 1),
                "minute": int(rng.integers(8, 60)),
                "is_fraud": 1, "fraud_archetype": "limit_probing",
            })
            budget -= 1
    return pd.DataFrame(rows)


def generate(params: GeneratorParams) -> pd.DataFrame:
    """Return the full labeled transaction frame sorted by (day, hour)."""
    params.validate()
    rng = np.random.default_rng(params.seed)

    # Customer category preferences: sharp Dirichlet so customers are habitual.
    cust_cat_pref = rng.dirichlet(alpha=np.full(len(CATEGORIES), 0.25),
                                  size=params.n_customers)

    frames: list[pd.DataFrame] = []
    for day in range(1, params.n_days + 1):
        drifted = day >= params.drift_start_day
        n_total = int(params.txns_per_day * (1.0 + rng.normal(0, 0.05)))
        n_fraud = rng.binomial(n_total, params.fraud_rate)
        frames.append(_legit_day(rng, day, n_total - n_fraud, params.n_customers,
                                 cust_cat_pref, drifted))
        frames.append(_fraud_day(rng, day, n_fraud, params.n_customers,
                                 cust_cat_pref, drifted))

    frame = pd.concat(frames, ignore_index=True)
    second = rng.integers(0, 60, size=len(frame))
    frame["ts"] = (pd.Timestamp("2025-09-01")
                   + pd.to_timedelta(frame["day"] - 1, unit="D")
                   + pd.to_timedelta(frame["hour"], unit="h")
                   + pd.to_timedelta(frame["minute"], unit="m")
                   + pd.to_timedelta(second, unit="s"))
    frame = frame.drop(columns=["minute"])
    frame = frame.sort_values("ts", kind="stable").reset_index(drop=True)
    frame.insert(0, "txn_id", np.arange(len(frame)))
    frame["category"] = frame["category_id"].map(dict(enumerate(CATEGORIES)))
    logger.info("generated %d transactions, fraud rate %.3f",
                len(frame), frame["is_fraud"].mean())
    return frame


def write_dataset(frame: pd.DataFrame, output_dir: str | Path) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "transactions.parquet"
    frame.to_parquet(path, index=False)
    return path
