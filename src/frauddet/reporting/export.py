"""Power BI ready exports: a small star schema in CSV.

Fact and dimension files land in artifacts/powerbi/ and map one-to-one to
the DDL in sql/ddl/create_tables.sql, so the same model can be loaded into
Power BI Desktop directly from CSV or via a warehouse.

    fact_scores.csv        one row per scored transaction (test + drift windows)
    fact_daily_summary.csv one row per day: volume, fraud, flagged, dollars
    dim_category.csv       category id, name, train-window risk encoding
    dim_threshold.csv      the operating threshold and its cost report
    drift_history.csv      one row per monitored window per feature
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from frauddet.models.threshold import ThresholdReport
from frauddet.monitoring.drift import DriftReport

logger = logging.getLogger(__name__)


def export_all(out_dir: str | Path, scored: pd.DataFrame,
               cat_risk: dict[int, float], categories: list[str],
               operating: ThresholdReport,
               drift_reports: list[DriftReport]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fact_cols = ["txn_id", "ts", "day", "customer_id", "category_id", "amount",
                 "is_fraud", "score", "flagged", "window"]
    scored[fact_cols].to_csv(out / "fact_scores.csv", index=False)

    daily = (scored.groupby(["window", "day"])
             .agg(n_txns=("txn_id", "count"),
                  n_fraud=("is_fraud", "sum"),
                  n_flagged=("flagged", "sum"),
                  fraud_amount_usd=("amount", lambda s: float(
                      s[scored.loc[s.index, "is_fraud"] == 1].sum())),
                  flagged_amount_usd=("amount", lambda s: float(
                      s[scored.loc[s.index, "flagged"]].sum())))
             .reset_index())
    daily.to_csv(out / "fact_daily_summary.csv", index=False)

    dim_cat = pd.DataFrame({
        "category_id": range(len(categories)),
        "category": categories,
        "train_risk": [cat_risk.get(i, np.nan) for i in range(len(categories))],
    })
    dim_cat.to_csv(out / "dim_category.csv", index=False)

    pd.DataFrame([operating.to_dict()]).to_csv(out / "dim_threshold.csv", index=False)

    drift_rows = []
    for rep in drift_reports:
        for feature, value in list(rep.feature_psi.items()) + [("model_score", rep.score_psi)]:
            drift_rows.append({"window": rep.window_label, "feature": feature,
                               "psi": value, "status": rep.status})
    pd.DataFrame(drift_rows).to_csv(out / "drift_history.csv", index=False)

    logger.info("powerbi exports written", extra={"extra_fields": {"dir": str(out)}})
    return out
