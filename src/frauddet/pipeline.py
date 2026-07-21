"""End-to-end pipeline: generate, features, train, pick threshold, score,
monitor drift, and export the reporting layer.

Steps mirror the Airflow DAG in airflow_home/dags/fraud_pipeline_dag.py;
each stage is a function an operator can call, and this module chains them
for local runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import pandas as pd

from frauddet.config import Config
from frauddet.data.generator import CATEGORIES, GeneratorParams, generate, write_dataset
from frauddet.eval.metrics import summarize
from frauddet.features.build import (apply_features, feature_columns, fit_category_risk,
                                     split_by_day, velocity_features)
from frauddet.logging_config import configure_logging
from frauddet.models.threshold import cost_at_threshold, f1_optimal_threshold, optimize
from frauddet.models.train import train_all
from frauddet.monitoring.drift import check_drift, write_report

logger = logging.getLogger(__name__)


def run(config_path: str | None = None) -> dict:
    cfg = Config.load(config_path)
    d = cfg.section("data")
    s = cfg.section("split")
    f = cfg.section("features")
    m = cfg.section("model")
    c = cfg.section("cost")
    t = cfg.section("threshold")
    dr = cfg.section("drift")
    artifacts = Path(str(cfg.raw.get("artifacts_dir", "artifacts")))
    artifacts.mkdir(parents=True, exist_ok=True)

    params = GeneratorParams(
        n_customers=int(d["n_customers"]), n_days=int(d["n_days"]),
        txns_per_day=int(d["txns_per_day"]), fraud_rate=float(d["fraud_rate"]),
        drift_start_day=int(d["drift_start_day"]), seed=int(d["seed"]))
    frame = generate(params)
    write_dataset(frame, d["output_dir"])

    windows = tuple(int(w) for w in f["velocity_windows_hours"])
    frame = velocity_features(frame, windows)
    train, valid, test, drift_win = split_by_day(
        frame, int(s["train_end_day"]), int(s["valid_end_day"]), int(s["test_end_day"]))

    cat_risk, prior = fit_category_risk(train, float(f["target_encode_smoothing"]))
    train = apply_features(train, cat_risk, prior)
    valid = apply_features(valid, cat_risk, prior)
    test = apply_features(test, cat_risk, prior)
    drift_win = apply_features(drift_win, cat_risk, prior)
    cols = feature_columns(windows)

    models = train_all(train[cols], train["is_fraud"].to_numpy(),
                       valid[cols], valid["is_fraud"].to_numpy(),
                       seed=int(m["seed"]), learning_rate=float(m["learning_rate"]),
                       num_boost_round=int(m["num_boost_round"]),
                       early_stopping_rounds=int(m["early_stopping_rounds"]))

    report: dict = {"models": {}, "threshold": {}, "drift": {}}
    test_labels = test["is_fraud"].to_numpy()
    test_scores_by_model = {}
    for name, tm in models.items():
        scores = tm.predict_proba(test[cols])
        test_scores_by_model[name] = scores
        report["models"][name] = summarize(scores, test_labels)

    champion = max(report["models"], key=lambda n: report["models"][n]["pr_auc"])
    report["champion"] = champion
    champ = models[champion]
    logger.info("champion model", extra={"extra_fields": {
        "model": champion, **report["models"][champion]}})

    review_cost = float(c["review_cost_usd"])
    grid_points = int(t["grid_points"])
    valid_scores = champ.predict_proba(valid[cols])
    valid_labels = valid["is_fraud"].to_numpy()
    valid_amounts = valid["amount"].to_numpy()

    best, curve = optimize(valid_scores, valid_labels, valid_amounts,
                           review_cost, grid_points)
    f1_t = f1_optimal_threshold(valid_scores, valid_labels, grid_points)

    test_scores = test_scores_by_model[champion]
    test_amounts = test["amount"].to_numpy()
    at_cost_opt = cost_at_threshold(test_scores, test_labels, test_amounts,
                                    best.threshold, review_cost)
    at_f1_opt = cost_at_threshold(test_scores, test_labels, test_amounts,
                                  f1_t, review_cost)
    at_default = cost_at_threshold(test_scores, test_labels, test_amounts,
                                   0.5, review_cost)
    report["threshold"] = {
        "cost_optimal": at_cost_opt.to_dict(),
        "f1_optimal": at_f1_opt.to_dict(),
        "default_0_5": at_default.to_dict(),
        "savings_vs_f1_usd": round(at_f1_opt.total_cost_usd - at_cost_opt.total_cost_usd, 2),
        "savings_vs_default_usd": round(at_default.total_cost_usd - at_cost_opt.total_cost_usd, 2),
    }
    pd.DataFrame(curve).to_csv(artifacts / "cost_curve.csv", index=False)

    # Review-cost sensitivity: the operating point should follow the
    # economics. F1 cannot move because it never sees a dollar.
    sweep = {}
    for rc in (25.0, review_cost, 150.0):
        opt_rc, _ = optimize(valid_scores, valid_labels, valid_amounts, rc, grid_points)
        at_rc = cost_at_threshold(test_scores, test_labels, test_amounts,
                                  opt_rc.threshold, rc)
        sweep[f"review_{int(rc)}"] = {"optimal_threshold": opt_rc.threshold,
                                      "test": at_rc.to_dict()}
    report["review_cost_sweep"] = sweep

    # Drift monitoring reference: the validation window, not training data.
    # The model's scores on its own training rows are optimistic, which
    # biased the reference flag rate high and made every serving window
    # look like it had drifted. The reference must be an out-of-sample
    # stable window. Check the test window (should stay green) and the
    # drift window (should alarm).
    monitor_cols = ["amount_log", "geo_distance_km", "cat_risk", "is_card_present",
                    "vel_cnt_1h", "mins_since_prev"]
    ref_scores = valid_scores
    reports = []
    for label, window in (("test_window", test), ("drift_window", drift_win)):
        rep = check_drift(valid, window, monitor_cols, ref_scores,
                          champ.predict_proba(window[cols]),
                          threshold=best.threshold,
                          warn=float(dr["psi_warn"]), alert=float(dr["psi_alert"]),
                          n_bins=int(dr["n_bins"]), window_label=label)
        write_report(rep, artifacts)
        report["drift"][label] = rep.to_dict()
        reports.append(rep)

    scored_parts = []
    for label, window, scores in (("test", test, test_scores),
                                  ("drift", drift_win, champ.predict_proba(drift_win[cols]))):
        part = window.copy()
        part["score"] = scores
        part["flagged"] = part["score"] >= best.threshold
        part["window"] = label
        scored_parts.append(part)
    scored = pd.concat(scored_parts, ignore_index=True)

    # Post-hoc confirmation of what the label-free monitor suspected:
    # once labels arrive, recall inside each window is measurable.
    post_hoc = {}
    for label in ("test", "drift"):
        sub = scored[(scored["window"] == label) & (scored["is_fraud"] == 1)]
        post_hoc[label] = {"n_fraud": int(len(sub)),
                           "recall_at_operating_threshold":
                               round(float(sub["flagged"].mean()), 4)}
    report["post_hoc_recall"] = post_hoc

    from frauddet.reporting.export import export_all
    export_all(artifacts / "powerbi", scored, cat_risk, CATEGORIES, at_cost_opt, reports)

    with open(artifacts / "model.pkl", "wb") as fh:
        pickle.dump({"model": champ, "cat_risk": cat_risk, "prior": prior,
                     "feature_columns": cols, "threshold": best.threshold,
                     "windows": windows}, fh)
    (artifacts / "eval_report.json").write_text(json.dumps(report, indent=2))
    logger.info("pipeline complete", extra={"extra_fields": {"artifacts": str(artifacts)}})
    return report


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Run the fraud detection pipeline")
    parser.add_argument("--config", default=None, help="path to YAML config")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
