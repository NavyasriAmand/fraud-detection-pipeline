"""Unit and integration tests for the fraud detection pipeline.

The two tests that earn their keep most are the leakage guard (future
rows must not change past features) and the threshold optimizer toy case
(a hand-computable optimum the code must reproduce).
"""

import json

import numpy as np
import pandas as pd
import pytest

from frauddet.data.generator import CATEGORIES, GeneratorParams, generate
from frauddet.eval.metrics import summarize
from frauddet.features.build import (apply_features, feature_columns,
                                     fit_category_risk, split_by_day,
                                     velocity_features)
from frauddet.models.threshold import (cost_at_threshold, f1_optimal_threshold,
                                       optimize)
from frauddet.monitoring.drift import check_drift, psi

SMALL = GeneratorParams(n_customers=200, n_days=30, txns_per_day=300,
                        fraud_rate=0.02, drift_start_day=25, seed=7)


class TestGenerator:
    def test_deterministic(self):
        a = generate(SMALL)
        b = generate(SMALL)
        pd.testing.assert_frame_equal(a, b)

    def test_fraud_rate_near_target(self):
        frame = generate(SMALL)
        assert 0.01 < frame["is_fraud"].mean() < 0.04

    def test_all_archetypes_present(self):
        frame = generate(SMALL)
        seen = set(frame.loc[frame["is_fraud"] == 1, "fraud_archetype"])
        assert seen == {"card_testing", "account_takeover", "limit_probing"}

    def test_card_testing_comes_in_bursts(self):
        frame = generate(SMALL)
        bursts = (frame[frame["fraud_archetype"] == "card_testing"]
                  .groupby(["customer_id", "day"]).size())
        assert bursts.median() >= 4

    def test_invalid_params_rejected(self):
        with pytest.raises(ValueError):
            GeneratorParams(0, 30, 300, 0.02, 25, 7).validate()
        with pytest.raises(ValueError):
            GeneratorParams(10, 30, 300, 0.9, 25, 7).validate()
        with pytest.raises(ValueError):
            GeneratorParams(10, 30, 300, 0.02, 99, 7).validate()


class TestVelocityFeatures:
    def test_strictly_past_no_future_influence(self):
        """The leakage guard: append future rows, past features must not move."""
        frame = generate(SMALL)
        cutoff = frame["ts"].quantile(0.6)
        past = frame[frame["ts"] <= cutoff].copy()

        full_feats = velocity_features(frame, (1, 24))
        past_feats = velocity_features(past, (1, 24))

        merged = past_feats.merge(
            full_feats[["txn_id", "vel_cnt_1h", "vel_cnt_24h", "vel_amt_24h"]],
            on="txn_id", suffixes=("_solo", "_full"))
        assert (merged["vel_cnt_1h_solo"] == merged["vel_cnt_1h_full"]).all()
        assert (merged["vel_cnt_24h_solo"] == merged["vel_cnt_24h_full"]).all()
        assert np.allclose(merged["vel_amt_24h_solo"], merged["vel_amt_24h_full"])

    def test_burst_counts_by_hand(self):
        ts = pd.to_datetime([
            "2025-09-01 10:00:00", "2025-09-01 10:05:00",
            "2025-09-01 10:10:00", "2025-09-01 11:30:00"])
        frame = pd.DataFrame({
            "txn_id": [0, 1, 2, 3], "customer_id": 1, "ts": ts,
            "amount": [10.0, 20.0, 30.0, 40.0]})
        out = velocity_features(frame, (1,)).sort_values("txn_id")
        assert out["vel_cnt_1h"].tolist() == [0, 1, 2, 0]
        assert out["vel_amt_1h"].tolist() == [0.0, 10.0, 30.0, 0.0]

    def test_equal_timestamps_are_not_past(self):
        ts = pd.to_datetime(["2025-09-01 10:00:00"] * 3)
        frame = pd.DataFrame({
            "txn_id": [0, 1, 2], "customer_id": 1, "ts": ts,
            "amount": [5.0, 6.0, 7.0]})
        out = velocity_features(frame, (1,))
        assert out["vel_cnt_1h"].tolist() == [0, 0, 0]


class TestCategoryRiskAndSplit:
    def test_risk_fitted_on_train_only(self):
        frame = velocity_features(generate(SMALL), (1,))
        train, valid, test, drift = split_by_day(frame, 15, 20, 25)
        risk, prior = fit_category_risk(train, 20.0)
        assert set(risk) <= set(range(len(CATEGORIES)))
        assert 0.0 <= prior <= 1.0
        applied = apply_features(test, risk, prior)
        assert applied["cat_risk"].notna().all()

    def test_split_is_disjoint_and_ordered(self):
        frame = generate(SMALL)
        train, valid, test, drift = split_by_day(frame, 15, 20, 25)
        assert train["day"].max() <= 15 < valid["day"].min()
        assert valid["day"].max() <= 20 < test["day"].min()
        assert test["day"].max() <= 25 < drift["day"].min()
        assert len(train) + len(valid) + len(test) + len(drift) == len(frame)

    def test_bad_split_rejected(self):
        with pytest.raises(ValueError):
            split_by_day(generate(SMALL), 20, 15, 25)


class TestThresholdOptimizer:
    def test_toy_case_hand_computable(self):
        """Four transactions, review cost 10.

        scores  labels  amounts
        0.9     1       100
        0.8     0       50
        0.3     1       40
        0.1     0       20

        t=0.5: flag 2 (review 20), miss the 40 fraud -> cost 60
        t=0.2: flag 3 (review 30), miss nothing      -> cost 30
        The optimizer must land at or below 0.3 and report cost 30.
        """
        scores = np.array([0.9, 0.8, 0.3, 0.1])
        labels = np.array([1, 0, 1, 0])
        amounts = np.array([100.0, 50.0, 40.0, 20.0])
        best, curve = optimize(scores, labels, amounts, review_cost=10.0,
                               grid_points=99)
        assert best.total_cost_usd == 30.0
        assert best.threshold <= 0.3
        assert best.n_missed_fraud == 0
        assert len(curve) == 99

    def test_expensive_reviews_raise_threshold(self):
        rng = np.random.default_rng(3)
        labels = (rng.random(4000) < 0.05).astype(int)
        scores = np.clip(labels * 0.6 + rng.random(4000) * 0.5, 0, 1)
        amounts = rng.uniform(20, 200, 4000)
        cheap, _ = optimize(scores, labels, amounts, review_cost=5.0)
        pricey, _ = optimize(scores, labels, amounts, review_cost=300.0)
        assert pricey.threshold > cheap.threshold

    def test_cost_report_fields(self):
        rep = cost_at_threshold(np.array([0.9, 0.1]), np.array([1, 1]),
                                np.array([100.0, 30.0]), 0.5, review_cost=10.0)
        assert rep.n_flagged == 1
        assert rep.n_missed_fraud == 1
        assert rep.missed_fraud_usd == 30.0
        assert rep.total_cost_usd == 40.0
        assert rep.recall == 0.5

    def test_f1_threshold_in_grid(self):
        rng = np.random.default_rng(4)
        labels = (rng.random(1000) < 0.1).astype(int)
        scores = np.clip(labels * 0.5 + rng.random(1000) * 0.6, 0, 1)
        t = f1_optimal_threshold(scores, labels)
        assert 0.0 < t < 1.0

    def test_misaligned_inputs_rejected(self):
        with pytest.raises(ValueError):
            cost_at_threshold(np.zeros(3), np.zeros(2), np.zeros(3), 0.5, 10.0)
        with pytest.raises(ValueError):
            optimize(np.zeros(3), np.zeros(3), np.zeros(3), 10.0, grid_points=2)


class TestDriftMonitor:
    def test_psi_zero_for_identical(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=5000)
        assert psi(x, x) < 1e-6

    def test_psi_catches_mean_shift(self):
        rng = np.random.default_rng(5)
        ref = rng.normal(0, 1, 5000)
        cur = rng.normal(1.2, 1, 5000)
        assert psi(ref, cur) > 0.25

    def test_psi_binary_feature_shift_visible(self):
        """Regression test for the quantile-bin collapse: a ten point shift
        in a binary feature must produce a nonzero PSI."""
        rng = np.random.default_rng(6)
        ref = (rng.random(20000) < 0.62).astype(float)
        cur = (rng.random(20000) < 0.52).astype(float)
        value = psi(ref, cur)
        assert 0.02 < value < 0.2

    def test_check_drift_statuses_and_flag_canary(self):
        rng = np.random.default_rng(7)
        ref = pd.DataFrame({"f": rng.normal(0, 1, 4000)})
        same = pd.DataFrame({"f": rng.normal(0, 1, 4000)})
        moved = pd.DataFrame({"f": rng.normal(2, 1, 4000)})
        ref_scores = rng.random(4000)
        stable = check_drift(ref, same, ["f"], ref_scores, rng.random(4000),
                             threshold=0.5, window_label="same")
        assert stable.status == "stable"
        shifted = check_drift(ref, moved, ["f"], ref_scores,
                              rng.random(4000) * 0.4,  # flag rate collapses
                              threshold=0.5, window_label="moved")
        assert shifted.status == "action"
        assert "f" in shifted.triggered_features
        assert "flag_rate" in shifted.triggered_features

    def test_psi_input_validation(self):
        with pytest.raises(ValueError):
            psi(np.ones(3), np.ones(100), n_bins=10)


class TestMetrics:
    def test_summarize_values(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        out = summarize(scores, labels)
        assert out["pr_auc"] == 1.0
        assert out["roc_auc"] == 1.0

    def test_single_class_rejected(self):
        with pytest.raises(ValueError):
            summarize(np.array([0.5, 0.6]), np.array([1, 1]))


class TestPipelineEndToEnd:
    def test_tiny_config_full_run(self, tmp_path):
        cfg = tmp_path / "tiny.yaml"
        cfg.write_text(f"""
data:
  n_customers: 150
  n_days: 24
  txns_per_day: 250
  fraud_rate: 0.03
  drift_start_day: 20
  seed: 3
  output_dir: {tmp_path}/generated
split:
  train_end_day: 12
  valid_end_day: 16
  test_end_day: 19
features:
  velocity_windows_hours: [1, 24]
  target_encode_smoothing: 20.0
model:
  seed: 3
  early_stopping_rounds: 10
  num_boost_round: 60
  learning_rate: 0.1
cost:
  review_cost_usd: 75.0
threshold:
  grid_points: 99
drift:
  psi_warn: 0.1
  psi_alert: 0.25
  n_bins: 10
artifacts_dir: {tmp_path}/artifacts
""")
        from frauddet.pipeline import run
        report = run(str(cfg))
        assert report["champion"] in {"logreg", "xgboost", "lightgbm"}
        assert report["threshold"]["cost_optimal"]["total_cost_usd"] > 0
        assert set(report["drift"]) == {"test_window", "drift_window"}
        art = tmp_path / "artifacts"
        assert (art / "eval_report.json").exists()
        assert (art / "cost_curve.csv").exists()
        assert (art / "model.pkl").exists()
        powerbi = art / "powerbi"
        for name in ("fact_scores.csv", "fact_daily_summary.csv", "dim_category.csv",
                     "dim_threshold.csv", "drift_history.csv"):
            assert (powerbi / name).exists(), name
        scores = pd.read_csv(powerbi / "fact_scores.csv")
        assert set(scores["window"]) == {"test", "drift"}
        saved = json.loads((art / "eval_report.json").read_text())
        assert saved["post_hoc_recall"]["test"]["n_fraud"] > 0
