"""Measured performance evidence: batch scoring throughput and feature
build timing, pandas vs Spark. Writes benchmark/results/results.json.

Run: PYTHONPATH=src python3 benchmark/run_benchmark.py
"""

import json
import pickle
import time
from pathlib import Path

import pandas as pd

from frauddet.config import Config
from frauddet.data.generator import GeneratorParams, generate
from frauddet.features.build import apply_features, fit_category_risk, velocity_features

RESULTS = Path(__file__).parent / "results" / "results.json"


def main() -> None:
    cfg = Config.load(None)
    d = cfg.section("data")
    params = GeneratorParams(
        n_customers=int(d["n_customers"]), n_days=int(d["n_days"]),
        txns_per_day=int(d["txns_per_day"]), fraud_rate=float(d["fraud_rate"]),
        drift_start_day=int(d["drift_start_day"]), seed=int(d["seed"]))

    out: dict = {}
    t0 = time.perf_counter()
    frame = generate(params)
    out["generate_seconds"] = round(time.perf_counter() - t0, 2)
    out["n_rows"] = len(frame)

    t0 = time.perf_counter()
    feats = velocity_features(frame, (1, 24))
    pandas_seconds = time.perf_counter() - t0
    out["feature_build_pandas_seconds"] = round(pandas_seconds, 2)

    try:
        from frauddet.spark.features_job import build_session, velocity_features_spark
        spark = build_session("frauddet-benchmark")
        sdf = spark.createDataFrame(frame[["txn_id", "customer_id", "ts", "amount"]])
        t0 = time.perf_counter()
        velocity_features_spark(sdf, (1, 24)).write.mode("overwrite").parquet(
            "/tmp/frauddet_bench_features")
        out["feature_build_spark_local_seconds"] = round(time.perf_counter() - t0, 2)
        spark.stop()
        out["spark_note"] = ("local[*] single machine; Spark pays JVM and shuffle "
                             "overhead here and wins only at data sizes pandas "
                             "cannot hold, which is the point of keeping both")
    except Exception as exc:  # pragma: no cover
        out["feature_build_spark_local_seconds"] = None
        out["spark_note"] = f"spark unavailable: {exc}"

    model_path = Path("artifacts/model.pkl")
    if model_path.exists():
        with open(model_path, "rb") as fh:
            bundle = pickle.load(fh)
        model = bundle["model"]
        cat_risk, prior = bundle["cat_risk"], bundle["prior"]
        cols = bundle["feature_columns"]
        scored = apply_features(feats, cat_risk, prior)
        t0 = time.perf_counter()
        model.predict_proba(scored[cols])
        elapsed = time.perf_counter() - t0
        out["batch_scoring_rows"] = len(scored)
        out["batch_scoring_seconds"] = round(elapsed, 3)
        out["batch_scoring_rows_per_second"] = int(len(scored) / elapsed)
    else:
        out["batch_scoring_note"] = "run the pipeline first to produce artifacts/model.pkl"

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
