"""Parity between the pandas reference feature build and the Spark job.

Same rows in, same velocity features out, exactly. If these two ever
disagree, one of them is silently corrupting training data at scale.
"""

import numpy as np
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from frauddet.data.generator import GeneratorParams, generate  # noqa: E402
from frauddet.features.build import velocity_features  # noqa: E402
from frauddet.spark.features_job import build_session, velocity_features_spark  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    session = build_session("frauddet-parity-test")
    yield session
    session.stop()


def test_velocity_parity_pandas_vs_spark(spark):
    frame = generate(GeneratorParams(300, 40, 400, 0.02, 35, seed=11))
    windows = (1, 24)

    pandas_out = velocity_features(frame, windows).sort_values("txn_id")

    sdf = spark.createDataFrame(frame[["txn_id", "customer_id", "ts", "amount"]])
    spark_out = (velocity_features_spark(sdf, windows)
                 .toPandas().sort_values("txn_id"))

    merged = pandas_out.merge(spark_out, on="txn_id", suffixes=("_pd", "_sp"))
    for w in windows:
        cnt_diff = (merged[f"vel_cnt_{w}h_pd"] != merged[f"vel_cnt_{w}h_sp"])
        amt_diff = ~np.isclose(merged[f"vel_amt_{w}h_pd"], merged[f"vel_amt_{w}h_sp"],
                               atol=0.01)
        assert cnt_diff.sum() == 0, (
            f"vel_cnt_{w}h mismatch on {cnt_diff.sum()} of {len(merged)} rows; "
            f"sample txn_ids: {merged[cnt_diff].txn_id.head(5).tolist()}")
        assert amt_diff.sum() == 0, f"vel_amt_{w}h mismatch on {amt_diff.sum()} rows"

    mins_diff = ~np.isclose(merged["mins_since_prev_pd"], merged["mins_since_prev_sp"],
                            atol=1.0 / 60)
    assert mins_diff.sum() == 0, f"mins_since_prev mismatch on {mins_diff.sum()} rows"
