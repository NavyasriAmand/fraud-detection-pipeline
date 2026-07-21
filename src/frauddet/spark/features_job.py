"""PySpark implementation of the velocity feature build.

The pandas build in features/build.py is the reference implementation and
is comfortable at a few hundred thousand rows. This job produces the same
strictly-past velocity features with Spark window functions for the scale
where pandas stops being an option (hundreds of millions of rows on EMR).

Parity with pandas is asserted by tests/test_spark_parity.py on a sample:
same rows in, same feature values out, within float tolerance. Window
semantics are the classic trap: rangeBetween bounds are inclusive on both
ends, so the strictly-past window (t - w, t) excludes the current row with
an upper bound of -1 (one second before t on the epoch-seconds axis) and
its lower bound is -w_seconds + 1.
"""

from __future__ import annotations

import argparse

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.window import Window


def build_session(app_name: str = "frauddet-features") -> SparkSession:
    return (SparkSession.builder.master("local[*]").appName(app_name)
            .config("spark.ui.enabled", "false")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.driver.extraJavaOptions",
                    "--add-exports=java.base/sun.nio.ch=ALL-UNNAMED")
            .getOrCreate())


def velocity_features_spark(df: DataFrame, windows_hours: tuple[int, ...]) -> DataFrame:
    df = df.withColumn("ts_sec", F.col("ts").cast("long"))
    base = Window.partitionBy("customer_id").orderBy("ts_sec")

    prev_ts = F.lag("ts_sec").over(base)
    cap = 7 * 24 * 60.0
    df = df.withColumn(
        "mins_since_prev",
        F.least(F.coalesce((F.col("ts_sec") - prev_ts) / 60.0, F.lit(cap)), F.lit(cap)))

    for w in windows_hours:
        seconds = w * 3600
        rng = base.rangeBetween(-(seconds - 1), -1)
        df = (df
              .withColumn(f"vel_cnt_{w}h",
                          F.coalesce(F.count("amount").over(rng), F.lit(0)))
              .withColumn(f"vel_amt_{w}h",
                          F.coalesce(F.sum("amount").over(rng), F.lit(0.0))))
    return df.drop("ts_sec")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build velocity features with Spark")
    parser.add_argument("--input", required=True, help="input transactions parquet")
    parser.add_argument("--output", required=True, help="output features parquet")
    parser.add_argument("--windows", default="1,24", help="comma-separated hours")
    args = parser.parse_args()

    windows = tuple(int(w) for w in args.windows.split(","))
    spark = build_session()
    df = spark.read.parquet(args.input)
    out = velocity_features_spark(df, windows)
    out.write.mode("overwrite").parquet(args.output)
    spark.stop()


if __name__ == "__main__":
    main()
