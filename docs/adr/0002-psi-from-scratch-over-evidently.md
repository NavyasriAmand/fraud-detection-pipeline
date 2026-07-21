# ADR 0002: Build the drift monitor from scratch instead of using Evidently

Date: 2026-07-21
Status: accepted

## Context

The pipeline needs to notice, without labels, when serving data stops
resembling training data. Evidently and similar libraries produce rich
drift reports. This pipeline needs exactly two statistics: PSI on
features and score, and an operating flag rate, evaluated in a scoring
image that should stay small and auditable.

## Decision

Implement PSI directly (about forty lines including binning edge cases)
plus a flag-rate canary, with conventional 0.1 warning and 0.25 action
thresholds, configurable in config/default.yaml.

## Consequences

- The scoring image carries no extra dependency tree, and every number
  in a drift report can be traced to arithmetic in one short module.
- Writing the binning by hand surfaced a real failure mode that a
  library would have hidden behind defaults: quantile edges collapse on
  binary features and score a ten point card-present shift as exactly
  0.0 PSI. Low-cardinality features are now compared as exact-value
  categories, and a regression test pins the fix.
- The flag-rate canary exists because population PSI is structurally
  blind to drift confined to the 1.4 percent fraud minority; the share
  of traffic crossing the operating threshold is the label-free signal
  for the class that matters.
- Cost: no prebuilt dashboards or statistical tests beyond PSI. The
  drift_history.csv export feeds Power BI instead.

## Boring choices, made deliberately

Batch scoring over a real-time API (the reporting story this pipeline
serves is daily), parquet over a database for local artifacts, and
PythonOperator over custom Airflow operators. Standard tools where the
problem is standard.
