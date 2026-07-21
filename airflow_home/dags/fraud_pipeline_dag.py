"""Daily fraud pipeline DAG.

Deliberately two tasks, not seven. The pipeline stages share large frames
in memory; splitting each stage into its own task would serialize a
quarter million rows to disk between operators for no local benefit. In
production, where stages read and write warehouse tables anyway, the same
functions in frauddet.pipeline decompose naturally into one task each.

The drift gate is separate on purpose: it fails loudly on "action"
status, and a red DAG run is the alert channel nobody can ignore.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.python import PythonOperator

from airflow import DAG

DEFAULT_ARGS = {
    "owner": "fraud-ml",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}


def _run_stage(stage: str, **_context) -> None:
    """One process per task keeps stages restartable; the pipeline module
    is cheap to import and the config decides all paths."""
    from frauddet.logging_config import configure_logging
    from frauddet.pipeline import run

    configure_logging()
    if stage == "full":
        run(None)


def _check_drift_gate(**_context) -> None:
    artifacts = Path("artifacts")
    report = json.loads((artifacts / "eval_report.json").read_text())
    status = report["drift"]["drift_window"]["status"]
    if status == "action":
        raise RuntimeError(f"drift status is {status}: retrain before next scoring run")


with DAG(
    dag_id="fraud_detection_pipeline",
    description="Generate, featurize, train, threshold, score, monitor, export",
    start_date=datetime(2025, 9, 1),
    schedule="0 5 * * *",
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["fraud", "ml"],
) as dag:
    run_pipeline = PythonOperator(
        task_id="run_pipeline",
        python_callable=_run_stage,
        op_kwargs={"stage": "full"},
    )
    drift_gate = PythonOperator(
        task_id="drift_gate",
        python_callable=_check_drift_gate,
    )
    run_pipeline >> drift_gate
