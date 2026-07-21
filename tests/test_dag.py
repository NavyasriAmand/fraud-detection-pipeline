"""The DAG file must import cleanly and wire the expected task graph."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("airflow")

DAG_PATH = Path(__file__).resolve().parents[1] / "airflow_home" / "dags" / "fraud_pipeline_dag.py"


def _load_dag_module():
    spec = importlib.util.spec_from_file_location("fraud_pipeline_dag", DAG_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fraud_pipeline_dag"] = module
    spec.loader.exec_module(module)
    return module


def test_dag_loads_and_has_expected_structure():
    module = _load_dag_module()
    dag = module.dag
    assert dag.dag_id == "fraud_detection_pipeline"
    assert set(dag.task_ids) == {"run_pipeline", "drift_gate"}
    gate = dag.get_task("drift_gate")
    assert [t.task_id for t in gate.upstream_list] == ["run_pipeline"]
    assert dag.schedule == "0 5 * * *" or str(dag.schedule_interval) == "0 5 * * *"
