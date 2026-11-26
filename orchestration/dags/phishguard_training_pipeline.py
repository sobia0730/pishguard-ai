"""Airflow DAG for the validation-only PhishGuard candidate pipeline.

This DAG orchestrates the existing DVC stages. It deliberately does not run
the final holdout evaluation or perform model promotion.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(os.environ.get("PHISHGUARD_PROJECT_ROOT", Path.cwd())).resolve()
PYTHON_BIN = os.environ.get("PHISHGUARD_PYTHON", sys.executable)
DVC_REMOTE = os.environ.get("PHISHGUARD_DVC_REMOTE", "dagshub")
PROJECT_PYTHON_DIR = str(Path(PYTHON_BIN).expanduser().resolve().parent)

COMMON_ENV = {
    "DVC_REMOTE": DVC_REMOTE,
    "PATH": PROJECT_PYTHON_DIR + os.pathsep + os.environ.get("PATH", ""),
    "PYTHON_BIN": PYTHON_BIN,
    "PYTHONUNBUFFERED": "1",
}


def report_failure(context: dict) -> None:
    """Write useful failure metadata without logging credentials."""
    task_instance = context.get("task_instance")
    LOGGER.error(
        "PhishGuard task failed: dag_id=%s task_id=%s run_id=%s try=%s log_url=%s exception=%r",
        getattr(task_instance, "dag_id", "unknown"),
        getattr(task_instance, "task_id", "unknown"),
        getattr(task_instance, "run_id", "unknown"),
        getattr(task_instance, "try_number", "unknown"),
        getattr(task_instance, "log_url", "unavailable"),
        context.get("exception"),
    )


DEFAULT_ARGS = {
    "owner": "member-2",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "on_failure_callback": report_failure,
}


with DAG(
    dag_id="phishguard_candidate_pipeline",
    description="DVC validation, preprocessing, Feast preparation, and candidate training",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    default_args=DEFAULT_ARGS,
    max_active_runs=1,
    tags=["phishguard", "dvc", "candidate"],
) as dag:
    pull_source_data = BashOperator(
        task_id="pull_source_data",
        bash_command=(
            '"$PYTHON_BIN" -m dvc pull -r "$DVC_REMOTE" '
            "data/raw/url_features_extracted1.csv.dvc"
        ),
        cwd=str(PROJECT_ROOT),
        env=COMMON_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=30),
    )

    validate = BashOperator(
        task_id="validate",
        bash_command='"$PYTHON_BIN" -m dvc repro validate',
        cwd=str(PROJECT_ROOT),
        env=COMMON_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=30),
    )

    preprocess = BashOperator(
        task_id="preprocess",
        bash_command='"$PYTHON_BIN" -m dvc repro preprocess',
        cwd=str(PROJECT_ROOT),
        env=COMMON_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=45),
    )

    prepare_feast = BashOperator(
        task_id="prepare_feast",
        bash_command='"$PYTHON_BIN" -m dvc repro prepare_feast',
        cwd=str(PROJECT_ROOT),
        env=COMMON_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=45),
    )

    train_candidate = BashOperator(
        task_id="train_candidate",
        bash_command='"$PYTHON_BIN" -m dvc repro train_candidate',
        cwd=str(PROJECT_ROOT),
        env=COMMON_ENV,
        append_env=True,
        execution_timeout=timedelta(hours=2),
    )

    verify_pipeline = BashOperator(
        task_id="verify_pipeline",
        bash_command='"$PYTHON_BIN" -m dvc status && "$PYTHON_BIN" -m pytest -q',
        cwd=str(PROJECT_ROOT),
        env=COMMON_ENV,
        append_env=True,
        execution_timeout=timedelta(minutes=30),
    )

    (
        pull_source_data
        >> validate
        >> preprocess
        >> prepare_feast
        >> train_candidate
        >> verify_pipeline
    )
