# Member 2 orchestration

The Airflow DAG in `dags/phishguard_training_pipeline.py` orchestrates the
existing DVC stages in this order:

1. pull the raw DVC-tracked dataset from the configured remote;
2. validate the raw records;
3. preprocess and split by registered domain;
4. prepare the Feast Parquet snapshot;
5. train the validation-only candidate; and
6. verify DVC status and run the test suite.

The DAG does not evaluate the reserved test split, promote a model, start a
prediction service, or deploy application infrastructure. Those actions are
outside the Member 2 boundary.

## Requirements

- Use Python 3.11 for the project and Airflow environment.
- Install project dependencies from `requirements-dev.txt`.
- Install Airflow separately using the constraint file that matches the
  selected Airflow and Python versions. Airflow is best run through its
  official Docker Compose image or on Linux/WSL; native Windows execution is
  not supported by Apache Airflow.
- Configure DagsHub credentials locally. Never commit a token or
  `.dvc/config.local`.

## Environment variables

| Variable | Required | Meaning |
| --- | --- | --- |
| `PHISHGUARD_PROJECT_ROOT` | Yes | Absolute path to the repository checkout used by Airflow. |
| `PHISHGUARD_PYTHON` | Recommended | Absolute path to the project virtual environment's Python executable. Defaults to the scheduler's Python. |
| `PHISHGUARD_DVC_REMOTE` | No | DVC remote name. Defaults to `dagshub`. |

The DAG prepends the directory containing `PHISHGUARD_PYTHON` to `PATH`.
This is required because DVC stage commands use `python`; without the PATH
guard, DVC could run a different machine-wide interpreter and dependency set.

DagsHub authentication belongs in DVC's local configuration or the secret
backend used by the Airflow deployment. The DAG passes only the remote name;
it does not contain usernames or tokens.

Example local DVC setup, entered in a private terminal:

```bash
python -m dvc remote modify --local dagshub auth basic
python -m dvc remote modify --local dagshub user YOUR_DAGSHUB_USERNAME
python -m dvc remote modify --local dagshub password YOUR_DAGSHUB_TOKEN
python -m dvc pull -r dagshub data/raw/url_features_extracted1.csv.dvc
```

The raw input is pulled first and downstream artifacts are reproduced from it.
This avoids treating a missing derived cache object as a substitute for a
pipeline run.

## Airflow setup

Point Airflow at the repository DAG directory and set the variables before
starting the scheduler:

```bash
export AIRFLOW__CORE__DAGS_FOLDER=/absolute/path/to/pishguard-ai/orchestration/dags
export PHISHGUARD_PROJECT_ROOT=/absolute/path/to/pishguard-ai
export PHISHGUARD_PYTHON=/absolute/path/to/pishguard-ai/.venv/bin/python
export PHISHGUARD_DVC_REMOTE=dagshub
airflow dags list
airflow dags test phishguard_candidate_pipeline 2026-11-26
```

On Windows through WSL, use Linux paths. In GitHub Actions, credentials are
provided only to the manual candidate-reproduction environment.

## Failure behavior

Each task has one retry after five minutes. A final failure records the DAG,
task, run, attempt, Airflow log URL, and exception. Credential values are not
added to the log message. Downstream tasks do not run after an upstream
failure.
