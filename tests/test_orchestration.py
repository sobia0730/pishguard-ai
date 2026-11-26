from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DAG_PATH = ROOT / "orchestration/dags/phishguard_training_pipeline.py"


def test_airflow_dag_orchestrates_existing_dvc_stages_in_order():
    source = DAG_PATH.read_text(encoding="utf-8")
    expected_commands = [
        "dvc repro validate",
        "dvc repro preprocess",
        "dvc repro prepare_feast",
        "dvc repro train_candidate",
    ]
    positions = [source.index(command) for command in expected_commands]
    assert positions == sorted(positions)
    assert "on_failure_callback" in source
    assert '"PATH": PROJECT_PYTHON_DIR' in source
    assert "dvc status" in source
    assert "pytest -q" in source


def test_member_2_files_do_not_implement_member_3_serving_scope():
    member_2_files = [
        DAG_PATH,
        ROOT / ".github/workflows/ci.yml",
        ROOT / ".github/workflows/candidate-reproduction.yml",
    ]
    combined = "\n".join(path.read_text(encoding="utf-8").lower() for path in member_2_files)
    forbidden = ("flask", "fastapi", "bentoml", "docker build", "kubectl", "prediction endpoint")
    assert not any(term in combined for term in forbidden)


def test_ci_and_manual_candidate_workflows_have_separate_permissions():
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    candidate_text = (ROOT / ".github/workflows/candidate-reproduction.yml").read_text(
        encoding="utf-8"
    )
    candidate = yaml.safe_load(candidate_text)

    assert ci["permissions"] == {"contents": "read"}
    assert candidate["permissions"] == {"contents": "read"}
    assert "workflow_dispatch" in candidate_text
    assert "environment: candidate-reproduction" in candidate_text
    assert "model_evaluation.json" not in candidate_text
    assert "src.models.tracking" not in candidate_text
    assert set(ci["jobs"]) == {"quality"}
    assert set(candidate["jobs"]) == {"reproduce_candidate"}
