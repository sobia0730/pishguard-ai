import json
from pathlib import Path

import pytest

REPORT = Path("reports/candidate_validation.json")

pytestmark = pytest.mark.skipif(
    not REPORT.exists(), reason="candidate report not pulled from DVC"
)

MIN_RECALL = 0.99
MAX_FPR = 0.10
MIN_PR_AUC = 0.99


def _metrics() -> dict:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    name = report["selected_model"]["model_name"]
    return report["validation_comparison"][name]["validation"]


def test_candidate_recall_not_degraded() -> None:
    assert _metrics()["recall"] >= MIN_RECALL


def test_candidate_false_positive_rate_within_cap() -> None:
    assert _metrics()["false_positive_rate"] <= MAX_FPR


def test_candidate_pr_auc_not_degraded() -> None:
    assert _metrics()["pr_auc"] >= MIN_PR_AUC