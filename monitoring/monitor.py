from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def evaluate_drift_and_retraining_trigger(
    current_phishing_rate: float,
    baseline_phishing_rate: float = 0.25,
    max_drift_delta: float = 0.15,
    current_error_count: int = 0,
    max_error_count: int = 5,
) -> dict[str, Any]:
    drift_delta = round(abs(current_phishing_rate - baseline_phishing_rate), 4)
    drift_detected = drift_delta > max_drift_delta
    error_threshold_breached = current_error_count > max_error_count
    should_retrain = drift_detected or error_threshold_breached

    reasons: list[str] = []
    if drift_detected:
        reasons.append(f"phishing_rate_drift_delta={drift_delta} > {max_drift_delta}")
    if error_threshold_breached:
        reasons.append(f"error_count={current_error_count} > {max_error_count}")

    return {
        "model_version": "phishguard-candidate-b659ea18ba9d",
        "current_phishing_rate": current_phishing_rate,
        "baseline_phishing_rate": baseline_phishing_rate,
        "drift_delta": drift_delta,
        "drift_detected": drift_detected,
        "error_threshold_breached": error_threshold_breached,
        "retraining_recommended": should_retrain,
        "reasons": reasons,
    }


if __name__ == "__main__":
    report = evaluate_drift_and_retraining_trigger(current_phishing_rate=0.52)
    Path("reports").mkdir(parents=True, exist_ok=True)
    out_path = Path("reports/monitoring_drift_check.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
