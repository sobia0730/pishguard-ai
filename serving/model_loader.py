from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features.preprocessing import extract_url_features

DEFAULT_FEATURES = [
    "url_length",
    "domain_length",
    "dot_count",
    "hyphen_count",
    "digit_count",
    "subdomain_count",
    "has_ip_address",
    "is_https",
    "has_at_symbol",
    "suspicious_keyword_count",
]


class PhishGuardModelService:
    def __init__(
        self,
        model_path: str | Path = "models/candidates/candidate.joblib",
        validation_report_path: str | Path = "reports/candidate_validation.json",
    ) -> None:
        self.model_path = Path(model_path)
        self.validation_report_path = Path(validation_report_path)

        artifact = joblib.load(self.model_path)
        report: dict[str, Any] = {}
        if self.validation_report_path.exists():
            report = json.loads(self.validation_report_path.read_text(encoding="utf-8"))

        selected = report.get("selected_model", {})

        if isinstance(artifact, dict):
            self.pipeline = artifact["pipeline"]
            self.model_version = artifact.get(
                "model_version",
                selected.get("model_version", "phishguard-candidate-unknown"),
            )
            self.model_name = artifact.get("model_name", selected.get("model_name", "random_forest"))
            self.feature_order = list(
                artifact.get("feature_order", selected.get("feature_order", DEFAULT_FEATURES))
            )
            self.threshold = float(artifact.get("threshold", selected.get("threshold", 0.005)))
            raw_labels = artifact.get(
                "label_names",
                selected.get("label_names", {"0": "legitimate", "1": "phishing"}),
            )
        else:
            self.pipeline = artifact
            self.model_version = selected.get("model_version", "phishguard-candidate-unknown")
            self.model_name = selected.get("model_name", "random_forest")
            self.feature_order = list(selected.get("feature_order", DEFAULT_FEATURES))
            self.threshold = float(selected.get("threshold", 0.005))
            raw_labels = selected.get("label_names", {"0": "legitimate", "1": "phishing"})

        override = os.environ.get("PHISHGUARD_THRESHOLD")
        if override:
            value = float(override)
            if not 0.0 < value < 1.0:
                raise ValueError("PHISHGUARD_THRESHOLD must be between 0 and 1.")
            self.threshold = value

        self.label_names = {int(k): str(v) for k, v in raw_labels.items()}

    def predict_url(self, url: str) -> dict[str, Any]:
        cleaned_url = (url or "").strip()
        if not cleaned_url:
            raise ValueError("URL must be a non-empty string.")

        raw_features = extract_url_features(cleaned_url)
        row = {col: int(raw_features.get(col, 0)) for col in self.feature_order}
        features_df = pd.DataFrame([row], columns=self.feature_order)

        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba(features_df)[0]
            phishing_prob = float(probs[1]) if len(probs) > 1 else float(probs[0])
        else:
            pred_val = int(self.pipeline.predict(features_df)[0])
            phishing_prob = float(pred_val)

        label_id = 1 if phishing_prob >= self.threshold else 0
        label_name = self.label_names.get(label_id, "phishing" if label_id == 1 else "legitimate")

        return {
            "url": cleaned_url,
            "phishing_probability": round(phishing_prob, 6),
            "threshold": self.threshold,
            "label_id": label_id,
            "prediction": label_name,
            "is_phishing": label_id == 1,
            "model_version": self.model_version,
            "model_name": self.model_name,
            "features": row,
        }