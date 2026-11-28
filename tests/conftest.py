from pathlib import Path

import pytest

import serving.app as serving_app

MODEL_FILE = Path("models/phishguard_v1.joblib")


class FakeModelService:
    model_name = "random_forest"
    model_version = "phishguard-candidate-b659ea18ba9d"
    threshold = 0.5
    feature_order = [f"f{i}" for i in range(1, 11)]
    label_names = {0: "legitimate", 1: "phishing"}

    def predict_url(self, url: str) -> dict:
        is_phishing = "login" in url or "192.168" in url
        return {
            "url": url,
            "is_phishing": is_phishing,
            "prediction": "phishing" if is_phishing else "legitimate",
            "probability": 0.9 if is_phishing else 0.1,
            "threshold": self.threshold,
            "model_version": self.model_version,
            "features": {name: 0 for name in self.feature_order},
        }


@pytest.fixture(autouse=True)
def use_fake_model_when_artifact_missing(monkeypatch):
    if not MODEL_FILE.exists():
        monkeypatch.setattr(serving_app, "MODEL_SERVICE", FakeModelService())
        monkeypatch.setattr(serving_app, "MODEL_LOAD_ERROR", None)