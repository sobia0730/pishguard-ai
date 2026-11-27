from __future__ import annotations

import os
from typing import Any

from serving.model_loader import PhishGuardModelService

_MODEL_SERVICE: PhishGuardModelService | None = None


def get_service_instance() -> PhishGuardModelService:
    global _MODEL_SERVICE
    if _MODEL_SERVICE is None:
        _MODEL_SERVICE = PhishGuardModelService()
    return _MODEL_SERVICE


def bentoml_health() -> dict[str, Any]:
    svc = get_service_instance()
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": svc.model_name,
        "model_version": svc.model_version,
        "threshold": svc.threshold,
    }


def bentoml_predict(url: str) -> dict[str, Any]:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Invalid 'url'. Provide a non-empty URL string.")
    svc = get_service_instance()
    return svc.predict_url(url)


try:
    import bentoml  # type: ignore

    @bentoml.service(
        name="phishguard_bentoml_service",
        resources={"cpu": "1", "memory": "1Gi"},
        traffic={"timeout": 30},
    )
    class PhishGuardBentoService:
        def __init__(self) -> None:
            self.model_service = get_service_instance()

        @bentoml.api
        def health(self) -> dict[str, Any]:
            return bentoml_health()

        @bentoml.api
        def model_info(self) -> dict[str, Any]:
            return {
                "model_name": self.model_service.model_name,
                "model_version": self.model_service.model_version,
                "threshold": self.model_service.threshold,
                "feature_count": len(self.model_service.feature_order),
                "feature_order": self.model_service.feature_order,
                "label_names": self.model_service.label_names,
            }

        @bentoml.api
        def predict(self, url: str) -> dict[str, Any]:
            return bentoml_predict(url)

except ImportError:
    PhishGuardBentoService = None  # type: ignore[assignment,misc]


if __name__ == "__main__":
    print(bentoml_health())
    sample_url = os.environ.get("TEST_URL", "https://example.com")
    print(bentoml_predict(sample_url))
