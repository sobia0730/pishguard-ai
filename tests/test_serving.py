from __future__ import annotations

from serving.app import app


def test_health_and_model_info_endpoints() -> None:
    client = app.test_client()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data["status"] == "ok"
    assert health_data["model_loaded"] is True
    assert health_data["model_version"] == "phishguard-candidate-b659ea18ba9d"

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    info_data = info_resp.get_json()
    assert info_data["model_name"] == "random_forest"
    assert info_data["model_version"] == "phishguard-candidate-b659ea18ba9d"
    assert info_data["feature_count"] == 10


def test_predict_valid_and_invalid() -> None:
    client = app.test_client()

    ok_resp = client.post("/predict", json={"url": "http://192.168.1.1/login/verify-account"})
    assert ok_resp.status_code == 200
    ok_data = ok_resp.get_json()
    assert ok_data["prediction"] in {"phishing", "legitimate"}
    assert len(ok_data["features"]) == 10
    assert "latency_ms" in ok_data

    bad_resp = client.post("/predict", json={"url": ""})
    assert bad_resp.status_code == 400


def test_metrics_endpoint() -> None:
    client = app.test_client()
    client.post("/predict", json={"url": "https://example.com"})
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "phishguard_requests_total" in body
    assert "phishguard_predictions_total" in body
    assert "phishguard_inference_avg_latency_ms" in body
