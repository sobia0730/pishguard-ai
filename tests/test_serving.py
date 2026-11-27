from __future__ import annotations

from serving.app import app


def test_health_endpoint() -> None:
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "phishguard-candidate-b659ea18ba9d"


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
