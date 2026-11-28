from __future__ import annotations

import os
import time
from flask import Flask, jsonify, request

from serving.model_loader import PhishGuardModelService

app = Flask(__name__)

SERVICE_START_TIME = time.time()
MODEL_SERVICE: PhishGuardModelService | None = None
MODEL_LOAD_ERROR: str | None = None

REQUEST_COUNT = 0
PREDICTION_COUNTS = {"phishing": 0, "legitimate": 0}
ERROR_COUNT = 0
TOTAL_LATENCY_SECONDS = 0.0


def get_model_service() -> PhishGuardModelService:
    global MODEL_SERVICE, MODEL_LOAD_ERROR
    if MODEL_SERVICE is None and MODEL_LOAD_ERROR is None:
        try:
            MODEL_SERVICE = PhishGuardModelService()
        except Exception as exc:
            MODEL_LOAD_ERROR = str(exc)
            raise
    if MODEL_SERVICE is None:
        raise RuntimeError(MODEL_LOAD_ERROR or "Model service failed to initialize.")
    return MODEL_SERVICE


@app.get("/health")
def health() -> tuple:
    try:
        svc = get_model_service()
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_loaded": True,
                    "model_version": svc.model_version,
                    "threshold": svc.threshold,
                    "uptime_seconds": round(time.time() - SERVICE_START_TIME, 2),
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"status": "error", "model_loaded": False, "detail": str(exc)}), 500


@app.get("/model-info")
def model_info() -> tuple:
    try:
        svc = get_model_service()
        return (
            jsonify(
                {
                    "model_name": svc.model_name,
                    "model_version": svc.model_version,
                    "threshold": svc.threshold,
                    "feature_count": len(svc.feature_order),
                    "feature_order": svc.feature_order,
                    "label_names": svc.label_names,
                }
            ),
            200,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/metrics")
def metrics() -> tuple:
    avg_latency_ms = (TOTAL_LATENCY_SECONDS / REQUEST_COUNT * 1000.0) if REQUEST_COUNT > 0 else 0.0
    prometheus_lines = [
        "# HELP phishguard_requests_total Total HTTP requests handled by the serving API",
        "# TYPE phishguard_requests_total counter",
        f"phishguard_requests_total {REQUEST_COUNT}",
        "# HELP phishguard_errors_total Total failed or invalid requests",
        "# TYPE phishguard_errors_total counter",
        f"phishguard_errors_total {ERROR_COUNT}",
        "# HELP phishguard_predictions_total Predictions grouped by class",
        "# TYPE phishguard_predictions_total counter",
        f'phishguard_predictions_total{{label="phishing"}} {PREDICTION_COUNTS["phishing"]}',
        f'phishguard_predictions_total{{label="legitimate"}} {PREDICTION_COUNTS["legitimate"]}',
        "# HELP phishguard_inference_avg_latency_ms Average inference latency in milliseconds",
        "# TYPE phishguard_inference_avg_latency_ms gauge",
        f"phishguard_inference_avg_latency_ms {round(avg_latency_ms, 4)}",
    ]
    return ("\n".join(prometheus_lines) + "\n", 200, {"Content-Type": "text/plain; version=0.0.4; charset=utf-8"})


@app.post("/predict")
def predict() -> tuple:
    global REQUEST_COUNT, ERROR_COUNT, TOTAL_LATENCY_SECONDS

    start_time = time.perf_counter()
    REQUEST_COUNT += 1

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("url"), str) or not payload["url"].strip():
        ERROR_COUNT += 1
        TOTAL_LATENCY_SECONDS += time.perf_counter() - start_time
        return jsonify({"error": "Invalid payload. Provide JSON with a non-empty 'url' string."}), 400

    try:
        svc = get_model_service()
        result = svc.predict_url(payload["url"])
        elapsed = time.perf_counter() - start_time
        TOTAL_LATENCY_SECONDS += elapsed

        pred_key = "phishing" if result["is_phishing"] else "legitimate"
        PREDICTION_COUNTS[pred_key] += 1
        result["latency_ms"] = round(elapsed * 1000.0, 3)

        return jsonify(result), 200
    except Exception as exc:
        ERROR_COUNT += 1
        TOTAL_LATENCY_SECONDS += time.perf_counter() - start_time
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False) # nosec B104
