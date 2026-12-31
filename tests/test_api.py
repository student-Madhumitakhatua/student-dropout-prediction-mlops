"""Integration tests for FastAPI endpoints, Pydantic validation, and response format."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main as api_main


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide a TestClient with prediction/feedback logging redirected to a temp dir."""
    pred_log = tmp_path / "predictions_log.jsonl"
    fb_log = tmp_path / "feedback_log.jsonl"

    orig_log_pred = api_main.log_prediction_event
    orig_log_fb = api_main.log_feedback_event

    def _tmp_log_pred(features, prediction_result, prediction_id=None, log_path=None):
        return orig_log_pred(features, prediction_result, prediction_id=prediction_id, log_path=pred_log)

    def _tmp_log_fb(prediction_id, actual_label, log_path=None):
        return orig_log_fb(prediction_id, actual_label, log_path=fb_log)

    monkeypatch.setattr(api_main, "log_prediction_event", _tmp_log_pred)
    monkeypatch.setattr(api_main, "log_feedback_event", _tmp_log_fb)

    with TestClient(api_main.app) as tc:
        yield tc


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert "uptime_seconds" in body


def test_model_info_endpoint(client: TestClient) -> None:
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["classes"] == ["Dropout", "Enrolled", "Graduate"]
    assert body["validation_metrics"] is not None
    assert body["test_metrics"] is not None


def test_predict_endpoint_valid_payload(client: TestClient, sample_student_payload: dict) -> None:
    resp = client.post("/predict", json=sample_student_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction_id" in body and len(body["prediction_id"]) >= 8
    assert body["predicted_class"] in {"Dropout", "Enrolled", "Graduate"}
    assert set(body["probabilities"].keys()) == {"Dropout", "Enrolled", "Graduate"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.02
    assert body["dropout_risk_level"] in {"Low", "Medium", "High"}
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_endpoint_rejects_invalid_input(client: TestClient, sample_student_payload: dict) -> None:
    bad_payload = dict(sample_student_payload)
    bad_payload["Age at enrollment"] = 5  # below minimum bound ge=15
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422

    missing_payload = dict(sample_student_payload)
    missing_payload.pop("Tuition fees up to date")
    resp2 = client.post("/predict", json=missing_payload)
    assert resp2.status_code == 422


def test_predict_batch_endpoint(
    client: TestClient,
    sample_student_payload: dict,
    at_risk_student_payload: dict,
) -> None:
    resp = client.post(
        "/predict/batch",
        json={"students": [sample_student_payload, at_risk_student_payload]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_feedback_endpoint(client: TestClient, sample_student_payload: dict) -> None:
    pred_resp = client.post("/predict", json=sample_student_payload)
    pid = pred_resp.json()["prediction_id"]

    fb_resp = client.post("/feedback", json={"prediction_id": pid, "actual_label": "Graduate"})
    assert fb_resp.status_code == 200
    assert fb_resp.json()["status"] == "recorded"

    bad_fb = client.post("/feedback", json={"prediction_id": pid, "actual_label": "Unknown"})
    assert bad_fb.status_code == 422
