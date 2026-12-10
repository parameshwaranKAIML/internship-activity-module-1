"""Automated tests for SmartGuard AI Flask backend and SQLite integration."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app


@pytest.fixture()
def client(tmp_path: Path):
    """Create a Flask test client backed by an isolated temporary SQLite DB."""
    db_file = tmp_path / "test_smartguard.db"
    flask_app = create_app({"TESTING": True, "DB_PATH": str(db_file)})
    return flask_app.test_client(), db_file, flask_app


def test_health_endpoint_startup(client) -> None:
    test_client, _, _ = client
    resp = test_client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
    assert data["database_ready"] is True
    assert data["engines"] == {"email": True, "sms": True, "url": True}


def test_analyze_email_sms_url_endpoints(client) -> None:
    test_client, _, _ = client

    email_resp = test_client.post(
        "/api/analyze/email",
        json={
            "subject": "Urgent Account Verification",
            "sender": "alert@example.com",
            "body": "Click https://bit.ly/verify-now to claim your $500 reward!",
        },
    )
    assert email_resp.status_code == 200
    email_data = email_resp.get_json()
    assert email_data["input_type"] == "email"
    assert email_data["prediction"] in {"legitimate", "spam"}
    assert email_data["risk_category"] in {"Low", "Medium", "High", "Uncertain"}
    assert 0.0 <= email_data["risk_score"] <= 100.0
    assert isinstance(email_data["explanation"], dict)
    assert email_data["detection_id"] is not None

    sms_resp = test_client.post(
        "/api/analyze/sms",
        json={"message": "Hey, are we still meeting for lunch at 1pm?"},
    )
    assert sms_resp.status_code == 200
    sms_data = sms_resp.get_json()
    assert sms_data["input_type"] == "sms"
    assert sms_data["prediction"] in {"ham", "spam"}

    url_resp = test_client.post(
        "/api/analyze/url",
        json={"url": "http://192.168.1.50/login/verify"},
    )
    assert url_resp.status_code == 200
    url_data = url_resp.get_json()
    assert url_data["input_type"] == "url"
    assert url_data["prediction"] in {"legitimate", "phishing"}


def test_invalid_empty_and_malformed_requests(client) -> None:
    test_client, _, _ = client

    # Malformed JSON
    bad_json = test_client.post(
        "/api/analyze/sms",
        data="{bad json",
        content_type="application/json",
    )
    assert bad_json.status_code == 400
    assert "error" in bad_json.get_json()

    # Empty & missing fields
    assert test_client.post("/api/analyze/email", json={"subject": "", "body": "   "}).status_code == 400
    assert test_client.post("/api/analyze/sms", json={}).status_code == 400
    assert test_client.post("/api/analyze/sms", json={"message": "   "}).status_code == 400
    assert test_client.post("/api/analyze/sms", json={"message": 123}).status_code == 400
    assert test_client.post("/api/analyze/url", json={"url": ""}).status_code == 400
    assert test_client.post("/api/analyze/url", json={"url": "x" * 3000}).status_code == 400


def test_database_history_privacy_and_feedback(client) -> None:
    test_client, db_file, _ = client
    secret_email_body = "CONFIDENTIAL_RAW_EMAIL_TOKEN_998877"
    secret_sms = "CONFIDENTIAL_RAW_SMS_TOKEN_112233"
    secret_url = "https://secret-domain-xyz-999.example.com/private"

    r1 = test_client.post("/api/analyze/email", json={"subject": "Hi", "body": secret_email_body})
    r2 = test_client.post("/api/analyze/sms", json={"message": secret_sms})
    r3 = test_client.post("/api/analyze/url", json={"url": secret_url})
    assert r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200

    # Privacy check: raw inputs must NEVER appear in SQLite
    conn = sqlite3.connect(str(db_file))
    rows = conn.execute("SELECT * FROM detection_history").fetchall()
    conn.close()
    assert len(rows) == 3
    serialized = str(rows)
    assert secret_email_body not in serialized
    assert secret_sms not in serialized
    assert secret_url not in serialized

    # History retrieval
    hist_resp = test_client.get("/api/history?limit=10")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.get_json()
    assert len(hist_data["history"]) == 3
    assert hist_data["summary"]["total_scans"] == 3

    # Feedback submission
    det_id = r1.get_json()["detection_id"]
    fb_resp = test_client.post("/api/feedback", json={"detection_id": det_id, "feedback": "correct"})
    assert fb_resp.status_code == 201
    assert fb_resp.get_json()["detection_id"] == det_id

    # Nonexistent detection_id
    bad_fb = test_client.post("/api/feedback", json={"detection_id": 999999, "feedback": "correct"})
    assert bad_fb.status_code == 404

    # History deletion
    del_resp = test_client.delete("/api/history")
    assert del_resp.status_code == 200
    assert del_resp.get_json()["deleted_count"] == 3


def test_metrics_endpoint_returns_seeded_metrics(client) -> None:
    test_client, _, _ = client
    resp = test_client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data["metrics"]) == 3
    assert "email" in data["evaluation_summary"]
    assert "sms" in data["evaluation_summary"]
    assert "url" in data["evaluation_summary"]


def test_models_loaded_once_not_per_request(client) -> None:
    test_client, _, _ = client
    with patch("joblib.load") as mock_load:
        r = test_client.post("/api/analyze/sms", json={"message": "Free prize claim now!"})
        assert r.status_code == 200
        assert mock_load.call_count == 0


def test_missing_models_handled_gracefully(tmp_path: Path) -> None:
    empty_models_dir = tmp_path / "missing_models"
    empty_models_dir.mkdir()
    db_file = tmp_path / "degraded.db"

    degraded_app = create_app(
        {"TESTING": True, "DB_PATH": str(db_file), "MODELS_DIR": str(empty_models_dir)}
    )
    degraded_client = degraded_app.test_client()

    health_resp = degraded_client.get("/api/health")
    assert health_resp.status_code == 503
    assert health_resp.get_json()["models_loaded"] is False

    pred_resp = degraded_client.post("/api/analyze/sms", json={"message": "hello"})
    assert pred_resp.status_code == 503
    body_text = pred_resp.get_data(as_text=True)
    assert "missing_models" not in body_text
    assert "Traceback" not in body_text
