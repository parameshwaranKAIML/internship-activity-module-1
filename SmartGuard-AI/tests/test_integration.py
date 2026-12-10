"""Phase 8 integration, edge-case, security, and privacy tests for SmartGuard AI."""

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
    db_file = tmp_path / "integration.db"
    flask_app = create_app({"TESTING": True, "DB_PATH": str(db_file)})
    return flask_app.test_client(), db_file, flask_app


def test_edge_cases_empty_whitespace_and_long_inputs(client) -> None:
    test_client, _, _ = client

    # Empty & whitespace
    assert test_client.post("/api/analyze/email", json={"subject": " ", "body": " "}).status_code == 400
    assert test_client.post("/api/analyze/sms", json={"message": "\t\n "}).status_code == 400
    assert test_client.post("/api/analyze/url", json={"url": "   "}).status_code == 400

    # Oversized inputs
    assert test_client.post("/api/analyze/email", json={"subject": "a" * 501, "body": "ok"}).status_code == 400
    assert test_client.post("/api/analyze/email", json={"subject": "ok", "body": "a" * 100001}).status_code == 400
    assert test_client.post("/api/analyze/sms", json={"message": "a" * 5001}).status_code == 400
    assert test_client.post("/api/analyze/url", json={"url": "https://example.com/" + "a" * 2048}).status_code == 400

    # Valid long email (70,000 chars) succeeds
    long_resp = test_client.post("/api/analyze/email", json={"subject": "Report", "body": "hello " * 11000})
    assert long_resp.status_code == 200


def test_malformed_urls_and_no_outbound_network(client) -> None:
    test_client, _, _ = client
    malformed_urls = [
        "http://[invalid",
        "http://example.com:99999/bad",
        "://missing-scheme",
        "example.com/login?user=test",
    ]
    with patch("socket.create_connection", side_effect=AssertionError("Outbound network forbidden")):
        for u in malformed_urls:
            resp = test_client.post("/api/analyze/url", json={"url": u})
            assert resp.status_code == 200
            data = resp.get_json()
            assert data["prediction"] in {"legitimate", "phishing", "uncertain"}
            assert data["risk_category"] in {"Low", "Medium", "High", "Uncertain"}


def test_empty_history_repeated_scans_and_invalid_feedback(client) -> None:
    test_client, _, _ = client

    # Empty history
    h0 = test_client.get("/api/history")
    assert h0.status_code == 200
    assert h0.get_json()["history"] == []
    assert h0.get_json()["summary"]["total_scans"] == 0
    assert test_client.delete("/api/history").get_json()["deleted_count"] == 0

    # Repeated scans
    for _ in range(3):
        r = test_client.post("/api/analyze/sms", json={"message": "Call 0800123456 now for free prize!"})
        assert r.status_code == 200

    h3 = test_client.get("/api/history").get_json()
    assert h3["summary"]["total_scans"] == 3

    # Invalid feedback IDs
    assert test_client.post("/api/feedback", json={"detection_id": True, "feedback": "correct"}).status_code == 400
    assert test_client.post("/api/feedback", json={"detection_id": "1", "feedback": "correct"}).status_code == 400
    assert test_client.post("/api/feedback", json={"detection_id": 99999, "feedback": "correct"}).status_code == 404


def test_corrupted_models_handled_safely(tmp_path: Path) -> None:
    bad_models = tmp_path / "corrupt_models"
    bad_models.mkdir()
    for fname in ("email_pipeline.joblib", "sms_pipeline.joblib", "url_pipeline.joblib"):
        (bad_models / fname).write_bytes(b"not a valid joblib pickle")

    db_file = tmp_path / "corrupt.db"
    corrupt_app = create_app(
        {"TESTING": True, "DB_PATH": str(db_file), "MODELS_DIR": str(bad_models)}
    )
    c = corrupt_app.test_client()
    health = c.get("/api/health")
    assert health.status_code == 503
    assert health.get_json()["models_loaded"] is False
    assert "corrupt_models" not in health.get_data(as_text=True)


def test_database_unavailable_handled_gracefully(client) -> None:
    test_client, _, _ = client

    with patch("app.database.get_history", side_effect=sqlite3.OperationalError("database is locked")):
        resp = test_client.get("/api/history")
        assert resp.status_code == 503
        assert "Traceback" not in resp.get_data(as_text=True)

    with patch("app.database.insert_detection", side_effect=sqlite3.OperationalError("database is locked")):
        scan_resp = test_client.post("/api/analyze/sms", json={"message": "Meeting at 5pm"})
        assert scan_resp.status_code == 200
        assert scan_resp.get_json()["detection_id"] is None
