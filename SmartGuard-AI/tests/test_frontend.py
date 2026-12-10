"""Phase 7 frontend and end-to-end integration tests for SmartGuard AI."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app


@pytest.fixture()
def client(tmp_path: Path):
    """Create a Flask test client backed by an isolated temporary SQLite DB."""
    db_file = tmp_path / "test_frontend.db"
    flask_app = create_app({"TESTING": True, "DB_PATH": str(db_file)})
    return flask_app.test_client()


def test_index_renders_all_views_and_offline_assets(client) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.content_type
    html = resp.get_data(as_text=True)

    # All required views and result slots
    for element_id in (
        "view-dashboard",
        "view-email",
        "view-sms",
        "view-url",
        "view-history",
        "view-metrics",
        "email-result-slot",
        "sms-result-slot",
        "url-result-slot",
        "confirm-modal",
    ):
        assert f'id="{element_id}"' in html

    # Static asset links
    assert "/static/css/style.css" in html
    assert "/static/js/app.js" in html

    # Strictly offline: no external CDN script/stylesheet links or frameworks
    assert not re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE)
    for forbidden in ("react", "vue", "angular", "bootstrap", "cdn.jsdelivr", "unpkg.com"):
        assert forbidden not in html.lower()

    # Safety & limitation notices
    assert "100% safe" not in html.lower()
    assert "56.67%" in html
    assert "never" in html.lower() and "url" in html.lower()
    assert "metadata" in html.lower()


def test_static_css_and_js_served_and_complete(client) -> None:
    css_resp = client.get("/static/css/style.css")
    assert css_resp.status_code == 200
    css = css_resp.get_data(as_text=True)
    assert "#0b1120" in css
    assert "#38bdf8" in css
    assert "@media (max-width: 1120px)" in css
    assert "@media (max-width: 820px)" in css

    js_resp = client.get("/static/js/app.js")
    assert js_resp.status_code == 200
    js = js_resp.get_data(as_text=True)

    # All 8 /api/* endpoints wired
    for endpoint in (
        "/api/health",
        "/api/analyze/email",
        "/api/analyze/sms",
        "/api/analyze/url",
        "/api/history",
        "/api/feedback",
        "/api/metrics",
    ):
        assert endpoint in js
    assert 'method: "DELETE"' in js

    # Low-risk caution & URL 56.67% recall limitation in JS result renderer
    assert "100% safe" not in js.lower()
    assert "does NOT guarantee safety" in js
    assert "56.67%" in js


def test_end_to_end_frontend_api_flow(client) -> None:
    # 1. Health check
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data["status"] == "ok"
    assert health_data["models_loaded"] is True
    assert health_data["engines"] == {"email": True, "sms": True, "url": True}

    # 2. All 3 scanners
    email_resp = client.post(
        "/api/analyze/email",
        json={
            "subject": "Claim your free prize now",
            "sender": "promo@example.com",
            "body": "Urgent! Click here to claim your cash reward.",
        },
    )
    assert email_resp.status_code == 200
    email_data = email_resp.get_json()
    assert email_data["input_type"] == "email"
    email_id = email_data["detection_id"]
    assert isinstance(email_id, int)

    sms_resp = client.post(
        "/api/analyze/sms",
        json={"message": "Hey, are we still meeting at 5pm?"},
    )
    assert sms_resp.status_code == 200
    sms_data = sms_resp.get_json()
    assert sms_data["input_type"] == "sms"
    assert isinstance(sms_data["detection_id"], int)

    url_resp = client.post(
        "/api/analyze/url",
        json={"url": "http://192.168.1.50/login/verify-account"},
    )
    assert url_resp.status_code == 200
    url_data = url_resp.get_json()
    assert url_data["input_type"] == "url"
    assert isinstance(url_data["detection_id"], int)

    # 3. Feedback on email detection
    fb_resp = client.post(
        "/api/feedback",
        json={"detection_id": email_id, "feedback": "accurate"},
    )
    assert fb_resp.status_code == 201
    assert fb_resp.get_json()["detection_id"] == email_id

    # 4. History retrieval & filtering
    hist_all = client.get("/api/history?limit=100").get_json()
    assert hist_all["summary"]["total_scans"] == 3
    assert len(hist_all["history"]) == 3

    hist_url = client.get("/api/history?limit=100&input_type=url").get_json()
    assert len(hist_url["history"]) == 1
    assert hist_url["history"][0]["input_type"] == "url"

    # 5. Metrics endpoint
    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics_data = metrics_resp.get_json()
    assert set(metrics_data["evaluation_summary"].keys()) >= {"email", "sms", "url"}

    # 6. Clear history
    del_resp = client.delete("/api/history")
    assert del_resp.status_code == 200
    assert del_resp.get_json()["deleted_count"] == 3

    hist_after = client.get("/api/history?limit=100").get_json()
    assert hist_after["summary"]["total_scans"] == 0
    assert hist_after["history"] == []
