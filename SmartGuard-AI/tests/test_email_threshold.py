"""Tests for Phase 10 configurable email spam threshold (0.55)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from src.detection.email_detector import DEFAULT_EMAIL_SPAM_THRESHOLD, EmailDetector
from src.detection.orchestrator import DetectionOrchestrator


def test_default_email_threshold_is_0_55() -> None:
    assert DEFAULT_EMAIL_SPAM_THRESHOLD == 0.55
    det = EmailDetector()
    assert det.spam_threshold == 0.55
    orch = DetectionOrchestrator()
    assert orch.email_detector.spam_threshold == 0.55


def test_invalid_threshold_raises_value_error() -> None:
    with pytest.raises(ValueError):
        EmailDetector(spam_threshold=0.0)
    with pytest.raises(ValueError):
        EmailDetector(spam_threshold=1.0)
    with pytest.raises(ValueError):
        EmailDetector(spam_threshold=1.2)


def test_threshold_consistency_and_hard_negatives_vs_spam() -> None:
    orch = DetectionOrchestrator(email_spam_threshold=0.55)

    # Genuine spam remains detected as High risk spam
    spam_res = orch.analyze_email(
        subject="URGENT: Claim your FREE $5000 cash bonus!",
        body="Click http://bit.ly/claim5000 now to verify your bank account and claim your free bonus!",
    )
    assert spam_res["prediction"] == "spam"
    assert spam_res["risk_level"] == "High"
    assert spam_res["probabilities"]["spam"] >= 0.55

    # Legitimate HR offer
    hr_res = orch.analyze_email(
        subject="Official Employment Offer and Signing Bonus Details",
        body="We are pleased to extend a formal job offer for the Junior Data Analyst position.",
    )
    assert hr_res["prediction"] == "legitimate"


def test_custom_threshold_overrides_decision_boundary() -> None:
    # A text with spam probability between 0.50 and 0.65 flips when threshold changes
    subject = "Exclusive Library Resource Offer for Thesis Students"
    body = (
        "Graduate students now have free access to the IEEE archive as part "
        "of our semester offer. As a bonus, workshops on citation tools are available."
    )
    det_low = EmailDetector(spam_threshold=0.50)
    det_high = EmailDetector(spam_threshold=0.70)

    r_low = det_low.predict(subject=subject, body=body)
    r_high = det_high.predict(subject=subject, body=body)
    assert r_low["probabilities"] == r_high["probabilities"]
    assert r_low["label"] == "spam"
    assert r_high["label"] == "legitimate"


def test_email_api_uses_0_55_threshold_and_sms_url_unchanged(tmp_path: Path) -> None:
    db_file = tmp_path / "phase10.db"
    flask_app = create_app({"TESTING": True, "DB_PATH": str(db_file)})
    client = flask_app.test_client()

    email_resp = client.post(
        "/api/analyze/email",
        json={
            "subject": "URGENT: Claim your FREE $5000 cash bonus!",
            "body": "Click http://bit.ly/claim5000 now to verify your bank account!",
        },
    )
    assert email_resp.status_code == 200
    assert email_resp.get_json()["prediction"] == "spam"

    sms_resp = client.post("/api/analyze/sms", json={"message": "Hey, see you at 5pm!"})
    assert sms_resp.status_code == 200
    assert sms_resp.get_json()["prediction"] == "ham"

    url_resp = client.post("/api/analyze/url", json={"url": "https://www.example.com/about"})
    assert url_resp.status_code == 200
    assert url_resp.get_json()["prediction"] in {"legitimate", "phishing", "uncertain"}
