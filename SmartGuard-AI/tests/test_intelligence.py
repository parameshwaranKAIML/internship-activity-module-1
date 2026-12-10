"""Phase 5 verification tests for RiskEngine, ExplanationEngine, and DetectionOrchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from src.detection import DetectionOrchestrator
from src.intelligence import DEFAULT_LIMITATIONS, RISK_LEVELS, ExplanationEngine, RiskEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def orchestrator() -> DetectionOrchestrator:
    return DetectionOrchestrator()


@pytest.fixture(scope="module")
def risk_engine() -> RiskEngine:
    return RiskEngine()


@pytest.fixture(scope="module")
def explanation_engine() -> ExplanationEngine:
    return ExplanationEngine()


def _assert_unified_schema(result: Dict[str, Any], expected_type: str) -> None:
    expected_keys = {
        "input_type",
        "prediction",
        "model_confidence",
        "probabilities",
        "risk_level",
        "risk_score",
        "explanation",
        "limitations",
    }
    assert expected_keys.issubset(result.keys())
    assert result["input_type"] == expected_type
    assert result["risk_level"] in RISK_LEVELS
    assert isinstance(result["risk_score"], float)
    assert 0.0 <= result["risk_score"] <= 100.0

    exp = result["explanation"]
    assert {"model_evidence", "rule_indicators", "summary"}.issubset(exp.keys())
    assert isinstance(exp["model_evidence"], dict)
    assert isinstance(exp["rule_indicators"], list)
    assert isinstance(exp["summary"], str) and len(exp["summary"]) > 0

    lim = result["limitations"]
    assert {
        "confidence_note",
        "limitation_note",
        "uncertainty_reasons",
        "is_calibrated_probability",
    }.issubset(lim.keys())
    assert lim["is_calibrated_probability"] is False


def test_risk_category_assignment_all_four_levels(risk_engine: RiskEngine) -> None:
    """Verify RiskEngine assigns Low, Medium, High, and Uncertain appropriately."""
    low = risk_engine.assess(
        input_type="email",
        prediction="legitimate",
        probabilities={"legitimate": 0.92, "spam": 0.08},
        model_confidence=0.92,
        rule_indicators=[],
        model_evidence={"active_feature_count": 5},
    )
    assert low["risk_level"] == "Low"
    assert low["risk_score"] < 35.0
    assert low["is_calibrated_probability"] is False

    medium = risk_engine.assess(
        input_type="sms",
        prediction="spam",
        probabilities={"ham": 0.35, "spam": 0.65},
        model_confidence=0.65,
        rule_indicators=[
            {
                "rule": "urgency_language",
                "severity": "low",
                "risk_impact": "increases_risk",
                "score_weight": 4.0,
            }
        ],
        model_evidence={"active_feature_count": 4},
    )
    assert medium["risk_level"] == "Medium"
    assert 35.0 <= medium["risk_score"] < 60.0

    high = risk_engine.assess(
        input_type="email",
        prediction="spam",
        probabilities={"legitimate": 0.05, "spam": 0.95},
        model_confidence=0.95,
        rule_indicators=[
            {
                "rule": "urgency_language",
                "severity": "medium",
                "risk_impact": "increases_risk",
                "score_weight": 8.0,
            },
            {
                "rule": "multiple_suspicious_keywords",
                "severity": "medium",
                "risk_impact": "increases_risk",
                "score_weight": 8.0,
            },
        ],
        model_evidence={"active_feature_count": 8},
    )
    assert high["risk_level"] == "High"
    assert high["risk_score"] >= 65.0

    uncertain = risk_engine.assess(
        input_type="url",
        prediction="phishing",
        probabilities={"legitimate": 0.45, "phishing": 0.55},
        model_confidence=0.55,
        rule_indicators=[],
        model_evidence={"active_feature_count": 6},
    )
    assert uncertain["risk_level"] == "Uncertain"
    assert len(uncertain["uncertainty_reasons"]) >= 1


def test_uncertain_borderline_and_conflicting_signals(risk_engine: RiskEngine) -> None:
    """Borderline confidence, conflicting benign+high-rule, and weak threat+no-rules -> Uncertain."""
    # Borderline confidence (< 0.62)
    borderline = risk_engine.assess(
        input_type="email",
        prediction="legitimate",
        probabilities={"legitimate": 0.60, "spam": 0.40},
        model_confidence=0.60,
        rule_indicators=[],
        model_evidence={"active_feature_count": 4},
    )
    assert borderline["risk_level"] == "Uncertain"
    assert any("below" in r.lower() for r in borderline["uncertainty_reasons"])

    # Conflict: model predicts benign, but strong rule indicator fires
    benign_with_strong_rule = risk_engine.assess(
        input_type="url",
        prediction="legitimate",
        probabilities={"legitimate": 0.80, "phishing": 0.20},
        model_confidence=0.80,
        rule_indicators=[
            {
                "rule": "ip_address_host",
                "severity": "high",
                "risk_impact": "increases_risk",
                "score_weight": 16.0,
            }
        ],
        model_evidence={"active_feature_count": 5},
    )
    assert benign_with_strong_rule["risk_level"] == "Uncertain"
    assert any("conflicting" in r.lower() for r in benign_with_strong_rule["uncertainty_reasons"])

    # Conflict: moderate threat prediction (< 0.72) with 0 rule support and <= 1 active feature
    weak_threat_no_support = risk_engine.assess(
        input_type="sms",
        prediction="spam",
        probabilities={"ham": 0.34, "spam": 0.66},
        model_confidence=0.66,
        rule_indicators=[],
        model_evidence={"active_feature_count": 1},
    )
    assert weak_threat_no_support["risk_level"] == "Uncertain"


def test_missing_indicators_and_invalid_empty_inputs(
    risk_engine: RiskEngine, orchestrator: DetectionOrchestrator
) -> None:
    """Missing active features and empty/None/malformed inputs must yield Uncertain safely."""
    no_features = risk_engine.assess(
        input_type="sms",
        prediction="ham",
        probabilities={"ham": 0.85, "spam": 0.15},
        model_confidence=0.85,
        rule_indicators=[],
        model_evidence={"active_feature_count": 0},
    )
    assert no_features["risk_level"] == "Uncertain"
    assert any("no recognizable" in r.lower() for r in no_features["uncertainty_reasons"])

    # Invalid / empty inputs across all 3 orchestrator methods
    invalid_email = orchestrator.analyze_email(subject="", body="   ", sender=None)
    _assert_unified_schema(invalid_email, "email")
    assert invalid_email["prediction"] == "uncertain"
    assert invalid_email["model_confidence"] is None
    assert invalid_email["risk_level"] == "Uncertain"
    assert invalid_email["risk_score"] == 0.0

    invalid_sms = orchestrator.analyze_sms("   ")
    _assert_unified_schema(invalid_sms, "sms")
    assert invalid_sms["prediction"] == "uncertain"
    assert invalid_sms["risk_level"] == "Uncertain"
    assert invalid_sms["risk_score"] == 0.0

    for bad_url in ("", "   ", None, "://bad-url", "http://[invalid", "has space.com"):
        invalid_url = orchestrator.analyze_url(bad_url)  # type: ignore[arg-type]
        _assert_unified_schema(invalid_url, "url")
        assert invalid_url["prediction"] == "uncertain"
        assert invalid_url["model_confidence"] is None
        assert invalid_url["risk_level"] == "Uncertain"
        assert invalid_url["risk_score"] == 0.0


def test_orchestrator_all_three_input_types(orchestrator: DetectionOrchestrator) -> None:
    """Verify DetectionOrchestrator end-to-end on email, sms, and url inputs."""
    email_res = orchestrator.analyze_email(
        subject="URGENT: Verify your bank account password now",
        body="Click http://192.168.1.50/login to confirm your account immediately or it will be suspended!",
        sender="security@alerts-example.com",
    )
    _assert_unified_schema(email_res, "email")
    assert email_res["prediction"] in {"spam", "legitimate"}
    assert email_res["model_confidence"] is not None
    assert email_res["risk_level"] in {"High", "Medium", "Uncertain"}

    sms_res = orchestrator.analyze_sms(
        "Congratulations! You won a FREE £1000 prize! Claim now at http://bit.ly/win1000!!"
    )
    _assert_unified_schema(sms_res, "sms")
    assert sms_res["prediction"] in {"spam", "ham"}
    assert sms_res["model_confidence"] is not None

    url_res = orchestrator.analyze_url("http://192.168.1.10/paypal/login/verify?id=123")
    _assert_unified_schema(url_res, "url")
    assert url_res["prediction"] in {"phishing", "legitimate"}
    assert url_res["model_confidence"] is not None


def test_confidence_and_risk_score_separation(orchestrator: DetectionOrchestrator) -> None:
    """model_confidence (0-1) and risk_score (0-100) must be distinct and non-calibrated."""
    benign_email = orchestrator.analyze_email(
        subject="Team meeting notes",
        body="Hi team, please review the quarterly project timeline before Thursday.",
        sender="colleague@company.org",
    )
    _assert_unified_schema(benign_email, "email")
    conf = benign_email["model_confidence"]
    score = benign_email["risk_score"]
    assert conf is not None
    assert 0.0 <= conf <= 1.0
    assert 0.0 <= score <= 100.0
    # High benign confidence should NOT produce a high risk_score
    if benign_email["prediction"] == "legitimate" and conf >= 0.7:
        assert score < 35.0
    assert "NOT a calibrated probability" in benign_email["limitations"]["confidence_note"]
    assert benign_email["limitations"]["is_calibrated_probability"] is False


def test_explanation_consistency_no_fabricated_evidence(
    orchestrator: DetectionOrchestrator,
) -> None:
    """Model feature contributions must come from real fitted pipelines and stay separate from rules."""
    url_res = orchestrator.analyze_url("https://secure-login.example.com/account/verify?id=9")
    exp = url_res["explanation"]
    model_ev = exp["model_evidence"]
    rules = exp["rule_indicators"]

    assert model_ev["method"] == "scaled_url_logistic_regression_contributions"
    assert model_ev["positive_class"] == "phishing"
    assert model_ev["active_feature_count"] > 0
    assert isinstance(model_ev["intercept"], float)
    assert isinstance(model_ev["raw_logit"], float)
    assert len(model_ev["top_features"]) > 0
    for feat in model_ev["top_features"]:
        assert {"feature", "raw_value", "scaled_value", "coefficient", "contribution", "direction"}.issubset(
            feat.keys()
        )
        assert feat["direction"] in {"increases_threat", "decreases_threat"}

    # Rule indicators must be separate and never fabricate IP or shortener rules when absent
    rule_names = {r["rule"] for r in rules}
    assert "ip_address_host" not in rule_names
    assert "url_shortener" not in rule_names
    assert "https_not_proof_of_safety" in rule_names

    # Email model contributions should only reference tokens actually present in the email
    sms_res = orchestrator.analyze_sms("Meeting at 3pm tomorrow in room 204.")
    sms_ev = sms_res["explanation"]["model_evidence"]
    assert sms_ev["method"] == "tfidf_logistic_regression_contributions"
    for feat in sms_ev["top_features"]:
        assert feat["tfidf_weight"] > 0.0


def test_url_https_not_proof_of_safety_and_fn_limitations(
    orchestrator: DetectionOrchestrator, risk_engine: RiskEngine
) -> None:
    """HTTPS must never reduce risk_score, and URL false-negative limitations must be surfaced."""
    https_res = orchestrator.analyze_url("https://www.example.com/about")
    _assert_unified_schema(https_res, "url")

    # Limitation note must explicitly reference the URL model's 56.67% test recall / FN risk
    lim_note = https_res["limitations"]["limitation_note"]
    assert "56.67%" in lim_note
    assert "false-negative" in lim_note.lower()
    assert "https" in lim_note.lower()
    assert "56.67%" in DEFAULT_LIMITATIONS["url"]["limitation_note"]

    # HTTPS rule indicator must be neutral (never negative score_weight)
    https_rules = [
        r for r in https_res["explanation"]["rule_indicators"] if r["rule"] == "https_not_proof_of_safety"
    ]
    assert len(https_rules) == 1
    assert https_rules[0]["risk_impact"] == "neutral"
    assert https_rules[0]["score_weight"] == 0.0

    # Verify RiskEngine does NOT subtract score even if a neutral/negative indicator is passed
    baseline = risk_engine.assess(
        input_type="url",
        prediction="legitimate",
        probabilities={"legitimate": 0.85, "phishing": 0.15},
        model_confidence=0.85,
        rule_indicators=[],
        model_evidence={"active_feature_count": 4},
    )
    with_https = risk_engine.assess(
        input_type="url",
        prediction="legitimate",
        probabilities={"legitimate": 0.85, "phishing": 0.15},
        model_confidence=0.85,
        rule_indicators=https_rules,
        model_evidence={"active_feature_count": 4},
    )
    assert with_https["risk_score"] == baseline["risk_score"]
    if baseline["risk_level"] == "Low":
        assert "does not guarantee safety" in baseline["confidence_note"].lower()
