"""Unified detection orchestrator combining detectors, explanations, and risk scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from src.detection.email_detector import (
    DEFAULT_EMAIL_SPAM_THRESHOLD,
    EmailDetector,
)
from src.detection.sms_detector import SMSDetector
from src.detection.url_detector import URLDetector
from src.features.url_features import _prepare_for_parsing
from src.intelligence.explanation_engine import ExplanationEngine
from src.intelligence.risk_engine import RiskEngine
from src.preprocessing.text_preprocessor import combine_email_fields


class DetectionOrchestrator:
    """Unified interface for Email, SMS, and URL threat analysis."""

    def __init__(
        self,
        email_detector: Optional[EmailDetector] = None,
        sms_detector: Optional[SMSDetector] = None,
        url_detector: Optional[URLDetector] = None,
        email_model_path: Optional[Path | str] = None,
        sms_model_path: Optional[Path | str] = None,
        url_model_path: Optional[Path | str] = None,
        email_spam_threshold: float = DEFAULT_EMAIL_SPAM_THRESHOLD,
        risk_engine: Optional[RiskEngine] = None,
        explanation_engine: Optional[ExplanationEngine] = None,
    ) -> None:
        self.email_detector = (
            email_detector
            if email_detector is not None
            else EmailDetector(
                model_path=email_model_path,
                spam_threshold=email_spam_threshold,
            )
        )
        self.sms_detector = (
            sms_detector
            if sms_detector is not None
            else SMSDetector(model_path=sms_model_path)
        )
        self.url_detector = (
            url_detector
            if url_detector is not None
            else URLDetector(model_path=url_model_path)
        )
        self.risk_engine = risk_engine if risk_engine is not None else RiskEngine()
        self.explanation_engine = (
            explanation_engine
            if explanation_engine is not None
            else ExplanationEngine()
        )

    def analyze_email(
        self,
        subject: Optional[str] = "",
        body: Optional[str] = "",
        sender: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze an email (subject, body, optional sender) and return unified output."""
        warnings: List[str] = []
        for field_name, val in (("subject", subject), ("body", body), ("sender", sender)):
            if val is not None and not isinstance(val, str):
                warnings.append(f"Email {field_name} must be a string.")

        if warnings:
            return self._build_invalid_result("email", warnings)

        combined = combine_email_fields(subject=subject, body=body, sender=sender)
        if not combined.strip():
            return self._build_invalid_result(
                "email", ["Email subject, body, and sender are all empty."]
            )

        det = self.email_detector.predict_text(combined)
        explanation = self.explanation_engine.explain_text(
            input_type="email",
            raw_text=combined,
            pipeline=self.email_detector.pipeline,
            prediction=det["label"],
            is_valid_input=True,
        )
        risk = self.risk_engine.assess(
            input_type="email",
            prediction=det["label"],
            probabilities=det["probabilities"],
            model_confidence=det["confidence"],
            rule_indicators=explanation["rule_indicators"],
            model_evidence=explanation["model_evidence"],
            is_valid_input=True,
        )
        return self._format_result(
            input_type="email",
            prediction=det["label"],
            model_confidence=det["confidence"],
            probabilities=det["probabilities"],
            risk=risk,
            explanation=explanation,
        )

    def analyze_sms(self, message: Optional[str]) -> Dict[str, Any]:
        """Analyze an SMS message and return unified output."""
        if not isinstance(message, str) or not message.strip():
            return self._build_invalid_result(
                "sms", ["SMS message must be a non-empty string."]
            )

        det = self.sms_detector.predict(message)
        explanation = self.explanation_engine.explain_text(
            input_type="sms",
            raw_text=message,
            pipeline=self.sms_detector.pipeline,
            prediction=det["label"],
            is_valid_input=True,
        )
        risk = self.risk_engine.assess(
            input_type="sms",
            prediction=det["label"],
            probabilities=det["probabilities"],
            model_confidence=det["confidence"],
            rule_indicators=explanation["rule_indicators"],
            model_evidence=explanation["model_evidence"],
            is_valid_input=True,
        )
        return self._format_result(
            input_type="sms",
            prediction=det["label"],
            model_confidence=det["confidence"],
            probabilities=det["probabilities"],
            risk=risk,
            explanation=explanation,
        )

    def analyze_url(self, url: Optional[str]) -> Dict[str, Any]:
        """Analyze a URL and return unified output."""
        is_valid, warnings = self._validate_url_input(url)
        if not is_valid:
            return self._build_invalid_result("url", warnings)

        raw_url = str(url).strip()
        det = self.url_detector.predict(raw_url)
        explanation = self.explanation_engine.explain_url(
            raw_url=raw_url,
            pipeline=self.url_detector.pipeline,
            prediction=det["label"],
            is_valid_input=True,
        )
        risk = self.risk_engine.assess(
            input_type="url",
            prediction=det["label"],
            probabilities=det["probabilities"],
            model_confidence=det["confidence"],
            rule_indicators=explanation["rule_indicators"],
            model_evidence=explanation["model_evidence"],
            is_valid_input=True,
            input_warnings=warnings,
        )
        return self._format_result(
            input_type="url",
            prediction=det["label"],
            model_confidence=det["confidence"],
            probabilities=det["probabilities"],
            risk=risk,
            explanation=explanation,
        )

    @staticmethod
    def _validate_url_input(url: Optional[str]) -> tuple[bool, List[str]]:
        """Validate URL string without making any network requests."""
        if not isinstance(url, str) or not url.strip():
            return False, ["URL must be a non-empty string."]

        raw = url.strip()
        if any(ch.isspace() for ch in raw):
            return False, ["URL contains whitespace and is malformed."]
        if raw.startswith("://"):
            return False, ["URL is missing a scheme or host before '://'."]

        parse_target, _ = _prepare_for_parsing(raw)
        try:
            parsed = urlsplit(parse_target)
        except ValueError:
            return False, ["URL is malformed and could not be parsed."]

        try:
            hostname = parsed.hostname or ""
        except ValueError:
            return False, ["URL hostname is malformed."]

        if not hostname:
            return False, ["URL does not contain a valid hostname."]

        warnings: List[str] = []
        try:
            _ = parsed.port
        except ValueError:
            warnings.append("URL specifies an invalid or out-of-range port.")

        return True, warnings

    def _build_invalid_result(
        self, input_type: str, warnings: List[str]
    ) -> Dict[str, Any]:
        """Return a standardized Uncertain result for empty or invalid inputs."""
        if input_type == "url":
            explanation = self.explanation_engine.explain_url(
                raw_url="",
                pipeline=self.url_detector.pipeline,
                prediction="uncertain",
                is_valid_input=False,
            )
        else:
            pipeline = (
                self.email_detector.pipeline
                if input_type == "email"
                else self.sms_detector.pipeline
            )
            explanation = self.explanation_engine.explain_text(
                input_type=input_type,
                raw_text="",
                pipeline=pipeline,
                prediction="uncertain",
                is_valid_input=False,
            )

        risk = self.risk_engine.assess(
            input_type=input_type,
            prediction="uncertain",
            probabilities={},
            model_confidence=None,
            rule_indicators=explanation["rule_indicators"],
            model_evidence=explanation["model_evidence"],
            is_valid_input=False,
            input_warnings=warnings,
        )
        return self._format_result(
            input_type=input_type,
            prediction="uncertain",
            model_confidence=None,
            probabilities={},
            risk=risk,
            explanation=explanation,
        )

    @staticmethod
    def _format_result(
        input_type: str,
        prediction: str,
        model_confidence: Optional[float],
        probabilities: Dict[str, float],
        risk: Dict[str, Any],
        explanation: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Assemble the unified detection result dictionary."""
        return {
            "input_type": input_type,
            "prediction": prediction,
            "model_confidence": (
                round(float(model_confidence), 6)
                if model_confidence is not None
                else None
            ),
            "probabilities": {
                str(k): round(float(v), 6) for k, v in probabilities.items()
            },
            "risk_level": risk["risk_level"],
            "risk_score": risk["risk_score"],
            "explanation": {
                "model_evidence": explanation["model_evidence"],
                "rule_indicators": explanation["rule_indicators"],
                "summary": explanation["summary"],
            },
            "limitations": {
                "confidence_note": risk["confidence_note"],
                "limitation_note": risk["limitation_note"],
                "uncertainty_reasons": risk["uncertainty_reasons"],
                "is_calibrated_probability": risk["is_calibrated_probability"],
            },
        }
