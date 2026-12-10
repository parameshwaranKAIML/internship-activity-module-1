"""Model-grounded and rule-based explanation engine for SmartGuard AI.

Computes real feature contributions directly from the fitted scikit-learn
pipelines (TF-IDF + LogisticRegression for Email/SMS; URLFeatureExtractor +
StandardScaler + LogisticRegression for URL) and keeps them strictly separate
from heuristic rule-based indicators.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import numpy as np
from sklearn.pipeline import Pipeline

from src.features.url_features import (
    SHORTENER_DOMAINS,
    SUSPICIOUS_KEYWORDS,
    extract_url_feature_dict,
)
from src.preprocessing.text_preprocessor import URL_RE

URGENCY_PATTERNS: Tuple[str, ...] = (
    "urgent",
    "immediately",
    "act now",
    "verify your account",
    "suspend",
    "suspended",
    "limited time",
    "expires",
    "action required",
    "unauthorized",
)

LURE_KEYWORDS: Tuple[str, ...] = (
    "password",
    "login",
    "signin",
    "bank",
    "credit card",
    "wire transfer",
    "ssn",
    "pin",
    "winner",
    "prize",
    "claim",
    "free",
    "congratulations",
    "refund",
    "invoice",
    "paypal",
    "verify",
    "account",
)

IP_IN_TEXT_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}\b", re.IGNORECASE)
CURRENCY_SYMBOL_RE = re.compile(r"[$£€]")


class ExplanationEngine:
    """Produces model_evidence, rule_indicators, and summary for predictions."""

    def __init__(self, top_k_features: int = 8) -> None:
        self.top_k_features = top_k_features

    def explain_text(
        self,
        input_type: str,
        raw_text: str,
        pipeline: Pipeline,
        prediction: str,
        is_valid_input: bool = True,
    ) -> Dict[str, Any]:
        """Explain an Email or SMS prediction using TF-IDF + LogisticRegression."""
        if not is_valid_input or not raw_text.strip():
            return {
                "model_evidence": {
                    "method": "tfidf_logistic_regression_contributions",
                    "positive_class": "spam",
                    "active_feature_count": 0,
                    "top_features": [],
                    "intercept": None,
                    "raw_logit": None,
                },
                "rule_indicators": [],
                "summary": (
                    f"No analyzable {input_type.upper()} text was provided; "
                    "no model features or rule indicators could be extracted."
                ),
            }

        model_evidence = self._extract_tfidf_contributions(raw_text, pipeline)
        rule_indicators = self._extract_text_rule_indicators(raw_text)
        summary = self._build_summary(
            input_type=input_type,
            prediction=prediction,
            model_evidence=model_evidence,
            rule_indicators=rule_indicators,
        )
        return {
            "model_evidence": model_evidence,
            "rule_indicators": rule_indicators,
            "summary": summary,
        }

    def explain_url(
        self,
        raw_url: str,
        pipeline: Pipeline,
        prediction: str,
        is_valid_input: bool = True,
    ) -> Dict[str, Any]:
        """Explain a URL prediction using URLFeatureExtractor + StandardScaler + LR."""
        if not is_valid_input or not raw_url.strip():
            return {
                "model_evidence": {
                    "method": "scaled_url_logistic_regression_contributions",
                    "positive_class": "phishing",
                    "active_feature_count": 0,
                    "top_features": [],
                    "intercept": None,
                    "raw_logit": None,
                },
                "rule_indicators": [],
                "summary": (
                    "No valid URL was provided; no structural model features or "
                    "rule indicators could be extracted."
                ),
            }

        model_evidence = self._extract_url_contributions(raw_url, pipeline)
        rule_indicators = self._extract_url_rule_indicators(raw_url)
        summary = self._build_summary(
            input_type="url",
            prediction=prediction,
            model_evidence=model_evidence,
            rule_indicators=rule_indicators,
        )
        return {
            "model_evidence": model_evidence,
            "rule_indicators": rule_indicators,
            "summary": summary,
        }

    def _extract_tfidf_contributions(
        self, raw_text: str, pipeline: Pipeline
    ) -> Dict[str, Any]:
        """Compute exact per-token contributions: tfidf_value * lr_coef."""
        preprocessor = pipeline.named_steps["preprocessor"]
        tfidf = pipeline.named_steps["tfidf"]
        classifier = pipeline.named_steps["classifier"]

        cleaned = preprocessor.transform([raw_text])[0]
        vec = tfidf.transform([cleaned])
        feature_names = tfidf.get_feature_names_out()
        coef = classifier.coef_[0]
        intercept = float(classifier.intercept_[0])
        classes = [str(c) for c in classifier.classes_]
        positive_class = classes[1] if len(classes) > 1 else classes[0]

        _, col_indices = vec.nonzero()
        contributions: List[Dict[str, Any]] = []
        for idx in col_indices:
            tfidf_val = float(vec[0, idx])
            weight = float(coef[idx])
            contrib = tfidf_val * weight
            contributions.append(
                {
                    "feature": str(feature_names[idx]),
                    "tfidf_weight": round(tfidf_val, 6),
                    "coefficient": round(weight, 6),
                    "contribution": round(contrib, 6),
                    "direction": (
                        "increases_threat" if contrib > 0 else "decreases_threat"
                    ),
                }
            )

        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        raw_logit = float(vec.dot(coef)[0] + intercept)

        return {
            "method": "tfidf_logistic_regression_contributions",
            "positive_class": positive_class,
            "active_feature_count": int(len(col_indices)),
            "top_features": contributions[: self.top_k_features],
            "intercept": round(intercept, 6),
            "raw_logit": round(raw_logit, 6),
        }

    def _extract_url_contributions(
        self, raw_url: str, pipeline: Pipeline
    ) -> Dict[str, Any]:
        """Compute exact scaled feature contributions: scaled_x * lr_coef."""
        extractor = pipeline.named_steps["features"]
        scaler = pipeline.named_steps["scaler"]
        classifier = pipeline.named_steps["classifier"]

        raw_vec = extractor.transform([raw_url])
        scaled_vec = scaler.transform(raw_vec)
        feature_names = extractor.get_feature_names_out()
        coef = classifier.coef_[0]
        intercept = float(classifier.intercept_[0])
        classes = [str(c) for c in classifier.classes_]
        positive_class = classes[1] if len(classes) > 1 else classes[0]

        contributions: List[Dict[str, Any]] = []
        active_count = 0
        for idx, name in enumerate(feature_names):
            raw_val = float(raw_vec[0, idx])
            scaled_val = float(scaled_vec[0, idx])
            weight = float(coef[idx])
            contrib = scaled_val * weight
            if raw_val != 0.0:
                active_count += 1
            contributions.append(
                {
                    "feature": str(name),
                    "raw_value": round(raw_val, 6),
                    "scaled_value": round(scaled_val, 6),
                    "coefficient": round(weight, 6),
                    "contribution": round(contrib, 6),
                    "direction": (
                        "increases_threat" if contrib > 0 else "decreases_threat"
                    ),
                }
            )

        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        raw_logit = float(np.dot(scaled_vec[0], coef) + intercept)

        return {
            "method": "scaled_url_logistic_regression_contributions",
            "positive_class": positive_class,
            "active_feature_count": active_count,
            "top_features": contributions[: self.top_k_features],
            "intercept": round(intercept, 6),
            "raw_logit": round(raw_logit, 6),
        }

    @staticmethod
    def _extract_text_rule_indicators(raw_text: str) -> List[Dict[str, Any]]:
        """Extract purely local rule-based indicators from Email or SMS text."""
        indicators: List[Dict[str, Any]] = []
        lower = raw_text.lower()

        urgency_hits = [
            p
            for p in URGENCY_PATTERNS
            if re.search(rf"\b{re.escape(p)}\b", lower)
        ]
        if urgency_hits:
            indicators.append(
                {
                    "rule": "urgency_language",
                    "severity": "medium" if len(urgency_hits) >= 2 else "low",
                    "risk_impact": "increases_risk",
                    "score_weight": 8.0 if len(urgency_hits) >= 2 else 4.0,
                    "detail": (
                        f"Urgency/pressure phrasing detected: {', '.join(urgency_hits[:4])}."
                    ),
                }
            )

        lure_hits = [
            kw
            for kw in LURE_KEYWORDS
            if re.search(rf"\b{re.escape(kw)}\b", lower)
        ]
        if len(lure_hits) >= 2:
            indicators.append(
                {
                    "rule": "multiple_suspicious_keywords",
                    "severity": "medium",
                    "risk_impact": "increases_risk",
                    "score_weight": 8.0,
                    "detail": (
                        f"Multiple credential/financial lure keywords detected: "
                        f"{', '.join(lure_hits[:5])}."
                    ),
                }
            )
        elif len(lure_hits) == 1:
            indicators.append(
                {
                    "rule": "single_suspicious_keyword",
                    "severity": "low",
                    "risk_impact": "increases_risk",
                    "score_weight": 3.0,
                    "detail": (
                        f"Single suspicious keyword ('{lure_hits[0]}') detected; "
                        "a single keyword alone is not proof of spam or phishing."
                    ),
                }
            )

        urls = URL_RE.findall(raw_text)
        if urls:
            has_shortener = False
            has_ip_url = bool(IP_IN_TEXT_RE.search(raw_text))
            for u in urls:
                try:
                    host = (urlsplit(u if "://" in u else f"http://{u}").hostname or "").lower()
                except ValueError:
                    host = ""
                host_norm = host[4:] if host.startswith("www.") else host
                if host_norm in SHORTENER_DOMAINS:
                    has_shortener = True

            if has_ip_url:
                indicators.append(
                    {
                        "rule": "embedded_ip_url",
                        "severity": "high",
                        "risk_impact": "increases_risk",
                        "score_weight": 15.0,
                        "detail": "Message contains a URL with a raw IP address host.",
                    }
                )
            elif has_shortener:
                indicators.append(
                    {
                        "rule": "embedded_shortened_url",
                        "severity": "medium",
                        "risk_impact": "increases_risk",
                        "score_weight": 9.0,
                        "detail": "Message contains a shortened URL that obscures its destination.",
                    }
                )
            else:
                indicators.append(
                    {
                        "rule": "embedded_url",
                        "severity": "info",
                        "risk_impact": "neutral",
                        "score_weight": 0.0,
                        "detail": f"Message contains {len(urls)} embedded URL(s).",
                    }
                )

        if raw_text.count("!") >= 2 or len(CURRENCY_SYMBOL_RE.findall(raw_text)) >= 1:
            indicators.append(
                {
                    "rule": "promotional_punctuation_or_currency",
                    "severity": "low",
                    "risk_impact": "increases_risk",
                    "score_weight": 3.5,
                    "detail": "Repeated exclamation marks or currency symbols present.",
                }
            )

        return indicators

    @staticmethod
    def _extract_url_rule_indicators(raw_url: str) -> List[Dict[str, Any]]:
        """Extract purely local lexical/structural rule indicators from a URL."""
        feats = extract_url_feature_dict(raw_url)
        indicators: List[Dict[str, Any]] = []

        if feats["is_ip_address"] == 1.0:
            indicators.append(
                {
                    "rule": "ip_address_host",
                    "severity": "high",
                    "risk_impact": "increases_risk",
                    "score_weight": 16.0,
                    "detail": "URL uses a raw IP address instead of a domain name.",
                }
            )

        if feats["has_at_symbol"] == 1.0:
            indicators.append(
                {
                    "rule": "at_symbol_in_url",
                    "severity": "high",
                    "risk_impact": "increases_risk",
                    "score_weight": 15.0,
                    "detail": "URL contains '@' which can obscure the true destination host.",
                }
            )

        if feats["has_unusual_port"] == 1.0:
            indicators.append(
                {
                    "rule": "unusual_or_invalid_port",
                    "severity": "high",
                    "risk_impact": "increases_risk",
                    "score_weight": 15.0,
                    "detail": "URL specifies a non-standard (not 80/443) or malformed port.",
                }
            )

        if feats["is_shortener"] == 1.0:
            indicators.append(
                {
                    "rule": "url_shortener",
                    "severity": "medium",
                    "risk_impact": "increases_risk",
                    "score_weight": 10.0,
                    "detail": "URL uses a known link shortener, hiding the final destination.",
                }
            )

        if feats["is_idn"] == 1.0:
            indicators.append(
                {
                    "rule": "internationalized_domain",
                    "severity": "medium",
                    "risk_impact": "increases_risk",
                    "score_weight": 8.0,
                    "detail": "Hostname uses non-ASCII or punycode characters (potential homograph risk).",
                }
            )

        if feats["url_length"] >= 75.0 or feats["num_subdomains"] >= 3.0:
            indicators.append(
                {
                    "rule": "long_url_or_deep_subdomains",
                    "severity": "medium",
                    "risk_impact": "increases_risk",
                    "score_weight": 7.0,
                    "detail": (
                        f"Unusual URL structure (length={int(feats['url_length'])}, "
                        f"subdomains={int(feats['num_subdomains'])})."
                    ),
                }
            )

        lower_url = raw_url.lower()
        matched_kw = [kw for kw in SUSPICIOUS_KEYWORDS if kw in lower_url]
        kw_count = int(feats["suspicious_keyword_count"])
        if kw_count >= 2:
            indicators.append(
                {
                    "rule": "multiple_suspicious_keywords",
                    "severity": "medium",
                    "risk_impact": "increases_risk",
                    "score_weight": 8.0,
                    "detail": (
                        f"Multiple suspicious URL keywords detected ({', '.join(matched_kw[:5])})."
                    ),
                }
            )
        elif kw_count == 1:
            indicators.append(
                {
                    "rule": "single_suspicious_keyword",
                    "severity": "low",
                    "risk_impact": "increases_risk",
                    "score_weight": 3.0,
                    "detail": (
                        f"Single suspicious keyword ('{matched_kw[0]}') found; "
                        "a single keyword alone is not proof of phishing."
                    ),
                }
            )

        if feats["is_https"] == 1.0:
            indicators.append(
                {
                    "rule": "https_not_proof_of_safety",
                    "severity": "info",
                    "risk_impact": "neutral",
                    "score_weight": 0.0,
                    "detail": (
                        "HTTPS is present, which only encrypts transit and is NOT proof "
                        "of safety (48.84% of missed validation phishing URLs used HTTPS)."
                    ),
                }
            )
        else:
            indicators.append(
                {
                    "rule": "no_https",
                    "severity": "low",
                    "risk_impact": "increases_risk",
                    "score_weight": 3.0,
                    "detail": "URL does not use HTTPS encryption.",
                }
            )

        return indicators

    @staticmethod
    def _build_summary(
        input_type: str,
        prediction: str,
        model_evidence: Dict[str, Any],
        rule_indicators: Sequence[Dict[str, Any]],
    ) -> str:
        """Build a concise summary strictly from observed model and rule evidence."""
        top_feats = model_evidence.get("top_features", [])
        if top_feats:
            feat_str = ", ".join(
                f"{f['feature']} ({f['contribution']:+.3f})" for f in top_feats[:3]
            )
            model_part = f"Top model contributors: {feat_str}."
        else:
            model_part = "No active model features were matched."

        risk_rules = [
            r["rule"] for r in rule_indicators if r.get("risk_impact") == "increases_risk"
        ]
        if risk_rules:
            rule_part = f"Rule indicators flagged: {', '.join(risk_rules)}."
        else:
            rule_part = "No risk-increasing rule indicators were triggered."

        return f"{input_type.upper()} predicted '{prediction}'. {model_part} {rule_part}"
