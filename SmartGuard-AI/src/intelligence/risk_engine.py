"""Heuristic risk assessment engine for SmartGuard AI.

Separates model probability/confidence from heuristic risk scoring (0.0-100.0)
and four discrete triage categories: ``Low``, ``Medium``, ``High``, and
``Uncertain``. Explicitly accounts for model calibration characteristics and
known structural limitations (especially the URL model's 56.67% test phishing
recall).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

RISK_LEVELS: Tuple[str, ...] = ("Low", "Medium", "High", "Uncertain")

POSITIVE_THREAT_LABELS: frozenset[str] = frozenset({"spam", "phishing"})
BENIGN_LABELS: frozenset[str] = frozenset({"legitimate", "ham"})


@dataclass(frozen=True)
class RiskConfig:
    """Configuration thresholds for heuristic risk categorization."""

    uncertain_confidence_threshold: float = 0.62
    moderate_confidence_threshold: float = 0.72
    high_risk_score_threshold: float = 65.0
    medium_risk_score_threshold: float = 35.0
    conflict_rule_boost_threshold: float = 15.0
    max_rule_boost: float = 25.0


# Grounded in models/evaluation_results.json and models/phase5_analysis.json
DEFAULT_LIMITATIONS: Dict[str, Dict[str, Any]] = {
    "email": {
        "model_type": "TfidfVectorizer + LogisticRegression",
        "test_recall_positive": 0.9821,
        "validation_ece_10": 0.1894,
        "validation_brier": 0.0670,
        "limitation_note": (
            "Email classifier relies on TF-IDF word/bigram patterns only; it does not "
            "verify sender SPF/DKIM/DMARC records, inspect attachments, or detonate "
            "embedded links. Validation probabilities are slightly underconfident "
            "(ECE=0.1894) despite strong discrimination."
        ),
    },
    "sms": {
        "model_type": "TfidfVectorizer + LogisticRegression",
        "test_recall_positive": 0.9583,
        "validation_ece_10": 0.1862,
        "validation_brier": 0.0768,
        "limitation_note": (
            "SMS classifier evaluates message text only and cannot verify sender "
            "reputation, phone carrier metadata, or external link destinations. "
            "Very short or novel-slang messages may fall outside training vocabulary."
        ),
    },
    "url": {
        "model_type": "URLFeatureExtractor (16 lexical/structural features) + StandardScaler + LogisticRegression",
        "test_recall_positive": 0.5667,
        "validation_recall_positive": 0.6417,
        "validation_ece_10": 0.0284,
        "validation_brier": 0.1670,
        "limitation_note": (
            "High false-negative risk: the URL structural model achieved 56.67% test "
            "phishing recall (64.17% validation recall; 43/120 validation phishing URLs "
            "missed). Purely lexical/structural features cannot detect phishing URLs that "
            "use HTTPS (48.84% of missed validation phishing URLs), omit suspicious "
            "keywords (100% of missed validation phishing URLs), are short, or abuse "
            "trusted cloud/brand hosts without WHOIS/domain-age or page-content checks."
        ),
    },
}


class RiskEngine:
    """Computes heuristic risk scores, risk levels, and limitation notes."""

    def __init__(self, config: Optional[RiskConfig] = None) -> None:
        self.config = config if config is not None else RiskConfig()

    def assess(
        self,
        input_type: str,
        prediction: str,
        probabilities: Optional[Dict[str, float]],
        model_confidence: Optional[float],
        rule_indicators: Optional[Sequence[Dict[str, Any]]] = None,
        model_evidence: Optional[Dict[str, Any]] = None,
        is_valid_input: bool = True,
        input_warnings: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Assess heuristic risk level and score from model + rule signals.

        ``risk_score`` (0.0 to 100.0) is an uncalibrated heuristic triage score,
        intentionally distinct from ``model_confidence``.
        """
        task = input_type.lower().strip()
        probs = probabilities or {}
        indicators = list(rule_indicators or [])
        warnings = list(input_warnings or [])
        base_limitations = DEFAULT_LIMITATIONS.get(task, {})

        # 1. Invalid or empty input -> always Uncertain
        if not is_valid_input or model_confidence is None or not probs:
            reason = (
                "; ".join(warnings)
                if warnings
                else "Input was empty, malformed, or lacked analyzable content."
            )
            return {
                "risk_level": "Uncertain",
                "risk_score": 0.0,
                "confidence_note": (
                    f"Unable to produce a reliable prediction ({reason}). "
                    "Risk score is 0.0 (unassessed) and NOT a safety guarantee."
                ),
                "limitation_note": base_limitations.get(
                    "limitation_note",
                    "Local static analysis only; no network or reputation checks performed.",
                ),
                "uncertainty_reasons": [reason],
                "is_calibrated_probability": False,
            }

        threat_prob = self._extract_threat_probability(probs)
        base_score = threat_prob * 75.0
        rule_boost, strong_rule_count, any_risk_rule_count = self._compute_rule_boost(
            indicators
        )
        risk_score = round(max(0.0, min(100.0, base_score + rule_boost)), 2)

        active_features = (
            int(model_evidence.get("active_feature_count", 0))
            if model_evidence is not None
            else 1
        )

        uncertainty_reasons: List[str] = []
        if warnings:
            uncertainty_reasons.extend(warnings)
        if active_features == 0:
            uncertainty_reasons.append(
                "No recognizable model features were extracted from the input."
            )
        if model_confidence < self.config.uncertain_confidence_threshold:
            uncertainty_reasons.append(
                f"Model confidence ({model_confidence:.2%}) is below the "
                f"{self.config.uncertain_confidence_threshold:.0%} certainty threshold."
            )

        pred_norm = str(prediction).lower().strip()
        is_benign_pred = pred_norm in BENIGN_LABELS
        is_threat_pred = pred_norm in POSITIVE_THREAT_LABELS

        # Conflict: model says benign, but rule indicators show strong threat cues
        if is_benign_pred and (
            rule_boost >= self.config.conflict_rule_boost_threshold
            or strong_rule_count >= 1
        ):
            uncertainty_reasons.append(
                "Conflicting signals: model predicted benign/legitimate, but "
                "rule-based indicators flagged suspicious structural or language cues."
            )

        # Conflict: model says threat with only moderate confidence and zero rule support
        if (
            is_threat_pred
            and model_confidence < self.config.moderate_confidence_threshold
            and any_risk_rule_count == 0
            and active_features <= 1
        ):
            uncertainty_reasons.append(
                "Conflicting/weak signals: moderate model threat score without "
                "corroborating rule indicators or sufficient active features."
            )

        if uncertainty_reasons:
            risk_level = "Uncertain"
        elif risk_score >= self.config.high_risk_score_threshold or (
            is_threat_pred and risk_score >= 60.0
        ):
            risk_level = "High"
        elif risk_score >= self.config.medium_risk_score_threshold or is_threat_pred:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        confidence_note = self._build_confidence_note(
            task=task,
            risk_level=risk_level,
            risk_score=risk_score,
            model_confidence=model_confidence,
            uncertainty_reasons=uncertainty_reasons,
        )

        return {
            "risk_level": risk_level,
            "risk_score": risk_score,
            "confidence_note": confidence_note,
            "limitation_note": base_limitations.get(
                "limitation_note",
                "Local static analysis only; no network or reputation checks performed.",
            ),
            "uncertainty_reasons": uncertainty_reasons,
            "is_calibrated_probability": False,
        }

    @staticmethod
    def _extract_threat_probability(probabilities: Dict[str, float]) -> float:
        """Return probability of the positive threat class (spam/phishing)."""
        for label in ("spam", "phishing"):
            if label in probabilities:
                return float(max(0.0, min(1.0, probabilities[label])))
        return 0.0

    def _compute_rule_boost(
        self, indicators: Sequence[Dict[str, Any]]
    ) -> Tuple[float, int, int]:
        """Sum heuristic rule boosts; never reduce risk for HTTPS or single keywords."""
        boost = 0.0
        strong_count = 0
        risk_rule_count = 0

        for item in indicators:
            impact = str(item.get("risk_impact", "neutral")).lower()
            severity = str(item.get("severity", "info")).lower()
            if impact != "increases_risk":
                continue

            risk_rule_count += 1
            weight = item.get("score_weight")
            if isinstance(weight, (int, float)):
                boost += float(weight)
            elif severity == "high":
                boost += 12.0
            elif severity == "medium":
                boost += 7.0
            elif severity == "low":
                boost += 3.5

            if severity == "high":
                strong_count += 1

        capped_boost = min(self.config.max_rule_boost, max(0.0, boost))
        return capped_boost, strong_count, risk_rule_count

    @staticmethod
    def _build_confidence_note(
        task: str,
        risk_level: str,
        risk_score: float,
        model_confidence: float,
        uncertainty_reasons: Sequence[str],
    ) -> str:
        """Build a clear, non-misleading note distinguishing confidence from risk."""
        base = (
            f"Model confidence is {model_confidence:.1%}; heuristic risk_score is "
            f"{risk_score:.1f}/100 (triage score, NOT a calibrated probability)."
        )
        if uncertainty_reasons:
            return f"{base} Marked Uncertain: {' '.join(uncertainty_reasons)}"
        if task == "url" and risk_level == "Low":
            return (
                f"{base} Caution: URL structural model misses ~43% of test phishing "
                "URLs (56.67% recall); a Low rating does not guarantee safety."
            )
        return base
