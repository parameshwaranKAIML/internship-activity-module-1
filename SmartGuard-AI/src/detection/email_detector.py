"""Email spam/phishing detection pipeline and inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocessing.text_preprocessor import (
    PreprocessorConfig,
    TextPreprocessor,
    combine_email_fields,
)

DEFAULT_EMAIL_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "email_pipeline.joblib"
)
DEFAULT_EMAIL_SPAM_THRESHOLD = 0.55


def build_email_pipeline(
    classifier: Any = None,
    max_chars: int = 15000,
    max_features: int = 5000,
) -> Pipeline:
    """Build a scikit-learn Pipeline for raw email text classification."""
    config = PreprocessorConfig.for_email()
    config.max_chars = max_chars

    clf = classifier if classifier is not None else MultinomialNB()
    return Pipeline(
        [
            ("preprocessor", TextPreprocessor(config)),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", clf),
        ]
    )


class EmailDetector:
    """Inference wrapper for the trained email spam/phishing detection pipeline."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        pipeline: Optional[Pipeline] = None,
        spam_threshold: float = DEFAULT_EMAIL_SPAM_THRESHOLD,
    ) -> None:
        if not (0.0 < float(spam_threshold) < 1.0):
            raise ValueError("spam_threshold must be strictly between 0.0 and 1.0.")
        self.spam_threshold = float(spam_threshold)

        if pipeline is not None:
            self.pipeline = pipeline
            self.model_path = Path(model_path) if model_path else None
        else:
            self.model_path = Path(model_path) if model_path else DEFAULT_EMAIL_MODEL_PATH
            self.pipeline = joblib.load(self.model_path)

    def predict_text(self, raw_text: Optional[str]) -> Dict[str, Any]:
        """Predict spam/legitimate from a single raw email text string."""
        text = "" if raw_text is None else str(raw_text)

        probabilities: Dict[str, float] = {}
        confidence: Optional[float] = None
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([text])[0]
            classes = [str(c) for c in self.pipeline.classes_]
            probabilities = {cls: float(p) for cls, p in zip(classes, probs)}
            confidence = float(max(probs))
            spam_prob = probabilities.get("spam", 0.0)
            pred_label = "spam" if spam_prob >= self.spam_threshold else "legitimate"
        else:
            pred_label = str(self.pipeline.predict([text])[0])

        return {
            "label": pred_label,
            "is_spam": pred_label == "spam",
            "confidence": confidence,
            "probabilities": probabilities,
            "threshold": self.spam_threshold,
        }

    def predict(
        self,
        subject: Optional[str] = "",
        body: Optional[str] = "",
        sender: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Combine raw email fields and run the trained detection pipeline."""
        combined = combine_email_fields(subject=subject, body=body, sender=sender)
        return self.predict_text(combined)
