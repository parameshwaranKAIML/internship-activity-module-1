"""SMS spam detection pipeline and inference wrapper."""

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
)

DEFAULT_SMS_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "sms_pipeline.joblib"
)


def build_sms_pipeline(
    classifier: Any = None,
    max_features: int = 4000,
) -> Pipeline:
    """Build a scikit-learn Pipeline for raw SMS message classification."""
    config = PreprocessorConfig.for_sms()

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


class SMSDetector:
    """Inference wrapper for the trained SMS spam detection pipeline."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        pipeline: Optional[Pipeline] = None,
    ) -> None:
        if pipeline is not None:
            self.pipeline = pipeline
            self.model_path = Path(model_path) if model_path else None
        else:
            self.model_path = Path(model_path) if model_path else DEFAULT_SMS_MODEL_PATH
            self.pipeline = joblib.load(self.model_path)

    def predict(self, message: Optional[str]) -> Dict[str, Any]:
        """Predict spam/ham from a raw SMS message string."""
        text = "" if message is None else str(message)
        pred_label = str(self.pipeline.predict([text])[0])

        probabilities: Dict[str, float] = {}
        confidence: Optional[float] = None
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([text])[0]
            classes = [str(c) for c in self.pipeline.classes_]
            probabilities = {cls: float(p) for cls, p in zip(classes, probs)}
            confidence = float(max(probs))

        return {
            "label": pred_label,
            "is_spam": pred_label == "spam",
            "confidence": confidence,
            "probabilities": probabilities,
        }
