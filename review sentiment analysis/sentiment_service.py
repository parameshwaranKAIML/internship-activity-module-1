"""Sentiment analysis inference service.

Loads the trained model, TF-IDF vectorizer, and configuration once at startup
and reuses the exact `preprocess_text` function from `preprocess_data.py`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from preprocess_data import preprocess_text

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = BASE_DIR / "models" / "final"


class SentimentService:
    """Singleton-style service for loading artifacts and predicting sentiment."""

    def __init__(self, models_dir: Path | str = DEFAULT_MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.model: Any = None
        self.vectorizer: Any = None
        self.config: Dict[str, Any] = {}
        self.load_error: Optional[str] = None
        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load model, vectorizer, and config JSON once from disk."""
        model_path = self.models_dir / "best_model.joblib"
        vectorizer_path = self.models_dir / "best_vectorizer.joblib"
        config_path = self.models_dir / "best_config.json"

        try:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            if config_path.exists():
                with config_path.open("r", encoding="utf-8") as f:
                    self.config = json.load(f)
            else:
                self.config = {}
            self.load_error = None
            logger.info("Loaded sentiment model and vectorizer from %s", self.models_dir)
        except Exception as exc:  # pragma: no cover - defensive startup guard
            self.model = None
            self.vectorizer = None
            self.load_error = str(exc)
            logger.exception("Failed to load sentiment artifacts: %s", exc)

    @property
    def model_loaded(self) -> bool:
        """Return True if the trained model is loaded."""
        return self.model is not None

    @property
    def vectorizer_loaded(self) -> bool:
        """Return True if the TF-IDF vectorizer is loaded."""
        return self.vectorizer is not None

    @property
    def is_ready(self) -> bool:
        """Return True if both model and vectorizer are loaded."""
        return self.model_loaded and self.vectorizer_loaded

    def get_model_info(self) -> Dict[str, Any]:
        """Return summary metadata about the loaded model and configuration."""
        model_params = self.config.get("model_params", {})
        return {
            "model_family": model_params.get(
                "model_family",
                type(self.model).__name__ if self.model is not None else None,
            ),
            "selection_metric": self.config.get("selection_metric"),
            "label_order": self.config.get("label_order"),
        }

    def predict_sentiment(self, review: str) -> Dict[str, Any]:
        """Preprocess a review string and return predicted sentiment and probabilities."""
        if not isinstance(review, str):
            raise ValueError("Field 'review' must be a string.")

        if not review.strip():
            raise ValueError("Field 'review' must not be empty.")

        if not self.is_ready:
            raise RuntimeError("Sentiment model artifacts are not loaded.")

        cleaned_text = preprocess_text(review)
        if not cleaned_text:
            raise ValueError(
                "Review contains no usable text after preprocessing "
                "(for example, only URLs, HTML tags, or symbols)."
            )

        features = self.vectorizer.transform([cleaned_text])
        predicted_sentiment = str(self.model.predict(features)[0])

        result: Dict[str, Any] = {
            "review": review,
            "cleaned_text": cleaned_text,
            "sentiment": predicted_sentiment,
        }

        if hasattr(self.model, "predict_proba"):
            proba_row = self.model.predict_proba(features)[0]
            classes = [str(label) for label in self.model.classes_]
            result["probabilities"] = {
                label: round(float(prob), 4)
                for label, prob in zip(classes, proba_row)
            }

        return result


_service: Optional[SentimentService] = None


def get_sentiment_service(models_dir: Path | str = DEFAULT_MODELS_DIR) -> SentimentService:
    """Return the shared SentimentService instance, creating it once if needed."""
    global _service
    if _service is None:
        _service = SentimentService(models_dir=models_dir)
    return _service


def predict_sentiment(review: str) -> Dict[str, Any]:
    """Convenience function that predicts sentiment using the shared service."""
    return get_sentiment_service().predict_sentiment(review)
