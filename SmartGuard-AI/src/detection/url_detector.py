"""URL phishing detection pipeline and inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.url_features import URLFeatureExtractor, extract_url_feature_dict

DEFAULT_URL_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "url_pipeline.joblib"
)


def build_url_pipeline(classifier: Any = None) -> Pipeline:
    """Build a scikit-learn Pipeline for raw URL phishing classification."""
    clf = (
        classifier
        if classifier is not None
        else LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    )
    return Pipeline(
        [
            ("features", URLFeatureExtractor()),
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )


class URLDetector:
    """Inference wrapper for the trained URL phishing detection pipeline."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        pipeline: Optional[Pipeline] = None,
    ) -> None:
        if pipeline is not None:
            self.pipeline = pipeline
            self.model_path = Path(model_path) if model_path else None
        else:
            self.model_path = Path(model_path) if model_path else DEFAULT_URL_MODEL_PATH
            self.pipeline = joblib.load(self.model_path)

    def predict(self, url: Optional[str]) -> Dict[str, Any]:
        """Predict phishing/legitimate from a raw URL string."""
        raw_url = "" if url is None else str(url).strip()
        features = extract_url_feature_dict(raw_url)
        pred_label = str(self.pipeline.predict([raw_url])[0])

        probabilities: Dict[str, float] = {}
        confidence: Optional[float] = None
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([raw_url])[0]
            classes = [str(c) for c in self.pipeline.classes_]
            probabilities = {cls: float(p) for cls, p in zip(classes, probs)}
            confidence = float(max(probs))

        return {
            "label": pred_label,
            "is_phishing": pred_label == "phishing",
            "confidence": confidence,
            "probabilities": probabilities,
            "features": features,
        }
