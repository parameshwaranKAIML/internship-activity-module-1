"""Flask backend for Customer Review Sentiment Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, render_template, request

from sentiment_service import DEFAULT_MODELS_DIR, SentimentService, get_sentiment_service


def create_app(models_dir: Optional[Path | str] = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)

    if models_dir is None:
        service = get_sentiment_service(DEFAULT_MODELS_DIR)
    else:
        service = SentimentService(models_dir=models_dir)

    app.extensions["sentiment_service"] = service

    @app.get("/")
    def index() -> str:
        """Render the main Customer Sentiment Analyzer web interface."""
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> tuple:
        svc: SentimentService = app.extensions["sentiment_service"]
        is_ok = svc.is_ready
        payload = {
            "status": "ok" if is_ok else "degraded",
            "model_loaded": svc.model_loaded,
            "vectorizer_loaded": svc.vectorizer_loaded,
            "model_info": svc.get_model_info(),
        }
        return jsonify(payload), (200 if is_ok else 503)

    @app.post("/api/predict")
    def predict() -> tuple:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be a valid JSON object."}), 400

        if "review" not in data:
            return jsonify({"error": "Missing required field: 'review'."}), 400

        review = data["review"]
        if not isinstance(review, str):
            return jsonify({"error": "Field 'review' must be a string."}), 400

        if not review.strip():
            return jsonify({"error": "Field 'review' must not be empty."}), 400

        svc: SentimentService = app.extensions["sentiment_service"]
        try:
            result = svc.predict_sentiment(review)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503

        return jsonify(result), 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
