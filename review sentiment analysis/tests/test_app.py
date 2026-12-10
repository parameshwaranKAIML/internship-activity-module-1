"""Automated pytest suite for the Phase 7 Flask sentiment backend."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import joblib
import pytest

import app as app_module
import preprocess_data
import sentiment_service


@pytest.fixture()
def client():
    """Provide a Flask test client using the initialized app."""
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def test_index_returns_html_page(client):
    """GET / returns 200 HTML containing the application title."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.content_type
    html = response.get_data(as_text=True)
    assert "Customer Sentiment Analyzer" in html


def test_health_endpoint_returns_ready(client):
    """GET /api/health returns 200 with model_loaded=True and vectorizer_loaded=True."""
    response = client.get("/api/health")
    assert response.status_code == 200

    data = response.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["vectorizer_loaded"] is True
    assert "model_info" in data
    assert data["model_info"]["label_order"] == ["negative", "neutral", "positive"]


def test_predict_positive_review(client):
    """POST /api/predict returns 200 with review, sentiment, and probabilities ~1.0."""
    review = "The product quality is excellent"
    response = client.post("/api/predict", json={"review": review})
    assert response.status_code == 200

    data = response.get_json()
    assert data["review"] == review
    assert data["cleaned_text"] == preprocess_data.preprocess_text(review)
    assert data["sentiment"] in {"negative", "neutral", "positive"}
    assert "probabilities" in data
    assert set(data["probabilities"].keys()) == {"negative", "neutral", "positive"}
    assert abs(sum(data["probabilities"].values()) - 1.0) < 0.01


def test_predict_negation_preserves_not(client):
    """POST /api/predict with negation preserves 'not' in cleaned_text."""
    review = "This product is not good"
    response = client.post("/api/predict", json={"review": review})
    assert response.status_code == 200

    data = response.get_json()
    assert "not" in data["cleaned_text"].split()
    assert data["sentiment"] in {"negative", "neutral", "positive"}
    assert "probabilities" in data
    assert abs(sum(data["probabilities"].values()) - 1.0) < 0.01


@pytest.mark.parametrize(
    "payload",
    [
        {"review": ""},
        {"review": "   "},
        {"review": "https://example.com"},
        {},
        {"review": 123},
    ],
)
def test_predict_invalid_payloads_return_400(client, payload):
    """POST /api/predict returns 400 with a clear error for invalid/empty inputs."""
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 400

    data = response.get_json()
    assert isinstance(data, dict)
    assert isinstance(data.get("error"), str)
    assert len(data["error"]) > 0


def test_predict_missing_or_malformed_json_returns_400(client):
    """POST /api/predict returns 400 when JSON body is missing or malformed."""
    empty_resp = client.post("/api/predict", data="", content_type="application/json")
    assert empty_resp.status_code == 400
    assert empty_resp.get_json().get("error")

    bad_resp = client.post(
        "/api/predict",
        data="{not-valid-json",
        content_type="application/json",
    )
    assert bad_resp.status_code == 400
    assert bad_resp.get_json().get("error")


def test_artifacts_loaded_once_at_startup_and_preprocess_reused(client):
    """Model/vectorizer are not reloaded per request and preprocess_text is reused."""
    svc = app_module.app.extensions["sentiment_service"]
    assert svc is sentiment_service.get_sentiment_service()

    with patch.object(joblib, "load", wraps=joblib.load) as mock_load:
        with patch.object(
            sentiment_service,
            "preprocess_text",
            wraps=preprocess_data.preprocess_text,
        ) as mock_preprocess:
            resp1 = client.post("/api/predict", json={"review": "Fast shipping and great item"})
            resp2 = client.post("/api/predict", json={"review": "Terrible packaging"})

            assert resp1.status_code == 200
            assert resp2.status_code == 200
            assert mock_load.call_count == 0
            assert mock_preprocess.call_count == 2


def test_preprocess_data_import_does_not_run_dataset_script():
    """preprocess_data.py guards its main pipeline under if __name__ == '__main__'."""
    source = Path(preprocess_data.__file__).read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in source
    assert sentiment_service.preprocess_text is preprocess_data.preprocess_text


def test_no_test_csv_usage_in_backend():
    """Backend modules must not reference data/preprocessed/test.csv."""
    for filename in ("app.py", "sentiment_service.py"):
        content = (Path(app_module.__file__).resolve().parent / filename).read_text(
            encoding="utf-8"
        )
        assert "test.csv" not in content
