"""Verification tests for Phase 4 URL feature extraction and phishing model."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.url_detector import URLDetector
from src.features.url_features import (
    FEATURE_NAMES,
    URLFeatureExtractor,
    extract_url_feature_dict,
)

MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"
URL_MODEL_PATH = MODELS_DIR / "url_pipeline.joblib"
EVAL_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"


def _assert_metrics_match_confusion_matrix(entry: dict, expected_total: int) -> None:
    cm = entry["confusion_matrix"]
    assert isinstance(cm, list) and len(cm) == 2 and all(len(row) == 2 for row in cm)
    tn, fp = cm[0]
    fn, tp = cm[1]
    total = tn + fp + fn + tp
    assert total == expected_total
    assert entry["false_positives"] == fp
    assert entry["false_negatives"] == fn
    assert entry["support"]["total"] == expected_total

    expected_acc = (tp + tn) / total
    expected_prec = tp / (tp + fp) if (tp + fp) else 0.0
    expected_rec = tp / (tp + fn) if (tp + fn) else 0.0
    expected_f1 = (
        (2 * expected_prec * expected_rec / (expected_prec + expected_rec))
        if (expected_prec + expected_rec)
        else 0.0
    )

    assert entry["accuracy"] == pytest.approx(expected_acc, abs=1e-9)
    assert entry["precision"] == pytest.approx(expected_prec, abs=1e-9)
    assert entry["recall"] == pytest.approx(expected_rec, abs=1e-9)
    assert entry["f1_score"] == pytest.approx(expected_f1, abs=1e-9)


def _assert_valid_prediction(res: dict) -> None:
    assert res["label"] in {"legitimate", "phishing"}
    assert res["is_phishing"] is (res["label"] == "phishing")
    assert 0.0 <= res["confidence"] <= 1.0
    assert set(res["probabilities"].keys()) == {"legitimate", "phishing"}
    assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert set(res["features"].keys()) == set(FEATURE_NAMES)


def test_url_joblib_pipeline_loads_cleanly() -> None:
    assert URL_MODEL_PATH.is_file(), "url_pipeline.joblib is missing"
    pipe = joblib.load(URL_MODEL_PATH)
    assert isinstance(pipe, Pipeline)
    assert set(pipe.named_steps.keys()) == {"features", "scaler", "classifier"}


def test_valid_urls() -> None:
    detector = URLDetector(URL_MODEL_PATH)

    f1 = extract_url_feature_dict("https://www.example.com/about")
    assert f1["is_https"] == 1.0
    assert f1["is_ip_address"] == 0.0
    assert f1["is_shortener"] == 0.0
    assert f1["path_length"] > 0.0

    f2 = extract_url_feature_dict("http://shop.example.org/items?id=5")
    assert f2["is_https"] == 0.0
    assert f2["query_param_count"] == 1.0
    assert f2["path_length"] > 0.0

    for url in ("https://www.example.com/about", "http://shop.example.org/items?id=5"):
        _assert_valid_prediction(detector.predict(url))


def test_missing_schemes() -> None:
    detector = URLDetector(URL_MODEL_PATH)

    f_login = extract_url_feature_dict("example.com/login")
    assert f_login["is_https"] == 0.0
    assert f_login["hostname_length"] == float(len("example.com"))
    assert f_login["suspicious_keyword_count"] >= 1.0

    f_google = extract_url_feature_dict("google.com")
    assert f_google["is_https"] == 0.0
    assert f_google["hostname_length"] == float(len("google.com"))

    for url in ("example.com/login", "google.com"):
        _assert_valid_prediction(detector.predict(url))


def test_ip_based_urls() -> None:
    detector = URLDetector(URL_MODEL_PATH)

    for url in ("http://192.168.1.10/login", "http://[2001:db8::1]/admin"):
        feats = extract_url_feature_dict(url)
        assert feats["is_ip_address"] == 1.0
        assert feats["num_subdomains"] == 0.0
        _assert_valid_prediction(detector.predict(url))


def test_shortened_urls() -> None:
    detector = URLDetector(URL_MODEL_PATH)

    for url in ("https://bit.ly/3abcXYZ", "http://tinyurl.com/test"):
        feats = extract_url_feature_dict(url)
        assert feats["is_shortener"] == 1.0
        _assert_valid_prediction(detector.predict(url))


def test_malformed_urls() -> None:
    detector = URLDetector(URL_MODEL_PATH)

    bad_port = extract_url_feature_dict("http://example.com:99999/bad")
    assert bad_port["has_unusual_port"] == 1.0

    for url in ("http://[invalid", "http://example.com:99999/bad", "://bad-url"):
        feats = extract_url_feature_dict(url)
        assert set(feats.keys()) == set(FEATURE_NAMES)
        assert all(isinstance(v, float) for v in feats.values())
        _assert_valid_prediction(detector.predict(url))


def test_empty_and_none_inputs() -> None:
    detector = URLDetector(URL_MODEL_PATH)

    for empty_val in ("", "   ", None):
        feats = extract_url_feature_dict(empty_val)
        assert set(feats.keys()) == set(FEATURE_NAMES)
        assert all(v == 0.0 for v in feats.values())
        _assert_valid_prediction(detector.predict(empty_val))


def test_internationalized_domains() -> None:
    detector = URLDetector(URL_MODEL_PATH)

    for url in ("https://münchen.de/info", "https://xn--mnchen-3ya.de"):
        feats = extract_url_feature_dict(url)
        assert feats["is_idn"] == 1.0
        assert feats["hostname_length"] > 0.0
        _assert_valid_prediction(detector.predict(url))


def test_feature_extractor_consistency_and_names() -> None:
    extractor = URLFeatureExtractor()
    sample_urls = [
        "https://www.example.com/about",
        "example.com/login",
        "http://192.168.1.10/login",
        "https://bit.ly/3abcXYZ",
        "http://[invalid",
        "",
        "https://münchen.de/info",
    ]

    fitted = extractor.fit(sample_urls)
    assert fitted is extractor

    names_out = extractor.get_feature_names_out()
    assert isinstance(names_out, np.ndarray)
    assert list(names_out) == list(FEATURE_NAMES)
    assert len(names_out) == 16

    matrix = extractor.transform(sample_urls)
    assert isinstance(matrix, np.ndarray)
    assert matrix.dtype == np.float64
    assert matrix.shape == (len(sample_urls), len(FEATURE_NAMES))

    for row, url in zip(matrix, sample_urls):
        expected = [extract_url_feature_dict(url)[name] for name in FEATURE_NAMES]
        np.testing.assert_allclose(row, expected)

    empty_matrix = extractor.transform([])
    assert empty_matrix.shape == (0, len(FEATURE_NAMES))

    matrix_2d = extractor.transform(np.array(sample_urls, dtype=object).reshape(-1, 1))
    np.testing.assert_allclose(matrix_2d, matrix)


def test_url_evaluation_and_dataset_leakage() -> None:
    assert EVAL_RESULTS_PATH.is_file(), "evaluation_results.json is missing"
    data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))

    assert "url" in data
    section = data["url"]
    splits = section["split_sizes"]
    assert splits["train"] + splits["validation"] + splits["test"] == splits["total"]

    exact_overlap = section["overlap"]["exact"]
    assert exact_overlap["train_val_unique"] == 0
    assert exact_overlap["train_test_unique"] == 0
    assert exact_overlap["val_test_unique"] == 0
    assert exact_overlap["val_rows_in_train"] == 0
    assert exact_overlap["test_rows_in_train"] == 0

    norm_overlap = section["overlap"]["normalized"]
    assert norm_overlap["val_test_unique"] == 0

    val_models = section["validation"]
    assert "LogisticRegression" in val_models
    for metrics in val_models.values():
        _assert_metrics_match_confusion_matrix(metrics, splits["validation"])

    selected = section["selected_model"]
    assert selected in val_models
    test_models = section["test"]
    assert list(test_models.keys()) == [selected]
    _assert_metrics_match_confusion_matrix(test_models[selected], splits["test"])

    assert section["model_artifact"]["size_bytes"] == URL_MODEL_PATH.stat().st_size

    urls_csv = DATASETS_DIR / "urls.csv"
    assert urls_csv.is_file(), "datasets/urls.csv is missing"
    assert urls_csv.stat().st_size > 0
    assert urls_csv.stat().st_mtime <= URL_MODEL_PATH.stat().st_mtime

    with urls_csv.open("r", encoding="utf-8", newline="") as f:
        url_rows = sum(1 for _ in csv.reader(f)) - 1
    assert url_rows == splits["total"]
