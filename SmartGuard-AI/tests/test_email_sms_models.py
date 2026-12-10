"""Verification tests for Phase 3 email and SMS spam/phishing models."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.email_detector import EmailDetector
from src.detection.sms_detector import SMSDetector

MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"
EMAIL_MODEL_PATH = MODELS_DIR / "email_pipeline.joblib"
SMS_MODEL_PATH = MODELS_DIR / "sms_pipeline.joblib"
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


def test_joblib_pipelines_load_cleanly() -> None:
    assert EMAIL_MODEL_PATH.is_file(), "email_pipeline.joblib is missing"
    assert SMS_MODEL_PATH.is_file(), "sms_pipeline.joblib is missing"

    email_pipe = joblib.load(EMAIL_MODEL_PATH)
    sms_pipe = joblib.load(SMS_MODEL_PATH)

    assert isinstance(email_pipe, Pipeline)
    assert isinstance(sms_pipe, Pipeline)
    assert set(email_pipe.named_steps.keys()) == {"preprocessor", "tfidf", "classifier"}
    assert set(sms_pipe.named_steps.keys()) == {"preprocessor", "tfidf", "classifier"}


def test_email_detector_raw_predictions() -> None:
    detector = EmailDetector(EMAIL_MODEL_PATH)

    spam_res = detector.predict(
        subject="URGENT: Verify your bank account NOW!",
        body="Click http://phish.example.com/login to claim your $5000 reward immediately.",
        sender="alerts@suspicious-bank-verify.com",
    )
    legit_res = detector.predict(
        subject="Q3 Sprint Planning Notes",
        body="Hi team, please review the attached agenda before tomorrow's 10am meeting.",
        sender="manager@company.com",
    )

    for res in (spam_res, legit_res):
        assert res["label"] in {"spam", "legitimate"}
        assert res["is_spam"] is (res["label"] == "spam")
        assert 0.0 <= res["confidence"] <= 1.0
        assert set(res["probabilities"].keys()) == {"legitimate", "spam"}
        assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)

    assert spam_res["label"] == "spam"
    assert legit_res["label"] == "legitimate"


def test_email_detector_long_and_edge_inputs() -> None:
    detector = EmailDetector(EMAIL_MODEL_PATH)

    long_body = ("Quarterly project status update and meeting notes. " * 1400).strip()
    assert len(long_body) >= 65000
    long_res = detector.predict(
        subject="Monthly Status Report",
        body=long_body,
        sender="team@company.com",
    )
    assert long_res["label"] in {"spam", "legitimate"}
    assert sum(long_res["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)

    for edge_subject, edge_body, edge_sender in [
        ("", "", None),
        ("   ", "   ", "   "),
        (None, None, None),
        ("<html></html>", "<p>!!!</p> https://example.com", "noreply@example.com"),
    ]:
        res = detector.predict(subject=edge_subject, body=edge_body, sender=edge_sender)
        assert res["label"] in {"spam", "legitimate"}
        assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)


def test_sms_detector_raw_and_edge_inputs() -> None:
    detector = SMSDetector(SMS_MODEL_PATH)

    spam_res = detector.predict(
        "URGENT! You have won a FREE GBP 1000 prize! Call 08001234567 now to claim!"
    )
    ham_res = detector.predict("Hey, are we still meeting for lunch at 1pm?")

    for res in (spam_res, ham_res):
        assert res["label"] in {"spam", "ham"}
        assert res["is_spam"] is (res["label"] == "spam")
        assert 0.0 <= res["confidence"] <= 1.0
        assert set(res["probabilities"].keys()) == {"ham", "spam"}
        assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)

    assert spam_res["label"] == "spam"
    assert ham_res["label"] == "ham"

    for edge_msg in ["", "   ", None, "!!! ??? $$$"]:
        res = detector.predict(edge_msg)
        assert res["label"] in {"spam", "ham"}
        assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)


def test_evaluation_results_json_is_valid_and_consistent() -> None:
    assert EVAL_RESULTS_PATH.is_file(), "evaluation_results.json is missing"
    data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))

    assert data["random_state"] == 42
    assert data["split_ratio"] == {"train": 0.7, "validation": 0.15, "test": 0.15}

    for modality, model_path in [
        ("email", EMAIL_MODEL_PATH),
        ("sms", SMS_MODEL_PATH),
    ]:
        section = data[modality]
        splits = section["split_sizes"]
        assert splits["train"] + splits["validation"] + splits["test"] == splits["total"]

        val_models = section["validation"]
        assert set(val_models.keys()) == {"MultinomialNB", "LogisticRegression"}
        for metrics in val_models.values():
            _assert_metrics_match_confusion_matrix(metrics, splits["validation"])

        selected = section["selected_model"]
        assert selected in val_models
        test_models = section["test"]
        assert list(test_models.keys()) == [selected]
        _assert_metrics_match_confusion_matrix(test_models[selected], splits["test"])

        assert section["model_artifact"]["size_bytes"] == model_path.stat().st_size


def test_datasets_exist_and_unmodified() -> None:
    data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))

    email_csv = DATASETS_DIR / "email.csv"
    sms_csv = DATASETS_DIR / "sms.csv"
    urls_csv = DATASETS_DIR / "urls.csv"

    for csv_path in (email_csv, sms_csv, urls_csv):
        assert csv_path.is_file(), f"{csv_path.name} is missing"
        assert csv_path.stat().st_size > 0, f"{csv_path.name} is empty"
        assert csv_path.stat().st_mtime <= EMAIL_MODEL_PATH.stat().st_mtime

    with email_csv.open("r", encoding="utf-8", newline="") as f:
        email_rows = sum(1 for _ in csv.reader(f)) - 1
    with sms_csv.open("r", encoding="utf-8", newline="") as f:
        sms_rows = sum(1 for _ in csv.reader(f)) - 1

    assert email_rows == data["email"]["split_sizes"]["total"]
    assert sms_rows == data["sms"]["split_sizes"]["total"]
