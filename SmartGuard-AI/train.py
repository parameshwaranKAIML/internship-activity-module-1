"""Train and evaluate Email, SMS, and URL spam/phishing detection models."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.detection.email_detector import build_email_pipeline
from src.detection.sms_detector import build_sms_pipeline
from src.detection.url_detector import build_url_pipeline
from src.evaluation.metrics import compute_binary_metrics, save_evaluation_results

PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
WHITESPACE_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^\w\s]")


def normalize_for_overlap(text: str) -> str:
    """Normalize text for near-duplicate overlap checks across splits."""
    cleaned = NON_ALNUM_RE.sub(" ", str(text).lower())
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_url_for_overlap(url: str) -> str:
    """Normalize URLs for near-duplicate overlap checks across splits."""
    normalized = str(url).strip().lower()
    normalized = re.sub(r"^https?://", "", normalized)
    normalized = re.sub(r"^www\.", "", normalized)
    return normalized.rstrip("/")


def compute_split_overlap(
    train_texts: Iterable[str],
    val_texts: Iterable[str],
    test_texts: Iterable[str],
    normalizer: Callable[[str], str] = normalize_for_overlap,
) -> Dict[str, Any]:
    """Compute exact and normalized overlap across train/val/test splits."""
    train_list = [str(t) for t in train_texts]
    val_list = [str(t) for t in val_texts]
    test_list = [str(t) for t in test_texts]

    train_exact = set(train_list)
    val_exact = set(val_list)
    test_exact = set(test_list)

    train_norm = {normalizer(t) for t in train_list}
    val_norm = {normalizer(t) for t in val_list}
    test_norm = {normalizer(t) for t in test_list}

    return {
        "exact": {
            "train_val_unique": len(train_exact & val_exact),
            "train_test_unique": len(train_exact & test_exact),
            "val_test_unique": len(val_exact & test_exact),
            "val_rows_in_train": sum(1 for t in val_list if t in train_exact),
            "test_rows_in_train": sum(1 for t in test_list if t in train_exact),
        },
        "normalized": {
            "train_val_unique": len(train_norm & val_norm),
            "train_test_unique": len(train_norm & test_norm),
            "val_test_unique": len(val_norm & test_norm),
            "val_rows_in_train": sum(
                1 for t in val_list if normalizer(t) in train_norm
            ),
            "test_rows_in_train": sum(
                1 for t in test_list if normalizer(t) in train_norm
            ),
        },
    }


def stratified_split(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    random_state: int = RANDOM_STATE,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    """Perform a stratified 70% train / 15% validation / 15% test split."""
    texts = df[text_col].astype(str).tolist()
    labels = df[label_col].astype(str).tolist()

    X_train, X_temp, y_train, y_temp = train_test_split(
        texts,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=random_state,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def selection_score(metrics: Dict[str, Any]) -> float:
    """Compute validation selection score balancing F1-score and spam recall."""
    return 0.6 * float(metrics["f1_score"]) + 0.4 * float(metrics["recall"])


def train_and_select(
    task_name: str,
    dataset_path: Path,
    labels_order: List[str],
    positive_label: str,
    pipeline_builder: Any,
    output_model_path: Path,
    text_col: str = "text",
    normalizer: Callable[[str], str] = normalize_for_overlap,
    candidates: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train candidate models on train split, select on validation, evaluate on test."""
    df = pd.read_csv(dataset_path)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        df, text_col=text_col
    )

    overlap = compute_split_overlap(X_train, X_val, X_test, normalizer=normalizer)
    split_sizes = {
        "total": len(df),
        "train": len(X_train),
        "validation": len(X_val),
        "test": len(X_test),
    }

    print(f"\n=== {task_name.upper()} DATASET ===")
    print(
        f"Splits (70/15/15): total={split_sizes['total']}, "
        f"train={split_sizes['train']}, val={split_sizes['validation']}, "
        f"test={split_sizes['test']}"
    )
    print(
        f"Exact overlap: train-val={overlap['exact']['train_val_unique']} "
        f"(rows={overlap['exact']['val_rows_in_train']}), "
        f"train-test={overlap['exact']['train_test_unique']} "
        f"(rows={overlap['exact']['test_rows_in_train']}), "
        f"val-test={overlap['exact']['val_test_unique']}"
    )
    print(
        f"Normalized overlap: train-val={overlap['normalized']['train_val_unique']} "
        f"(rows={overlap['normalized']['val_rows_in_train']}), "
        f"train-test={overlap['normalized']['train_test_unique']} "
        f"(rows={overlap['normalized']['test_rows_in_train']}), "
        f"val-test={overlap['normalized']['val_test_unique']}"
    )

    if candidates is None:
        candidates = {
            "MultinomialNB": MultinomialNB(),
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        }

    validation_results: Dict[str, Any] = {}
    trained_pipelines: Dict[str, Any] = {}

    for model_name, clf in candidates.items():
        t0 = time.perf_counter()
        pipeline = pipeline_builder(classifier=clf)
        pipeline.fit(X_train, y_train)
        train_seconds = time.perf_counter() - t0

        y_val_pred = pipeline.predict(X_val)
        val_metrics = compute_binary_metrics(
            y_val,
            y_val_pred,
            positive_label=positive_label,
            labels=labels_order,
        )
        val_metrics["selection_score"] = selection_score(val_metrics)
        val_metrics["train_time_seconds"] = round(train_seconds, 4)

        validation_results[model_name] = val_metrics
        trained_pipelines[model_name] = pipeline

        print(
            f"[Validation] {task_name} {model_name}: "
            f"acc={val_metrics['accuracy']:.4f}, "
            f"prec={val_metrics['precision']:.4f}, "
            f"rec={val_metrics['recall']:.4f}, "
            f"f1={val_metrics['f1_score']:.4f}, "
            f"sel_score={val_metrics['selection_score']:.4f}, "
            f"cm={val_metrics['confusion_matrix']}"
        )

    best_model_name = max(
        validation_results.keys(),
        key=lambda name: (
            validation_results[name]["selection_score"],
            validation_results[name]["f1_score"],
            validation_results[name]["recall"],
        ),
    )
    best_pipeline = trained_pipelines[best_model_name]

    y_test_pred = best_pipeline.predict(X_test)
    test_metrics = compute_binary_metrics(
        y_test,
        y_test_pred,
        positive_label=positive_label,
        labels=labels_order,
    )

    print(
        f"[Selected] {task_name}: {best_model_name} "
        f"(val_f1={validation_results[best_model_name]['f1_score']:.4f}, "
        f"val_recall={validation_results[best_model_name]['recall']:.4f})"
    )
    print(
        f"[Test] {task_name} {best_model_name}: "
        f"acc={test_metrics['accuracy']:.4f}, "
        f"prec={test_metrics['precision']:.4f}, "
        f"rec={test_metrics['recall']:.4f}, "
        f"f1={test_metrics['f1_score']:.4f}, "
        f"cm={test_metrics['confusion_matrix']}"
    )

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, output_model_path, compress=3)
    size_bytes = output_model_path.stat().st_size
    print(f"Saved {output_model_path} ({size_bytes / 1024:.2f} KB)")

    return {
        "dataset": str(dataset_path.relative_to(PROJECT_ROOT)),
        "split_sizes": split_sizes,
        "overlap": overlap,
        "validation": validation_results,
        "selected_model": best_model_name,
        "selection_criterion": "0.6 * validation_f1_score + 0.4 * validation_spam_recall",
        "test": {
            best_model_name: test_metrics,
        },
        "model_artifact": {
            "path": str(output_model_path.relative_to(PROJECT_ROOT)),
            "size_bytes": size_bytes,
        },
    }


def main() -> None:
    """Run training and evaluation for Email, SMS, and URL detectors."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    email_results = train_and_select(
        task_name="email",
        dataset_path=DATASETS_DIR / "email.csv",
        labels_order=["legitimate", "spam"],
        positive_label="spam",
        pipeline_builder=build_email_pipeline,
        output_model_path=MODELS_DIR / "email_pipeline.joblib",
    )

    sms_results = train_and_select(
        task_name="sms",
        dataset_path=DATASETS_DIR / "sms.csv",
        labels_order=["ham", "spam"],
        positive_label="spam",
        pipeline_builder=build_sms_pipeline,
        output_model_path=MODELS_DIR / "sms_pipeline.joblib",
    )

    url_results = train_and_select(
        task_name="url",
        dataset_path=DATASETS_DIR / "urls.csv",
        labels_order=["legitimate", "phishing"],
        positive_label="phishing",
        pipeline_builder=build_url_pipeline,
        output_model_path=MODELS_DIR / "url_pipeline.joblib",
        text_col="url",
        normalizer=normalize_url_for_overlap,
        candidates={
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        },
    )

    results = {
        "random_state": RANDOM_STATE,
        "split_ratio": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "email": email_results,
        "sms": sms_results,
        "url": url_results,
    }

    eval_path = MODELS_DIR / "evaluation_results.json"
    save_evaluation_results(results, eval_path)
    print(f"\nSaved evaluation summary to {eval_path}")


if __name__ == "__main__":
    main()
