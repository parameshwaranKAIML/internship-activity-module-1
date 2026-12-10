"""Model Improvement and Hyperparameter Tuning for Customer Review Sentiment Analysis.

Runs controlled validation-only experiments across TF-IDF configurations
(ngram_range and max_features), Logistic Regression (C values and L1/L2
regularization), and Multinomial Naive Bayes (alpha values). Selects the best
configuration by validation macro F1-score, saves the final model, vectorizer,
and exact configuration to `models/final/`, and writes detailed reports.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB

PREPROCESSED_DIR = Path("data") / "preprocessed"
FINAL_DIR = Path("models") / "final"
REPORTS_DIR = Path("reports")

LABEL_ORDER = ["negative", "neutral", "positive"]
RANDOM_SEED = 42

BASELINE_METRICS = {
    "model_name": "Logistic Regression (Baseline)",
    "accuracy": 0.5406,
    "precision_macro": 0.5433,
    "recall_macro": 0.5406,
    "f1_macro": 0.5411,
}

NGRAM_OPTIONS = [(1, 1), (1, 2)]
MAX_FEATURES_OPTIONS = [5000, 10000, 15000]
LR_C_VALUES = [0.01, 0.1, 1.0, 5.0, 10.0]
LR_REG_SETTINGS = [
    {"reg_type": "L2", "solver": "lbfgs", "l1_ratio": 0.0},
    {"reg_type": "L1", "solver": "liblinear", "l1_ratio": 1.0},
]
NB_ALPHA_VALUES = [0.1, 0.5, 1.0, 2.0]

PREPROCESSING_SETTINGS = {
    "lowercase": True,
    "remove_html_tags": True,
    "remove_urls": True,
    "normalize_repeated_characters": "3+ consecutive letters -> 2",
    "remove_unnecessary_special_chars": "keep a-z, 0-9, word-internal apostrophes",
    "preserve_negations": True,
    "remove_stopwords": False,
    "normalize_whitespace": True,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_preprocessed_train_val(
    data_dir: Path = PREPROCESSED_DIR,
) -> Tuple[pd.Series, np.ndarray, pd.Series, np.ndarray]:
    """Load preprocessed training and validation splits only (never test)."""
    train_path = data_dir / "train.csv"
    val_path = data_dir / "validation.csv"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Expected preprocessed train/validation CSVs in {data_dir}"
        )

    train_df = pd.read_csv(train_path, encoding="utf-8")
    val_df = pd.read_csv(val_path, encoding="utf-8")

    for name, df in (("train", train_df), ("validation", val_df)):
        if df["cleaned_text"].isna().any() or df["label"].isna().any():
            raise ValueError(f"Missing values found in '{name}' split.")

    return (
        train_df["cleaned_text"],
        train_df["label"].to_numpy(),
        val_df["cleaned_text"],
        val_df["label"].to_numpy(),
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Compute macro and class-wise metrics in fixed LABEL_ORDER."""
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
        zero_division=0,
    )

    metrics: Dict[str, Any] = {
        "accuracy": acc,
        "precision_macro": float(np.mean(prec)),
        "recall_macro": float(np.mean(rec)),
        "f1_macro": float(np.mean(f1)),
    }
    for idx, label in enumerate(LABEL_ORDER):
        metrics[f"{label}_precision"] = float(prec[idx])
        metrics[f"{label}_recall"] = float(rec[idx])
        metrics[f"{label}_f1"] = float(f1[idx])

    return metrics


def run_experiments(
    train_texts: pd.Series,
    y_train: np.ndarray,
    val_texts: pd.Series,
    y_val: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run TF-IDF and hyperparameter experiments and return results + best bundle."""
    records: List[Dict[str, Any]] = []
    best_bundle: Dict[str, Any] = {"f1_macro": -1.0}

    for ngram_range in NGRAM_OPTIONS:
        for max_features in MAX_FEATURES_OPTIONS:
            tfidf_params = {
                "ngram_range": ngram_range,
                "max_features": max_features,
                "min_df": 2,
                "max_df": 0.95,
                "sublinear_tf": True,
            }
            vectorizer = TfidfVectorizer(**tfidf_params)
            X_train = vectorizer.fit_transform(train_texts)
            X_val = vectorizer.transform(val_texts)
            vocab_size = len(vectorizer.vocabulary_)

            # 1. Logistic Regression experiments
            for reg in LR_REG_SETTINGS:
                for c_val in LR_C_VALUES:
                    base_lr = LogisticRegression(
                        C=c_val,
                        l1_ratio=reg["l1_ratio"],
                        solver=reg["solver"],
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_SEED,
                    )
                    estimator = (
                        OneVsRestClassifier(base_lr)
                        if reg["solver"] == "liblinear"
                        else base_lr
                    )
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always", ConvergenceWarning)
                        estimator.fit(X_train, y_train)
                        warn_count = len(w)

                    y_pred = estimator.predict(X_val)
                    metrics = evaluate_predictions(y_val, y_pred)

                    row = {
                        "model_family": "LogisticRegression",
                        "ngram_range": str(ngram_range),
                        "max_features": max_features,
                        "vocab_size": vocab_size,
                        "C": c_val,
                        "regularization": reg["reg_type"],
                        "solver": reg["solver"],
                        "alpha": None,
                        "warnings_count": warn_count,
                        **metrics,
                    }
                    records.append(row)

                    if metrics["f1_macro"] > best_bundle["f1_macro"]:
                        best_bundle = {
                            "f1_macro": metrics["f1_macro"],
                            "row": row,
                            "estimator": estimator,
                            "vectorizer": vectorizer,
                            "tfidf_params": {
                                **tfidf_params,
                                "ngram_range": list(ngram_range),
                            },
                            "model_params": {
                                "model_family": "LogisticRegression",
                                "C": c_val,
                                "l1_ratio": reg["l1_ratio"],
                                "regularization": reg["reg_type"],
                                "solver": reg["solver"],
                                "class_weight": "balanced",
                                "max_iter": 1000,
                                "random_state": RANDOM_SEED,
                            },
                            "y_pred": y_pred,
                        }

            # 2. Multinomial Naive Bayes experiments
            for alpha in NB_ALPHA_VALUES:
                estimator = MultinomialNB(alpha=alpha)
                estimator.fit(X_train, y_train)
                y_pred = estimator.predict(X_val)
                metrics = evaluate_predictions(y_val, y_pred)

                row = {
                    "model_family": "MultinomialNB",
                    "ngram_range": str(ngram_range),
                    "max_features": max_features,
                    "vocab_size": vocab_size,
                    "C": None,
                    "regularization": "Laplace/Lidstone",
                    "solver": "closed_form",
                    "alpha": alpha,
                    "warnings_count": 0,
                    **metrics,
                }
                records.append(row)

                if metrics["f1_macro"] > best_bundle["f1_macro"]:
                    best_bundle = {
                        "f1_macro": metrics["f1_macro"],
                        "row": row,
                        "estimator": estimator,
                        "vectorizer": vectorizer,
                        "tfidf_params": {
                            **tfidf_params,
                            "ngram_range": list(ngram_range),
                        },
                        "model_params": {
                            "model_family": "MultinomialNB",
                            "alpha": alpha,
                        },
                        "y_pred": y_pred,
                    }

    results_df = (
        pd.DataFrame(records)
        .sort_values(by="f1_macro", ascending=False)
        .reset_index(drop=True)
    )
    return results_df, best_bundle


def save_best_artifacts(
    best_bundle: Dict[str, Any],
    final_dir: Path = FINAL_DIR,
) -> Dict[str, Path]:
    """Save best model, fitted vectorizer, and exact configuration JSON."""
    final_dir.mkdir(parents=True, exist_ok=True)

    model_path = final_dir / "best_model.joblib"
    vec_path = final_dir / "best_vectorizer.joblib"
    config_path = final_dir / "best_config.json"

    joblib.dump(best_bundle["estimator"], model_path)
    joblib.dump(best_bundle["vectorizer"], vec_path)

    best_row = best_bundle["row"]
    config_payload = {
        "selection_metric": "validation_macro_f1",
        "validation_metrics": {
            "accuracy": round(best_row["accuracy"], 4),
            "precision_macro": round(best_row["precision_macro"], 4),
            "recall_macro": round(best_row["recall_macro"], 4),
            "f1_macro": round(best_row["f1_macro"], 4),
            "class_wise": {
                lbl: {
                    "precision": round(best_row[f"{lbl}_precision"], 4),
                    "recall": round(best_row[f"{lbl}_recall"], 4),
                    "f1": round(best_row[f"{lbl}_f1"], 4),
                }
                for lbl in LABEL_ORDER
            },
        },
        "model_params": best_bundle["model_params"],
        "tfidf_params": best_bundle["tfidf_params"],
        "preprocessing_settings": PREPROCESSING_SETTINGS,
        "label_order": LABEL_ORDER,
    }
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    logger.info("Saved best model to %s", model_path)
    logger.info("Saved best vectorizer to %s", vec_path)
    logger.info("Saved best configuration to %s", config_path)
    return {
        "model": model_path,
        "vectorizer": vec_path,
        "config": config_path,
    }


def save_best_confusion_matrix(
    y_val: np.ndarray,
    y_pred: np.ndarray,
    best_row: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot and save confusion matrix for the selected best model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_val, y_pred, labels=LABEL_ORDER)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABEL_ORDER)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(
        f"Best Model Validation Confusion Matrix\n"
        f"{best_row['model_family']} | ngram={best_row['ngram_range']} | "
        f"max_feat={best_row['max_features']}"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved best model confusion matrix to %s", output_path)
    return output_path


def generate_improvement_report(
    results_df: pd.DataFrame,
    best_bundle: Dict[str, Any],
    y_val: np.ndarray,
    output_path: Path,
) -> str:
    """Write markdown report comparing baseline vs. tuned results."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_row = best_bundle["row"]
    cls_report = classification_report(
        y_val,
        best_bundle["y_pred"],
        labels=LABEL_ORDER,
        digits=4,
        zero_division=0,
    )

    acc_delta = best_row["accuracy"] - BASELINE_METRICS["accuracy"]
    f1_delta = best_row["f1_macro"] - BASELINE_METRICS["f1_macro"]

    lines = [
        "# Customer Review Sentiment Analysis — Phase 5 Improvement Analysis",
        "",
        f"- **Total Experiments Run:** `{len(results_df)}` (validation split only; test split untouched)",
        f"- **Selection Metric:** Validation Macro F1-score",
        "",
        "## 1. Baseline vs. Improved Validation Performance",
        "",
        "| Metric | Phase 4 Baseline (LR) | Phase 5 Best Model | Change |",
        "| --- | ---: | ---: | ---: |",
        f"| Accuracy | {BASELINE_METRICS['accuracy']:.4f} | {best_row['accuracy']:.4f} | {acc_delta:+.4f} |",
        f"| Precision (macro) | {BASELINE_METRICS['precision_macro']:.4f} | {best_row['precision_macro']:.4f} | {best_row['precision_macro'] - BASELINE_METRICS['precision_macro']:+.4f} |",
        f"| Recall (macro) | {BASELINE_METRICS['recall_macro']:.4f} | {best_row['recall_macro']:.4f} | {best_row['recall_macro'] - BASELINE_METRICS['recall_macro']:+.4f} |",
        f"| **F1-score (macro)** | **{BASELINE_METRICS['f1_macro']:.4f}** | **{best_row['f1_macro']:.4f}** | **{f1_delta:+.4f}** |",
        "",
        "## 2. Selected Best Configuration",
        "",
        f"- **Model Family:** `{best_bundle['model_params']['model_family']}`",
        f"- **Model Parameters:** `{json.dumps(best_bundle['model_params'])}`",
        f"- **TF-IDF Parameters:** `{json.dumps(best_bundle['tfidf_params'])}`",
        f"- **Vocabulary Size:** `{best_row['vocab_size']:,}`",
        "",
        "## 3. Class-Wise Performance (Best Model on Validation)",
        "",
        "| Class | Precision | Recall | F1-Score |",
        "| --- | ---: | ---: | ---: |",
    ]

    for lbl in LABEL_ORDER:
        lines.append(
            f"| {lbl} | {best_row[f'{lbl}_precision']:.4f} | "
            f"{best_row[f'{lbl}_recall']:.4f} | {best_row[f'{lbl}_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "```text",
            cls_report.rstrip(),
            "```",
            "",
            "## 4. Top 10 Configurations by Validation Macro F1-Score",
            "",
            "| Rank | Model | ngram_range | max_features | C | Regularization | alpha | Accuracy | Macro F1 |",
            "| ---: | --- | --- | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )

    for idx, row in results_df.head(10).iterrows():
        c_str = f"{row['C']}" if pd.notna(row["C"]) else "-"
        a_str = f"{row['alpha']}" if pd.notna(row["alpha"]) else "-"
        lines.append(
            f"| {idx + 1} | {row['model_family']} | {row['ngram_range']} | "
            f"{int(row['max_features'])} | {c_str} | {row['regularization']} | "
            f"{a_str} | {row['accuracy']:.4f} | {row['f1_macro']:.4f} |"
        )

    report_text = "\n".join(lines) + "\n"
    output_path.write_text(report_text, encoding="utf-8")
    logger.info("Saved improvement analysis report to %s", output_path)
    return report_text


def main() -> None:
    """Execute Phase 5 hyperparameter tuning and save best model artifacts."""
    train_texts, y_train, val_texts, y_val = load_preprocessed_train_val(PREPROCESSED_DIR)
    logger.info(
        "Loaded train (%d) and validation (%d) splits.",
        len(train_texts),
        len(val_texts),
    )

    results_df, best_bundle = run_experiments(train_texts, y_train, val_texts, y_val)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results_csv_path = REPORTS_DIR / "hyperparameter_results.csv"
    results_df.to_csv(results_csv_path, index=False, encoding="utf-8")
    logger.info("Saved all %d experiment results to %s", len(results_df), results_csv_path)

    save_best_artifacts(best_bundle, FINAL_DIR)
    save_best_confusion_matrix(
        y_val=y_val,
        y_pred=best_bundle["y_pred"],
        best_row=best_bundle["row"],
        output_path=REPORTS_DIR / "best_model_confusion_matrix.png",
    )
    generate_improvement_report(
        results_df=results_df,
        best_bundle=best_bundle,
        y_val=y_val,
        output_path=REPORTS_DIR / "improvement_analysis.md",
    )

    best_row = best_bundle["row"]
    print("\n" + "=" * 70)
    print("TOP 5 CONFIGURATIONS (VALIDATION MACRO F1)")
    print("=" * 70)
    display_cols = [
        "model_family",
        "ngram_range",
        "max_features",
        "C",
        "regularization",
        "alpha",
        "accuracy",
        "f1_macro",
    ]
    print(results_df[display_cols].head(5).to_string(index=False))

    print("\n" + "=" * 70)
    print("BASELINE VS. IMPROVED")
    print("=" * 70)
    print(
        f"Baseline (Phase 4): Accuracy={BASELINE_METRICS['accuracy']:.4f}, "
        f"Macro F1={BASELINE_METRICS['f1_macro']:.4f}"
    )
    print(
        f"Improved (Phase 5): Accuracy={best_row['accuracy']:.4f}, "
        f"Macro F1={best_row['f1_macro']:.4f}"
    )
    print(
        f"Best Config: {best_bundle['model_params']} | "
        f"TF-IDF: {best_bundle['tfidf_params']}"
    )


if __name__ == "__main__":
    main()
