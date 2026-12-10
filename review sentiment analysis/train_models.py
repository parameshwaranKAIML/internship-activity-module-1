"""Machine Learning Model Training and Comparison for Customer Review Sentiment Analysis.

Loads the saved TF-IDF training and validation matrices/labels, trains
Logistic Regression, Multinomial Naive Bayes, and Linear SVM exclusively on
the training split, evaluates each on the validation split, compares metrics,
selects the best model by macro F1-score, saves all trained models and reports,
and generates comparison and confusion matrix visualizations.
"""

from __future__ import annotations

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
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

TFIDF_DIR = Path("models") / "tfidf"
TRAINED_DIR = Path("models") / "trained"
REPORTS_DIR = Path("reports")

LABEL_ORDER = ["negative", "neutral", "positive"]
RANDOM_SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_tfidf_splits(
    tfidf_dir: Path = TFIDF_DIR,
) -> Tuple[sparse.csr_matrix, np.ndarray, sparse.csr_matrix, np.ndarray]:
    """Load training and validation TF-IDF matrices and labels."""
    required_files = [
        tfidf_dir / "X_train.npz",
        tfidf_dir / "y_train.joblib",
        tfidf_dir / "X_validation.npz",
        tfidf_dir / "y_validation.joblib",
    ]
    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required TF-IDF artifact not found: {path}")

    X_train = sparse.load_npz(tfidf_dir / "X_train.npz")
    y_train = joblib.load(tfidf_dir / "y_train.joblib")
    X_val = sparse.load_npz(tfidf_dir / "X_validation.npz")
    y_val = joblib.load(tfidf_dir / "y_validation.joblib")

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: train={X_train.shape[1]}, val={X_val.shape[1]}"
        )
    if X_train.shape[0] != len(y_train) or X_val.shape[0] != len(y_val):
        raise ValueError("Sample count mismatch between feature matrices and labels.")

    return X_train, y_train, X_val, y_val


def build_models() -> Dict[str, Tuple[str, Any]]:
    """Return dictionary mapping model key to (display_name, estimator)."""
    return {
        "logistic_regression": (
            "Logistic Regression",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
        ),
        "naive_bayes": (
            "Multinomial Naive Bayes",
            MultinomialNB(alpha=1.0),
        ),
        "linear_svm": (
            "Linear SVM",
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_SEED,
                max_iter=2000,
            ),
        ),
    }


def train_and_evaluate(
    model_key: str,
    display_name: str,
    estimator: Any,
    X_train: sparse.csr_matrix,
    y_train: np.ndarray,
    X_val: sparse.csr_matrix,
    y_val: np.ndarray,
) -> Dict[str, Any]:
    """Train estimator on training split and evaluate on validation split."""
    logger.info("Training %s on %d samples...", display_name, X_train.shape[0])
    caught_warnings: List[str] = []

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X_train, y_train)
        for item in w:
            msg = f"{item.category.__name__}: {item.message}"
            caught_warnings.append(msg)
            logger.warning("%s warning: %s", display_name, msg)

    y_pred = estimator.predict(X_val)

    acc = float(accuracy_score(y_val, y_pred))
    prec = float(precision_score(y_val, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_val, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))

    cls_report = classification_report(
        y_val,
        y_pred,
        labels=LABEL_ORDER,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_val, y_pred, labels=LABEL_ORDER)

    return {
        "model_key": model_key,
        "model_name": display_name,
        "estimator": estimator,
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
        "classification_report": cls_report,
        "confusion_matrix": cm,
        "warnings": caught_warnings,
    }


def save_trained_models(
    results: List[Dict[str, Any]],
    output_dir: Path = TRAINED_DIR,
) -> Dict[str, Path]:
    """Save trained models using joblib."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}
    for res in results:
        model_path = output_dir / f"{res['model_key']}.joblib"
        joblib.dump(res["estimator"], model_path)
        saved_paths[res["model_key"]] = model_path
        logger.info("Saved %s to %s", res["model_name"], model_path)
    return saved_paths


def save_comparison_csv(
    results: List[Dict[str, Any]],
    output_path: Path,
) -> pd.DataFrame:
    """Save validation comparison metrics to CSV sorted by macro F1-score."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "model_key": r["model_key"],
            "model_name": r["model_name"],
            "accuracy": round(r["accuracy"], 4),
            "precision_macro": round(r["precision_macro"], 4),
            "recall_macro": round(r["recall_macro"], 4),
            "f1_macro": round(r["f1_macro"], 4),
            "warnings_count": len(r["warnings"]),
        }
        for r in results
    ]
    df = pd.DataFrame(rows).sort_values(by="f1_macro", ascending=False).reset_index(
        drop=True
    )
    df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info("Saved model comparison CSV to %s", output_path)
    return df


def plot_metric_comparison(
    comparison_df: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> Path:
    """Generate and save a bar chart comparing models on a given metric."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        comparison_df["model_name"],
        comparison_df[metric_col],
        color=["#2b6cb0", "#38a169", "#dd6b20"][: len(comparison_df)],
    )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved chart to %s", output_path)
    return output_path


def plot_confusion_matrices(
    results: List[Dict[str, Any]],
    reports_dir: Path = REPORTS_DIR,
) -> Dict[str, Path]:
    """Generate and save a confusion matrix plot for each trained model."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    saved_charts: Dict[str, Path] = {}

    for res in results:
        fig, ax = plt.subplots(figsize=(6, 5))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=res["confusion_matrix"],
            display_labels=LABEL_ORDER,
        )
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"Validation Confusion Matrix — {res['model_name']}")
        plt.tight_layout()

        out_path = reports_dir / f"confusion_matrix_{res['model_key']}.png"
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        saved_charts[res["model_key"]] = out_path
        logger.info("Saved confusion matrix chart to %s", out_path)

    return saved_charts


def generate_evaluation_report(
    comparison_df: pd.DataFrame,
    results: List[Dict[str, Any]],
    best_result: Dict[str, Any],
    output_path: Path,
) -> str:
    """Write a markdown evaluation report for validation results."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Customer Review Sentiment Analysis — Validation Model Evaluation",
        "",
        f"- **Selection Criterion:** Macro F1-score on validation set",
        f"- **Best Model:** `{best_result['model_name']}` "
        f"(Macro F1 = `{best_result['f1_macro']:.4f}`, "
        f"Accuracy = `{best_result['accuracy']:.4f}`)",
        f"- **Label Order:** `{LABEL_ORDER}`",
        "",
        "## 1. Validation Comparison Summary",
        "",
        "| Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Warnings |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['model_name']} | {row['accuracy']:.4f} | "
            f"{row['precision_macro']:.4f} | {row['recall_macro']:.4f} | "
            f"{row['f1_macro']:.4f} | {int(row['warnings_count'])} |"
        )

    lines.extend(["", "## 2. Per-Model Classification Reports & Confusion Matrices", ""])

    results_by_key = {r["model_key"]: r for r in results}
    for _, row in comparison_df.iterrows():
        res = results_by_key[row["model_key"]]
        cm = res["confusion_matrix"]
        lines.extend(
            [
                f"### {res['model_name']}",
                "",
                "```text",
                res["classification_report"].rstrip(),
                "```",
                "",
                "**Confusion Matrix:**",
                "",
                "| True \\ Pred | negative | neutral | positive |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for idx, lbl in enumerate(LABEL_ORDER):
            lines.append(
                f"| **{lbl}** | {cm[idx, 0]} | {cm[idx, 1]} | {cm[idx, 2]} |"
            )
        lines.append("")

    report_text = "\n".join(lines) + "\n"
    output_path.write_text(report_text, encoding="utf-8")
    logger.info("Saved markdown evaluation report to %s", output_path)
    return report_text


def main() -> None:
    """Run Phase 4 training, validation evaluation, comparison, and artifact saving."""
    X_train, y_train, X_val, y_val = load_tfidf_splits(TFIDF_DIR)
    logger.info(
        "Loaded TF-IDF splits: X_train=%s, X_val=%s",
        X_train.shape,
        X_val.shape,
    )

    models = build_models()
    results: List[Dict[str, Any]] = []
    for model_key, (display_name, estimator) in models.items():
        res = train_and_evaluate(
            model_key=model_key,
            display_name=display_name,
            estimator=estimator,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
        )
        results.append(res)

    best_result = max(results, key=lambda r: r["f1_macro"])
    save_trained_models(results, TRAINED_DIR)
    comparison_df = save_comparison_csv(results, REPORTS_DIR / "model_comparison.csv")

    plot_metric_comparison(
        comparison_df,
        metric_col="accuracy",
        title="Validation Accuracy Comparison",
        ylabel="Accuracy",
        output_path=REPORTS_DIR / "accuracy_comparison.png",
    )
    plot_metric_comparison(
        comparison_df,
        metric_col="f1_macro",
        title="Validation Macro F1-Score Comparison",
        ylabel="Macro F1-Score",
        output_path=REPORTS_DIR / "f1_comparison.png",
    )
    plot_confusion_matrices(results, REPORTS_DIR)

    generate_evaluation_report(
        comparison_df=comparison_df,
        results=results,
        best_result=best_result,
        output_path=REPORTS_DIR / "model_evaluation.md",
    )

    print("\n" + "=" * 70)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 70)
    print(comparison_df.to_string(index=False))
    print(
        f"\nBest Model (by Macro F1-score): {best_result['model_name']} "
        f"(f1_macro={best_result['f1_macro']:.4f}, accuracy={best_result['accuracy']:.4f})"
    )

    for res in results:
        print("\n" + "-" * 70)
        print(f"Model: {res['model_name']}")
        print("-" * 70)
        print(res["classification_report"])
        print("Confusion Matrix (rows=true, cols=pred; order=negative, neutral, positive):")
        print(res["confusion_matrix"])
        if res["warnings"]:
            print(f"Warnings: {res['warnings']}")


if __name__ == "__main__":
    main()
