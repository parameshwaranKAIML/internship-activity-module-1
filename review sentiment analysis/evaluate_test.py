"""Final Test Set Evaluation for Customer Review Sentiment Analysis (Phase 6).

Loads the frozen Phase 5 model, TF-IDF vectorizer, and configuration from
`models/final/`, evaluates once on the untouched `data/preprocessed/test.csv`
split (no retraining or hyperparameter tuning), and writes all Phase 6
artifacts to `reports/`:
  - reports/test_predictions.csv
  - reports/test_confusion_matrix.png
  - reports/test_performance.png
  - reports/final_test_results.md
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

TEST_CSV_PATH = Path("data") / "preprocessed" / "test.csv"
FINAL_DIR = Path("models") / "final"
REPORTS_DIR = Path("reports")

DEFAULT_LABEL_ORDER = ["negative", "neutral", "positive"]
RANDOM_SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_final_artifacts(
    final_dir: Path = FINAL_DIR,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load the saved model, vectorizer, and config without modifying them."""
    model_path = final_dir / "best_model.joblib"
    vec_path = final_dir / "best_vectorizer.joblib"
    config_path = final_dir / "best_config.json"

    for path in (model_path, vec_path, config_path):
        if not path.exists():
            raise FileNotFoundError(f"Required final artifact not found: {path}")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    logger.info("Loaded model from %s", model_path)
    logger.info("Loaded vectorizer from %s", vec_path)
    logger.info("Loaded config from %s", config_path)
    return model, vectorizer, config


def load_test_data(test_path: Path = TEST_CSV_PATH) -> pd.DataFrame:
    """Load the preprocessed test split in read-only fashion."""
    if not test_path.exists():
        raise FileNotFoundError(f"Preprocessed test dataset not found: {test_path}")

    test_df = pd.read_csv(test_path, encoding="utf-8")
    required_cols = {"sentence", "cleaned_text", "label"}
    missing_cols = required_cols - set(test_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in test.csv: {sorted(missing_cols)}")

    if test_df["cleaned_text"].isna().any() or test_df["label"].isna().any():
        raise ValueError("Missing values found in 'cleaned_text' or 'label' in test.csv.")

    logger.info("Loaded test dataset with %d rows from %s", len(test_df), test_path)
    return test_df


def evaluate_test_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_order: List[str],
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute accuracy, macro/per-class metrics, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_order,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_order)

    metrics: Dict[str, Any] = {
        "accuracy": acc,
        "precision_macro": float(np.mean(prec)),
        "recall_macro": float(np.mean(rec)),
        "f1_macro": float(np.mean(f1)),
        "total_samples": int(len(y_true)),
        "class_wise": {},
    }
    for idx, label in enumerate(label_order):
        metrics["class_wise"][label] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
        }

    return metrics, cm


def save_test_predictions(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    """Save test predictions CSV with required columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(
        {
            "sentence": test_df["sentence"],
            "cleaned_text": test_df["cleaned_text"],
            "actual_label": test_df["label"],
            "predicted_label": y_pred,
            "is_correct": (test_df["label"].to_numpy() == y_pred),
        }
    )
    pred_df.to_csv(output_path, index=False, encoding="utf-8")
    logger.info("Saved test predictions to %s", output_path)
    return pred_df


def save_confusion_matrix_plot(
    cm: np.ndarray,
    label_order: List[str],
    metrics: Dict[str, Any],
    config: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot and save the test set confusion matrix."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_family = config.get("model_params", {}).get("model_family", "Best Model")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_order)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(
        f"Final Test Confusion Matrix ({model_family})\n"
        f"Accuracy: {metrics['accuracy']:.4f} | Macro F1: {metrics['f1_macro']:.4f}"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved test confusion matrix plot to %s", output_path)
    return output_path


def save_performance_chart(
    metrics: Dict[str, Any],
    label_order: List[str],
    output_path: Path,
) -> Path:
    """Plot and save per-class & macro precision, recall, and F1-score chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    categories = [*label_order, "Macro Avg"]
    precisions = [metrics["class_wise"][lbl]["precision"] for lbl in label_order] + [
        metrics["precision_macro"]
    ]
    recalls = [metrics["class_wise"][lbl]["recall"] for lbl in label_order] + [
        metrics["recall_macro"]
    ]
    f1_scores = [metrics["class_wise"][lbl]["f1"] for lbl in label_order] + [
        metrics["f1_macro"]
    ]

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars_p = ax.bar(x - width, precisions, width, label="Precision", color="#4C78A8")
    bars_r = ax.bar(x, recalls, width, label="Recall", color="#F58518")
    bars_f = ax.bar(x + width, f1_scores, width, label="F1-score", color="#54A24B")

    ax.axhline(
        metrics["accuracy"],
        color="#E45756",
        linestyle="--",
        linewidth=1.3,
        label=f"Test Accuracy ({metrics['accuracy']:.4f})",
    )

    for bars in (bars_p, bars_r, bars_f):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([c.title() if c != "Macro Avg" else c for c in categories])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Score")
    ax.set_title("Final Test Performance: Per-Class & Macro Metrics")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved test performance chart to %s", output_path)
    return output_path


def _sanitize_md_cell(text: str, max_len: int = 120) -> str:
    """Clean text for safe single-line Markdown table rendering."""
    cleaned = " ".join(str(text).split()).replace("|", "\\|")
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _select_stratified_samples(
    pred_df: pd.DataFrame,
    label_order: List[str],
    per_class: int = 5,
) -> pd.DataFrame:
    """Select a deterministic, class-balanced sample of 15 predictions."""
    samples = []
    for lbl in label_order:
        subset = pred_df[pred_df["actual_label"] == lbl]
        n = min(per_class, len(subset))
        samples.append(subset.sample(n=n, random_state=RANDOM_SEED))
    return pd.concat(samples, axis=0)


def _select_misclassified_examples(
    pred_df: pd.DataFrame,
    cm: np.ndarray,
    label_order: List[str],
    per_top_pair: int = 2,
) -> Tuple[List[Tuple[str, str, int]], pd.DataFrame]:
    """Identify the most frequent confusion pairs and sample examples from them."""
    pair_counts: List[Tuple[str, str, int]] = []
    for i, actual in enumerate(label_order):
        for j, predicted in enumerate(label_order):
            if i != j:
                pair_counts.append((actual, predicted, int(cm[i, j])))
    pair_counts.sort(key=lambda item: item[2], reverse=True)

    misclassified = pred_df[~pred_df["is_correct"]]
    examples = []
    for actual, predicted, _ in pair_counts[:4]:
        subset = misclassified[
            (misclassified["actual_label"] == actual)
            & (misclassified["predicted_label"] == predicted)
        ]
        if not subset.empty:
            n = min(per_top_pair, len(subset))
            examples.append(subset.sample(n=n, random_state=RANDOM_SEED))

    examples_df = pd.concat(examples, axis=0) if examples else misclassified.head(8)
    return pair_counts, examples_df


def generate_final_report(
    pred_df: pd.DataFrame,
    metrics: Dict[str, Any],
    cm: np.ndarray,
    config: Dict[str, Any],
    label_order: List[str],
    output_path: Path,
) -> str:
    """Generate the comprehensive Phase 6 Markdown evaluation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = pred_df["actual_label"].to_numpy()
    y_pred = pred_df["predicted_label"].to_numpy()
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=label_order,
        digits=4,
        zero_division=0,
    )

    val_metrics = config.get("validation_metrics", {})
    model_params = config.get("model_params", {})
    tfidf_params = config.get("tfidf_params", {})

    total = metrics["total_samples"]
    correct_count = int(pred_df["is_correct"].sum())
    incorrect_count = total - correct_count

    sample_15 = _select_stratified_samples(pred_df, label_order, per_class=5)
    pair_counts, misclassified_examples = _select_misclassified_examples(
        pred_df, cm, label_order, per_top_pair=2
    )

    lines: List[str] = [
        "# Customer Review Sentiment Analysis — Phase 6 Final Test Results",
        "",
        "## 1. Evaluation Scope & Frozen Model Configuration",
        "",
        f"- **Test Dataset:** `data/preprocessed/test.csv` (`{total:,}` samples; untouched during training/tuning)",
        f"- **Model Family:** `{model_params.get('model_family', 'LogisticRegression')}`",
        f"- **Model Parameters:** `{json.dumps(model_params)}`",
        f"- **TF-IDF Parameters:** `{json.dumps(tfidf_params)}`",
        f"- **Label Order:** `{label_order}`",
        f"- **Correct Predictions:** `{correct_count:,} / {total:,}` (`{correct_count / total:.2%}`)",
        f"- **Misclassified Samples:** `{incorrect_count:,} / {total:,}` (`{incorrect_count / total:.2%}`)",
        "",
        "## 2. Final Test Metrics",
        "",
        "### Overall Metrics",
        "",
        "| Metric | Test Score |",
        "| --- | ---: |",
        f"| Accuracy | {metrics['accuracy']:.4f} |",
        f"| Precision (macro) | {metrics['precision_macro']:.4f} |",
        f"| Recall (macro) | {metrics['recall_macro']:.4f} |",
        f"| **F1-score (macro)** | **{metrics['f1_macro']:.4f}** |",
        "",
        "### Per-Class Performance",
        "",
        "| Class | Precision | Recall | F1-Score | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for lbl in label_order:
        cw = metrics["class_wise"][lbl]
        lines.append(
            f"| {lbl} | {cw['precision']:.4f} | {cw['recall']:.4f} | {cw['f1']:.4f} | {cw['support']} |"
        )

    lines.extend(
        [
            "",
            "```text",
            cls_report.rstrip(),
            "```",
            "",
            "### Confusion Matrix (Rows = Actual, Columns = Predicted)",
            "",
            "| Actual \\ Predicted | negative | neutral | positive |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for idx, actual_lbl in enumerate(label_order):
        lines.append(
            f"| **{actual_lbl}** | {cm[idx, 0]} | {cm[idx, 1]} | {cm[idx, 2]} |"
        )

    lines.extend(
        [
            "",
            "## 3. Sample Predictions (15 Stratified Examples)",
            "",
            "| # | Row Index | Sentence | Actual | Predicted | Correct |",
            "| ---: | ---: | --- | --- | --- | :---: |",
        ]
    )

    for step, (row_idx, row) in enumerate(sample_15.iterrows(), start=1):
        status = "Yes" if row["is_correct"] else "No"
        lines.append(
            f"| {step} | {row_idx} | {_sanitize_md_cell(row['sentence'])} | "
            f"{row['actual_label']} | {row['predicted_label']} | {status} |"
        )

    lines.extend(
        [
            "",
            "## 4. Misclassified Examples & Error Analysis",
            "",
            "### Confusion Pair Breakdown",
            "",
            "| Actual Label | Predicted Label | Count | Share of All Errors |",
            "| --- | --- | ---: | ---: |",
        ]
    )

    for actual_lbl, pred_lbl, count in pair_counts:
        share = (count / incorrect_count) if incorrect_count else 0.0
        lines.append(f"| {actual_lbl} | {pred_lbl} | {count} | {share:.2%} |")

    lines.extend(
        [
            "",
            "### Representative Misclassified Examples",
            "",
            "| Row Index | Sentence | Actual | Predicted |",
            "| ---: | --- | --- | --- |",
        ]
    )

    for row_idx, row in misclassified_examples.iterrows():
        lines.append(
            f"| {row_idx} | {_sanitize_md_cell(row['sentence'], max_len=140)} | "
            f"{row['actual_label']} | {row['predicted_label']} |"
        )

    top_pair_1 = pair_counts[0] if len(pair_counts) > 0 else ("-", "-", 0)
    top_pair_2 = pair_counts[1] if len(pair_counts) > 1 else ("-", "-", 0)

    lines.extend(
        [
            "",
            "### Common Classification Mistakes",
            "",
            f"1. **Boundary Confusion with `neutral`:** The largest error modes are "
            f"`{top_pair_1[0]} -> {top_pair_1[1]}` ({top_pair_1[2]} errors) and "
            f"`{top_pair_2[0]} -> {top_pair_2[1]}` ({top_pair_2[2]} errors). Reviews with "
            "factual or hedged phrasing (e.g., \"not bad\", \"expected more\", or mixed praise "
            "and complaints) lack strong polar unigrams/bigrams and frequently cross the "
            "`neutral` decision boundary.",
            "2. **Bag-of-Ngrams Blindness to Long-Range Negation & Contrast:** TF-IDF "
            "unigrams/bigrams capture local negation (e.g., \"not good\") but struggle when "
            "negation or contrast spans across clauses (\"I wanted to love it, but...\"), "
            "causing positive words in the sentence to outweigh the negative conclusion.",
            "3. **Adversarial & Subtle Phrasing (DynaSent):** The dataset includes "
            "linguistically challenging reviews crafted to fool surface-level lexical models "
            "(irony, understatement, comparative expectations), which linear TF-IDF models "
            "cannot resolve without deeper syntactic/semantic context.",
            "",
            "## 5. Validation vs. Final Test Performance Comparison",
            "",
            "| Metric | Validation (`best_config.json`) | Final Test | Difference (Test - Val) |",
            "| --- | ---: | ---: | ---: |",
            f"| Accuracy | {val_metrics.get('accuracy', 0.0):.4f} | {metrics['accuracy']:.4f} | {metrics['accuracy'] - val_metrics.get('accuracy', 0.0):+.4f} |",
            f"| Precision (macro) | {val_metrics.get('precision_macro', 0.0):.4f} | {metrics['precision_macro']:.4f} | {metrics['precision_macro'] - val_metrics.get('precision_macro', 0.0):+.4f} |",
            f"| Recall (macro) | {val_metrics.get('recall_macro', 0.0):.4f} | {metrics['recall_macro']:.4f} | {metrics['recall_macro'] - val_metrics.get('recall_macro', 0.0):+.4f} |",
            f"| **F1-score (macro)** | **{val_metrics.get('f1_macro', 0.0):.4f}** | **{metrics['f1_macro']:.4f}** | **{metrics['f1_macro'] - val_metrics.get('f1_macro', 0.0):+.4f}** |",
            "",
            "### Per-Class F1 Comparison",
            "",
            "| Class | Validation F1 | Test F1 | Difference (Test - Val) |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    val_class_wise = val_metrics.get("class_wise", {})
    for lbl in label_order:
        val_f1 = val_class_wise.get(lbl, {}).get("f1", 0.0)
        test_f1 = metrics["class_wise"][lbl]["f1"]
        lines.append(
            f"| {lbl} | {val_f1:.4f} | {test_f1:.4f} | {test_f1 - val_f1:+.4f} |"
        )

    f1_diff = metrics["f1_macro"] - val_metrics.get("f1_macro", 0.0)
    lines.extend(
        [
            "",
            "### Reasons for Validation vs. Test Differences",
            "",
            f"- **Overall Generalization Gap (`{f1_diff:+.4f}` Macro F1):** A modest shift "
            "between validation and test is expected when evaluating a frozen model on an "
            "unseen split.",
            "- **Vocabulary & Out-of-Vocabulary (OOV) Drift:** The TF-IDF vectorizer uses a "
            "fixed 10,000-feature vocabulary learned strictly on the training split; unseen "
            "domain-specific terms, proper nouns, or rare bigrams in `test.csv` are ignored.",
            "- **Split Variance & Adversarial Composition:** Validation was used for model "
            "selection across 44 configurations, which can introduce slight optimistic selection "
            "bias, alongside natural sampling variance in how subtle/adversarial DynaSent "
            "examples are distributed between validation and test.",
            "",
        ]
    )

    report_text = "\n".join(lines)
    output_path.write_text(report_text, encoding="utf-8")
    logger.info("Saved final test report to %s", output_path)
    return report_text


def main() -> None:
    """Run final Phase 6 evaluation on the frozen model and test split."""
    model, vectorizer, config = load_final_artifacts(FINAL_DIR)
    label_order = config.get("label_order", DEFAULT_LABEL_ORDER)

    test_df = load_test_data(TEST_CSV_PATH)
    X_test = vectorizer.transform(test_df["cleaned_text"])
    y_true = test_df["label"].to_numpy()
    y_pred = model.predict(X_test)

    metrics, cm = evaluate_test_predictions(y_true, y_pred, label_order)

    pred_df = save_test_predictions(
        test_df=test_df,
        y_pred=y_pred,
        output_path=REPORTS_DIR / "test_predictions.csv",
    )
    save_confusion_matrix_plot(
        cm=cm,
        label_order=label_order,
        metrics=metrics,
        config=config,
        output_path=REPORTS_DIR / "test_confusion_matrix.png",
    )
    save_performance_chart(
        metrics=metrics,
        label_order=label_order,
        output_path=REPORTS_DIR / "test_performance.png",
    )
    generate_final_report(
        pred_df=pred_df,
        metrics=metrics,
        cm=cm,
        config=config,
        label_order=label_order,
        output_path=REPORTS_DIR / "final_test_results.md",
    )

    logger.info(
        "Phase 6 evaluation complete | Accuracy=%.4f | Macro F1=%.4f",
        metrics["accuracy"],
        metrics["f1_macro"],
    )


if __name__ == "__main__":
    main()
