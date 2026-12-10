"""Evaluation utilities for SmartGuard AI binary classification models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def _to_json_serializable(obj: Any) -> Any:
    """Recursively convert numpy and Path types to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_serializable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _resolve_binary_labels(
    y_true_list: list[Any],
    y_pred_list: list[Any],
    positive_label: Any,
    labels: Optional[Sequence[Any]],
) -> tuple[list[Any], Any]:
    """Validate and resolve the ordered pair of binary labels."""
    if labels is not None:
        resolved = list(labels)
        if len(resolved) != 2:
            raise ValueError(
                f"Expected exactly 2 labels for binary metrics, got {len(resolved)}: {resolved}"
            )
        if positive_label not in resolved:
            raise ValueError(
                f"positive_label {positive_label!r} must be one of labels {resolved!r}"
            )
        negative_label = resolved[0] if resolved[1] == positive_label else resolved[1]
        return resolved, negative_label

    observed = list(dict.fromkeys([*y_true_list, *y_pred_list]))
    if positive_label not in observed:
        observed.append(positive_label)
    if len(observed) != 2:
        raise ValueError(
            "Could not infer binary labels automatically; pass `labels` explicitly. "
            f"Observed labels: {observed}"
        )
    negative_label = observed[0] if observed[1] == positive_label else observed[1]
    return [negative_label, positive_label], negative_label


def compute_binary_metrics(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    positive_label: Any = "spam",
    labels: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Compute binary classification metrics and confusion matrix details.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        positive_label: Label treated as the positive class (e.g. ``"spam"`` or ``1``).
        labels: Optional 2-element sequence specifying the label order for the
            2x2 confusion matrix. Defaults to ``[negative_label, positive_label]``.

    Returns:
        Dictionary containing ``accuracy``, ``precision``, ``recall``, ``f1_score``,
        ``confusion_matrix`` (2x2 list), ``confusion_matrix_labeled`` (dict with
        label mapping and TN/FP/FN/TP counts), ``false_negatives``,
        ``false_positives``, ``support``, ``positive_label``, and ``labels``.
    """
    y_true_list = list(y_true)
    y_pred_list = list(y_pred)

    if len(y_true_list) != len(y_pred_list):
        raise ValueError(
            f"y_true and y_pred must have the same length, got {len(y_true_list)} and {len(y_pred_list)}"
        )
    if not y_true_list:
        raise ValueError("y_true and y_pred must not be empty")

    ordered_labels, negative_label = _resolve_binary_labels(
        y_true_list, y_pred_list, positive_label, labels
    )

    cm = confusion_matrix(y_true_list, y_pred_list, labels=ordered_labels)
    cm_list = [[int(cell) for cell in row] for row in cm.tolist()]

    pos_idx = ordered_labels.index(positive_label)
    neg_idx = 1 - pos_idx

    tp = int(cm[pos_idx, pos_idx])
    fn = int(cm[pos_idx, neg_idx])
    fp = int(cm[neg_idx, pos_idx])
    tn = int(cm[neg_idx, neg_idx])

    accuracy = float(accuracy_score(y_true_list, y_pred_list))
    precision = float(
        precision_score(y_true_list, y_pred_list, pos_label=positive_label, zero_division=0)
    )
    recall = float(
        recall_score(y_true_list, y_pred_list, pos_label=positive_label, zero_division=0)
    )
    f1 = float(
        f1_score(y_true_list, y_pred_list, pos_label=positive_label, zero_division=0)
    )

    lbl0, lbl1 = ordered_labels[0], ordered_labels[1]
    confusion_matrix_labeled = {
        "labels": ordered_labels,
        "matrix": cm_list,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "by_label": {
            str(lbl0): {str(lbl0): cm_list[0][0], str(lbl1): cm_list[0][1]},
            str(lbl1): {str(lbl0): cm_list[1][0], str(lbl1): cm_list[1][1]},
        },
    }

    support = {
        "total": len(y_true_list),
        str(negative_label): tn + fp,
        str(positive_label): tp + fn,
    }

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": cm_list,
        "confusion_matrix_labeled": confusion_matrix_labeled,
        "false_negatives": fn,
        "false_positives": fp,
        "support": support,
        "positive_label": positive_label,
        "labels": ordered_labels,
    }


def save_evaluation_results(results: dict[str, Any], output_path: Path) -> Path:
    """Save structured evaluation results to a JSON file.

    Args:
        results: Evaluation dictionary to persist.
        output_path: Destination JSON file path.

    Returns:
        Resolved ``Path`` to the written JSON file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = _to_json_serializable(results)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(serializable, fh, indent=2)
    return path


def load_evaluation_results(path: Path) -> dict[str, Any]:
    """Load structured evaluation results from a JSON file.

    Args:
        path: Source JSON file path.

    Returns:
        Parsed evaluation dictionary.
    """
    source = Path(path)
    with source.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data
