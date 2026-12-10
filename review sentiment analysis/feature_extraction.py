"""TF-IDF Feature Extraction script for Customer Review Sentiment Analysis.

Loads preprocessed train, validation, and test datasets, fits a TfidfVectorizer
exclusively on the training split to prevent data leakage, transforms all three
splits into sparse TF-IDF feature matrices, verifies matching feature
dimensions, and saves the vectorizer, matrices, and labels to `models/tfidf/`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

PREPROCESSED_DIR = Path("data") / "preprocessed"
ARTIFACTS_DIR = Path("models") / "tfidf"
SPLITS = ("train", "validation", "test")

TFIDF_PARAMS = {
    "max_features": 10000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_preprocessed_split(
    split_name: str,
    input_dir: Path = PREPROCESSED_DIR,
) -> pd.DataFrame:
    """Load a preprocessed CSV split and validate `cleaned_text` and `label`."""
    file_path = input_dir / f"{split_name}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Preprocessed file not found: {file_path}")

    df = pd.read_csv(file_path, encoding="utf-8")
    required_cols = {"cleaned_text", "label"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise KeyError(
            f"File {file_path} is missing required columns: {sorted(missing_cols)}"
        )

    if df["cleaned_text"].isna().any() or df["label"].isna().any():
        raise ValueError(f"Missing values detected in '{split_name}' split.")

    return df


def build_vectorizer() -> TfidfVectorizer:
    """Instantiate TfidfVectorizer with reproducible configuration."""
    return TfidfVectorizer(**TFIDF_PARAMS)


def extract_tfidf_features(
    train_texts: pd.Series,
    val_texts: pd.Series,
    test_texts: pd.Series,
) -> Tuple[TfidfVectorizer, sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
    """Fit TF-IDF on training text only and transform all three splits."""
    vectorizer = build_vectorizer()
    logger.info("Fitting TfidfVectorizer on training split (%d samples)...", len(train_texts))
    X_train = vectorizer.fit_transform(train_texts)

    logger.info("Transforming validation split (%d samples)...", len(val_texts))
    X_val = vectorizer.transform(val_texts)

    logger.info("Transforming test split (%d samples)...", len(test_texts))
    X_test = vectorizer.transform(test_texts)

    return vectorizer, X_train, X_val, X_test


def verify_matrices(
    matrices: Dict[str, sparse.csr_matrix],
    labels: Dict[str, np.ndarray],
) -> None:
    """Verify matching feature dimensions and sample-label alignment."""
    feature_dims = {name: mat.shape[1] for name, mat in matrices.items()}
    unique_dims = set(feature_dims.values())
    if len(unique_dims) != 1:
        raise ValueError(
            f"Feature dimension mismatch across splits: {feature_dims}"
        )

    for split_name, mat in matrices.items():
        if not sparse.issparse(mat):
            raise TypeError(f"Expected sparse matrix for '{split_name}', got {type(mat)}")
        if mat.shape[0] != len(labels[split_name]):
            raise ValueError(
                f"Row count mismatch in '{split_name}': "
                f"matrix={mat.shape[0]}, labels={len(labels[split_name])}"
            )


def save_artifacts(
    vectorizer: TfidfVectorizer,
    matrices: Dict[str, sparse.csr_matrix],
    labels: Dict[str, np.ndarray],
    output_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Path]:
    """Save TF-IDF vectorizer, sparse feature matrices, and labels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}

    vectorizer_path = output_dir / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vectorizer_path)
    saved_paths["vectorizer"] = vectorizer_path

    for split_name, mat in matrices.items():
        matrix_path = output_dir / f"X_{split_name}.npz"
        sparse.save_npz(matrix_path, mat)
        saved_paths[f"X_{split_name}"] = matrix_path

        label_path = output_dir / f"y_{split_name}.joblib"
        joblib.dump(labels[split_name], label_path)
        saved_paths[f"y_{split_name}"] = label_path

    logger.info("Saved all TF-IDF artifacts to %s", output_dir)
    return saved_paths


def format_sparse_info(mat: sparse.csr_matrix) -> str:
    """Return human-readable sparsity and storage statistics for a CSR matrix."""
    total_elements = mat.shape[0] * mat.shape[1]
    nnz = mat.nnz
    density = (nnz / total_elements) * 100 if total_elements > 0 else 0.0
    sparsity = 100.0 - density
    return (
        f"format={mat.format}, dtype={mat.dtype}, nnz={nnz:,}, "
        f"density={density:.4f}%, sparsity={sparsity:.4f}%"
    )


def display_summary(
    vectorizer: TfidfVectorizer,
    matrices: Dict[str, sparse.csr_matrix],
    saved_paths: Dict[str, Path],
) -> None:
    """Print TF-IDF vocabulary, shape, and sparse matrix statistics."""
    vocab = vectorizer.vocabulary_
    feature_names = vectorizer.get_feature_names_out()
    unigrams = [t for t in feature_names if " " not in t]
    bigrams = [t for t in feature_names if " " in t]

    print("\n" + "=" * 70)
    print("TF-IDF FEATURE EXTRACTION SUMMARY")
    print("=" * 70)
    print(f"Vectorizer parameters: {TFIDF_PARAMS}")
    print(f"Vocabulary size: {len(vocab):,}")
    print(f"Number of TF-IDF features: {len(feature_names):,}")
    print(f"Example unigrams: {unigrams[:10]}")
    print(f"Example bigrams : {bigrams[:10]}")

    print("\n--- Split Matrices ---")
    for split_name in SPLITS:
        mat = matrices[split_name]
        print(
            f"  {split_name:<10} | samples={mat.shape[0]:,} | "
            f"shape={mat.shape} | {format_sparse_info(mat)}"
        )

    print("\n--- Saved Artifacts ---")
    for key, path in saved_paths.items():
        print(f"  {key:<14}: {path.as_posix()}")


def main() -> None:
    """Run the TF-IDF feature extraction pipeline."""
    splits_df = {name: load_preprocessed_split(name) for name in SPLITS}

    vectorizer, X_train, X_val, X_test = extract_tfidf_features(
        train_texts=splits_df["train"]["cleaned_text"],
        val_texts=splits_df["validation"]["cleaned_text"],
        test_texts=splits_df["test"]["cleaned_text"],
    )

    matrices = {
        "train": X_train,
        "validation": X_val,
        "test": X_test,
    }
    labels = {
        name: df["label"].to_numpy()
        for name, df in splits_df.items()
    }

    verify_matrices(matrices, labels)
    saved_paths = save_artifacts(vectorizer, matrices, labels, ARTIFACTS_DIR)
    display_summary(vectorizer, matrices, saved_paths)


if __name__ == "__main__":
    main()
