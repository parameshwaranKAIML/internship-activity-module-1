"""Dataset preparation script for Customer Review Sentiment Analysis.

Loads the `jbeno/sentiment_merged` dataset from Hugging Face, inspects its
structure, normalizes labels, removes missing and duplicate reviews, performs
balanced stratified sampling with a fixed random seed (42) while preserving
original splits, saves processed CSVs, and generates a summary report.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from datasets import DatasetDict, load_dataset
from sklearn.utils import shuffle

DATASET_ID = "jbeno/sentiment_merged"
RANDOM_SEED = 42
TARGET_CLASSES = ("positive", "negative", "neutral")

SPLIT_SAMPLE_TARGETS: Dict[str, int] = {
    "train": 1500,
    "validation": 300,
    "test": 300,
}

LABEL_MAP: Dict[str, str] = {
    "positive": "positive",
    "pos": "positive",
    "1": "positive",
    "2": "positive",
    "negative": "negative",
    "neg": "negative",
    "0": "negative",
    "neutral": "neutral",
    "neu": "neutral",
}

PROCESSED_DIR = Path("data") / "processed"
REPORTS_DIR = Path("reports")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_raw_dataset(dataset_id: str = DATASET_ID) -> DatasetDict:
    """Load the dataset directly from Hugging Face Hub."""
    logger.info("Loading dataset '%s' from Hugging Face...", dataset_id)
    try:
        dataset = load_dataset(dataset_id)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load dataset '{dataset_id}' from Hugging Face."
        ) from exc

    required_splits = {"train", "validation", "test"}
    missing_splits = required_splits - set(dataset.keys())
    if missing_splits:
        raise ValueError(
            f"Dataset '{dataset_id}' is missing expected splits: {sorted(missing_splits)}"
        )
    return dataset


def inspect_split(df: pd.DataFrame, split_name: str) -> Dict[str, object]:
    """Inspect a raw split for columns, samples, labels, nulls, and duplicates."""
    if "sentence" not in df.columns or "label" not in df.columns:
        raise KeyError(
            f"Expected 'sentence' and 'label' columns in '{split_name}', "
            f"found: {list(df.columns)}"
        )

    missing_per_col = df.isna().sum().to_dict()
    empty_sentences = int(
        df["sentence"].dropna().astype(str).str.strip().eq("").sum()
    )
    duplicate_rows = int(df.duplicated().sum())
    duplicate_sentences = int(df.duplicated(subset=["sentence"]).sum())
    unique_labels = sorted(df["label"].dropna().astype(str).unique().tolist())
    label_counts = df["label"].astype(str).value_counts(dropna=False).to_dict()

    stats = {
        "split": split_name,
        "raw_rows": int(len(df)),
        "columns": list(df.columns),
        "sample_records": df.head(3).to_dict(orient="records"),
        "unique_labels": unique_labels,
        "missing_values": missing_per_col,
        "empty_sentences": empty_sentences,
        "duplicate_rows": duplicate_rows,
        "duplicate_sentences": duplicate_sentences,
        "label_distribution": {str(k): int(v) for k, v in label_counts.items()},
    }
    return stats


def print_inspection_summary(inspection_results: Dict[str, Dict[str, object]]) -> None:
    """Print detailed inspection output for all raw splits."""
    print("\n" + "=" * 70)
    print("DATASET INSPECTION")
    print("=" * 70)
    for split_name, stats in inspection_results.items():
        print(f"\n--- Split: {split_name} ({stats['raw_rows']:,} rows) ---")
        print(f"Columns: {stats['columns']}")
        print(f"Unique labels: {stats['unique_labels']}")
        print(f"Missing values per column: {stats['missing_values']}")
        print(f"Empty/whitespace sentences: {stats['empty_sentences']}")
        print(f"Duplicate full rows: {stats['duplicate_rows']}")
        print(f"Duplicate reviews (by sentence): {stats['duplicate_sentences']}")
        print(f"Sentiment distribution: {stats['label_distribution']}")
        print("Sample records:")
        for idx, rec in enumerate(stats["sample_records"], start=1):
            sentence_preview = str(rec.get("sentence", ""))[:100]
            print(f"  [{idx}] label={rec.get('label')!r} | sentence={sentence_preview!r}")


def normalize_labels(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    """Normalize sentiment labels into positive, negative, and neutral."""
    cleaned = df.copy()
    cleaned[label_col] = (
        cleaned[label_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(LABEL_MAP)
    )
    unmapped = cleaned[label_col].isna().sum()
    if unmapped > 0:
        logger.warning("Dropping %d rows with unmapped sentiment labels.", unmapped)
        cleaned = cleaned.dropna(subset=[label_col])
    return cleaned


def clean_split(
    df: pd.DataFrame,
    text_col: str = "sentence",
    label_col: str = "label",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Remove missing, empty, and duplicate reviews and normalize labels."""
    initial_count = len(df)

    # Drop missing text or label
    cleaned = df.dropna(subset=[text_col, label_col]).copy()
    cleaned[text_col] = cleaned[text_col].astype(str).str.strip()
    cleaned = cleaned[cleaned[text_col] != ""]
    after_missing = len(cleaned)
    missing_removed = initial_count - after_missing

    # Normalize labels
    cleaned = normalize_labels(cleaned, label_col=label_col)
    after_label_norm = len(cleaned)

    # Drop duplicate reviews by text
    cleaned = cleaned.drop_duplicates(subset=[text_col], keep="first").reset_index(
        drop=True
    )
    duplicates_removed = after_label_norm - len(cleaned)

    cleaning_stats = {
        "initial_rows": int(initial_count),
        "missing_or_empty_removed": int(missing_removed),
        "duplicates_removed": int(duplicates_removed),
        "clean_rows": int(len(cleaned)),
    }
    return cleaned, cleaning_stats


def sample_balanced_stratified(
    df: pd.DataFrame,
    per_class_count: int,
    label_col: str = "label",
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Perform balanced stratified sampling across positive, negative, and neutral."""
    sampled_parts = []
    for sentiment in TARGET_CLASSES:
        stratum = df[df[label_col] == sentiment]
        available = len(stratum)
        if available < per_class_count:
            raise ValueError(
                f"Insufficient records for class '{sentiment}': "
                f"requested {per_class_count}, available {available}."
            )
        sampled_stratum = stratum.sample(n=per_class_count, random_state=random_state)
        sampled_parts.append(sampled_stratum)

    combined = pd.concat(sampled_parts, axis=0)
    combined = shuffle(combined, random_state=random_state).reset_index(drop=True)
    return combined


def verify_split_counts(
    df: pd.DataFrame,
    expected_per_class: int,
    split_name: str,
    label_col: str = "label",
) -> None:
    """Verify exact class counts, no missing values, and no duplicate reviews."""
    if df[label_col].isna().any() or df["sentence"].isna().any():
        raise ValueError(f"Split '{split_name}' contains missing values after sampling.")

    if df["sentence"].duplicated().any():
        raise ValueError(f"Split '{split_name}' contains duplicate reviews after sampling.")

    counts = df[label_col].value_counts().to_dict()
    for sentiment in TARGET_CLASSES:
        actual = counts.get(sentiment, 0)
        if actual != expected_per_class:
            raise ValueError(
                f"Split '{split_name}' class '{sentiment}' count mismatch: "
                f"expected {expected_per_class}, got {actual}."
            )

    expected_total = expected_per_class * len(TARGET_CLASSES)
    if len(df) != expected_total:
        raise ValueError(
            f"Split '{split_name}' total count mismatch: "
            f"expected {expected_total}, got {len(df)}."
        )


def save_datasets(
    splits: Dict[str, pd.DataFrame],
    output_dir: Path = PROCESSED_DIR,
) -> Dict[str, Path]:
    """Save processed splits to CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: Dict[str, Path] = {}
    for split_name, df in splits.items():
        file_path = output_dir / f"{split_name}.csv"
        df.to_csv(file_path, index=False, encoding="utf-8")
        saved_paths[split_name] = file_path
        logger.info("Saved %s split (%d rows) to %s", split_name, len(df), file_path)
    return saved_paths


def plot_class_distribution(
    sampled_splits: Dict[str, pd.DataFrame],
    output_path: Path,
) -> Path:
    """Generate and save a bar chart of class distribution across splits."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts_df = pd.DataFrame(
        {
            split_name: df["label"].value_counts().reindex(TARGET_CLASSES, fill_value=0)
            for split_name, df in sampled_splits.items()
        }
    )

    ax = counts_df.plot(kind="bar", figsize=(8, 5), rot=0)
    ax.set_title("Collected Dataset Class Distribution by Split")
    ax.set_xlabel("Sentiment Label")
    ax.set_ylabel("Number of Reviews")
    ax.legend(title="Split")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info("Saved class distribution chart to %s", output_path)
    return output_path


def generate_summary_report(
    inspection_stats: Dict[str, Dict[str, object]],
    cleaning_stats: Dict[str, Dict[str, int]],
    sampled_splits: Dict[str, pd.DataFrame],
    saved_paths: Dict[str, Path],
    report_path: Path,
) -> str:
    """Generate a markdown summary report and return its text."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    total_collected = sum(len(df) for df in sampled_splits.values())

    lines = [
        "# Customer Review Sentiment Analysis — Dataset Summary Report",
        "",
        f"- **Source Dataset:** `{DATASET_ID}`",
        f"- **Random Seed:** `{RANDOM_SEED}`",
        f"- **Total Records Collected:** `{total_collected:,}`",
        "",
        "## 1. Split Information & Saved Files",
        "",
        "| Split | Raw Rows | Clean Rows | Collected Rows | Output File |",
        "| --- | ---: | ---: | ---: | --- |",
    ]

    for split_name in ("train", "validation", "test"):
        raw_n = inspection_stats[split_name]["raw_rows"]
        clean_n = cleaning_stats[split_name]["clean_rows"]
        collected_n = len(sampled_splits[split_name])
        out_file = saved_paths[split_name].as_posix()
        lines.append(
            f"| {split_name} | {raw_n:,} | {clean_n:,} | {collected_n:,} | `{out_file}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Class Distribution (Collected Splits)",
            "",
            "| Split | positive | negative | neutral | Total |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for split_name in ("train", "validation", "test"):
        df = sampled_splits[split_name]
        vc = df["label"].value_counts().to_dict()
        pos = vc.get("positive", 0)
        neg = vc.get("negative", 0)
        neu = vc.get("neutral", 0)
        lines.append(f"| {split_name} | {pos:,} | {neg:,} | {neu:,} | {len(df):,} |")

    lines.extend(
        [
            "",
            "## 3. Missing Values & Duplicate Counts (Raw vs. Cleaned)",
            "",
            "| Split | Raw Missing (sentence/label) | Empty Sentences | Raw Duplicate Reviews | Removed Missing/Empty | Removed Duplicates |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for split_name in ("train", "validation", "test"):
        insp = inspection_stats[split_name]
        cln = cleaning_stats[split_name]
        mv = insp["missing_values"]
        mv_str = f"sentence={mv.get('sentence', 0)}, label={mv.get('label', 0)}"
        lines.append(
            f"| {split_name} | {mv_str} | {insp['empty_sentences']:,} | "
            f"{insp['duplicate_sentences']:,} | {cln['missing_or_empty_removed']:,} | "
            f"{cln['duplicates_removed']:,} |"
        )

    report_text = "\n".join(lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    logger.info("Saved dataset summary report to %s", report_path)
    return report_text


def main() -> None:
    """Run the full dataset collection, cleaning, sampling, and verification pipeline."""
    dataset = load_raw_dataset(DATASET_ID)

    inspection_stats: Dict[str, Dict[str, object]] = {}
    cleaning_stats: Dict[str, Dict[str, int]] = {}
    sampled_splits: Dict[str, pd.DataFrame] = {}

    for split_name in ("train", "validation", "test"):
        raw_df = dataset[split_name].to_pandas()
        inspection_stats[split_name] = inspect_split(raw_df, split_name)

        cleaned_df, cln_stats = clean_split(raw_df)
        cleaning_stats[split_name] = cln_stats

        target_per_class = SPLIT_SAMPLE_TARGETS[split_name]
        sampled_df = sample_balanced_stratified(
            cleaned_df,
            per_class_count=target_per_class,
            random_state=RANDOM_SEED,
        )
        verify_split_counts(sampled_df, target_per_class, split_name)
        sampled_splits[split_name] = sampled_df

    print_inspection_summary(inspection_stats)

    saved_paths = save_datasets(sampled_splits, PROCESSED_DIR)
    plot_class_distribution(sampled_splits, REPORTS_DIR / "class_distribution.png")
    report_text = generate_summary_report(
        inspection_stats=inspection_stats,
        cleaning_stats=cleaning_stats,
        sampled_splits=sampled_splits,
        saved_paths=saved_paths,
        report_path=REPORTS_DIR / "dataset_summary.md",
    )

    print("\n" + "=" * 70)
    print("DATASET SUMMARY REPORT")
    print("=" * 70)
    print(report_text)


if __name__ == "__main__":
    main()
