"""NLP Data Preprocessing script for Customer Review Sentiment Analysis.

Loads the processed train, validation, and test CSVs, applies identical
stateless text-cleaning operations to create a `cleaned_text` column while
preserving the original `sentence` and `label` columns, verifies data integrity,
prints before-and-after examples, and saves outputs to `data/preprocessed/`.
"""

from __future__ import annotations

import html
import logging
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROCESSED_DIR = Path("data") / "processed"
PREPROCESSED_DIR = Path("data") / "preprocessed"
SPLITS = ("train", "validation", "test")

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
REPEATED_CHAR_RE = re.compile(r"([a-z])\1{2,}")
SPECIAL_CHAR_RE = re.compile(r"[^a-z0-9'\s]")
STRAY_APOSTROPHE_RE = re.compile(r"(?<!\w)'|'(?!\w)")
WHITESPACE_RE = re.compile(r"\s+")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def remove_html_tags(text: str) -> str:
    """Decode HTML entities and strip HTML tags."""
    unescaped = html.unescape(text)
    return HTML_TAG_RE.sub(" ", unescaped)


def remove_urls(text: str) -> str:
    """Remove HTTP/HTTPS and www URLs."""
    return URL_RE.sub(" ", text)


def normalize_repeated_characters(text: str) -> str:
    """Collapse 3+ consecutive identical letters to 2 to preserve valid double letters."""
    return REPEATED_CHAR_RE.sub(r"\1\1", text)


def remove_unnecessary_special_chars(text: str) -> str:
    """Remove unnecessary punctuation/symbols while keeping word apostrophes."""
    cleaned = SPECIAL_CHAR_RE.sub(" ", text)
    return STRAY_APOSTROPHE_RE.sub(" ", cleaned)


def normalize_whitespace(text: str) -> str:
    """Collapse multiple whitespace characters into a single space and trim."""
    return WHITESPACE_RE.sub(" ", text).strip()


def preprocess_text(text: object) -> str:
    """Apply stateless NLP cleaning while preserving negation and sentiment cues.

    No stopwords are removed so negation words (e.g., 'not', 'no', 'never')
    and sentiment-bearing contractions (e.g., "don't", "isn't") remain intact.
    """
    if pd.isna(text):
        return ""

    cleaned = str(text)
    cleaned = remove_html_tags(cleaned)
    cleaned = remove_urls(cleaned)
    cleaned = cleaned.lower()
    cleaned = normalize_repeated_characters(cleaned)
    cleaned = remove_unnecessary_special_chars(cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned


def load_split(split_name: str, input_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load a processed split CSV and validate required columns."""
    file_path = input_dir / f"{split_name}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Expected input file not found: {file_path}")

    df = pd.read_csv(file_path, encoding="utf-8")
    required_cols = {"sentence", "label"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise KeyError(
            f"File {file_path} is missing required columns: {sorted(missing_cols)}"
        )
    return df


def preprocess_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Create `cleaned_text` column without mutating `sentence` or `label`.

    Drops rows whose `cleaned_text` becomes empty after removing URLs/symbols
    so downstream CSV loads have zero missing values.
    """
    result = df.copy()
    result["cleaned_text"] = result["sentence"].apply(preprocess_text)
    empty_mask = result["cleaned_text"].astype(str).str.strip().eq("")
    empty_removed = int(empty_mask.sum())
    if empty_removed > 0:
        result = result[~empty_mask].reset_index(drop=True)
        logger.info(
            "Removed %d row(s) with empty `cleaned_text` after preprocessing.",
            empty_removed,
        )
    return result, empty_removed


def verify_preprocessed_split(df: pd.DataFrame, split_name: str) -> Dict[str, object]:
    """Verify missing values, empty cleaned texts, duplicates, and label integrity."""
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    empty_cleaned = int(df["cleaned_text"].astype(str).str.strip().eq("").sum())
    dup_sentence = int(df["sentence"].duplicated().sum())
    dup_cleaned = int(df["cleaned_text"].duplicated().sum())
    label_counts = {str(k): int(v) for k, v in df["label"].value_counts().items()}

    if missing_counts.get("sentence", 0) > 0 or missing_counts.get("cleaned_text", 0) > 0:
        raise ValueError(f"Missing values detected in '{split_name}': {missing_counts}")
    if empty_cleaned > 0:
        logger.warning(
            "Split '%s' has %d empty `cleaned_text` rows after preprocessing.",
            split_name,
            empty_cleaned,
        )

    return {
        "split": split_name,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_counts": missing_counts,
        "empty_cleaned_text": empty_cleaned,
        "duplicate_sentence": dup_sentence,
        "duplicate_cleaned_text": dup_cleaned,
        "label_distribution": label_counts,
    }


def select_before_after_examples(
    df: pd.DataFrame,
    count: int = 5,
) -> List[Dict[str, str]]:
    """Select representative before-and-after examples showing transformations."""
    changed = df[df["sentence"].astype(str) != df["cleaned_text"].astype(str)]
    sample_df = changed.head(count) if len(changed) >= count else df.head(count)
    examples: List[Dict[str, str]] = []
    for _, row in sample_df.iterrows():
        examples.append(
            {
                "label": str(row["label"]),
                "before": str(row["sentence"]),
                "after": str(row["cleaned_text"]),
            }
        )
    return examples


def save_preprocessed_split(
    df: pd.DataFrame,
    split_name: str,
    output_dir: Path = PREPROCESSED_DIR,
) -> Path:
    """Save a preprocessed DataFrame to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{split_name}.csv"
    df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved %s split (%d rows) to %s", split_name, len(df), out_path)
    return out_path


def main() -> None:
    """Run identical preprocessing across train, validation, and test splits."""
    verification_results: List[Dict[str, object]] = []
    train_examples: List[Dict[str, str]] = []

    for split_name in SPLITS:
        raw_df = load_split(split_name, PROCESSED_DIR)
        logger.info(
            "Loaded %s split: %d rows, columns=%s",
            split_name,
            len(raw_df),
            list(raw_df.columns),
        )

        preprocessed_df, empty_removed = preprocess_dataframe(raw_df)
        stats = verify_preprocessed_split(preprocessed_df, split_name)
        stats["empty_cleaned_removed"] = empty_removed
        verification_results.append(stats)

        if split_name == "train":
            train_examples = select_before_after_examples(preprocessed_df, count=5)

        save_preprocessed_split(preprocessed_df, split_name, PREPROCESSED_DIR)

    print("\n" + "=" * 70)
    print("PREPROCESSING VERIFICATION SUMMARY")
    print("=" * 70)
    for stats in verification_results:
        print(
            f"\nSplit: {stats['split']} | Records: {stats['rows']:,} | "
            f"Columns: {stats['columns']}"
        )
        print(f"  Missing values: {stats['missing_counts']}")
        print(f"  Empty cleaned_text removed: {stats['empty_cleaned_removed']}")
        print(f"  Duplicate sentence: {stats['duplicate_sentence']}")
        print(f"  Duplicate cleaned_text: {stats['duplicate_cleaned_text']}")
        print(f"  Label distribution: {stats['label_distribution']}")

    print("\n" + "=" * 70)
    print("BEFORE-AND-AFTER TEXT EXAMPLES (train)")
    print("=" * 70)
    for idx, ex in enumerate(train_examples, start=1):
        print(f"\n[{idx}] Label: {ex['label']}")
        print(f"  Before: {ex['before']}")
        print(f"  After : {ex['after']}")


if __name__ == "__main__":
    main()
