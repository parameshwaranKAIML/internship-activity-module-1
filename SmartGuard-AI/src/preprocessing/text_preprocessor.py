"""Reusable, configurable text preprocessing for Email and SMS detection.

Designed to preserve spam/phishing signals such as URLs, numbers, currency
symbols, exclamation/question cues, and negation words while normalizing HTML,
excessive whitespace, and repeated characters. Compatible with scikit-learn
Pipeline via BaseEstimator and TransformerMixin.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

from sklearn.base import BaseEstimator, TransformerMixin

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
REPEATED_CHAR_RE = re.compile(r"([a-z])\1{2,}")
EXCLAMATION_RE = re.compile(r"!+")
QUESTION_RE = re.compile(r"\?+")
CURRENCY_RE = re.compile(r"([$£€])")


@dataclass
class PreprocessorConfig:
    """Configuration controlling Email vs. SMS text preprocessing behavior."""

    lowercase: bool = True
    strip_html: bool = True
    mark_urls: bool = True
    preserve_numbers: bool = True
    preserve_punctuation_cues: bool = True
    normalize_repeated_chars: bool = True
    max_chars: Optional[int] = None

    @classmethod
    def for_email(cls) -> "PreprocessorConfig":
        """Preset tuned for email subject + body text."""
        return cls(
            lowercase=True,
            strip_html=True,
            mark_urls=True,
            preserve_numbers=True,
            preserve_punctuation_cues=True,
            normalize_repeated_chars=True,
            max_chars=None,
        )

    @classmethod
    def for_sms(cls) -> "PreprocessorConfig":
        """Preset tuned for short SMS messages."""
        return cls(
            lowercase=True,
            strip_html=False,
            mark_urls=True,
            preserve_numbers=True,
            preserve_punctuation_cues=True,
            normalize_repeated_chars=True,
            max_chars=None,
        )


def combine_email_fields(
    subject: Optional[str] = "",
    body: Optional[str] = "",
    sender: Optional[str] = None,
) -> str:
    """Combine email subject, optional sender, and body into a structured string."""
    parts: List[str] = []

    subj_clean = "" if subject is None else str(subject).strip()
    body_clean = "" if body is None else str(body).strip()
    sender_clean = "" if sender is None else str(sender).strip()

    if subj_clean:
        parts.append(f"Subject: {subj_clean}")
    if sender_clean:
        parts.append(f"From: {sender_clean}")
    if body_clean:
        parts.append(body_clean)

    return "\n".join(parts)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Stateless, scikit-learn compatible text preprocessor for Email and SMS."""

    def __init__(self, config: Optional[PreprocessorConfig] = None) -> None:
        self.config = config if config is not None else PreprocessorConfig()

    def fit(self, X: Iterable[str], y: object = None) -> "TextPreprocessor":
        """Stateless transformer; returns self without fitting on data."""
        return self

    def clean_text(self, text: object) -> str:
        """Clean a single text string according to `self.config`."""
        if text is None:
            return ""

        cleaned = str(text)
        if not cleaned.strip() or cleaned.strip().lower() == "nan":
            return ""

        if self.config.strip_html:
            cleaned = html.unescape(cleaned)
            cleaned = HTML_TAG_RE.sub(" ", cleaned)

        if self.config.mark_urls:
            cleaned = URL_RE.sub(lambda m: f" __url__ {m.group(0)} ", cleaned)

        if self.config.lowercase:
            cleaned = cleaned.lower()

        if self.config.normalize_repeated_chars:
            cleaned = REPEATED_CHAR_RE.sub(r"\1\1", cleaned)

        if self.config.preserve_punctuation_cues:
            cleaned = EXCLAMATION_RE.sub(" ! ", cleaned)
            cleaned = QUESTION_RE.sub(" ? ", cleaned)
            cleaned = CURRENCY_RE.sub(r" \1 ", cleaned)

        if not self.config.preserve_numbers:
            cleaned = re.sub(r"\d+", " ", cleaned)

        cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()

        if self.config.max_chars is not None and len(cleaned) > self.config.max_chars:
            cleaned = cleaned[: self.config.max_chars].rstrip()

        return cleaned

    def transform(self, X: Iterable[str]) -> List[str]:
        """Transform an iterable of raw texts into cleaned text strings."""
        return [self.clean_text(item) for item in X]
