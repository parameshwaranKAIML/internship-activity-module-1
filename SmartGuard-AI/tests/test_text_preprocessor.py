"""Unit tests for SmartGuard AI text preprocessing."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.text_preprocessor import (
    PreprocessorConfig,
    TextPreprocessor,
    combine_email_fields,
)


def test_combine_email_fields_with_and_without_sender() -> None:
    full = combine_email_fields(
        subject="Account Alert",
        body="Please review your invoice.",
        sender="billing@example.com",
    )
    assert "Subject: Account Alert" in full
    assert "From: billing@example.com" in full
    assert "Please review your invoice." in full

    no_sender = combine_email_fields(subject="Hello", body="Meeting at 3pm")
    assert "From:" not in no_sender
    assert "Subject: Hello" in no_sender


def test_email_preprocessor_strips_html_and_preserves_signals() -> None:
    prep = TextPreprocessor(PreprocessorConfig.for_email())
    raw = (
        "<p>URGENT!!! Win $500 NOW at https://phish.example.com/login "
        "do not ignore 12345</p>"
    )
    cleaned = prep.clean_text(raw)

    assert "<p>" not in cleaned
    assert "__url__" in cleaned
    assert "https://phish.example.com/login" in cleaned
    assert "$ 500" in cleaned
    assert "!" in cleaned
    assert "not" in cleaned
    assert "12345" in cleaned


def test_sms_preprocessor_preserves_numbers_and_normalizes_repeats() -> None:
    prep = TextPreprocessor(PreprocessorConfig.for_sms())
    raw = "FREEEEE entry!! Call 08001234567 now? Never miss this!"
    cleaned = prep.clean_text(raw)

    assert "free" in cleaned
    assert "08001234567" in cleaned
    assert "!" in cleaned
    assert "?" in cleaned
    assert "never" in cleaned


def test_sklearn_transformer_fit_transform_and_empty_inputs() -> None:
    prep = TextPreprocessor(PreprocessorConfig.for_sms())
    texts = ["Hello world", "", None, "   "]
    fitted = prep.fit(texts)
    assert fitted is prep

    out = prep.transform(texts)
    assert out == ["hello world", "", "", ""]
