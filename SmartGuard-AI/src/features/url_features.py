"""Purely local URL feature extraction for phishing and malicious URL detection.

Extracts lexical, structural, and host-based features from URLs using only the
Python standard library (`urllib.parse`, `ipaddress`, `re`). Never performs
network requests, DNS lookups, or external URL downloads.
"""

from __future__ import annotations

import ipaddress
import math
import re
from typing import Iterable, Tuple
from urllib.parse import parse_qsl, urlsplit

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

HAS_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
NON_HTTP_SCHEME_RE = re.compile(r"^(javascript|data|vbscript|mailto|file):", re.IGNORECASE)
NETLOC_PORT_RE = re.compile(r":([^:/?#]*)$")

SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "goo.gl",
        "t.co",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rb.gy",
        "cutt.ly",
        "shorturl.at",
        "tiny.cc",
        "bit.do",
        "lnkd.in",
        "soo.gd",
        "s.id",
        "clck.ru",
        "v.gd",
        "t.ly",
        "rebrand.ly",
        "bl.ink",
        "short.io",
        "adf.ly",
        "qr.ae",
        "mcaf.ee",
    }
)

SUSPICIOUS_KEYWORDS: Tuple[str, ...] = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "bank",
    "signin",
    "paypal",
    "confirm",
    "password",
    "credential",
    "wallet",
    "suspend",
    "urgent",
)

FEATURE_NAMES: Tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "num_dots",
    "num_subdomains",
    "is_https",
    "is_ip_address",
    "special_char_count",
    "digit_count",
    "is_shortener",
    "suspicious_keyword_count",
    "path_length",
    "query_param_count",
    "has_unusual_port",
    "has_at_symbol",
    "hyphen_count",
    "is_idn",
)


def _normalize_raw_url(url: object) -> str:
    """Convert an arbitrary input object into a stripped URL string."""
    if url is None:
        return ""
    if isinstance(url, float) and math.isnan(url):
        return ""
    if isinstance(url, bytes):
        return url.decode("utf-8", errors="replace").strip()
    return str(url).strip()


def _prepare_for_parsing(raw: str) -> Tuple[str, float]:
    """Return a URL string suitable for `urlsplit` and the `is_https` flag.

    Missing schemes are prefixed with ``http://`` only for parsing while
    recording ``is_https=0.0``.
    """
    if raw.startswith("//"):
        return f"http:{raw}", 0.0
    if HAS_SCHEME_RE.match(raw):
        is_https = 1.0 if raw.lower().startswith("https://") else 0.0
        return raw, is_https
    if NON_HTTP_SCHEME_RE.match(raw):
        return raw, 0.0
    return f"http://{raw}", 0.0


def _is_valid_ip(hostname: str) -> bool:
    """Return True if *hostname* is an IPv4 or IPv6 literal."""
    if not hostname:
        return False
    candidate = hostname.strip("[]")
    # Strip IPv6 zone index (e.g., fe80::1%eth0) if present.
    if "%" in candidate:
        candidate = candidate.split("%", 1)[0]
    try:
        ipaddress.ip_address(candidate)
        return True
    except ValueError:
        return False


def _extract_port_unusual_flag(parsed_netloc: str, parsed_port: object) -> float:
    """Determine whether a non-standard (not 80/443) or invalid port is present."""
    if parsed_port is None:
        # Check for an empty trailing colon like "example.com:/path" outside IPv6 brackets.
        host_part = parsed_netloc.rsplit("@", 1)[-1]
        if "]" in host_part:
            after_bracket = host_part.split("]", 1)[1]
            return 1.0 if after_bracket.startswith(":") else 0.0
        if ":" in host_part:
            return 1.0
        return 0.0
    return 0.0 if parsed_port in (80, 443) else 1.0


def _is_idn_hostname(hostname: str) -> bool:
    """Return True if *hostname* contains non-ASCII characters or punycode labels."""
    if not hostname:
        return False
    if any(ord(ch) > 127 for ch in hostname):
        return True
    return any(label.startswith("xn--") for label in hostname.split("."))


def extract_url_feature_dict(url: object) -> dict[str, float]:
    """Extract purely local lexical and structural features from a single URL.

    Safely handles malformed URLs, missing schemes, IPv4/IPv6 addresses,
    internationalized domains (IDN/punycode), and empty/None inputs without
    raising exceptions.
    """
    raw = _normalize_raw_url(url)
    if not raw:
        return {name: 0.0 for name in FEATURE_NAMES}

    parse_target, is_https = _prepare_for_parsing(raw)

    hostname = ""
    path = ""
    query = ""
    has_unusual_port = 0.0

    try:
        parsed = urlsplit(parse_target)
        path = parsed.path or ""
        query = parsed.query or ""
        netloc = parsed.netloc or ""

        try:
            hostname = (parsed.hostname or "").lower()
        except ValueError:
            hostname = ""

        try:
            port_val = parsed.port
            has_unusual_port = _extract_port_unusual_flag(netloc, port_val)
        except ValueError:
            # Invalid or out-of-range port (e.g., :99999 or :abc).
            has_unusual_port = 1.0
    except ValueError:
        # Malformed bracketed IPv6 or netloc; fall back to lexical-only values.
        has_unusual_port = 1.0 if NETLOC_PORT_RE.search(raw) else 0.0

    # Safely attempt IDN normalization for consistent domain checks without failing.
    hostname_ascii = hostname
    if hostname and any(ord(ch) > 127 for ch in hostname):
        try:
            hostname_ascii = hostname.encode("idna").decode("ascii").lower()
        except UnicodeError:
            hostname_ascii = hostname

    is_ip = _is_valid_ip(hostname)

    if is_ip or not hostname_ascii:
        num_subdomains = 0.0
    else:
        labels = [lbl for lbl in hostname_ascii.split(".") if lbl]
        num_subdomains = float(max(0, len(labels) - 2))

    host_for_shortener = hostname_ascii[4:] if hostname_ascii.startswith("www.") else hostname_ascii
    is_shortener = 1.0 if host_for_shortener in SHORTENER_DOMAINS else 0.0

    lower_raw = raw.lower()
    suspicious_keyword_count = float(sum(lower_raw.count(kw) for kw in SUSPICIOUS_KEYWORDS))

    query_param_count = float(len(parse_qsl(query, keep_blank_values=True))) if query else 0.0

    return {
        "url_length": float(len(raw)),
        "hostname_length": float(len(hostname)),
        "num_dots": float(raw.count(".")),
        "num_subdomains": num_subdomains,
        "is_https": is_https,
        "is_ip_address": 1.0 if is_ip else 0.0,
        "special_char_count": float(sum(1 for ch in raw if not ch.isalnum())),
        "digit_count": float(sum(1 for ch in raw if ch.isdigit())),
        "is_shortener": is_shortener,
        "suspicious_keyword_count": suspicious_keyword_count,
        "path_length": float(len(path)),
        "query_param_count": query_param_count,
        "has_unusual_port": has_unusual_port,
        "has_at_symbol": 1.0 if "@" in raw else 0.0,
        "hyphen_count": float(hostname.count("-")),
        "is_idn": 1.0 if _is_idn_hostname(hostname) else 0.0,
    }


def _iter_urls(X: Iterable[object]) -> Iterable[object]:
    """Yield individual URL values from a 1D iterable or 2D single-column input."""
    if hasattr(X, "iloc") and hasattr(X, "ndim") and X.ndim == 2:
        return X.iloc[:, 0]
    if isinstance(X, np.ndarray) and X.ndim == 2:
        return X[:, 0]
    return X


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """Stateless, scikit-learn compatible transformer for local URL features."""

    def fit(self, X: Iterable[object], y: object = None) -> "URLFeatureExtractor":
        """Stateless transformer; returns self without fitting on data."""
        return self

    def transform(self, X: Iterable[object]) -> np.ndarray:
        """Transform a collection of URLs into a 2D float64 feature matrix."""
        rows = [
            [feat_dict[name] for name in FEATURE_NAMES]
            for feat_dict in (extract_url_feature_dict(u) for u in _iter_urls(X))
        ]
        if not rows:
            return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return output feature names in column order."""
        return np.asarray(FEATURE_NAMES, dtype=object)
