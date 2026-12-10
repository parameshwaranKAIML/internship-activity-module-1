"""Feature extraction utilities for SmartGuard AI."""

from src.features.url_features import (
    FEATURE_NAMES,
    SHORTENER_DOMAINS,
    SUSPICIOUS_KEYWORDS,
    URLFeatureExtractor,
    extract_url_feature_dict,
)

__all__ = [
    "FEATURE_NAMES",
    "SHORTENER_DOMAINS",
    "SUSPICIOUS_KEYWORDS",
    "URLFeatureExtractor",
    "extract_url_feature_dict",
]
