"""Detection pipelines and inference wrappers for SmartGuard AI."""

from src.detection.email_detector import EmailDetector, build_email_pipeline
from src.detection.orchestrator import DetectionOrchestrator
from src.detection.sms_detector import SMSDetector, build_sms_pipeline
from src.detection.url_detector import URLDetector, build_url_pipeline

__all__ = [
    "DetectionOrchestrator",
    "EmailDetector",
    "SMSDetector",
    "URLDetector",
    "build_email_pipeline",
    "build_sms_pipeline",
    "build_url_pipeline",
]
