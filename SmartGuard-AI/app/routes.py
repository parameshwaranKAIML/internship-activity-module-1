"""Flask REST API routes for SmartGuard AI."""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Dict, Optional, Tuple

from flask import Blueprint, current_app, jsonify, render_template, request

from app import database

logger = logging.getLogger(__name__)

ui_bp = Blueprint("ui", __name__)
api_bp = Blueprint("api", __name__, url_prefix="/api")


@ui_bp.get("/")
def index() -> str:
    """Render the SmartGuard AI single-page web interface."""
    return render_template("index.html")

MAX_EMAIL_SUBJECT_LEN = 500
MAX_EMAIL_SENDER_LEN = 320
MAX_EMAIL_BODY_LEN = 100_000
MAX_SMS_LEN = 5_000
MAX_URL_LEN = 2_048
MAX_FEEDBACK_LEN = 200

VALID_INPUT_TYPES = frozenset({"email", "sms", "url"})


def _get_json_body() -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[Any, int]]]:
    """Parse JSON request body and validate that it is a JSON object."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, (jsonify({"error": "Request body must be a valid JSON object."}), 400)
    return data, None


def _get_orchestrator() -> Tuple[Any, Optional[Tuple[Any, int]]]:
    """Retrieve the startup-loaded DetectionOrchestrator or return 503."""
    orchestrator = current_app.extensions.get("orchestrator")
    if orchestrator is None:
        return None, (
            jsonify(
                {
                    "error": "Detection models are currently unavailable.",
                    "status": "degraded",
                }
            ),
            503,
        )
    return orchestrator, None


def _format_detection_response(
    result: Dict[str, Any],
    detection_id: Optional[int],
) -> Dict[str, Any]:
    """Format a consistent, client-safe JSON response from orchestrator output."""
    return {
        "detection_id": detection_id,
        "input_type": result["input_type"],
        "prediction": result["prediction"],
        "model_confidence": result["model_confidence"],
        "probabilities": result["probabilities"],
        "risk_score": result["risk_score"],
        "risk_category": result["risk_level"],
        "explanation": result["explanation"],
        "limitations": result["limitations"],
    }


def _maybe_record_history(data: Dict[str, Any], result: Dict[str, Any]) -> Optional[int]:
    """Persist metadata-only detection record unless `save_history` is False."""
    save_history = data.get("save_history", True)
    if save_history is False:
        return None
    db_path = current_app.config["DB_PATH"]
    try:
        return database.insert_detection(
            db_path,
            input_type=result["input_type"],
            prediction=result["prediction"],
            model_confidence=result["model_confidence"],
            risk_score=result["risk_score"],
            risk_category=result["risk_level"],
        )
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Could not persist detection history: %s", exc)
        return None


@api_bp.get("/health")
def health() -> Tuple[Any, int]:
    """Return service readiness and model availability without exposing paths."""
    orchestrator = current_app.extensions.get("orchestrator")
    models_loaded = orchestrator is not None
    payload = {
        "status": "ok" if models_loaded else "degraded",
        "models_loaded": models_loaded,
        "engines": {
            "email": models_loaded,
            "sms": models_loaded,
            "url": models_loaded,
        },
        "database_ready": bool(current_app.extensions.get("db_ready", False)),
    }
    return jsonify(payload), (200 if models_loaded else 503)


@api_bp.post("/analyze/email")
def analyze_email() -> Tuple[Any, int]:
    """Analyze an email (subject, body, optional sender) for spam/suspicious cues."""
    data, err = _get_json_body()
    if err is not None:
        return err

    subject = data.get("subject", "")
    body = data.get("body", "")
    sender = data.get("sender")

    if not isinstance(subject, str):
        return jsonify({"error": "Field 'subject' must be a string."}), 400
    if not isinstance(body, str):
        return jsonify({"error": "Field 'body' must be a string."}), 400
    if sender is not None and not isinstance(sender, str):
        return jsonify({"error": "Field 'sender' must be a string when provided."}), 400

    if not subject.strip() and not body.strip():
        return jsonify({"error": "Email 'subject' or 'body' must not be empty."}), 400

    if len(subject) > MAX_EMAIL_SUBJECT_LEN:
        return jsonify({"error": f"Field 'subject' exceeds max length ({MAX_EMAIL_SUBJECT_LEN})."}), 400
    if len(body) > MAX_EMAIL_BODY_LEN:
        return jsonify({"error": f"Field 'body' exceeds max length ({MAX_EMAIL_BODY_LEN})."}), 400
    if sender is not None and len(sender) > MAX_EMAIL_SENDER_LEN:
        return jsonify({"error": f"Field 'sender' exceeds max length ({MAX_EMAIL_SENDER_LEN})."}), 400

    orchestrator, orch_err = _get_orchestrator()
    if orch_err is not None:
        return orch_err

    result = orchestrator.analyze_email(subject=subject, body=body, sender=sender)
    detection_id = _maybe_record_history(data, result)
    return jsonify(_format_detection_response(result, detection_id)), 200


@api_bp.post("/analyze/sms")
def analyze_sms() -> Tuple[Any, int]:
    """Analyze an SMS message for spam indicators."""
    data, err = _get_json_body()
    if err is not None:
        return err

    if "message" not in data:
        return jsonify({"error": "Missing required field: 'message'."}), 400

    message = data["message"]
    if not isinstance(message, str):
        return jsonify({"error": "Field 'message' must be a string."}), 400
    if not message.strip():
        return jsonify({"error": "Field 'message' must not be empty."}), 400
    if len(message) > MAX_SMS_LEN:
        return jsonify({"error": f"Field 'message' exceeds max length ({MAX_SMS_LEN})."}), 400

    orchestrator, orch_err = _get_orchestrator()
    if orch_err is not None:
        return orch_err

    result = orchestrator.analyze_sms(message)
    detection_id = _maybe_record_history(data, result)
    return jsonify(_format_detection_response(result, detection_id)), 200


@api_bp.post("/analyze/url")
def analyze_url() -> Tuple[Any, int]:
    """Analyze a URL locally using structural/lexical features (no network calls)."""
    data, err = _get_json_body()
    if err is not None:
        return err

    if "url" not in data:
        return jsonify({"error": "Missing required field: 'url'."}), 400

    url = data["url"]
    if not isinstance(url, str):
        return jsonify({"error": "Field 'url' must be a string."}), 400
    if not url.strip():
        return jsonify({"error": "Field 'url' must not be empty."}), 400
    if len(url) > MAX_URL_LEN:
        return jsonify({"error": f"Field 'url' exceeds max length ({MAX_URL_LEN})."}), 400

    orchestrator, orch_err = _get_orchestrator()
    if orch_err is not None:
        return orch_err

    result = orchestrator.analyze_url(url)
    detection_id = _maybe_record_history(data, result)
    return jsonify(_format_detection_response(result, detection_id)), 200


@api_bp.get("/history")
def get_history() -> Tuple[Any, int]:
    """Return metadata-only detection history and aggregate counts."""
    limit_raw = request.args.get("limit", "50")
    input_type = request.args.get("input_type")

    try:
        limit = int(limit_raw)
    except ValueError:
        return jsonify({"error": "Query parameter 'limit' must be an integer."}), 400

    if input_type is not None and input_type not in VALID_INPUT_TYPES:
        return jsonify({"error": "Query parameter 'input_type' must be email, sms, or url."}), 400

    db_path = current_app.config["DB_PATH"]
    try:
        records = database.get_history(db_path, limit=limit, input_type=input_type)
        summary = database.get_history_summary(db_path)
    except (sqlite3.Error, OSError):
        return jsonify({"error": "Database is currently unavailable."}), 503
    return jsonify({"history": records, "summary": summary}), 200


@api_bp.delete("/history")
def clear_history() -> Tuple[Any, int]:
    """Delete all detection history records."""
    db_path = current_app.config["DB_PATH"]
    try:
        deleted = database.delete_history(db_path)
    except (sqlite3.Error, OSError):
        return jsonify({"error": "Database is currently unavailable."}), 503
    return jsonify({"deleted_count": deleted}), 200


@api_bp.post("/feedback")
def submit_feedback() -> Tuple[Any, int]:
    """Record user feedback for an existing detection_history entry."""
    data, err = _get_json_body()
    if err is not None:
        return err

    detection_id = data.get("detection_id")
    feedback = data.get("feedback")

    if not isinstance(detection_id, int) or isinstance(detection_id, bool):
        return jsonify({"error": "Field 'detection_id' must be an integer."}), 400
    if not isinstance(feedback, str) or not feedback.strip():
        return jsonify({"error": "Field 'feedback' must be a non-empty string."}), 400
    if len(feedback) > MAX_FEEDBACK_LEN:
        return jsonify({"error": f"Field 'feedback' exceeds max length ({MAX_FEEDBACK_LEN})."}), 400

    db_path = current_app.config["DB_PATH"]
    try:
        if not database.detection_exists(db_path, detection_id):
            return jsonify({"error": "Referenced detection_id does not exist."}), 404

        feedback_id = database.insert_feedback(
            db_path,
            detection_id=detection_id,
            feedback=feedback.strip(),
        )
    except (sqlite3.Error, OSError):
        return jsonify({"error": "Database is currently unavailable."}), 503
    return jsonify(
        {
            "feedback_id": feedback_id,
            "detection_id": detection_id,
            "feedback": feedback.strip(),
        }
    ), 201


@api_bp.get("/metrics")
def get_metrics() -> Tuple[Any, int]:
    """Return stored model evaluation metrics and evaluation summary."""
    db_path = current_app.config["DB_PATH"]
    try:
        metrics_rows = database.get_model_metrics(db_path)
    except (sqlite3.Error, OSError):
        return jsonify({"error": "Database is currently unavailable."}), 503
    eval_summary = current_app.extensions.get("evaluation_summary", {})
    return jsonify({"metrics": metrics_rows, "evaluation_summary": eval_summary}), 200
