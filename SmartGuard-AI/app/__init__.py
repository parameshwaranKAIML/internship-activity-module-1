"""Flask application factory for SmartGuard AI."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, jsonify

from app import database
from app.routes import api_bp, ui_bp
from src.detection.orchestrator import DetectionOrchestrator

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = BASE_DIR / "models"

logger = logging.getLogger(__name__)


def _load_evaluation_summary(models_dir: Path) -> Dict[str, Any]:
    """Load sanitized evaluation summary from models/evaluation_results.json."""
    eval_path = models_dir / "evaluation_results.json"
    if not eval_path.exists():
        return {}
    try:
        raw = json.loads(eval_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    summary: Dict[str, Any] = {}
    for domain in ("email", "sms", "url"):
        dom = raw.get(domain)
        if not isinstance(dom, dict):
            continue
        selected = dom.get("selected_model")
        summary[domain] = {
            "selected_model": selected,
            "split_sizes": dom.get("split_sizes"),
            "validation": dom.get("validation"),
            "test": dom.get("test"),
        }
    return summary


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Create and configure the SmartGuard AI Flask application."""
    app = Flask(__name__)
    app.config["DB_PATH"] = str(database.DEFAULT_DB_PATH)
    app.config["MODELS_DIR"] = str(DEFAULT_MODELS_DIR)

    if test_config:
        app.config.update(test_config)

    db_path = Path(app.config["DB_PATH"])
    models_dir = Path(app.config["MODELS_DIR"])

    # Initialize SQLite database safely
    try:
        database.init_db(db_path)
        app.extensions["db_ready"] = True
    except (sqlite3.Error, OSError) as exc:
        logger.error("Failed to initialize SQLite database: %s", exc)
        app.extensions["db_ready"] = False

    # Load all three ML pipelines once at startup
    try:
        orchestrator = DetectionOrchestrator(
            email_model_path=models_dir / "email_pipeline.joblib",
            sms_model_path=models_dir / "sms_pipeline.joblib",
            url_model_path=models_dir / "url_pipeline.joblib",
        )
        app.extensions["orchestrator"] = orchestrator
        app.extensions["model_load_error"] = False
    except Exception as exc:
        logger.error("Failed to initialize DetectionOrchestrator: %s", exc)
        app.extensions["orchestrator"] = None
        app.extensions["model_load_error"] = True

    # Sync evaluation metrics into SQLite without exposing filesystem paths
    eval_path = models_dir / "evaluation_results.json"
    if eval_path.exists():
        try:
            raw_eval = json.loads(eval_path.read_text(encoding="utf-8"))
            database.sync_metrics_from_evaluation(db_path, raw_eval)
        except Exception as exc:
            logger.warning("Could not sync evaluation metrics: %s", exc)

    app.extensions["evaluation_summary"] = _load_evaluation_summary(models_dir)
    app.register_blueprint(ui_bp)
    app.register_blueprint(api_bp)

    @app.errorhandler(404)
    def handle_not_found(_err: Any) -> tuple:
        return jsonify({"error": "Endpoint not found."}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_err: Any) -> tuple:
        return jsonify({"error": "HTTP method not allowed."}), 405

    @app.errorhandler(500)
    def handle_internal_error(_err: Any) -> tuple:
        return jsonify({"error": "An internal server error occurred."}), 500

    return app
