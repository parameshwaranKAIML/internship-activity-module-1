"""SQLite persistence layer for SmartGuard AI.

Privacy-first design: stores only detection metadata (input_type, prediction,
model_confidence, risk_score, risk_category, timestamp) and never stores raw
email content, SMS messages, submitted URLs, passwords, or secrets.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "smartguard.db"


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@contextmanager
def get_connection(db_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory and foreign keys enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Safely initialize SQLite tables and indexes if they do not exist."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(db_file) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_type TEXT NOT NULL,
                prediction TEXT NOT NULL,
                model_confidence REAL NOT NULL,
                risk_score REAL NOT NULL,
                risk_category TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_detection_history_input_type
                ON detection_history (input_type);

            CREATE INDEX IF NOT EXISTS idx_detection_history_timestamp
                ON detection_history (timestamp DESC);

            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_id INTEGER NOT NULL,
                feedback TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (detection_id) REFERENCES detection_history (id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_user_feedback_detection_id
                ON user_feedback (detection_id);

            CREATE TABLE IF NOT EXISTS model_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL UNIQUE,
                accuracy REAL NOT NULL,
                precision REAL NOT NULL,
                recall REAL NOT NULL,
                f1_score REAL NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )


def insert_detection(
    db_path: Path | str,
    *,
    input_type: str,
    prediction: str,
    model_confidence: Optional[float],
    risk_score: float,
    risk_category: str,
) -> int:
    """Insert a metadata-only detection record and return its row ID."""
    safe_conf = float(model_confidence) if model_confidence is not None else 0.0
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO detection_history (
                input_type, prediction, model_confidence, risk_score, risk_category, timestamp
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(input_type),
                str(prediction),
                safe_conf,
                float(risk_score),
                str(risk_category),
                _utc_now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def get_history(
    db_path: Path | str,
    limit: int = 50,
    input_type: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve recent metadata-only detection history records."""
    safe_limit = max(1, min(int(limit), 200))
    with get_connection(db_path) as conn:
        if input_type:
            rows = conn.execute(
                """
                SELECT id, input_type, prediction, model_confidence,
                       risk_score, risk_category, timestamp
                FROM detection_history
                WHERE input_type = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (input_type, safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, input_type, prediction, model_confidence,
                       risk_score, risk_category, timestamp
                FROM detection_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
    return [dict(row) for row in rows]


def get_history_summary(db_path: Path | str) -> Dict[str, Any]:
    """Return aggregate counts from detection_history."""
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM detection_history").fetchone()[0]
        by_type = {
            row["input_type"]: row["cnt"]
            for row in conn.execute(
                "SELECT input_type, COUNT(*) AS cnt FROM detection_history GROUP BY input_type"
            ).fetchall()
        }
        by_risk = {
            row["risk_category"]: row["cnt"]
            for row in conn.execute(
                "SELECT risk_category, COUNT(*) AS cnt FROM detection_history GROUP BY risk_category"
            ).fetchall()
        }
    return {
        "total_scans": int(total),
        "by_input_type": by_type,
        "by_risk_category": by_risk,
    }


def delete_history(db_path: Path | str, detection_id: Optional[int] = None) -> int:
    """Delete a specific detection record or all history records."""
    with get_connection(db_path) as conn:
        if detection_id is not None:
            cursor = conn.execute(
                "DELETE FROM detection_history WHERE id = ?",
                (int(detection_id),),
            )
        else:
            cursor = conn.execute("DELETE FROM detection_history")
        return int(cursor.rowcount)


def detection_exists(db_path: Path | str, detection_id: int) -> bool:
    """Return True if a detection_history record exists for `detection_id`."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM detection_history WHERE id = ?",
            (int(detection_id),),
        ).fetchone()
    return row is not None


def insert_feedback(
    db_path: Path | str,
    *,
    detection_id: int,
    feedback: str,
) -> int:
    """Insert a user feedback record linked to `detection_id`."""
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO user_feedback (detection_id, feedback, timestamp)
            VALUES (?, ?, ?)
            """,
            (int(detection_id), str(feedback), _utc_now_iso()),
        )
        return int(cursor.lastrowid)


def upsert_model_metric(
    db_path: Path | str,
    *,
    model_name: str,
    accuracy: float,
    precision: float,
    recall: float,
    f1_score: float,
) -> None:
    """Insert or update evaluation metrics for a named model."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO model_metrics (model_name, accuracy, precision, recall, f1_score, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_name) DO UPDATE SET
                accuracy = excluded.accuracy,
                precision = excluded.precision,
                recall = excluded.recall,
                f1_score = excluded.f1_score,
                updated_at = excluded.updated_at
            """,
            (
                str(model_name),
                float(accuracy),
                float(precision),
                float(recall),
                float(f1_score),
                _utc_now_iso(),
            ),
        )


def sync_metrics_from_evaluation(
    db_path: Path | str,
    evaluation_results: Dict[str, Any],
) -> None:
    """Populate `model_metrics` table from `models/evaluation_results.json`."""
    for domain in ("email", "sms", "url"):
        domain_data = evaluation_results.get(domain)
        if not isinstance(domain_data, dict):
            continue
        selected = domain_data.get("selected_model")
        test_metrics = domain_data.get("test", {}).get(selected)
        if not isinstance(test_metrics, dict):
            continue
        upsert_model_metric(
            db_path,
            model_name=f"{domain}_{selected}",
            accuracy=test_metrics.get("accuracy", 0.0),
            precision=test_metrics.get("precision", 0.0),
            recall=test_metrics.get("recall", 0.0),
            f1_score=test_metrics.get("f1_score", 0.0),
        )


def get_model_metrics(db_path: Path | str) -> List[Dict[str, Any]]:
    """Return all stored model metric rows."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, model_name, accuracy, precision, recall, f1_score, updated_at
            FROM model_metrics
            ORDER BY id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]
