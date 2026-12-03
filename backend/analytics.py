"""SQLite persistence and analytics aggregation for FruitVision AI."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import (
    CNN_CONFUSION_MATRIX_PATH,
    CNN_HISTORY_PLOT_PATH,
    CNN_METRICS_PATH,
    DB_PATH,
    YOLO_METRICS_PATH,
)


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create analytics tables if they do not already exist."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                input_type TEXT NOT NULL,
                model_type TEXT NOT NULL,
                filename TEXT NOT NULL,
                total_fruits INTEGER NOT NULL,
                unique_classes INTEGER NOT NULL,
                top_fruit TEXT,
                top_confidence REAL NOT NULL,
                frames_processed INTEGER NOT NULL DEFAULT 1,
                fruit_counts_json TEXT NOT NULL,
                details_json TEXT NOT NULL,
                output_url TEXT
            )
            """
        )
        conn.commit()


def record_detection(
    *,
    input_type: str,
    model_type: str,
    filename: str,
    fruit_counts: dict[str, int],
    top_fruit: str | None,
    top_confidence: float,
    frames_processed: int = 1,
    details: dict[str, Any] | None = None,
    output_url: str | None = None,
) -> int:
    """Persist a completed detection or processing session to SQLite."""
    init_db()
    total_fruits = int(sum(fruit_counts.values()))
    unique_classes = len([k for k, v in fruit_counts.items() if v > 0])
    created_at = datetime.now(timezone.utc).isoformat()

    with _get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO detections (
                created_at, input_type, model_type, filename,
                total_fruits, unique_classes, top_fruit, top_confidence,
                frames_processed, fruit_counts_json, details_json, output_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                input_type,
                model_type,
                filename,
                total_fruits,
                unique_classes,
                top_fruit,
                float(top_confidence),
                int(frames_processed),
                json.dumps(fruit_counts),
                json.dumps(details or {}),
                output_url,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def get_detection_history(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent detection records ordered newest-first."""
    init_db()
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    history: list[dict[str, Any]] = []
    for row in rows:
        history.append(
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "input_type": row["input_type"],
                "model_type": row["model_type"],
                "filename": row["filename"],
                "total_fruits": row["total_fruits"],
                "unique_classes": row["unique_classes"],
                "top_fruit": row["top_fruit"],
                "top_confidence": round(float(row["top_confidence"]), 2),
                "frames_processed": row["frames_processed"],
                "fruit_counts": json.loads(row["fruit_counts_json"]),
                "details": json.loads(row["details_json"]),
                "output_url": row["output_url"],
            }
        )
    return history


def get_analytics_summary() -> dict[str, Any]:
    """Aggregate analytics metrics, fruit distribution, and training curves."""
    init_db()
    with _get_connection() as conn:
        rows = conn.execute("SELECT * FROM detections ORDER BY id DESC").fetchall()

    total_images = 0
    total_videos = 0
    total_camera_frames = 0
    total_fruits = 0
    total_frames = 0
    fruit_counter: Counter[str] = Counter()

    for row in rows:
        itype = row["input_type"]
        if itype == "image":
            total_images += 1
        elif itype == "video":
            total_videos += 1
        elif itype == "camera":
            total_camera_frames += 1

        total_fruits += int(row["total_fruits"])
        total_frames += int(row["frames_processed"])

        counts = json.loads(row["fruit_counts_json"])
        for fruit, count in counts.items():
            fruit_counter[fruit] += int(count)

    most_frequent_fruit = (
        fruit_counter.most_common(1)[0][0] if fruit_counter else None
    )
    fruit_distribution = [
        {"fruit": fruit, "count": count}
        for fruit, count in fruit_counter.most_common(15)
    ]

    cnn_metrics = _load_json_if_exists(CNN_METRICS_PATH)
    if cnn_metrics is not None:
        cnn_metrics["training_plot_url"] = (
            "/models/training_history.png"
            if CNN_HISTORY_PLOT_PATH.exists()
            else None
        )
        cnn_metrics["confusion_matrix_url"] = (
            "/models/confusion_matrix.png"
            if CNN_CONFUSION_MATRIX_PATH.exists()
            else None
        )

    yolo_metrics = _load_json_if_exists(YOLO_METRICS_PATH)

    return {
        "total_images_processed": total_images,
        "total_videos_processed": total_videos,
        "total_camera_captures": total_camera_frames,
        "total_fruits_recognized": total_fruits,
        "total_frames_processed": total_frames,
        "unique_fruits_recognized": len(fruit_counter),
        "most_frequent_fruit": most_frequent_fruit,
        "fruit_distribution": fruit_distribution,
        "cnn_metrics": cnn_metrics,
        "yolo_metrics": yolo_metrics,
        "recent_history": get_detection_history(limit=30),
    }


def clear_history() -> int:
    """Delete all stored detection history rows and return count removed."""
    init_db()
    with _get_connection() as conn:
        cursor = conn.execute("DELETE FROM detections")
        conn.commit()
        return int(cursor.rowcount)
