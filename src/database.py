"""
database.py
-----------
Lightweight persistent storage for fraud-detection predictions, using
SQLite (built into Python — no extra dependency, no separate database
server to install/run). This replaces the previous in-memory-only
(React state) audit log, which was lost on every browser refresh.
"""

import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path("data/fraud_audit.db")


def _get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Creates the predictions table if it doesn't already exist. Safe to
    call every time the app starts."""
    conn = _get_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            amount REAL NOT NULL,
            time_offset REAL NOT NULL,
            prediction INTEGER NOT NULL,
            label TEXT NOT NULL,
            fraud_probability REAL NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_prediction(amount, time_offset, prediction, label, fraud_probability):
    """Persists one prediction record and returns it (with a generated
    transaction ID and timestamp), ready to send straight to the frontend."""
    conn = _get_connection()
    timestamp = datetime.now().isoformat(timespec="seconds")
    cursor = conn.execute(
        """
        INSERT INTO predictions (timestamp, amount, time_offset, prediction, label, fraud_probability)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (timestamp, amount, time_offset, prediction, label, fraud_probability),
    )
    conn.commit()
    row_id = cursor.lastrowid
    conn.close()

    return {
        "id": row_id,
        "transaction_id": f"TX-{1000 + row_id}",
        "timestamp": timestamp,
        "amount": amount,
        "time_offset": time_offset,
        "prediction": prediction,
        "label": label,
        "fraud_probability": fraud_probability,
    }


def get_all_predictions():
    """Returns every persisted prediction, newest first."""
    conn = _get_connection()
    rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    conn.close()

    return [
        {
            "id": row["id"],
            "transaction_id": f"TX-{1000 + row['id']}",
            "timestamp": row["timestamp"],
            "amount": row["amount"],
            "time_offset": row["time_offset"],
            "prediction": row["prediction"],
            "label": row["label"],
            "fraud_probability": row["fraud_probability"],
        }
        for row in rows
    ]