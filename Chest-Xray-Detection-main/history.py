"""Local analysis history (SQLite).

Stores one row per analysis in outputs/history.db so users can review past
scans, download them as CSV, or clear the history. Everything stays on disk
inside the app directory; nothing leaves the machine.
"""
import csv
import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "outputs" / "history.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    filename    TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    prediction  TEXT NOT NULL,
    confidence  REAL NOT NULL,
    probabilities TEXT NOT NULL,
    elapsed_sec REAL,
    device      TEXT
);
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(_SCHEMA)
    return conn


def save_analysis(*, filename: str, sha256: str, prediction: str,
                  confidence: float, probabilities: dict[str, float],
                  elapsed_sec: float | None, device: str) -> int:
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO analyses"
            " (timestamp, filename, sha256, prediction, confidence, probabilities, elapsed_sec, device)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             filename, sha256, prediction, confidence,
             json.dumps(probabilities), elapsed_sec, device),
        )
        return int(cur.lastrowid)


def load_analyses(limit: int = 200) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def count_analyses() -> int:
    with _connect() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])


def clear_analyses() -> int:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM analyses")
        return int(cur.rowcount)


def export_csv_bytes() -> bytes:
    rows = load_analyses(limit=1_000_000)
    columns = ["id", "timestamp", "filename", "sha256", "prediction",
               "confidence", "probabilities", "elapsed_sec", "device"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")
