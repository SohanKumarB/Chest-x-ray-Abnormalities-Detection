"""Per-user accounts and scan storage.

The app used to read one shared SQLite table for every visitor, so each person
who opened the link saw everyone else's scans. This module gives every scan an
owner:

* **Signed-in users** get their own rows, keyed by ``user_key``, loaded only for
  them and deleted only by them.
* **Anonymous visitors** never touch the database. Their history lives in
  Streamlit's session state, which is per browser session, so a refresh (or
  another visitor) starts clean.

Legacy rows written before the ``user_key`` column existed keep an empty owner
and are therefore invisible to everybody, which is the privacy-preserving
default.

This is deliberately dependency-free (no Streamlit import) so it can be tested
on its own, and demo-grade: salted PBKDF2 password hashes, no email
verification, no rate limiting. Do not reuse it as production authentication.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

PBKDF2_ROUNDS = 200_000
MIN_PASSWORD_LENGTH = 8
MIN_USERNAME_LENGTH = 3
MAX_USERNAME_LENGTH = 32
ALLOWED_USERNAME_EXTRA = set("._-@")

SCAN_COLUMNS = ("scan_id", "timestamp", "file_name", "ood_status", "prediction", "confidence")


class AccountError(ValueError):
    """Raised for invalid credentials, duplicate accounts or missing users."""


def default_db_path() -> Path:
    override = os.environ.get("PULMOAI_HISTORY_DB")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "pulmoai_history.sqlite3"


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


def init_db(db_path: str | Path | None = None) -> None:
    """Create/upgrade the schema. Safe to call on every run."""
    with closing(connect(db_path)) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                scan_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                file_name TEXT NOT NULL,
                ood_status TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence TEXT NOT NULL,
                report_pdf BLOB
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login TEXT
            )"""
        )

        # Older databases have no owner column: add it and leave existing rows
        # unowned, so nothing that was written before is exposed to a new account.
        columns = {row[1] for row in connection.execute("PRAGMA table_info(analyses)")}
        if "user_key" not in columns:
            connection.execute("ALTER TABLE analyses ADD COLUMN user_key TEXT NOT NULL DEFAULT ''")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses(user_key, timestamp)"
        )


# --------------------------------------------------------------------------- #
# Accounts
# --------------------------------------------------------------------------- #


def normalise_username(username: str) -> str:
    return (username or "").strip().lower()


def _validate(username: str, password: str) -> None:
    if not (MIN_USERNAME_LENGTH <= len(username) <= MAX_USERNAME_LENGTH):
        raise AccountError(
            f"Choose a username between {MIN_USERNAME_LENGTH} and {MAX_USERNAME_LENGTH} characters."
        )
    if not all(character.isalnum() or character in ALLOWED_USERNAME_EXTRA for character in username):
        raise AccountError("Usernames may only contain letters, digits, dot, dash, underscore or @.")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise AccountError(f"Passwords need at least {MIN_PASSWORD_LENGTH} characters.")


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ROUNDS
    ).hex()


def register(db_path: str | Path | None, username: str, password: str, confirm: str | None = None) -> str:
    """Create an account and return its canonical username."""
    name = normalise_username(username)
    _validate(name, password or "")
    if confirm is not None and confirm != password:
        raise AccountError("The two passwords do not match.")

    salt = secrets.token_hex(16)
    digest = _hash(password, salt)
    with closing(connect(db_path)) as connection, connection:
        exists = connection.execute(
            "SELECT 1 FROM users WHERE username = ?", (name,)
        ).fetchone()
        if exists:
            raise AccountError("That username is already taken.")
        connection.execute(
            "INSERT INTO users (username, password_hash, salt, created_at, last_login) "
            "VALUES (?, ?, ?, ?, ?)",
            (name, digest, salt, datetime.now().isoformat(timespec="seconds"), None),
        )
    return name


def authenticate(db_path: str | Path | None, username: str, password: str) -> str:
    """Return the canonical username when the password matches."""
    name = normalise_username(username)
    with closing(connect(db_path)) as connection, connection:
        row = connection.execute(
            "SELECT password_hash, salt FROM users WHERE username = ?", (name,)
        ).fetchone()
        if row is None:
            # constant-ish work even for unknown users, to avoid a trivial timing signal
            _hash(password or "", "0" * 32)
            raise AccountError("Incorrect username or password.")
        stored_hash, salt = row
        if not hmac.compare_digest(stored_hash, _hash(password or "", salt)):
            raise AccountError("Incorrect username or password.")
        connection.execute(
            "UPDATE users SET last_login = ? WHERE username = ?",
            (datetime.now().isoformat(timespec="seconds"), name),
        )
    return name


def user_exists(db_path: str | Path | None, username: str) -> bool:
    with closing(connect(db_path)) as connection:
        row = connection.execute(
            "SELECT 1 FROM users WHERE username = ?", (normalise_username(username),)
        ).fetchone()
    return row is not None


def account_count(db_path: str | Path | None = None) -> int:
    with closing(connect(db_path)) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM users").fetchone()[0])


# --------------------------------------------------------------------------- #
# Scans
# --------------------------------------------------------------------------- #


def _require_owner(user_key: str | None) -> str:
    owner = (user_key or "").strip()
    if not owner:
        raise AccountError("Scans can only be stored for a signed-in user.")
    return owner


def save_scan(db_path, user_key: str, row: dict, report_pdf: bytes | None = None) -> None:
    owner = _require_owner(user_key)
    with closing(connect(db_path)) as connection, connection:
        connection.execute(
            """INSERT INTO analyses
               (scan_id, timestamp, file_name, ood_status, prediction, confidence, report_pdf, user_key)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(scan_id) DO UPDATE SET
                 timestamp=excluded.timestamp,
                 file_name=excluded.file_name,
                 ood_status=excluded.ood_status,
                 prediction=excluded.prediction,
                 confidence=excluded.confidence,
                 report_pdf=COALESCE(excluded.report_pdf, analyses.report_pdf),
                 user_key=excluded.user_key""",
            (
                row.get("Scan ID", ""),
                row.get("Timestamp", ""),
                row.get("File", ""),
                row.get("OOD Status", ""),
                row.get("Prediction", "—"),
                row.get("Confidence", "—"),
                sqlite3.Binary(report_pdf) if report_pdf else None,
                owner,
            ),
        )


def load_scans(db_path, user_key: str) -> list[dict]:
    """Scans belonging to *user_key* only."""
    owner = (user_key or "").strip()
    if not owner:
        return []
    with closing(connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT scan_id, timestamp, file_name, ood_status, prediction, confidence "
            "FROM analyses WHERE user_key = ? ORDER BY timestamp, scan_id",
            (owner,),
        ).fetchall()
    return [
        {
            "Scan ID": row[0],
            "Timestamp": row[1],
            "File": row[2],
            "OOD Status": row[3],
            "Prediction": row[4],
            "Confidence": row[5],
            "Images": None,
        }
        for row in rows
    ]


def load_reports(db_path, user_key: str) -> list[tuple]:
    owner = (user_key or "").strip()
    if not owner:
        return []
    with closing(connect(db_path)) as connection:
        return connection.execute(
            "SELECT scan_id, timestamp, file_name, prediction, confidence, report_pdf "
            "FROM analyses WHERE user_key = ? AND report_pdf IS NOT NULL "
            "ORDER BY timestamp DESC, scan_id DESC",
            (owner,),
        ).fetchall()


def delete_scan(db_path, user_key: str, scan_id_value: str) -> bool:
    owner = _require_owner(user_key)
    with closing(connect(db_path)) as connection, connection:
        cursor = connection.execute(
            "DELETE FROM analyses WHERE scan_id = ? AND user_key = ?", (scan_id_value, owner)
        )
        return cursor.rowcount > 0


def clear_scans(db_path, user_key: str) -> int:
    owner = _require_owner(user_key)
    with closing(connect(db_path)) as connection, connection:
        cursor = connection.execute("DELETE FROM analyses WHERE user_key = ?", (owner,))
        return cursor.rowcount


def count_scans(db_path, user_key: str) -> int:
    owner = (user_key or "").strip()
    if not owner:
        return 0
    with closing(connect(db_path)) as connection:
        return int(
            connection.execute(
                "SELECT COUNT(*) FROM analyses WHERE user_key = ?", (owner,)
            ).fetchone()[0]
        )
