"""Tests for per-user accounts and owner-scoped scan storage."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accounts  # noqa: E402


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "history.sqlite3"
    accounts.init_db(path)
    return path


def scan(scan_id_value: str, prediction: str = "Normal") -> dict:
    return {
        "Scan ID": scan_id_value,
        "Timestamp": "2027-01-01 10:00:00",
        "File": f"{scan_id_value}.png",
        "OOD Status": "Valid chest X-ray",
        "Prediction": prediction,
        "Confidence": "92.10%",
    }


# ------------------------------------------------------------------ accounts
def test_register_then_authenticate(db):
    username = accounts.register(db, "Alice", "correct-horse", "correct-horse")
    assert username == "alice"
    assert accounts.authenticate(db, "ALICE", "correct-horse") == "alice"
    assert accounts.user_exists(db, "alice")
    assert accounts.account_count(db) == 1


def test_wrong_password_is_rejected(db):
    accounts.register(db, "alice", "correct-horse", "correct-horse")
    with pytest.raises(accounts.AccountError):
        accounts.authenticate(db, "alice", "wrong-password")


def test_unknown_user_is_rejected(db):
    with pytest.raises(accounts.AccountError):
        accounts.authenticate(db, "nobody", "whatever-password")


def test_duplicate_and_weak_credentials_are_rejected(db):
    accounts.register(db, "alice", "correct-horse", "correct-horse")
    with pytest.raises(accounts.AccountError):
        accounts.register(db, "alice", "another-password", "another-password")
    with pytest.raises(accounts.AccountError):
        accounts.register(db, "bob", "short", "short")
    with pytest.raises(accounts.AccountError):
        accounts.register(db, "bob", "good-password", "different-password")
    with pytest.raises(accounts.AccountError):
        accounts.register(db, "no spaces", "good-password")  # fringe characters rejected


def test_passwords_are_salted_and_not_stored_in_clear(db):
    accounts.register(db, "alice", "correct-horse", "correct-horse")
    accounts.register(db, "bob", "correct-horse", "correct-horse")
    with accounts.connect(db) as connection:
        rows = connection.execute("SELECT password_hash, salt FROM users").fetchall()
    assert all("correct-horse" not in digest for digest, _ in rows)
    assert rows[0][1] != rows[1][1]  # distinct salts
    assert rows[0][0] != rows[1][0]  # distinct hashes for identical passwords


# --------------------------------------------------------------------- scans
def test_history_is_private_per_user(db):
    accounts.save_scan(db, "local:alice", scan("alice-1"))
    accounts.save_scan(db, "local:alice", scan("alice-2", "Tuberculosis"))
    accounts.save_scan(db, "local:bob", scan("bob-1", "Pneumonia"))

    alice = accounts.load_scans(db, "local:alice")
    bob = accounts.load_scans(db, "local:bob")

    assert {row["Scan ID"] for row in alice} == {"alice-1", "alice-2"}
    assert {row["Scan ID"] for row in bob} == {"bob-1"}
    assert accounts.count_scans(db, "local:alice") == 2
    assert accounts.count_scans(db, "local:bob") == 1


def test_anonymous_viewers_read_nothing(db):
    accounts.save_scan(db, "local:alice", scan("alice-1"))
    assert accounts.load_scans(db, None) == []
    assert accounts.load_scans(db, "") == []
    assert accounts.count_scans(db, None) == 0


def test_anonymous_viewers_cannot_write(db):
    with pytest.raises(accounts.AccountError):
        accounts.save_scan(db, None, scan("guest-1"))
    with pytest.raises(accounts.AccountError):
        accounts.save_scan(db, "", scan("guest-2"))
    assert accounts.count_scans(db, "local:alice") == 0


def test_clearing_and_deleting_is_owner_scoped(db):
    accounts.save_scan(db, "local:alice", scan("alice-1"))
    accounts.save_scan(db, "local:bob", scan("bob-1"))

    assert accounts.delete_scan(db, "local:bob", "alice-1") is False  # cannot touch others
    assert accounts.count_scans(db, "local:alice") == 1
    assert accounts.delete_scan(db, "local:alice", "alice-1") is True
    assert accounts.count_scans(db, "local:alice") == 0
    assert accounts.count_scans(db, "local:bob") == 1

    accounts.save_scan(db, "local:alice", scan("alice-2"))
    assert accounts.clear_scans(db, "local:alice") == 1
    assert accounts.count_scans(db, "local:bob") == 1  # untouched


def test_reports_are_private_per_user(db):
    accounts.save_scan(db, "local:alice", scan("alice-1"), report_pdf=b"%PDF-1.4 alice")
    accounts.save_scan(db, "local:bob", scan("bob-1"), report_pdf=b"%PDF-1.4 bob")

    alice_reports = accounts.load_reports(db, "local:alice")
    assert len(alice_reports) == 1
    assert b"alice" in alice_reports[0][-1]
    assert accounts.load_reports(db, None) == []


# ----------------------------------------------------------------- migration
def test_legacy_rows_without_owner_stay_hidden(tmp_path):
    legacy = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(legacy) as connection:
        connection.execute(
            """CREATE TABLE analyses (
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
            "INSERT INTO analyses VALUES ('old-1', '2026-12-01', 'old.png', 'Valid', 'Normal', '90%', NULL)"
        )

    accounts.init_db(legacy)  # adds user_key and the index

    with accounts.connect(legacy) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(analyses)")}
    assert "user_key" in columns

    # the pre-existing row must not be visible to any account
    assert accounts.load_scans(legacy, "local:alice") == []
    assert accounts.load_scans(legacy, "") == []


def test_init_db_is_idempotent(db):
    accounts.init_db(db)
    accounts.init_db(db)
    accounts.register(db, "alice", "correct-horse", "correct-horse")
    assert accounts.account_count(db) == 1


def test_db_path_can_be_overridden(monkeypatch, tmp_path):
    target = tmp_path / "custom" / "scan-store.sqlite3"
    monkeypatch.setenv("PULMOAI_HISTORY_DB", str(target))
    assert accounts.default_db_path() == target
    accounts.init_db()
    assert target.exists()
