"""End-to-end checks that the app never shows one visitor another's scans."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import accounts  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def build_scan(scan_id_value: str) -> dict:
    return {
        "Scan ID": scan_id_value,
        "Timestamp": "2027-01-01 10:00:00",
        "File": f"{scan_id_value}.png",
        "OOD Status": "Valid chest X-ray",
        "Prediction": "Normal",
        "Confidence": "93.00%",
    }


@pytest.fixture()
def seeded_db(tmp_path, monkeypatch):
    db = tmp_path / "isolation.sqlite3"
    monkeypatch.setenv("PULMOAI_HISTORY_DB", str(db))
    accounts.init_db(db)
    accounts.register(db, "alice", "correct-horse", "correct-horse")
    accounts.register(db, "bob", "correct-horse", "correct-horse")
    accounts.save_scan(db, "local:alice", build_scan("alice-only"))
    accounts.save_scan(db, "local:bob", build_scan("bob-only"))
    return db


def test_guest_session_starts_empty_and_reads_nothing(seeded_db):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()

    assert not at.exception
    assert at.session_state["history"] == []
    assert at.session_state["history_owner"] is None
    # nothing was written on behalf of a visitor who never signed in
    assert accounts.count_scans(seeded_db, "local:alice") == 1
    assert accounts.count_scans(seeded_db, "local:bob") == 1


def test_signed_in_user_only_sees_own_scans(seeded_db):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["local_user"] = "alice"
    at.run()

    assert not at.exception
    visible = {row["Scan ID"] for row in at.session_state["history"]}
    assert visible == {"alice-only"}


def test_switching_account_swaps_history(seeded_db):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["local_user"] = "alice"
    at.run()
    assert {row["Scan ID"] for row in at.session_state["history"]} == {"alice-only"}

    at.session_state["local_user"] = "bob"
    at.run()
    assert {row["Scan ID"] for row in at.session_state["history"]} == {"bob-only"}

    # signing out falls back to an empty guest session, not bob's scans
    at.session_state["local_user"] = None
    at.run()
    assert at.session_state["history"] == []


def test_guest_history_is_dropped_by_a_fresh_session(seeded_db):
    first = AppTest.from_file(APP, default_timeout=120)
    first.run()
    first.session_state["history"] = [
        {
            "Scan ID": "guest-tab-only",
            "Timestamp": "now",
            "File": "guest.png",
            "OOD Status": "Valid chest X-ray",
            "Prediction": "Normal",
            "Confidence": "91.00%",
        }
    ]
    first.run()
    assert [row["Scan ID"] for row in first.session_state["history"]] == ["guest-tab-only"]

    # a brand new browser session (refresh) starts clean
    refreshed = AppTest.from_file(APP, default_timeout=120)
    refreshed.run()
    assert refreshed.session_state["history"] == []
