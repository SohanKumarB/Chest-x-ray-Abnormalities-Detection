"""Tests for the Stage 2 inconclusive-result guard."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reliability import assess_reliability, reliability_note  # noqa: E402


def test_confident_prediction_passes():
    verdict = assess_reliability({"Normal": 0.94, "Pneumonia": 0.04, "Tuberculosis": 0.02})
    assert verdict["inconclusive"] is False
    assert verdict["reasons"] == []
    assert verdict["top"] == 0.94
    assert "passed" in reliability_note({"reliability": verdict})


def test_low_top_probability_is_inconclusive():
    verdict = assess_reliability({"Normal": 0.40, "Pneumonia": 0.35, "Tuberculosis": 0.25})
    assert verdict["inconclusive"] is True
    assert any("floor" in reason for reason in verdict["reasons"])
    assert "INCONCLUSIVE" in reliability_note({"reliability": verdict})


def test_flat_distribution_trips_the_entropy_ceiling():
    # top score clears the 60% floor, but with only three classes 0.62 means the
    # rest is spread evenly and normalised entropy stays high
    verdict = assess_reliability(
        {"Normal": 0.62, "Pneumonia": 0.19, "Tuberculosis": 0.19},
        confidence_floor=0.60,
        entropy_ceiling=0.70,
    )
    assert verdict["inconclusive"] is True
    assert any("entropy" in reason for reason in verdict["reasons"])


def test_uniform_distribution_is_maximally_uncertain():
    verdict = assess_reliability({"Normal": 1 / 3, "Pneumonia": 1 / 3, "Tuberculosis": 1 / 3})
    assert verdict["inconclusive"] is True
    assert verdict["entropy"] == 1.0
    assert verdict["margin"] == 0.0


def test_probabilities_are_normalised_before_use():
    verdict = assess_reliability({"Normal": 9.0, "Pneumonia": 0.5, "Tuberculosis": 0.5})
    assert verdict["top"] == 0.9
    assert verdict["inconclusive"] is False


def test_degenerate_inputs_do_not_crash():
    zeros = assess_reliability({"Normal": 0.0, "Pneumonia": 0.0, "Tuberculosis": 0.0})
    assert zeros["inconclusive"] is True

    empty = assess_reliability({})
    assert empty["inconclusive"] is True

    single = assess_reliability({"Normal": 1.0})
    assert single["entropy"] == 0.0
    assert single["inconclusive"] is False


def test_thresholds_are_reported_for_the_ui():
    verdict = assess_reliability({"Normal": 0.9, "Pneumonia": 0.05, "Tuberculosis": 0.05})
    assert verdict["confidence_floor"] > 0
    assert verdict["entropy_ceiling"] > 0


def test_note_handles_missing_reliability_block():
    assert "not run" in reliability_note({})
    assert "not run" in reliability_note({"prediction": "Normal"})
