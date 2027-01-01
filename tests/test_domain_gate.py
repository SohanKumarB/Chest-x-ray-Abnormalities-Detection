"""Unit tests for the Stage 1 chest X-ray domain gate.

The decision rules of ``LocalRadiographGate`` are exercised directly with
feature dictionaries measured on real images, so the tests are deterministic
and need no image fixtures:

* positives - confirmed frontal chest radiographs (PA/lateral, portable ICU)
* negatives - colour photograph, text document, plot screenshot, random
  noise, blank canvas, smooth gradient, CT slice

Run with:  python -m pytest tests -q      (or)  python tests/test_domain_gate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chest_xray_validator import (  # noqa: E402
    LocalRadiographGate,
    describe_gate,
    load_validator,
    validate_uploaded_image,
)


def features(**overrides):
    """Neutral baseline that only the supplied overrides can change."""
    base = {
        "width": 900.0,
        "height": 1100.0,
        "aspect": 0.818,
        "chroma": 0.0,
        "saturation": 0.0,
        "std": 52.0,
        "dynamic_range": 200.0,
        "median": 130.0,
        "bright_fraction": 0.0,
        "dark_fraction": 0.10,
        "entropy": 0.85,
        "edge": 3.0,
        "autocorr": 0.99,
        "structure": 0.66,
    }
    base.update(overrides)
    return base


def decide(**overrides):
    return LocalRadiographGate._decide(features(**overrides))


# --------------------------------------------------------------- positives
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="synthetic-baseline"),
        pytest.param({"chroma": 0.0, "std": 41.1, "entropy": 0.87, "edge": 2.77, "structure": 0.68, "dark_fraction": 0.0}, id="normal-pa"),
        pytest.param({"chroma": 1.74, "saturation": 0.025, "std": 56.6, "dynamic_range": 251.0, "dark_fraction": 0.38, "structure": 0.53, "edge": 5.56, "entropy": 0.74}, id="portable-icu"),
        pytest.param({"chroma": 6.22, "saturation": 0.052, "std": 96.3, "dark_fraction": 0.29, "entropy": 0.80, "edge": 3.69, "structure": 0.71}, id="warm-tinted-film-scan"),
    ],
)
def test_real_radiographs_are_accepted(overrides):
    status, _ = decide(**overrides)
    assert status == "accepted"


# --------------------------------------------------------------- negatives
@pytest.mark.parametrize(
    "overrides, needle",
    [
        pytest.param({"chroma": 45.5, "saturation": 0.49, "std": 42.3}, "colour", id="colour-photo"),
        pytest.param({"chroma": 80.6, "saturation": 0.47, "std": 31.6, "edge": 30.6, "structure": 0.001, "autocorr": 0.25}, "colour", id="random-noise"),
        pytest.param({"std": 0.0, "dynamic_range": 0.0, "median": 0.0, "dark_fraction": 1.0}, "blank", id="blank-canvas"),
        pytest.param({"std": 22.7, "dynamic_range": 112.0, "bright_fraction": 0.89, "median": 255.0, "entropy": 0.18, "structure": 0.13}, "white", id="text-document"),
        pytest.param({"std": 18.7, "bright_fraction": 0.96, "median": 255.0, "entropy": 0.08, "structure": 0.03, "edge": 2.6}, "white", id="plot-screenshot"),
        pytest.param({"std": 73.8, "dynamic_range": 252.0, "entropy": 1.0, "edge": 0.33, "structure": 0.98}, "smooth", id="gradient"),
        pytest.param({"std": 52.1, "dark_fraction": 0.74, "median": 0.1, "entropy": 0.38, "structure": 0.38}, "CT", id="ct-slice"),
        pytest.param({"width": 64.0, "height": 64.0, "aspect": 1.0}, "geometry", id="tiny-image"),
        pytest.param({"width": 4000.0, "height": 200.0, "aspect": 20.0}, "geometry", id="extreme-aspect"),
    ],
)
def test_out_of_domain_images_are_rejected(overrides, needle):
    status, reason = decide(**overrides)
    assert status == "rejected"
    assert needle.lower() in reason.lower()


# ---------------------------------------------------------------- plumbing
def test_low_contrast_radiograph_is_flagged_for_review():
    status, reason = decide(dynamic_range=60.0)
    assert status == "review"
    assert "review" in reason.lower()


def test_predict_returns_status_and_metrics(tmp_path):
    array = np.zeros((256, 256, 3), dtype=np.uint8)
    array[40:200, 60:200] = 180
    array[..., 0] += 20  # slight warm tint, still radiograph-like
    path = tmp_path / "synthetic.png"
    Image.fromarray(array).save(path)

    result = LocalRadiographGate().predict(path)

    assert set(result) >= {"status", "gate", "reason", "metrics"}
    assert result["gate"] == "local-radiograph-screen"
    assert "chroma" in result["metrics"]


def test_load_validator_reports_a_backend(monkeypatch):
    monkeypatch.setenv("PULMOAI_GATE_BACKEND", "local")
    gate = load_validator()
    info = describe_gate(gate)
    assert info["backend"] in {"local", "huggingface"}
    assert info["label"]


def test_validate_uploaded_image_maps_status(tmp_path):
    blank = tmp_path / "blank.png"
    Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8)).save(blank)
    payload = blank.read_bytes()

    passed, result = validate_uploaded_image(LocalRadiographGate(), payload, "blank.png")

    assert passed is False
    assert result["status"] == "rejected"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
