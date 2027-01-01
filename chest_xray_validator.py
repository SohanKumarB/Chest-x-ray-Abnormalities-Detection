"""Chest X-ray domain gate ("Stage 1" of the app pipeline).

The gate screens an uploaded image *before* the three-class EfficientNet-B0
classifier runs. Anything that does not look like a frontal thoracic
radiograph is rejected so the classifier never labels a photograph, a
document scan, a chart or a CT slice.

Two interchangeable backends are provided:

1. ``HuggingFaceDomainGate`` - the official inference pipeline published with
   ``FarhanKO/lung-disease-prediction`` (DenseNet121 + Isolation-Forest OOD
   gate). Used when ``huggingface_hub`` is installed and the Hub can be
   reached; downloaded files are cached, so later runs work offline.
   Its six-class disease prediction is *not* used by this app.

2. ``LocalRadiographGate`` - a dependency-free radiograph screen built from
   image statistics (chroma, dynamic range, large-scale structure, noise
   autocorrelation, background darkness). It runs entirely offline and is the
   fallback whenever the Hub pipeline is unavailable, which keeps the gate
   functional on machines without network access.

``load_validator()`` picks the best backend that actually works and reports
which one is active through ``describe_gate()``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

# Only relevant for the optional Keras/JAX-free Hugging Face backend.
os.environ.setdefault("KERAS_BACKEND", "torch")

REPO_ID = "FarhanKO/lung-disease-prediction"

# Files the official pipeline needs (DenseNet121_FT is both the classifier and
# the embedding model behind the OOD gate).
HF_FILES = (
    "inference.py",
    "metadata.json",
    "lung_ood_detector.joblib",
    "DenseNet121_FT_best.keras",
)

GATE_CACHE_DIR = Path(
    os.environ.get("PULMOAI_GATE_CACHE", Path.home() / ".cache" / "pulmoai_domain_gate")
)

# "auto"  -> try the Hugging Face backend first, fall back to the local screen
# "local" -> always use the offline screen (no network, no downloads)
# "hf"    -> require the Hugging Face backend, no fallback
GATE_BACKEND = os.environ.get("PULMOAI_GATE_BACKEND", "auto").strip().lower()

# The Hub client retries for tens of seconds when the network is blocked, which
# would look like a hang on the first upload. Probe quickly instead, and keep
# the download timeouts modest when the probe does succeed.
HUB_PROBE_TIMEOUT = float(os.environ.get("PULMOAI_GATE_PROBE_TIMEOUT", "4"))
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _as_rgb(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode not in {"RGB", "L", "I;16", "I", "F"}:
        image = image.convert("RGB")
    return image.convert("RGB")


def _load_input(image: Any) -> Image.Image:
    """Accept a path, bytes or PIL image and normalise it to RGB."""
    if isinstance(image, Image.Image):
        return _as_rgb(image)
    if isinstance(image, (bytes, bytearray)):
        from io import BytesIO

        return _as_rgb(Image.open(BytesIO(bytes(image))))
    path = Path(str(image))
    with Image.open(path) as handle:
        return _as_rgb(handle.copy())


# --------------------------------------------------------------------------- #
# Backend 1: local, offline radiograph screen
# --------------------------------------------------------------------------- #

# Thresholds were calibrated on confirmed chest radiographs and on negatives
# (colour photograph, text document, plot screenshot, random noise, blank
# canvas, smooth gradient, CT slice).
_MIN_EDGE_PIXELS = 96
_MIN_ASPECT = 0.20
_MAX_ASPECT = 5.00
_MAX_CHROMA = 22.0  # mean max(R,G,B)-min(R,G,B) in 0-255 units
_MAX_SATURATION = 0.22
_MAX_BRIGHT_FRACTION = 0.45  # washed-out document / screenshot background
_MIN_STRUCTURE = 0.15  # large-scale structure vs total variance
_MIN_EDGE = 0.80  # mean absolute gradient
_MIN_AUTOCORR = 0.40  # lag-1 autocorrelation (random noise is ~0.25)
_MAX_CT_DARK_FRACTION = 0.55  # cross-sectional images are mostly black
_CT_MEDIAN_LIMIT = 20.0


def _radiograph_features(image: Image.Image) -> dict[str, float]:
    width, height = image.size
    scale = 384.0 / max(width, height)
    if scale < 1.0:
        image = image.resize(
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            Image.BILINEAR,
        )

    array = np.asarray(image, dtype=np.float32)
    high = array.max(axis=2)
    low = array.min(axis=2)
    gray = array @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        saturation = np.nan_to_num((high - low) / np.maximum(high, 1.0)).mean()

    p1, _, p50, _, p99 = np.percentile(gray, [1, 5, 50, 95, 99])

    histogram = np.histogram(gray, bins=64, range=(0.0, 255.0))[0].astype(np.float64)
    probabilities = histogram / max(histogram.sum(), 1.0)
    nonzero = probabilities[probabilities > 0]
    entropy = float(-(nonzero * np.log(nonzero)).sum() / np.log(64.0))

    gradient = (
        np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()
    ) / 2.0

    left = gray[:, :-1].ravel()
    right = gray[:, 1:].ravel()
    if left.std() < 1e-6 or right.std() < 1e-6:
        autocorr = 1.0
    else:
        autocorr = float(np.corrcoef(left, right)[0, 1])

    block_h = max(1, gray.shape[0] // 8)
    block_w = max(1, gray.shape[1] // 8)
    blocks = (
        gray[: block_h * 8, : block_w * 8]
        .reshape(8, block_h, 8, block_w)
        .mean(axis=(1, 3))
    )
    structure = float(blocks.var() / max(gray.var(), 1e-6))

    return {
        "width": float(width),
        "height": float(height),
        "aspect": float(width / max(height, 1)),
        "chroma": float((high - low).mean()),
        "saturation": float(saturation),
        "std": float(gray.std()),
        "dynamic_range": float(p99 - p1),
        "median": float(p50),
        "bright_fraction": float((gray > 250).mean()),
        "dark_fraction": float((gray < 5).mean()),
        "entropy": entropy,
        "edge": float(gradient),
        "autocorr": autocorr,
        "structure": structure,
    }


class LocalRadiographGate:
    """Offline screen that rejects images outside the chest-radiograph domain."""

    name = "local-radiograph-screen"
    label = "Built-in radiograph screen"
    backend = "local"

    def predict(self, image: Any) -> dict[str, Any]:
        picture = _load_input(image)
        features = _radiograph_features(picture)
        status, reason = self._decide(features)
        return {
            "status": status,
            "gate": self.name,
            "reason": reason,
            "metrics": {key: round(value, 4) for key, value in features.items()},
        }

    @staticmethod
    def _decide(features: dict[str, float]) -> tuple[str, str]:
        width, height = features["width"], features["height"]
        aspect = features["aspect"]

        if max(width, height) < _MIN_EDGE_PIXELS or not _MIN_ASPECT <= aspect <= _MAX_ASPECT:
            return "rejected", (
                f"Unsupported geometry ({int(width)}x{int(height)}, aspect "
                f"{aspect:.2f}); a chest radiograph should be a normal "
                "portrait or landscape image."
            )

        if features["std"] < 5.0 or features["dynamic_range"] < 20.0:
            return "rejected", (
                "The image is blank or has almost no contrast, so no anatomical "
                "structure can be assessed."
            )

        if features["chroma"] > _MAX_CHROMA or features["saturation"] > _MAX_SATURATION:
            return "rejected", (
                "The image carries broad colour information (chroma "
                f"{features['chroma']:.1f}), which is not typical of a "
                "radiograph. Colour photographs and scans are out of domain."
            )

        if features["bright_fraction"] > _MAX_BRIGHT_FRACTION:
            return "rejected", (
                f"{features['bright_fraction'] * 100:.0f}% of the image is pure "
                "white, which matches a document, screenshot or slide rather "
                "than a radiograph."
            )

        if (
            features["dark_fraction"] > _MAX_CT_DARK_FRACTION
            and features["median"] < _CT_MEDIAN_LIMIT
        ):
            return "rejected", (
                "Most of the frame is empty black space around a small "
                "structure, which matches cross-sectional imaging (CT) rather "
                "than a frontal chest radiograph."
            )

        if features["structure"] < _MIN_STRUCTURE:
            return "rejected", (
                "The image has no large-scale anatomical structure (structure "
                f"score {features['structure']:.2f}); it looks like noise, a "
                "texture or a flat graphic."
            )

        if features["edge"] < _MIN_EDGE:
            return "rejected", (
                "The image is almost entirely smooth with no anatomical edges, "
                "which is out of domain."
            )

        if features["autocorr"] < _MIN_AUTOCORR:
            return "rejected", (
                "Pixel-level statistics match synthetic noise rather than a "
                "radiograph."
            )

        if (
            features["entropy"] < 0.45
            or features["dynamic_range"] < 70.0
            or features["std"] < 25.0
            or features["dark_fraction"] > 0.55
        ):
            return "review", (
                "The image passed the hard domain checks but has unusual "
                "exposure or contrast for a chest radiograph, so it was "
                "accepted with a review flag."
            )

        return "accepted", (
            "Single-channel thoracic radiograph with anatomical contrast "
            "confirmed by the built-in screen."
        )

    def close(self) -> None:  # pragma: no cover - symmetry with the HF backend
        return None


# --------------------------------------------------------------------------- #
# Backend 2: official Hugging Face pipeline
# --------------------------------------------------------------------------- #


class HuggingFaceDomainGate:
    """Wrapper around the official ``ChestXrayClassifier`` inference script."""

    name = "hf-densenet121-ood"
    label = "Hugging Face DenseNet121 OOD gate"
    backend = "huggingface"

    def __init__(self, repo_id: str = REPO_ID, revision: str | None = None) -> None:
        if importlib.util.find_spec("huggingface_hub") is None:
            raise RuntimeError("huggingface_hub is not installed")

        self.repo_id = repo_id
        self.revision = revision or os.environ.get("PULMOAI_GATE_REVISION") or None
        self._classifier = None

    def _download(self, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        GATE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return hf_hub_download(
            repo_id=self.repo_id,
            filename=filename,
            revision=self.revision,
            local_dir=str(GATE_CACHE_DIR),
        )

    def _build(self):
        if self._classifier is not None:
            return self._classifier

        inference_path = self._download("inference.py")
        for extra in HF_FILES[1:]:
            self._download(extra)

        spec = importlib.util.spec_from_file_location("pulmoai_hf_inference", inference_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load the Hugging Face inference script.")

        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        self._classifier = module.ChestXrayClassifier(str(GATE_CACHE_DIR))
        return self._classifier

    def predict(self, image: Any) -> dict[str, Any]:
        classifier = self._build()
        picture = _load_input(image)
        result = classifier.predict(picture)
        if not isinstance(result, dict):
            raise RuntimeError(
                "Unexpected response from the Hugging Face pipeline; expected a "
                "dictionary containing a status."
            )
        enriched = dict(result)
        enriched.setdefault("gate", self.name)
        return enriched

    def close(self) -> None:  # pragma: no cover
        self._classifier = None


# --------------------------------------------------------------------------- #
# Public API used by app.py
# --------------------------------------------------------------------------- #


def _hub_reachable(repo_id: str = REPO_ID, timeout: float | None = None) -> bool:
    """Cheap reachability probe so a blocked network cannot stall the app."""
    import urllib.request

    request = urllib.request.Request(
        f"https://huggingface.co/api/models/{repo_id}",
        headers={"User-Agent": "pulmoai-domain-gate"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout or HUB_PROBE_TIMEOUT) as response:
            return 200 <= int(response.status) < 400
    except Exception:
        return False


def _gate_files_cached() -> bool:
    return all((GATE_CACHE_DIR / name).is_file() for name in HF_FILES)


def _hf_backend_error() -> str | None:
    """Return why the Hugging Face backend is unavailable, or ``None``."""
    if GATE_BACKEND == "local":
        return "PULMOAI_GATE_BACKEND=local, so the offline screen is pinned."
    if importlib.util.find_spec("huggingface_hub") is None:
        return (
            "huggingface_hub is not installed (pip install -r requirements.txt) "
            "so the Hugging Face backend is unavailable."
        )
    if not _gate_files_cached() and not _hub_reachable():
        return (
            "huggingface.co is unreachable from this host, so the Hugging Face "
            "gate files cannot be downloaded."
        )
    return None


def load_validator(prefer_hf: bool | None = None) -> Any:
    """Load the best available domain gate.

    ``PULMOAI_GATE_BACKEND`` controls the order: ``auto`` (default) tries the
    Hugging Face pipeline and falls back to the offline screen, ``local``
    pins the offline screen, ``hf`` requires the Hugging Face pipeline.
    """
    if prefer_hf is None:
        prefer_hf = GATE_BACKEND in {"auto", "hf"}

    if prefer_hf:
        reason = _hf_backend_error()
        if reason is None:
            try:
                gate = HuggingFaceDomainGate()
                gate._build()  # eager: surface download/import failures now
                return gate
            except Exception as error:  # noqa: BLE001 - fall back deliberately
                if GATE_BACKEND == "hf":
                    raise
                load_validator.last_error = f"{type(error).__name__}: {error}"
        else:
            load_validator.last_error = reason

    if GATE_BACKEND == "hf":
        raise RuntimeError(load_validator.last_error or "Hugging Face gate unavailable.")

    return LocalRadiographGate()


load_validator.last_error = None  # type: ignore[attr-defined]


def describe_gate(gate: Any) -> dict[str, str]:
    """Best-effort description of the active gate for the UI."""
    if gate is None:
        return {
            "name": "none",
            "label": "No domain gate loaded",
            "backend": "none",
        }
    return {
        "name": getattr(gate, "name", "unknown"),
        "label": getattr(gate, "label", getattr(gate, "name", "Unknown gate")),
        "backend": getattr(gate, "backend", "unknown"),
    }


def validate_uploaded_image(gate: Any, image_bytes: bytes, filename: str = "upload.png"):
    """Run the gate on an uploaded image.

    Returns ``(passed, result)`` where ``passed`` is ``True`` for ``accepted``
    and ``review``, ``False`` for ``rejected`` and ``None`` when the gate has
    no decision.
    """
    if gate is None:
        return None, {"status": "unavailable", "reason": "No domain gate is loaded."}

    suffix = Path(filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
        suffix = ".png"

    temporary_path = None
    try:
        # The Hugging Face pipeline expects a path; the local screen also
        # accepts a PIL image, so write once and use the path for both.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(image_bytes)
            temporary_path = handle.name
        result = gate.predict(temporary_path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)

    if not isinstance(result, dict):
        raise RuntimeError(
            "Unexpected response from the domain gate; expected a dictionary "
            "containing a status."
        )

    status = result.get("status")
    if status == "rejected":
        return False, result
    if status in {"accepted", "review"}:
        return True, result
    if status in {None, "unavailable"}:
        return None, result
    raise RuntimeError(f"Unknown domain gate status: {status!r}")


# Backwards-compatible alias: the app used to import only this name.
load_hf_validator = load_validator
