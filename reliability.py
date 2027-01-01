"""Stage 2 reliability guard.

The classifier's softmax output is not calibrated (see ``MODEL_DIAGNOSIS.md``):
on the shipped checkpoint a blank image scored 91% for Tuberculosis, so a high
number alone must never be presented as a finding. This module is the single
place that decides whether an answer may be shown as a result or has to be
labelled "inconclusive".

Two independent conditions have to hold for a result to be shown:

* the top probability clears ``CONFIDENCE_FLOOR``;
* the distribution is not almost flat, measured by the normalised entropy
  ceiling ``ENTROPY_CEILING``.

Both limits are overridable through the environment
(``PULMOAI_CONFIDENCE_FLOOR``, ``PULMOAI_ENTROPY_CEILING``) and are echoed in
the UI so the reader can see what was applied.

Nothing here needs Streamlit or torch, so it is unit-testable on its own.
"""

from __future__ import annotations

import os

import numpy as np

CONFIDENCE_FLOOR = float(os.environ.get("PULMOAI_CONFIDENCE_FLOOR", "0.60"))
ENTROPY_CEILING = float(os.environ.get("PULMOAI_ENTROPY_CEILING", "0.85"))


def assess_reliability(
    probabilities: dict,
    confidence_floor: float | None = None,
    entropy_ceiling: float | None = None,
) -> dict:
    """Decide whether the classifier's top class may be shown as a result."""
    floor = CONFIDENCE_FLOOR if confidence_floor is None else float(confidence_floor)
    ceiling = ENTROPY_CEILING if entropy_ceiling is None else float(entropy_ceiling)

    values = np.asarray([max(float(value), 0.0) for value in probabilities.values()], dtype=np.float64)
    total = float(values.sum())
    if values.size == 0:
        values = np.zeros(1, dtype=np.float64)
        total = 1.0
    if total <= 0.0 or not np.isfinite(total):
        values = np.full(values.size, 1.0 / values.size)
    else:
        values = values / total

    top = float(values.max())
    ordered = np.sort(values)[::-1]
    margin = float(ordered[0] - ordered[1]) if ordered.size > 1 else 1.0
    if values.size > 1:
        positive = values[values > 0]
        entropy = float(-(positive * np.log(positive)).sum() / np.log(values.size))
    else:
        entropy = 0.0

    reasons = []
    if top < floor:
        reasons.append(
            f"the top score is {top * 100:.1f}%, below the {floor * 100:.0f}% reliability floor"
        )
    if entropy > ceiling:
        reasons.append(
            f"the probability distribution is close to flat (normalised entropy "
            f"{entropy:.2f} against a {ceiling:.2f} ceiling)"
        )

    return {
        "inconclusive": bool(reasons),
        "reasons": reasons,
        "top": round(top, 4),
        "margin": round(margin, 4),
        "entropy": round(entropy, 4),
        "confidence_floor": floor,
        "entropy_ceiling": ceiling,
    }


def reliability_note(result: dict) -> str:
    """One-line explanation used by the TXT and PDF reports."""
    reliability = (result or {}).get("reliability") or {}
    if not reliability:
        return "Reliability check: not run."

    if not reliability.get("inconclusive"):
        return (
            "Reliability check: passed (top score "
            f"{reliability.get('top', 0.0) * 100:.1f}%, normalised entropy "
            f"{reliability.get('entropy', 0.0):.2f})."
        )

    joined = "; ".join(
        reliability.get("reasons") or ["the model could not commit to a class"]
    )
    return (
        "RELIABILITY CHECK FAILED - this answer is INCONCLUSIVE and is not a "
        f"finding: {joined}."
    )
