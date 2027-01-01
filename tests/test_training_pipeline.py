"""Tests for the leakage-safe training pipeline and the honest evaluation.

Everything here runs on synthetic images, so it needs no dataset and finishes in
a couple of seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_model import (  # noqa: E402
    RandomMargin,
    build_duplicate_groups,
    build_transforms,
    compute_metrics,
    discover_images,
    make_splits,
)

CLASSES = ("Normal", "Pneumonia", "Tuberculosis")


def write_image(path: Path, seed: int, size=(96, 120)) -> Path:
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, (size[1], size[0]), dtype=np.uint8)
    array = np.clip(array.astype(np.int16) + 40, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    return path


# ----------------------------------------------------------------- discovery
def test_discover_images_supports_class_folders(tmp_path):
    for index, name in enumerate(CLASSES):
        write_image(tmp_path / name / f"img{index}.png", index)
    items = discover_images(tmp_path)
    assert len(items) == 3
    assert {name for _, name in items} == set(CLASSES)


def test_discover_images_supports_split_folders(tmp_path):
    for split in ("train", "test"):
        for index, name in enumerate(CLASSES):
            write_image(tmp_path / split / name / f"img{index}.png", index + (10 if split == "test" else 0))
    items = discover_images(tmp_path)
    assert len(items) == 6
    assert {path.parent.parent.name for path, _ in items} == {"train", "test"}


# ---------------------------------------------------------------- duplicates
def test_duplicate_groups_merge_exact_and_near_duplicates(tmp_path):
    original = write_image(tmp_path / "Normal" / "a.png", 1)
    exact_copy = tmp_path / "Normal" / "a_exact.png"
    exact_copy.write_bytes(original.read_bytes())

    near_copy = tmp_path / "Pneumonia" / "a_near.jpg"
    near_copy.parent.mkdir(parents=True, exist_ok=True)
    Image.open(original).resize((90, 114)).save(near_copy, quality=70)

    different = write_image(tmp_path / "Normal" / "b.png", 999)

    items = discover_images(tmp_path)
    groups, digests, phashes = build_duplicate_groups(items)

    assert groups[original] == groups[exact_copy] == groups[near_copy]
    assert groups[different] != groups[original]
    assert digests[original] == digests[exact_copy]
    assert len(phashes) == len(items)


# --------------------------------------------------------------------- splits
def test_splits_never_separate_a_duplicate_group(tmp_path):
    for index, name in enumerate(CLASSES):
        for variant in range(6):
            image = write_image(tmp_path / name / f"{name}_{variant}.png", index * 100 + variant)
            if variant == 1:  # duplicate of the first image of the class
                (tmp_path / name / f"{name}_dup.png").write_bytes(image.read_bytes())

    items = discover_images(tmp_path)
    groups, _, _ = build_duplicate_groups(items)
    splits = make_splits(items, groups, seed=7, val_fraction=0.2, test_fraction=0.2)

    seen: dict[str, set[str]] = {}
    for split, entries in splits.items():
        for path, _ in entries:
            seen.setdefault(groups[path], set()).add(split)

    assert all(len(value) == 1 for value in seen.values()), "a duplicate group crossed splits"
    assert len(splits["train"]) > 0 and len(splits["val"]) > 0
    assert sum(len(entries) for entries in splits.values()) == len(items)


def test_tiny_dataset_keeps_a_training_group():
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for index, name in enumerate(CLASSES):
            write_image(root / name / "only.png", index)
        items = discover_images(root)
        groups, _, _ = build_duplicate_groups(items)
        splits = make_splits(items, groups, seed=1, val_fraction=0.2, test_fraction=0.2)
        assert len(splits["train"]) == len(items)  # too small to hold anything out


# -------------------------------------------------------------------- metrics
def test_compute_metrics_matches_hand_calculation():
    class_names = ["Normal", "Pneumonia", "Tuberculosis"]
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    metrics = compute_metrics(y_true, y_pred, 3, class_names)

    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    normal = next(entry for entry in metrics["per_class"] if entry["class"] == "Normal")
    assert normal["recall"] == pytest.approx(0.5)
    # two images were predicted Normal (one true Normal, one Tuberculosis)
    assert normal["precision"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


# ----------------------------------------------------------------- transforms
def test_random_margin_and_train_transform_keep_three_channels():
    image = Image.fromarray(np.full((80, 64, 3), 128, dtype=np.uint8))
    padded = RandomMargin(probability=1.0, max_fraction=0.2)(image)
    assert padded.size[0] >= image.size[0] and padded.size[1] >= image.size[1]

    tensor = build_transforms(True)(image)
    assert tuple(tensor.shape) == (3, 224, 224)
    assert tensor.dtype.is_floating_point
