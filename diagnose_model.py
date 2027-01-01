"""Audit the Stage 2 classifier: is it actually looking at anatomy?

The app ships a 3-class EfficientNet-B0 head (Normal / Pneumonia / Tuberculosis)
that reports ~99.9% test accuracy in ``evaluation_results.txt``. This script
checks whether that number transfers to images that were never in the training
split, by probing four things:

    1. metadata      - class order, normalisation statistics in the checkpoint
    2. class bias    - how often each class is predicted on real radiographs
    3. degenerate    - what the model says about blank, noise and gradient images
    4. nuisance      - how the prediction reacts to a white margin, JPEG
                       compression, brightness/contrast, rotation, flip

Usage
-----
    # probe the bundled model on a folder of your own radiographs
    python diagnose_model.py --images path/to/folder

    # also score a labelled dataset: <dir>/Normal, <dir>/Pneumonia, <dir>/Tuberculosis
    python diagnose_model.py --images path/to/folder --dataset chest_xray_dataset/test

Exit code is 0 when the audit finishes; the printed verdict summarises the
problems found.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageOps
from torchvision.models import efficientnet_b0

MODEL_FILE = Path("models/efficientnet_b0_best.pth")
IMAGE_SIZE = 224
CLASS_NAMES = ["Normal", "Pneumonia", "Tuberculosis"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# Model loading and inference
# --------------------------------------------------------------------------- #


def load_model(model_file: Path = MODEL_FILE):
    checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}

    class_names = [str(name) for name in checkpoint.get("class_names", CLASS_NAMES)]
    mean = torch.tensor(checkpoint.get("mean", [0.485, 0.456, 0.406]), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(checkpoint.get("std", [0.229, 0.224, 0.225]), dtype=torch.float32).view(3, 1, 1)

    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(state_dict)
    model.eval()

    metadata = {
        "class_names": class_names,
        "image_size": checkpoint.get("image_size", IMAGE_SIZE),
        "mean": checkpoint.get("mean"),
        "std": checkpoint.get("std"),
        "frozen_features": checkpoint.get("frozen_features"),
        "class_to_idx": checkpoint.get("class_to_idx"),
        "num_batches_tracked": next(
            (int(value) for key, value in state_dict.items() if key.endswith("num_batches_tracked")),
            0,
        ),
    }
    return model, class_names, mean, std, metadata


def predict(model, image: Image.Image, mean, std) -> list[float]:
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    tensor = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1)
    tensor = ((tensor - mean) / std).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
    return torch.softmax(logits, dim=1)[0].tolist()


# --------------------------------------------------------------------------- #
# Image variants used by the nuisance probe
# --------------------------------------------------------------------------- #


def add_border(image: Image.Image, fraction: float, fill: int = 255) -> Image.Image:
    width, height = image.size
    new_width = int(width * (1 + 2 * fraction))
    new_height = int(height * (1 + 2 * fraction))
    canvas = Image.new("RGB", (new_width, new_height), fill)
    canvas.paste(image.convert("RGB"), (int(width * fraction), int(height * fraction)))
    return canvas


def jpeg_recompress(image: Image.Image, quality: int = 35) -> Image.Image:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def nuisance_variants(image: Image.Image) -> dict[str, Image.Image]:
    base = image.convert("RGB")
    return {
        "original": base,
        "white margin 5%": add_border(base, 0.05, 255),
        "white margin 10%": add_border(base, 0.10, 255),
        "white margin 25%": add_border(base, 0.25, 255),
        "black margin 10%": add_border(base, 0.10, 0),
        "brightness +25%": ImageEnhance.Brightness(base).enhance(1.25),
        "brightness -25%": ImageEnhance.Brightness(base).enhance(0.75),
        "contrast +40%": ImageEnhance.Contrast(base).enhance(1.4),
        "JPEG q35": jpeg_recompress(base, 35),
        "rotated 4 deg": base.rotate(4, fillcolor=(0, 0, 0)),
        "horizontal flip": ImageOps.mirror(base),
    }


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #


def probe_metadata(metadata: dict) -> None:
    print("\n=== 1. CHECKPOINT METADATA ===")
    for key, value in metadata.items():
        print(f"  {key:22} {value}")
    if metadata["class_names"] != CLASS_NAMES:
        print("  [!] class order differs from the app's expected order")
    if metadata["num_batches_tracked"]:
        print(
            "  [i] backbone BatchNorm counters are non-zero, i.e. the feature extractor "
            "carries pre-trained ImageNet statistics."
        )


def probe_class_bias(model, class_names, mean, std, images: list[Path]) -> None:
    print(f"\n=== 2. CLASS BIAS ON {len(images)} IMAGES ===")
    tally = {name: 0 for name in class_names}
    probability_sums = {name: 0.0 for name in class_names}

    for path in images:
        try:
            probabilities = predict(model, Image.open(path), mean, std)
        except Exception as error:  # noqa: BLE001 - keep auditing the rest
            print(f"  skip {path.name}: {error}")
            continue
        index = int(np.argmax(probabilities))
        tally[class_names[index]] += 1
        for name, value in zip(class_names, probabilities):
            probability_sums[name] += value

    total = max(sum(tally.values()), 1)
    print("  predicted class distribution:")
    for name in class_names:
        share = 100 * tally[name] / total
        average = probability_sums[name] / total
        print(f"    {name:14} {tally[name]:4d} images ({share:5.1f}%)  mean P = {average:.3f}")

    missing = [name for name in class_names if tally[name] == 0]
    if missing:
        print(f"  [!] never predicted on this set: {', '.join(missing)}")


def probe_degenerate_inputs(model, class_names, mean, std) -> None:
    print("\n=== 3. DEGENERATE INPUTS (should be 'uncertain', not a disease) ===")
    rng = np.random.default_rng(0)
    probes = {
        "all white": np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, np.uint8),
        "all black": np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
        "uniform grey": np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 128, np.uint8),
        "random noise": rng.integers(0, 256, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8),
    }
    for label, array in probes.items():
        probabilities = predict(model, Image.fromarray(array), mean, std)
        index = int(np.argmax(probabilities))
        pretty = " ".join(f"{name[:4]}={value:.2f}" for name, value in zip(class_names, probabilities))
        print(f"  {label:14} -> {class_names[index]:14} ({probabilities[index] * 100:.1f}%)   {pretty}")
    print("  [i] any confident label here means the head keys on global intensity, not anatomy")


def probe_nuisance(model, class_names, mean, std, images: list[Path]) -> None:
    print("\n=== 4. NUISANCE SENSITIVITY ===")
    variants = list(nuisance_variants(Image.open(images[0])).keys())
    flipped = {name: 0 for name in variants}
    tb_average = {name: 0.0 for name in variants}
    tb_index = class_names.index("Tuberculosis") if "Tuberculosis" in class_names else -1

    for path in images:
        image = Image.open(path)
        for label, variant in nuisance_variants(image).items():
            probabilities = predict(model, variant, mean, std)
            if int(np.argmax(probabilities)) != int(np.argmax(predict(model, image, mean, std))):
                flipped[label] += 1
            if tb_index >= 0:
                tb_average[label] += probabilities[tb_index]

    count = max(len(images), 1)
    print(f"  over {count} images, mean P(Tuberculosis) and prediction flips:")
    for label in variants:
        average = tb_average[label] / count
        print(f"    {label:18} mean P(TB) = {average:.3f}   flips = {flipped[label]:3d}/{count}")


def probe_dataset(model, class_names, mean, std, root: Path) -> None:
    print(f"\n=== 5. LABELLED DATASET: {root} ===")
    labels = [name for name in class_names if (root / name).is_dir()]
    if not labels:
        print("  no class sub-folders found - skipped")
        return

    confusion = np.zeros((len(class_names), len(class_names)), dtype=int)
    for label in labels:
        truth = class_names.index(label)
        for path in sorted((root / label).iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            probabilities = predict(model, Image.open(path), mean, std)
            confusion[truth, int(np.argmax(probabilities))] += 1

    print("  confusion matrix (rows = truth, columns = prediction)")
    header = "".join(f"{name[:12]:>14}" for name in class_names)
    print(f"  {'':14}{header}")
    for index, name in enumerate(class_names):
        row = "".join(f"{value:14d}" for value in confusion[index])
        print(f"  {name:14}{row}")

    total = confusion.sum()
    correct = int(np.trace(confusion))
    print(f"\n  overall accuracy: {100 * correct / max(total, 1):.2f}% on {total} images")
    for index, name in enumerate(class_names):
        support = int(confusion[index].sum())
        if support:
            recall = confusion[index, index] / support
            precision = confusion[index, index] / max(confusion[:, index].sum(), 1)
            print(f"    {name:14} recall {recall * 100:6.2f}%  precision {precision * 100:6.2f}%  n={support}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def collect_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--images", type=Path, help="folder of radiographs to probe")
    parser.add_argument("--dataset", type=Path, help="labelled folder with Normal/Pneumonia/Tuberculosis sub-folders")
    parser.add_argument("--limit", type=int, default=24, help="max images used for the probes (default 24)")
    args = parser.parse_args()

    print("=" * 72)
    print("  CHEST X-RAY CLASSIFIER AUDIT")
    print("=" * 72)

    model, class_names, mean, std, metadata = load_model(args.model)
    print(f"  checkpoint: {args.model}  ({args.model.stat().st_size / 1e6:.1f} MB)")
    probe_metadata(metadata)

    images = collect_images(args.images) if args.images else []
    images = images[: args.limit]

    if images:
        probe_class_bias(model, class_names, mean, std, images)
    else:
        print("\n=== 2. CLASS BIAS === skipped (pass --images <folder>)")

    probe_degenerate_inputs(model, class_names, mean, std)

    if images:
        probe_nuisance(model, class_names, mean, std, images)
    else:
        print("\n=== 4. NUISANCE SENSITIVITY === skipped (pass --images <folder>)")

    if args.dataset:
        probe_dataset(model, class_names, mean, std, args.dataset)

    print("\n" + "=" * 72)
    print("  VERDICT")
    print("=" * 72)
    print(
        "  Compare the numbers above with the accuracy reported in evaluation_results.txt.\n"
        "  A classifier that labels blank images as a disease, or whose output flips when a\n"
        "  white margin is added, is keying on acquisition style instead of lung pathology.\n"
        "  See MODEL_DIAGNOSIS.md for the full analysis and remediation plan."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
