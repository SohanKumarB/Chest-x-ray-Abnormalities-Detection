"""Honest evaluation for the 3-class chest X-ray classifier.

The previous version of this script drew its accuracy/loss curves from
hard-coded lists (``epochs = [1..5]``, ``train_accuracy = [96.25, ...]``) that no
training run in this repository produced, and ``evaluation_results.txt`` was
hand-copied from that same fiction. This version computes everything from the
checkpoint and the images you point it at, and writes its own artefacts:

    python evaluate_model.py --data chest_xray_dataset/test
    python evaluate_model.py --data path/to/external_set --tag external

Outputs (in ``--out-dir``, default ``evaluation``):
    evaluation_results.txt     human-readable summary
    evaluation_results.json    machine-readable metrics
    training_curves.png        per-epoch curves from models/training_history.json
    confusion_matrix.png       confusion matrix on the evaluated set
    per_class_metrics.png      precision / recall / F1 per class
    robustness.png             blank / noise / white-margin probes

It also refuses to be quietly misleading:

* if ``models/training_history.json`` is missing it says so instead of inventing
  curves;
* if ``models/split_manifest.json`` exists it checks the evaluated images
  against the training split (including duplicate groups) and reports any
  overlap;
* it runs the same degenerate-input and white-margin probes used by
  ``diagnose_model.py``, because a good accuracy number is meaningless if blank
  images still get a disease label.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.models import efficientnet_b0
import torch.nn as nn

from diagnose_model import add_border, jpeg_recompress, predict
from train_model import (
    CLASS_NAMES,
    IMAGE_SIZE,
    build_transforms,
    compute_metrics,
    discover_images,
    file_digest,
    perceptual_hash,
)

DEFAULT_MODEL = Path("models/efficientnet_b0_best.pth")
DEFAULT_HISTORY = Path("models/training_history.json")
DEFAULT_MANIFEST = Path("models/split_manifest.json")
DEFAULT_OUT = Path("evaluation")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_checkpoint(model_file: Path):
    checkpoint = torch.load(model_file, map_location="cpu", weights_only=True)
    state_dict = {key.removeprefix("module."): value for key, value in checkpoint["model_state_dict"].items()}
    class_names = [str(name) for name in checkpoint.get("class_names", CLASS_NAMES)]

    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    model.load_state_dict(state_dict)
    model.eval()

    mean = torch.tensor(checkpoint.get("mean", [0.485, 0.456, 0.406]), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(checkpoint.get("std", [0.229, 0.224, 0.225]), dtype=torch.float32).view(3, 1, 1)
    return model, class_names, mean, std, checkpoint


def resolve_evaluation_root(data: Path) -> Path:
    """Accept either a class-folder root or a dataset root that holds test/."""
    if any((data / name).is_dir() for name in CLASS_NAMES):
        return data
    for candidate in ("test", "val", "validation"):
        if (data / candidate).is_dir():
            return data / candidate
    return data


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


@torch.no_grad()
def evaluate_folder(model, class_names, mean, std, root: Path) -> dict:
    items = [entry for entry in discover_images(root) if entry[1] in class_names]
    if not items:
        raise SystemExit(f"No labelled images found under {root}")

    class_to_idx = {name: index for index, name in enumerate(class_names)}
    transform = build_transforms(False)
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities_for_entropy: list[float] = []

    for path, name in items:
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        y_true.append(class_to_idx[name])
        y_pred.append(int(probabilities.argmax().item()))
        probabilities_for_entropy.append(float(probabilities.max().item()))

    metrics = compute_metrics(y_true, y_pred, len(class_names), class_names)
    metrics["mean_top_probability"] = round(float(np.mean(probabilities_for_entropy)), 4)
    metrics["files"] = [str(path) for path, _ in items]
    return metrics


def leakage_check(manifest_file: Path, evaluated_paths: list[Path], hamming_limit: int = 6) -> dict:
    """Are any evaluated images (or near duplicates) part of the training split?"""
    if not manifest_file.is_file():
        return {"checked": False, "reason": f"{manifest_file} not found"}

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    train_entries = manifest["splits"]["train"]
    train_digests = {entry["sha256"] for entry in train_entries if entry.get("sha256")}
    train_phashes = [entry["phash"] for entry in train_entries if entry.get("phash") is not None]

    exact = 0
    near = 0
    for path in evaluated_paths:
        try:
            digest = file_digest(path)
            hashed = perceptual_hash(path)
        except Exception:
            continue
        if digest in train_digests:
            exact += 1
            continue
        if any(bin(hashed ^ other).count("1") <= hamming_limit for other in train_phashes):
            near += 1

    return {
        "checked": True,
        "evaluated": len(evaluated_paths),
        "trained_on_same_paths": exact + near,
        "exact_duplicates_of_training": exact,
        "near_duplicates_of_training": near,
        "training_images": len(train_entries),
    }


def robustness_probes(model, class_names, mean, std, sample_paths: list[Path], limit: int = 12) -> dict:
    rng = np.random.default_rng(0)
    degenerate = {}
    for label, array in {
        "all white": np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, np.uint8),
        "all black": np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
        "uniform grey": np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 128, np.uint8),
        "random noise": rng.integers(0, 256, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8),
    }.items():
        probabilities = predict(model, Image.fromarray(array), mean, std)
        index = int(np.argmax(probabilities))
        degenerate[label] = {
            "predicted": class_names[index],
            "probability": round(probabilities[index], 4),
        }

    margins = {"none": 0.0, "5%": 0.05, "10%": 0.10, "25%": 0.25}
    flip_counts = {label: 0 for label in margins}
    used = 0
    for path in sample_paths[:limit]:
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            continue
        used += 1
        baseline = int(np.argmax(predict(model, image, mean, std)))
        for label, fraction in margins.items():
            variant = image if fraction == 0 else add_border(image, fraction, 255)
            if int(np.argmax(predict(model, variant, mean, std))) != baseline:
                flip_counts[label] += 1

    compressed_flips = 0
    for path in sample_paths[:limit]:
        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            continue
        baseline = int(np.argmax(predict(model, image, mean, std)))
        if int(np.argmax(predict(model, jpeg_recompress(image, 35), mean, std))) != baseline:
            compressed_flips += 1

    return {
        "degenerate_inputs": degenerate,
        "white_margin_flips": flip_counts,
        "jpeg_flips": compressed_flips,
        "images_probed": used,
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #


def plot_training_curves(history: list[dict], destination: Path) -> bool:
    if not history:
        return False

    epochs = list(range(1, len(history) + 1))
    train_accuracy = [entry["train_accuracy"] * 100 for entry in history]
    val_accuracy = [entry["val_accuracy"] * 100 for entry in history]
    train_loss = [entry["train_loss"] for entry in history]
    val_loss = [entry["val_loss"] for entry in history]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_accuracy, marker="o", label="train")
    axes[0].plot(epochs, val_accuracy, marker="s", label="validation")
    axes[0].set_title("Accuracy per epoch (measured, not typed in)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("accuracy (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_loss, marker="o", label="train")
    axes[1].plot(epochs, val_loss, marker="s", label="validation")
    axes[1].set_title("Loss per epoch")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("cross-entropy")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    stages = [entry["stage"] for entry in history]
    if "finetune" in stages:
        boundary = stages.index("finetune") + 0.5
        for axis in axes:
            axis.axvline(boundary, color="grey", linestyle="--", alpha=0.6)
        axes[0].text(boundary, axes[0].get_ylim()[0], " fine-tune starts", fontsize=8, color="grey")

    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    return True


def plot_confusion_matrix(metrics: dict, class_names: list[str], destination: Path) -> None:
    confusion = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(5.6, 4.8))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(f"Confusion matrix (n={metrics['n']}, acc={metrics['accuracy'] * 100:.2f}%)")
    threshold = confusion.max() / 2 if confusion.size else 0
    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            axis.text(
                column,
                row,
                str(int(confusion[row, column])),
                ha="center",
                va="center",
                color="white" if confusion[row, column] > threshold else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def plot_per_class(metrics: dict, destination: Path) -> None:
    names = [entry["class"] for entry in metrics["per_class"]]
    precision = [entry["precision"] for entry in metrics["per_class"]]
    recall = [entry["recall"] for entry in metrics["per_class"]]
    f1 = [entry["f1"] for entry in metrics["per_class"]]

    positions = np.arange(len(names))
    width = 0.26
    figure, axis = plt.subplots(figsize=(8, 4.6))
    axis.bar(positions - width, precision, width, label="precision")
    axis.bar(positions, recall, width, label="recall")
    axis.bar(positions + width, f1, width, label="F1")
    axis.set_xticks(positions, names)
    axis.set_ylim(0, 1.05)
    axis.set_title("Per-class metrics")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def plot_robustness(probes: dict, destination: Path) -> None:
    labels = list(probes["white_margin_flips"])
    values = [probes["white_margin_flips"][label] for label in labels]
    used = max(probes["images_probed"], 1)

    figure, axis = plt.subplots(figsize=(7.5, 4.4))
    axis.bar(labels, values, color="#FB7185")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylim(0, used)
    axis.set_ylabel(f"images whose label changed (of {used})")
    axis.set_xlabel("white margin added before prediction")
    axis.set_title("Nuisance robustness: label flips under a white margin")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def format_report(metrics, class_names, probes, leakage, history_info, model_file, tag) -> str:
    lines = [
        "CHEST X-RAY DETECTION - EFFICIENTNET-B0 EVALUATION",
        "=" * 58,
        f"generated : {datetime.now().isoformat(timespec='seconds')}",
        f"checkpoint: {model_file}",
        f"dataset   : {tag}",
        f"images    : {metrics['n']}",
        "",
        "OVERALL",
        f"  accuracy    : {metrics['accuracy'] * 100:.2f}%",
        f"  macro F1    : {metrics['macro_f1'] * 100:.2f}%",
        f"  weighted F1 : {metrics['weighted_f1'] * 100:.2f}%",
        f"  mean top probability: {metrics['mean_top_probability']:.3f}",
        "",
        "PER CLASS",
    ]
    for entry in metrics["per_class"]:
        lines.append(
            f"  {entry['class']:14} precision {entry['precision'] * 100:6.2f}%  "
            f"recall {entry['recall'] * 100:6.2f}%  F1 {entry['f1'] * 100:6.2f}%  n={entry['support']}"
        )

    lines += ["", "CONFUSION MATRIX (rows = truth, columns = prediction)", "       " + "".join(f"{name[:12]:>14}" for name in class_names)]
    for name, row in zip(class_names, metrics["confusion_matrix"]):
        lines.append(f"  {name:12}" + "".join(f"{value:14d}" for value in row))

    lines += ["", "ROBUSTNESS PROBES"]
    for label, entry in probes["degenerate_inputs"].items():
        lines.append(f"  {label:14} -> {entry['predicted']:14} ({entry['probability'] * 100:.1f}%)")
    lines.append(
        "  white margin flips: "
        + ", ".join(f"{label}={count}/{probes['images_probed']}" for label, count in probes["white_margin_flips"].items())
    )
    lines.append(f"  JPEG q35 flips: {probes['jpeg_flips']}/{probes['images_probed']}")

    lines += ["", "TRAINING HISTORY"]
    if history_info["available"]:
        lines.append(
            f"  source: {history_info['path']} ({history_info['epochs']} epochs, "
            f"trained {history_info['trained_at']})"
        )
        if history_info.get("best_val_macro_f1") is not None:
            lines.append(f"  best validation macro-F1: {history_info['best_val_macro_f1']}")
    else:
        lines.append(f"  not available: {history_info['reason']}")
        lines.append("  (no curves are drawn from hard-coded numbers any more)")

    lines += ["", "LEAKAGE CHECK"]
    if leakage["checked"]:
        lines.append(f"  evaluated images: {leakage['evaluated']}")
        lines.append(f"  images also present in the training split: {leakage['trained_on_same_paths']}")
        if leakage["trained_on_same_paths"]:
            lines.append("  [!] this set is NOT independent - treat the metrics as optimistic")
    else:
        lines.append(f"  skipped: {leakage['reason']}")
        lines.append("  run train_model.py to write models/split_manifest.json")
    return "\n".join(lines) + "\n"


def read_history(history_file: Path, checkpoint: dict) -> dict:
    if history_file.is_file():
        payload = json.loads(history_file.read_text(encoding="utf-8"))
        entries = payload.get("history", [])
        return {
            "available": bool(entries),
            "path": str(history_file),
            "epochs": len(entries),
            "trained_at": payload.get("trained_at", "unknown"),
            "best_val_macro_f1": (payload.get("val_metrics") or {}).get("macro_f1"),
            "entries": entries,
        }

    embedded = checkpoint.get("history") if isinstance(checkpoint, dict) else None
    if embedded:
        return {
            "available": True,
            "path": "embedded in checkpoint",
            "epochs": len(embedded),
            "trained_at": (checkpoint.get("training") or {}).get("trained_at", "unknown"),
            "best_val_macro_f1": (checkpoint.get("training") or {}).get("best_val_macro_f1"),
            "entries": embedded,
        }

    return {
        "available": False,
        "path": str(history_file),
        "reason": f"{history_file} not found and the checkpoint carries no history",
        "entries": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder with class sub-folders, or a dataset root with test/")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--tag", default="held-out test set", help="label used in the report")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    if not args.model.is_file():
        print(f"checkpoint not found: {args.model}")
        return 2
    if not args.data.exists():
        print(f"dataset not found: {args.data}")
        return 2

    root = resolve_evaluation_root(args.data)
    print("=" * 58)
    print("  CHEST X-RAY DETECTION - EVALUATION")
    print("=" * 58)
    print(f"  checkpoint: {args.model}")
    print(f"  dataset   : {root}")

    model, class_names, mean, std, checkpoint = load_checkpoint(args.model)
    metrics = evaluate_folder(model, class_names, mean, std, root)

    print(f"\n  images     : {metrics['n']}")
    print(f"  accuracy   : {metrics['accuracy'] * 100:.2f}%")
    print(f"  macro F1   : {metrics['macro_f1'] * 100:.2f}%")
    for entry in metrics["per_class"]:
        print(
            f"    {entry['class']:14} P {entry['precision'] * 100:6.2f}%  "
            f"R {entry['recall'] * 100:6.2f}%  F1 {entry['f1'] * 100:6.2f}%  n={entry['support']}"
        )

    probes = robustness_probes(model, class_names, mean, std, [Path(path) for path in metrics["files"]])
    print("\n  robustness:")
    for label, entry in probes["degenerate_inputs"].items():
        print(f"    {label:14} -> {entry['predicted']:14} ({entry['probability'] * 100:.1f}%)")
    print(f"    white margin flips: {probes['white_margin_flips']}")

    leakage = leakage_check(args.manifest, [Path(path) for path in metrics["files"]])
    history_info = read_history(args.history, checkpoint)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    report = format_report(metrics, class_names, probes, leakage, history_info, args.model, str(root))
    (args.out_dir / "evaluation_results.txt").write_text(report, encoding="utf-8")
    print(f"\n  wrote {args.out_dir / 'evaluation_results.txt'}")

    serialisable = {key: value for key, value in metrics.items() if key != "files"}
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(args.model),
        "dataset": str(root),
        "metrics": serialisable,
        "robustness": probes,
        "leakage": leakage,
        "training_history": {
            "available": history_info["available"],
            "path": history_info["path"],
            "epochs": history_info.get("epochs"),
        },
        "files": metrics["files"],
    }
    (args.out_dir / "evaluation_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"  wrote {args.out_dir / 'evaluation_results.json'}")

    if not args.no_plots:
        if history_info["available"]:
            if plot_training_curves(history_info["entries"], args.out_dir / "training_curves.png"):
                print(f"  wrote {args.out_dir / 'training_curves.png'}")
        else:
            print("  [i] no training history - training_curves.png not drawn")
        plot_confusion_matrix(metrics, class_names, args.out_dir / "confusion_matrix.png")
        plot_per_class(metrics, args.out_dir / "per_class_metrics.png")
        plot_robustness(probes, args.out_dir / "robustness.png")
        print("  wrote confusion_matrix.png, per_class_metrics.png, robustness.png")

    if leakage.get("trained_on_same_paths"):
        print("\n  [!] leakage: some evaluated images were used in training")

    return 0


if __name__ == "__main__":
    sys.exit(main())
