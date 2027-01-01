"""Leakage-safe training for the 3-class chest X-ray classifier.

Why this replaces the old ``train_model.py``
--------------------------------------------
The previous script trained only the head of a frozen EfficientNet-B0 for a
single epoch on ``ImageFolder`` splits that nobody checked for duplicates. Near
duplicate images (and several views of the same patient) ended up in both the
training and the test split, so the reported ~99.9% accuracy described the
leakage, not the model. On images from outside that dataset the shipped
checkpoint acted as a brightness/background detector and answered
"Tuberculosis" for requester-supplied pneumonia films (see
``MODEL_DIAGNOSIS.md``).

What this script does differently
---------------------------------
* **Duplicate-safe splits.** Every image is hashed (exact duplicates) and
  perceptually hashed (near duplicates). Duplicates and near duplicates are
  merged into groups, and a whole group is placed in exactly one split, so the
  same picture can never be seen in training and tested on later.
* **Fine-tuning.** The head is trained first on a frozen backbone, then the
  last ``--unfreeze-blocks`` blocks are unfrozen and trained with a small
  learning rate.
* **Margin augmentation.** Random grey/white margins are pasted around training
  images, because the old model had learned to read "bright border" as
  Tuberculosis. Padding style is now noise, not a label cue.
* **Honest bookkeeping.** Per-epoch metrics go to ``models/training_history.json``
  and are embedded in the checkpoint; the split manifest goes to
  ``models/split_manifest.json`` so a later evaluation can prove which images
  were held out.

Typical use
-----------
    python train_model.py --data chest_xray_dataset
    python train_model.py --data chest_xray_dataset --unfreeze-blocks 3 --epochs-finetune 12
    python train_model.py --data chest_xray_dataset --external-test path/to/other/hospital

The dataset folder may be organised either as ``<root>/<split>/<class>/*.png``
as before, or as ``<root>/<class>/*.png``. Existing split folders are only
respected with ``--use-existing-splits``; by default everything is re-split from
scratch, which is what removes the leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

CLASS_NAMES = ("Normal", "Pneumonia", "Tuberculosis")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224
DEFAULT_MODEL = Path("models/efficientnet_b0_best.pth")
DEFAULT_HISTORY = Path("models/training_history.json")
DEFAULT_MANIFEST = Path("models/split_manifest.json")


# --------------------------------------------------------------------------- #
# Dataset discovery
# --------------------------------------------------------------------------- #


def discover_images(root: Path) -> list[tuple[Path, str]]:
    """Return ``(path, class_name)`` for every labelled image under *root*.

    Accepts ``root/<split>/<class>/...`` and ``root/<class>/...``.
    """
    found: list[tuple[Path, str]] = []
    known = {name.lower(): name for name in CLASS_NAMES}

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        name = known.get(class_dir.name.lower())
        if name:
            candidates = class_dir.rglob("*")
        else:
            # maybe a split folder such as train/ or val/
            candidates = [
                item
                for sub in class_dir.iterdir()
                if sub.is_dir() and sub.name.lower() in known
                for item in sub.rglob("*")
            ]
            if candidates:
                for item in candidates:
                    if item.suffix.lower() in IMAGE_SUFFIXES and item.is_file():
                        found.append((item, known[item.parent.name.lower()]))
            continue

        for item in candidates:
            if item.suffix.lower() in IMAGE_SUFFIXES and item.is_file():
                found.append((item, name))

    deduped: dict[Path, str] = {}
    for path, name in found:
        deduped.setdefault(path.resolve(), name)
    return sorted(deduped.items())


def split_of(path: Path) -> str:
    for part in path.parts:
        lowered = part.lower()
        if lowered in {"train", "training", "val", "valid", "validation", "test", "testing"}:
            return "val" if lowered.startswith("val") else ("test" if lowered.startswith("test") else "train")
    return "unknown"


# --------------------------------------------------------------------------- #
# Duplicate detection
# --------------------------------------------------------------------------- #


def file_digest(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def perceptual_hash(path: Path) -> int:
    """64-bit difference hash: robust to re-encoding and small resizes."""
    with Image.open(path) as handle:
        gray = handle.convert("L").resize((9, 8), Image.BILINEAR)
        pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:  # path compression
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def build_duplicate_groups(
    items: list[tuple[Path, str]], hamming_limit: int = 6
) -> tuple[dict[Path, str], dict[Path, str], dict[Path, int]]:
    """Cluster exact and near duplicates.

    Returns ``(group_of_path, sha256_of_path, perceptual_hash_of_path)``. A
    cluster must never cross splits.
    """
    union = UnionFind()
    digests: dict[str, str] = {}
    hashes: dict[str, int] = {}

    for path, _ in items:
        key = str(path)
        union.find(key)
        try:
            hash_value = perceptual_hash(path)
        except Exception:
            hash_value = None
        hashes[key] = hash_value
        digests[key] = file_digest(path)

    # merge groups by exact content
    by_digest: dict[str, list[str]] = defaultdict(list)
    for key, digest in digests.items():
        by_digest[digest].append(key)
    for keys in by_digest.values():
        for other in keys[1:]:
            union.union(keys[0], other)

    # merge groups by perceptual similarity (bucketed so this stays fast)
    buckets: dict[int, list[str]] = defaultdict(list)
    for key, value in hashes.items():
        if value is None:
            continue
        buckets[value >> 48].append(key)  # coarse bucket on the top 16 bits
    bucket_keys = list(buckets)
    for bucket in bucket_keys:
        members = buckets[bucket]
        for index, left in enumerate(members):
            for right in members[index + 1 :]:
                if bin(hashes[left] ^ hashes[right]).count("1") <= hamming_limit:
                    union.union(left, right)
    # neighbouring buckets catch hashes that straddle a bucket boundary
    for bucket in bucket_keys:
        for neighbour in (bucket - 1, bucket + 1):
            for left in buckets[bucket]:
                for right in buckets.get(neighbour, []):
                    if bin(hashes[left] ^ hashes[right]).count("1") <= hamming_limit:
                        union.union(left, right)

    groups = {path: union.find(str(path)) for path, _ in items}
    digests_by_path = {Path(key): value for key, value in digests.items()}
    hashes_by_path = {Path(key): value for key, value in hashes.items()}
    return groups, digests_by_path, hashes_by_path


def make_splits(
    items: list[tuple[Path, str]],
    groups: dict[Path, str],
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, list[tuple[Path, str]]]:
    """Split by duplicate-group, stratified per class."""
    rng = random.Random(seed)
    splits: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}

    per_class: dict[str, dict[str, list[tuple[Path, str]]]] = defaultdict(lambda: defaultdict(list))
    for path, name in items:
        per_class[name][groups[path]].append((path, name))

    for name, group_map in sorted(per_class.items()):
        group_ids = sorted(group_map)
        rng.shuffle(group_ids)
        total_groups = len(group_ids)

        n_test = max(1, round(total_groups * test_fraction)) if total_groups >= 3 else 0
        n_val = max(1, round(total_groups * val_fraction)) if total_groups >= 3 else 0
        if n_val + n_test >= total_groups:  # tiny class: keep at least one group in train
            n_test = min(n_test, max(total_groups - 1, 0))
            n_val = min(n_val, max(total_groups - 1 - n_test, 0))

        test_ids = set(group_ids[:n_test])
        val_ids = set(group_ids[n_test : n_test + n_val])

        for group_id in group_ids:
            split = "test" if group_id in test_ids else ("val" if group_id in val_ids else "train")
            splits[split].extend(group_map[group_id])

    for split in splits:
        splits[split].sort()
    return splits


def leakage_report(items: list[tuple[Path, str]], groups: dict[Path, str]) -> dict[str, int]:
    """Count duplicate groups that span more than one split folder."""
    spans: dict[str, set[str]] = defaultdict(set)
    for path, _ in items:
        spans[groups[path]].add(split_of(path))
    cross = sum(1 for value in spans.values() if len(value - {"unknown"}) > 1)
    return {"groups": len(spans), "cross_split_groups": cross}


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #


class RandomMargin:
    """Paste the image onto a random grey/white canvas before resizing.

    Directly attacks the shortcut found in the audit, where a bright border made
    the model answer "Tuberculosis".
    """

    def __init__(self, probability: float = 0.5, max_fraction: float = 0.18) -> None:
        self.probability = probability
        self.max_fraction = max_fraction

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() > self.probability:
            return image
        width, height = image.size
        margin = int(min(width, height) * random.uniform(0.02, self.max_fraction))
        if margin <= 0:
            return image
        shade = random.choice([0, 0, 255, random.randint(0, 255)])
        canvas = Image.new("RGB", (width + 2 * margin, height + 2 * margin), (shade,) * 3)
        canvas.paste(image.convert("RGB"), (margin, margin))
        return canvas


def build_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Lambda(lambda image: image.convert("RGB")),
                RandomMargin(probability=0.5, max_fraction=0.18),
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.11)),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Lambda(lambda image: image.convert("RGB")),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class ChestXrayDataset(Dataset):
    def __init__(self, items: list[tuple[Path, str]], class_to_idx: dict[str, int], transform) -> None:
        self.items = items
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, name = self.items[index]
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        return self.transform(image), self.class_to_idx[name]


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def compute_metrics(y_true: list[int], y_pred: list[int], n_classes: int, class_names) -> dict:
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for truth, prediction in zip(y_true_array, y_pred_array):
        confusion[truth, prediction] += 1

    per_class = []
    for index, name in enumerate(class_names):
        support = int(confusion[index].sum())
        true_positive = int(confusion[index, index])
        predicted = int(confusion[:, index].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "class": name,
                "support": support,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )

    total = int(confusion.sum())
    accuracy = float(np.trace(confusion) / total) if total else 0.0
    macro_f1 = float(np.mean([entry["f1"] for entry in per_class])) if per_class else 0.0
    weights = [entry["support"] for entry in per_class]
    weighted_f1 = (
        float(np.average([entry["f1"] for entry in per_class], weights=weights)) if sum(weights) else 0.0
    )
    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "n": total,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, class_names, criterion=None) -> dict:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    total_loss = 0.0
    seen = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        if criterion is not None:
            total_loss += float(criterion(logits, labels).detach()) * labels.size(0)
        seen += labels.size(0)
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(labels.cpu().tolist())

    metrics = compute_metrics(y_true, y_pred, len(class_names), class_names)
    metrics["loss"] = round(total_loss / seen, 4) if seen and criterion is not None else None
    return metrics


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(n_classes: int, weights: str, dropout: float, device: torch.device) -> nn.Module:
    if weights == "imagenet":
        try:
            model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
            print("  backbone: ImageNet weights loaded")
        except Exception as error:  # offline sandbox / no cache
            print(f"  [!] ImageNet weights unavailable ({error}); falling back to random init")
            model = efficientnet_b0(weights=None)
    else:
        model = efficientnet_b0(weights=None)
        print("  backbone: randomly initialised (--weights none)")

    model.classifier[0] = nn.Dropout(dropout)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model.to(device)


def freeze_backbone(model: nn.Module) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = False


def unfreeze_last_blocks(model: nn.Module, n_blocks: int) -> None:
    blocks = list(model.features.children())
    for block in blocks[-n_blocks:] if n_blocks > 0 else []:
        for parameter in block.parameters():
            parameter.requires_grad = True


def run_epoch(model, loader, device, criterion, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    if training:
        # keep frozen BatchNorm statistics stable while the head warms up
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(
                parameter.requires_grad for parameter in module.parameters()
            ):
                module.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    total_loss = 0.0
    seen = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.set_grad_enabled(training):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * labels.size(0)
            seen += labels.size(0)
            y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
            y_true.extend(labels.cpu().tolist())

    return {
        "loss": round(total_loss / max(seen, 1), 4),
        "accuracy": round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 4),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def summarise_epoch(stage: str, epoch: int, train_metrics: dict, val_metrics: dict, class_names) -> dict:
    return {
        "stage": stage,
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "train_accuracy": train_metrics["accuracy"],
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_per_class_recall": {entry["class"]: entry["recall"] for entry in val_metrics["per_class"]},
        "val_confusion_matrix": val_metrics["confusion_matrix"],
    }


def backup_existing(path: Path) -> Path | None:
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_suffix(f".backup-{stamp}{path.suffix}")
    shutil.copy2(path, backup)
    return backup


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Leakage-safe fine-tuning for the chest X-ray classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", type=Path, default=Path("chest_xray_dataset"), help="dataset root")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL, help="checkpoint to write")
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY, help="per-epoch metrics JSON")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="split manifest JSON")
    parser.add_argument("--external-test", type=Path, help="extra labelled folder never used for training")
    parser.add_argument("--use-existing-splits", action="store_true", help="respect train/val/test folders")
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--unfreeze-blocks", type=int, default=2, help="how many feature blocks to fine-tune")
    parser.add_argument("--epochs-head", type=int, default=3, help="epochs with a frozen backbone")
    parser.add_argument("--epochs-finetune", type=int, default=8, help="epochs after unfreezing")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--class-weights", choices=["auto", "none"], default="auto")
    parser.add_argument("--sampler", choices=["none", "balanced"], default="none")
    parser.add_argument("--patience", type=int, default=3, help="early stopping on val macro-F1")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="cap images per class (smoke tests)")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("  CHEST X-RAY CLASSIFIER - LEAKAGE-SAFE TRAINING")
    print("=" * 72)
    print(f"  device     {device}")
    print(f"  dataset    {args.data}")
    print(f"  checkpoint {args.out}")

    if not args.data.is_dir():
        print(f"  [x] dataset folder not found: {args.data}")
        return 2

    items = discover_images(args.data)
    if not items:
        print("  [x] no labelled images found (expected <class>/... or <split>/<class>/...)")
        return 2

    if args.limit:
        limited: list[tuple[Path, str]] = []
        counts: Counter = Counter()
        for path, name in items:
            if counts[name] < args.limit:
                limited.append((path, name))
                counts[name] += 1
        items = limited

    print(f"\n  images found: {len(items)}  {dict(sorted(Counter(name for _, name in items).items()))}")

    print("\n  hashing for duplicates ...")
    groups, digests, phashes = build_duplicate_groups(items)
    leakage = leakage_report(items, groups)
    print(
        f"  duplicate groups: {leakage['groups']}  "
        f"(groups spanning existing split folders: {leakage['cross_split_groups']})"
    )

    if args.use_existing_splits:
        splits = {"train": [], "val": [], "test": []}
        for path, name in items:
            split = split_of(path)
            splits["train" if split == "unknown" else split].append((path, name))
        print("  using the existing train/val/test folders as given")
    else:
        splits = make_splits(items, groups, args.seed, args.val_fraction, args.test_fraction)
        print("  re-split from scratch by duplicate group (leakage removed by construction)")

    for split, entries in splits.items():
        counts = Counter(name for _, name in entries)
        print(f"    {split:5} {len(entries):5d} images  {dict(sorted(counts.items()))}")

    if not splits["train"]:
        print("  [x] the training split is empty")
        return 2
    if not splits["val"]:
        print("  [x] the validation split is empty - use more images or lower --val-fraction")
        return 2

    class_names = [name for name in CLASS_NAMES if any(name == entry[1] for entry in items)]
    class_to_idx = {name: index for index, name in enumerate(class_names)}
    print(f"\n  classes: {class_names}")

    train_dataset = ChestXrayDataset(splits["train"], class_to_idx, build_transforms(True))
    val_dataset = ChestXrayDataset(splits["val"], class_to_idx, build_transforms(False))

    if args.sampler == "balanced":
        targets = Counter(entry[1] for entry in splits["train"])
        weights = [1.0 / targets[entry[1]] for entry in splits["train"]]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers
        )
        print("  sampler: balanced (weighted random)")
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
        )

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    if args.class_weights == "auto":
        counts = Counter(entry[1] for entry in splits["train"])
        totals = np.array([counts.get(name, 0) for name in class_names], dtype=np.float64)
        weights = np.where(totals > 0, totals.sum() / (len(class_names) * np.maximum(totals, 1)), 1.0)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
        print("  class weights:", {name: round(float(w), 3) for name, w in zip(class_names, weights)})
    else:
        criterion = nn.CrossEntropyLoss()
        print("  class weights: none")

    model = build_model(len(class_names), args.weights, args.dropout, device)

    history: list[dict] = []
    best_macro_f1 = -1.0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_epoch = 0
    epochs_without_improvement = 0

    stages = [("head", args.epochs_head, args.lr_head, 0), ("finetune", args.epochs_finetune, args.lr_finetune, args.unfreeze_blocks)]

    for stage_name, epochs, learning_rate, unfreeze in stages:
        if epochs <= 0:
            continue

        freeze_backbone(model)
        unfreeze_last_blocks(model, unfreeze)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.3, patience=1
        )

        epochs_without_improvement = 0
        print(f"\n  --- stage '{stage_name}': {epochs} epochs, lr {learning_rate}, "
              f"unfrozen blocks {unfreeze}, trainable tensors {len(trainable)}")

        for epoch in range(1, epochs + 1):
            train_metrics = run_epoch(model, train_loader, device, criterion, optimizer)
            val_metrics = evaluate(model, val_loader, device, class_names, criterion)
            entry = summarise_epoch(stage_name, epoch, train_metrics, val_metrics, class_names)
            history.append(entry)

            print(
                f"    epoch {epoch:2d}  train loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy'] * 100:5.2f}%  "
                f"val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy'] * 100:5.2f}%  "
                f"macro-F1 {val_metrics['macro_f1']:.4f}"
            )

            scheduler.step(val_metrics["macro_f1"])

            if val_metrics["macro_f1"] > best_macro_f1 + 1e-6:
                best_macro_f1 = val_metrics["macro_f1"]
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_epoch = len(history)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"    early stop: no macro-F1 improvement for {args.patience} epochs")
                    break
        if epochs_without_improvement >= args.patience:
            print(f"    stage '{stage_name}' ended early")

    if best_macro_f1 < 0:
        print("  [x] training produced no validation metric")
        return 1

    model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, device, class_names, criterion)

    external_metrics = None
    if args.external_test:
        external_items = discover_images(args.external_test)
        if external_items:
            external_dataset = ChestXrayDataset(
                [entry for entry in external_items if entry[1] in class_to_idx],
                class_to_idx,
                build_transforms(False),
            )
            if len(external_dataset):
                external_loader = DataLoader(external_dataset, batch_size=args.batch_size, shuffle=False)
                external_metrics = evaluate(model, external_loader, device, class_names, criterion)
                print(
                    f"\n  external test: accuracy {external_metrics['accuracy'] * 100:.2f}%  "
                    f"macro-F1 {external_metrics['macro_f1']:.4f}  n={external_metrics['n']}"
                )

    payload = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "image_size": IMAGE_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "frozen_features": args.unfreeze_blocks == 0,
        "training": {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "dataset": str(args.data),
            "weights": args.weights,
            "unfreeze_blocks": args.unfreeze_blocks,
            "epochs_head": args.epochs_head,
            "epochs_finetune": args.epochs_finetune,
            "best_epoch": best_epoch,
            "best_val_macro_f1": round(best_macro_f1, 4),
            "val_metrics": val_metrics,
            "external_metrics": external_metrics,
            "split_sizes": {split: len(entries) for split, entries in splits.items()},
            "duplicate_groups": leakage["groups"],
            "class_weights": args.class_weights,
            "sampler": args.sampler,
        },
        "history": history,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    backup = backup_existing(args.out)
    if backup:
        print(f"\n  previous checkpoint backed up to {backup}")
    torch.save(payload, args.out)

    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.history.write_text(
        json.dumps(
            {
                "trained_at": payload["training"]["trained_at"],
                "class_names": class_names,
                "history": history,
                "val_metrics": val_metrics,
                "external_metrics": external_metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = {
        "dataset": str(args.data),
        "seed": args.seed,
        "created_at": payload["training"]["trained_at"],
        "splits": {
            split: [
                {
                    "path": str(path),
                    "class": name,
                    "group": groups[path],
                    "sha256": digests.get(path, ""),
                    "phash": phashes.get(path),
                }
                for path, name in entries
            ]
            for split, entries in splits.items()
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"\n  saved checkpoint : {args.out}")
    print(f"  saved history    : {args.history}")
    print(f"  saved manifest   : {args.manifest}")
    print(f"  best val macro-F1: {best_macro_f1:.4f} (epoch {best_epoch})")
    print("\n  Next: python evaluate_model.py --data <held-out folder>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
