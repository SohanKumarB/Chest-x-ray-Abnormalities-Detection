"""Merge the two public Kaggle datasets into chest_xray_dataset/{train,val,test}/<Class>.

Expected inputs (after you extract the downloads anywhere, e.g. into raw_data/):

  Chest X-Ray Images (Pneumonia)            TB Chest Radiography Database
  -------------------------------            ------------------------------
  chest_xray/train/NORMAL/*.jpeg            TB_Chest_Radiography_Database/Normal/*.png
  chest_xray/train/PNEUMONIA/*.jpeg         TB_Chest_Radiography_Database/Tuberculosis/*.png
  chest_xray/test/NORMAL/*.jpeg
  chest_xray/test/PNEUMONIA/*.jpeg
  chest_xray/val/NORMAL/*.jpeg
  chest_xray/val/PNEUMONIA/*.jpeg

Class mapping:
  Normal       = pneumonia-dataset NORMAL + tb-dataset Normal
  Pneumonia    = pneumonia-dataset PNEUMONIA
  Tuberculosis = tb-dataset Tuberculosis

Everything is merged and then re-split stratified (seed configurable), so the
tiny official 'val' folder is not a limiting factor. Original splits are ignored.

Usage:
  python import_kaggle_dataset.py --pneumonia-root raw_data --tb-root raw_data
"""

import argparse
import hashlib
import random
import shutil
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--pneumonia-root", required=True, help="Folder containing (or being) chest_xray/")
parser.add_argument("--tb-root", required=True, help="Folder containing (or being) TB_Chest_Radiography_Database/")
parser.add_argument("--output", default="chest_xray_dataset")
parser.add_argument("--val-frac", type=float, default=0.1)
parser.add_argument("--test-frac", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--balance", action="store_true",
                    help="Downsample all classes to the smallest class count (recommended for this mix, "
                         "which is naturally Normal-heavy)")
args = parser.parse_args()


def find_images(root: Path):
    return [f for f in root.rglob("*")
            if f.is_file() and f.suffix.lower() in EXT and not f.name.startswith("._")]


def class_of(path: Path):
    """Infer class from the closest folder name, case-insensitively."""
    for part in reversed(path.parts):
        p = part.lower()
        if p in ("normal",):            return "Normal"
        if p in ("pneumonia",):         return "Pneumonia"
        if p in ("tuberculosis", "tb"): return "Tuberculosis"
    return None


pneumonia_root = Path(args.pneumonia_root)
tb_root = Path(args.tb_root)

print("Scanning pneumonia dataset under:", pneumonia_root)
pneumonia = [f for f in find_images(pneumonia_root) if class_of(f) in ("Normal", "Pneumonia")]
print("  images found:", len(pneumonia))

print("Scanning TB dataset under:", tb_root)
tb = [f for f in find_images(tb_root) if class_of(f) in ("Normal", "Tuberculosis")]
print("  images found:", len(tb))

pool = {"Normal": [], "Pneumonia": [], "Tuberculosis": []}
for f in pneumonia:
    pool[class_of(f)].append(f)
for f in tb:
    pool[class_of(f)].append(f)

for cls, files in pool.items():
    # de-duplicate identical bytes
    seen, unique = set(), []
    for f in files:
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(f)
    random.Random(args.seed).shuffle(unique)
    pool[cls] = unique
    print(f"{cls}: {len(unique)} unique images")

if min(len(v) for v in pool.values()) == 0:
    raise SystemExit("ERROR: at least one class has 0 images — check the input folders.")

if args.balance:
    n = min(len(v) for v in pool.values())
    pool = {cls: files[:n] for cls, files in pool.items()}
    print(f"Balanced: keeping {n} images per class")

output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)

counts = {}
for cls, files in pool.items():
    n = len(files)
    n_test = max(1, int(round(n * args.test_frac)))
    n_val = max(1, int(round(n * args.val_frac)))
    splits = {
        "test": files[:n_test],
        "val": files[n_test:n_test + n_val],
        "train": files[n_test + n_val:],
    }
    for split, split_files in splits.items():
        dest_dir = output / split / cls
        dest_dir.mkdir(parents=True, exist_ok=True)
        for idx, src in enumerate(split_files):
            digest = hashlib.sha1(str(src).encode()).hexdigest()[:10]
            dest = dest_dir / f"{cls.lower()}_{digest}{src.suffix.lower()}"
            shutil.copy2(src, dest)
        counts[(split, cls)] = len(split_files)

print("\n========== IMPORTED ==========")
for (split, cls), n in sorted(counts.items()):
    print(f"{split:5s} {cls:13s} {n}")
total = sum(counts.values())
print(f"TOTAL images copied: {total} -> {output.resolve()}")
print("Next step: python verify_dataset.py && python train_model.py")
