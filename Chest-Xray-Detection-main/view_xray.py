"""Quick headless preview of the first X-ray found in a dataset folder.

    python view_xray.py [--dataset-path dataset/chestxray] [--output outputs/first_xray.png]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset-path", default="chest_xray_dataset")
parser.add_argument("--output", default="outputs/first_xray.png")
args = parser.parse_args()

dataset_path = Path(args.dataset_path)
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

images = [
    f for f in dataset_path.rglob("*")
    if f.is_file()
    and f.suffix.lower() in extensions
    and not f.name.startswith("._")
    and "__MACOSX" not in f.parts
] if dataset_path.exists() else []

print("Dataset folder exists:", dataset_path.exists())
print("Valid image candidates:", len(images))

if not images:
    print("No valid image candidates found.")
    raise SystemExit(1)

image_path = images[0]
print("First image:", image_path)

with Image.open(image_path) as image:
    print("Image size:", image.size)
    print("Image mode:", image.mode)
    plt.figure(figsize=(6, 6))
    plt.imshow(image.convert("L"), cmap="gray")
    plt.title(image_path.name)
    plt.axis("off")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("Saved preview to:", out)
