"""Before/after preprocessing grid for one random train image per class.

Headless-safe. Writes the figure to disk instead of opening a window.

    python visualize_preprocessing.py [--dataset-path chest_xray_dataset] [--output outputs/preprocessing_grid.png]
"""

import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from cxr import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, denormalize

CLASSES = ["Normal", "Pneumonia", "Tuberculosis"]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset-path", default="chest_xray_dataset")
parser.add_argument("--output", default="outputs/preprocessing_grid.png")
args = parser.parse_args()

DATASET_DIR = Path(args.dataset_path)

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

fig, axes = plt.subplots(3, 2, figsize=(10, 13))
used_any = False

for row, class_name in enumerate(CLASSES):
    folder = DATASET_DIR / "train" / class_name
    images = list(folder.glob("*")) if folder.is_dir() else []

    if not images:
        print("No images found:", folder)
        for col in range(2):
            axes[row, col].axis("off")
        continue

    used_any = True
    image_path = random.choice(images)
    original = Image.open(image_path).convert("RGB")
    processed = preprocess(original)

    axes[row, 0].imshow(original)
    axes[row, 0].set_title(f"{class_name} - Before Preprocessing")
    axes[row, 0].axis("off")

    axes[row, 1].imshow(denormalize(processed))
    axes[row, 1].set_title(f"{class_name} - After Preprocessing")
    axes[row, 1].axis("off")

    print(f"\n{class_name}")
    print("Original image size:", original.size)
    print("Processed tensor shape:", processed.shape)
    print("Tensor data type:", processed.dtype)

plt.tight_layout()
out = Path(args.output)
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=150)
print("\nSaved figure to:", out)
raise SystemExit(0 if used_any else 1)
