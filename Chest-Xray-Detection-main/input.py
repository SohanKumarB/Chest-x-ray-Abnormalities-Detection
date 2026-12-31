"""Headless preprocessing inspection tool (no GUI / tkinter).

Writes a 3-panel comparison figure and a preprocessing report to disk.

    python input.py path/to/xray.png --outdir outputs/input_report
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from cxr import denormalize, preprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("image", help="Path to the chest X-ray image")
parser.add_argument("--outdir", default="outputs/input_report")
args = parser.parse_args()

os.makedirs(args.outdir, exist_ok=True)

raw_image = Image.open(args.image)
original_image = raw_image.convert("RGB")
original_width, original_height = original_image.size

processed = preprocess(original_image)[0]  # [3, 224, 224]
display = denormalize(processed)
resized = original_image.resize((224, 224))

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle("CHEST X-RAY IMAGE PREPROCESSING", fontsize=17, fontweight="bold")
axes[0].imshow(raw_image, cmap="gray"); axes[0].set_title("1. Original Uploaded X-ray"); axes[0].axis("off")
axes[1].imshow(resized); axes[1].set_title("2. Before Normalization (224 x 224)"); axes[1].axis("off")
axes[2].imshow(display); axes[2].set_title("3. After Preprocessing"); axes[2].axis("off")
fig.tight_layout(rect=[0, 0, 1, 0.91])
figure_path = os.path.join(args.outdir, "preprocessing_comparison.png")
fig.savefig(figure_path, dpi=150)

save_path = os.path.join(args.outdir, "input_processed.pt")
torch.save(processed, save_path)

info_text = f"""PREPROCESSING INFORMATION REPORT
=================================================

IMAGE DETAILS
  Image name       : {os.path.basename(args.image)}
  Original width   : {original_width} pixels
  Original height  : {original_height} pixels
  Original mode    : {raw_image.mode}
  Converted mode   : {original_image.mode}

1. IMAGE LOADING
  User-selected image loaded and converted to RGB.

2. IMAGE RESIZING
  {original_width} x {original_height} -> 224 x 224 pixels

3. TENSOR CONVERSION
  PIL -> torch.float tensor, pixel values scaled from 0-255 to 0-1.

4. IMAGE NORMALIZATION (ImageNet statistics)
  Mean : [0.485, 0.456, 0.406]
  Std  : [0.229, 0.224, 0.225]

5. FINAL PROCESSED IMAGE
  Tensor shape : {tuple(processed.shape)}
  Data type    : {processed.dtype}
  Framework    : PyTorch

6. OUTPUTS
  Figure : {figure_path}
  Tensor : {save_path}
"""

report_path = os.path.join(args.outdir, "preprocessing_report.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(info_text)

print(info_text)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
