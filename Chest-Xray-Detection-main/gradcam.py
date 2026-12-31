"""Headless Grad-CAM inference from the command line (no GUI).

    python gradcam.py path/to/xray.png --output outputs/gradcam.png
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from cxr import IMAGE_SIZE, load_model, overlay_heatmap, predict_with_gradcam, preprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("image", help="Path to the chest X-ray image")
parser.add_argument("--model-file", default="models/efficientnet_b0_best.pth")
parser.add_argument("--output", default="outputs/gradcam.png")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

image = Image.open(args.image).convert("RGB")
input_tensor = preprocess(image).to(device)

model, class_names, _ = load_model(args.model_file, device)
print("EfficientNet-B0 loaded successfully!")

cam, probs, predicted_class = predict_with_gradcam(model, input_tensor)
predicted_name = class_names[predicted_class]
confidence = float(probs[predicted_class]) * 100

print("\n========== PREDICTION ==========")
print("Predicted Class:", predicted_name)
print(f"Confidence: {confidence:.2f}%")
print("Class probabilities:")
for name, p in zip(class_names, probs):
    print(f"  {name}: {p * 100:.2f}%")

overlay = overlay_heatmap(image, cam, alpha=0.4)
original_array = np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE)))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(original_array); axes[0].set_title("Original X-ray"); axes[0].axis("off")
axes[1].imshow(cam, cmap="jet"); axes[1].set_title("Grad-CAM Heatmap"); axes[1].axis("off")
axes[2].imshow(overlay); axes[2].set_title("Grad-CAM Overlay"); axes[2].axis("off")
fig.suptitle(f"Prediction: {predicted_name} | Confidence: {confidence:.2f}%", fontsize=14)
fig.tight_layout()

import os
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
fig.savefig(args.output, dpi=150)
print(f"\nSaved: {args.output}")
