"""Evaluate the trained checkpoint on the test split.

Headless-safe (Agg backend). Saves the confusion matrix to disk.

    python evaluate_model.py
    python evaluate_model.py --dataset-path chest_xray_dataset --model-file models/efficientnet_b0_best.pth
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cxr import IMAGENET_MEAN, IMAGENET_STD, load_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset-path", default="chest_xray_dataset")
parser.add_argument("--model-file", default="models/efficientnet_b0_best.pth")
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--image-size", type=int, default=224)
parser.add_argument("--output", default="outputs/confusion_matrix.png")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model, class_names, checkpoint = load_model(args.model_file, device)
print("Model loaded successfully!")
print("Classes:", class_names)

test_transform = transforms.Compose([
    transforms.Resize((args.image_size, args.image_size)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

test_dir = os.path.join(args.dataset_path, "test")
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
if test_dataset.class_to_idx != checkpoint["class_to_idx"]:
    raise ValueError(
        f"Test dataset class mapping {test_dataset.class_to_idx} does not match "
        f"checkpoint {checkpoint['class_to_idx']}!")

test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                         shuffle=False, num_workers=0)
print("Test images:", len(test_dataset))

all_labels, all_predictions = [], []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        all_labels.extend(labels.tolist())
        all_predictions.extend(outputs.argmax(1).cpu().tolist())

accuracy = accuracy_score(all_labels, all_predictions)
print("\n========== TEST RESULTS ==========")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n")
print(classification_report(
    all_labels, all_predictions,
    labels=list(range(len(class_names))),
    target_names=class_names, zero_division=0))

cm = confusion_matrix(all_labels, all_predictions,
                      labels=list(range(len(class_names))))
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("EfficientNet-B0 Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
plt.savefig(args.output, dpi=150)
print(f"Confusion matrix saved to: {args.output}")
print("\nEvaluation completed successfully!")
