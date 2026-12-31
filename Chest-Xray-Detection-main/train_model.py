"""Train EfficientNet-B0 for chest X-ray classification.

Usage:
    python train_model.py                          # original defaults (frozen features, ImageNet weights)
    python train_model.py --pretrained false       # offline run: random init (needed if pytorch.org is unreachable)
    python train_model.py --finetune full          # fine-tune the whole network, not just the head
    python train_model.py --epochs 10 --batch-size 16 --lr 3e-4

Dataset layout:
    chest_xray_dataset/{train,val}/{Normal,Pneumonia,Tuberculosis}/*.png

Note on "frozen": freezing the feature extractor only makes sense on top of
pretrained ImageNet weights. With random init (--pretrained false) use
--finetune full or the backbone learns nothing useful.
"""

import argparse
import copy
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--dataset-path", default="chest_xray_dataset")
parser.add_argument("--model-path", default="models")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--pretrained", type=str, choices=["true", "false"], default="true")
parser.add_argument("--finetune", choices=["frozen", "full"], default="frozen")
args = parser.parse_args()

os.makedirs(args.model_path, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("Config:", vars(args))

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

train_dataset = datasets.ImageFolder(
    os.path.join(args.dataset_path, "train"), transform=train_transform)
val_dataset = datasets.ImageFolder(
    os.path.join(args.dataset_path, "val"), transform=val_transform)

class_names = train_dataset.classes
print("\nClasses:", class_names)
print("Class mapping:", train_dataset.class_to_idx)
if train_dataset.class_to_idx != val_dataset.class_to_idx:
    raise ValueError("Training and validation class mappings do not match!")

train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                          shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))

class_counts = torch.bincount(
    torch.tensor(train_dataset.targets), minlength=len(class_names)).float()
class_weights = (len(train_dataset) / (len(class_names) * class_counts)).to(device)
print("\nClass counts:", class_counts.tolist())
print("Class weights:", class_weights)

use_pretrained = args.pretrained == "true"
if use_pretrained:
    weights = EfficientNet_B0_Weights.DEFAULT
else:
    weights = None
    print("NOTE: pretrained weights disabled; backbone starts from random init.")

model = efficientnet_b0(weights=weights)

if args.finetune == "frozen":
    if use_pretrained:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        print("Feature extractor frozen (classifier-head training).")
    else:
        print("WARNING: --finetune frozen with random-init backbone learns almost "
              "nothing; consider --finetune full.")

model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
model = model.to(device)
print("\nEfficientNet-B0 loaded successfully!")

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(
    (p for p in model.parameters() if p.requires_grad), lr=args.lr)

best_accuracy = 0.0
best_weights = copy.deepcopy(model.state_dict())
best_ckpt_path = os.path.join(args.model_path, "efficientnet_b0_best.pth")

for epoch in range(args.epochs):
    print(f"\n========== EPOCH {epoch + 1}/{args.epochs} ==========")
    model.train()
    if args.finetune == "frozen":
        model.features.eval()  # keep frozen BN stats fixed

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

        if (batch_index + 1) % 50 == 0:
            print(f"Training batch {batch_index + 1}/{len(train_loader)}")

    train_loss = running_loss / total
    train_accuracy = 100 * correct / total

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item() * images.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss / val_total
    val_accuracy = 100 * val_correct / val_total

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_weights = copy.deepcopy(model.state_dict())
        torch.save({
            "model_state_dict": best_weights,
            "class_names": class_names,
            "class_to_idx": train_dataset.class_to_idx,
            "image_size": IMAGE_SIZE,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "frozen_features": args.finetune == "frozen",
            "pretrained_backbone": use_pretrained,
        }, best_ckpt_path)
        print("Best model saved successfully!")

print("\n========== TRAINING COMPLETE ==========")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print("Model saved at:", best_ckpt_path)
