"""Shared inference utilities for the Chest X-ray AI Analysis app.

Single source of truth for:
  * checkpoint loading (must match what train_model.py saves)
  * preprocessing / denormalization
  * Grad-CAM (single forward+backward pass, unlike the original copy-paste)

Imported by app.py, gradcam.py, evaluate_model.py and input.py.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

inference_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def build_model(num_classes: int) -> nn.Module:
    """EfficientNet-B0 with the classifier head replaced."""
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, num_classes
    )
    return model


def load_model(model_file: str, device: torch.device):
    """Load a checkpoint saved by train_model.py. Returns (model, class_names)."""
    checkpoint = torch.load(model_file, map_location=device, weights_only=True)
    class_names = checkpoint["class_names"]
    model = build_model(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, class_names, checkpoint


def preprocess(image_rgb: Image.Image) -> torch.Tensor:
    """RGB PIL image -> normalized [1, 3, 224, 224] tensor."""
    return inference_transform(image_rgb).unsqueeze(0)


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """[3, 224, 224] normalized tensor -> displayable HWC float array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = (tensor.cpu() * std + mean).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def predict_with_gradcam(model: nn.Module, input_tensor: torch.Tensor,
                         target_class: int | None = None):
    """One forward + one backward pass.

    Returns (cam[np.ndarray 224x224 in 0..1], probabilities[np.ndarray]).
    If target_class is None, uses the predicted class.
    """
    input_tensor = input_tensor.to(next(model.parameters()).device)
    activations, gradients = [], []

    target_layer = model.features[-1]

    def forward_hook(module, inputs, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(forward_hook)
    model.zero_grad(set_to_none=True)

    outputs = model(input_tensor)
    probs = torch.softmax(outputs, dim=1)[0]

    if target_class is None:
        target_class = int(torch.argmax(probs).item())

    outputs[0, target_class].backward()
    handle.remove()

    feature_map = activations[0]
    gradient = gradients[0]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feature_map).sum(dim=1))
    cam = F.interpolate(
        cam.unsqueeze(1), size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear", align_corners=False,
    )[0, 0].detach().cpu().numpy()

    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    return cam, probs.detach().cpu().numpy(), target_class


def overlay_heatmap(original_image: Image.Image, cam: np.ndarray,
                    alpha: float = 0.4, cmap_name: str = "jet") -> np.ndarray:
    """Blend a Grad-CAM heatmap over the original 224x224 RGB image.

    original_image: RGB PIL image (any size; resized to IMAGE_SIZE).
    Returns float HWC array in [0, 1].
    """
    import matplotlib.pyplot as plt

    base = np.asarray(original_image.resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0
    heat = plt.get_cmap(cmap_name)(cam)[..., :3]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)
