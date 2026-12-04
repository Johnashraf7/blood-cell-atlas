"""Model definitions and the preprocessing used in training and inference."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

ROOT = Path(__file__).resolve().parent
CLASSES = ("Basophil", "Eosinophil", "Erythroblast", "Immature granulocyte",
           "Lymphocyte", "Monocyte", "Neutrophil", "Platelet")


def image_tensor(images):
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float().div_(255)


def prepare_image(image):
    image = ImageOps.exif_transpose(image).convert("RGBA")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    rgb = Image.new("RGB", image.size)
    rgb.paste(image, mask=image.getchannel("A"))
    return image_tensor(np.array(rgb.resize((28, 28), Image.Resampling.BILINEAR))[None])


def conv(input_channels, channels):
    return nn.Sequential(nn.Conv2d(input_channels, channels, 3, padding=1),
                         nn.BatchNorm2d(channels), nn.ReLU())


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.path = nn.Sequential(conv(channels, channels),
                                  nn.Conv2d(channels, channels, 3, padding=1),
                                  nn.BatchNorm2d(channels))

    def forward(self, x):
        return torch.relu(x + self.path(x))


def build_model(architecture):
    if architecture == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(2352, 128), nn.GELU(),
                             nn.Dropout(0.20), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 8))
    if architecture == "cnn":
        return nn.Sequential(conv(3, 16), nn.MaxPool2d(2), conv(16, 32), nn.MaxPool2d(2),
                             nn.Flatten(), nn.Linear(32 * 7 * 7, 64),
                             nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 8))
    if architecture == "residual":
        return nn.Sequential(conv(3, 16), ResidualBlock(16), nn.MaxPool2d(2),
                             conv(16, 32), ResidualBlock(32), nn.MaxPool2d(2),
                             conv(32, 48), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                             nn.Dropout(0.30), nn.Linear(48, 8))
    raise ValueError(f"Unknown architecture: {architecture}")


def load_model():
    metadata = json.loads((ROOT / "artifacts" / "preprocessing.json").read_text(encoding="utf-8"))
    model = build_model(metadata["architecture"])
    model.load_state_dict(torch.load(ROOT / "artifacts" / "best_model.pt",
                                     weights_only=True, map_location="cpu"))
    return model.eval(), metadata


@torch.inference_mode()
def predict(model, image):
    probabilities = model(prepare_image(image)).softmax(dim=1)[0]
    return [(CLASSES[index], float(probabilities[index]))
            for index in probabilities.argsort(descending=True).tolist()]
