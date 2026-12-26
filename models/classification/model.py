"""CNN architecture for 32 x 32 normalized parking crops."""

import torch
from torch import nn




CLASSES = ["empty", "occupied"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def conv_block(in_ch, out_ch):
    """Convolution -> batch norm -> ReLU -> max pooling (halves the size)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def build_model(name, pretrained=True):
    """Build the two-class convolutional network."""
    if name == "cnn":
        return nn.Sequential(
            conv_block(3, 16), conv_block(16, 32), conv_block(32, 64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(64, 2),
        )
    raise ValueError(name)
