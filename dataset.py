"""PyTorch Dataset and DataLoader for the parking-space crops (owner: Member 3).

Member 5 (CNN, MobileNetV2) uses make_dataloader() directly:

    from preprocessing.dataset import make_dataloader
    train_loader = make_dataloader("train", batch_size=32)
    val_loader = make_dataloader("val", batch_size=32)

Folder layout (CONVENTIONS.md):
    data/classification/{train,val,test}/{empty,occupied}/*.jpg
Label index: empty = 0, occupied = 1.
"""
import glob
import os

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing.steps import normalize, preprocess_crop
from preprocessing.augmentation import build_train_augmentation

CLASSES = ["empty", "occupied"]  # index = label


class ParkingCropDataset(Dataset):
    """One item = one parking-space crop: (tensor 3x224x224 float32, label int)."""

    def __init__(self, root="data/classification", split="train", augment=None):
        self.augment = augment
        self.samples = []
        for label, name in enumerate(CLASSES):
            pattern = os.path.join(root, split, name, "*.jpg")
            for path in sorted(glob.glob(pattern)):
                self.samples.append((path, label))
        if not self.samples:
            raise FileNotFoundError(f"No images found for split '{split}' under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(preprocess_crop(bgr), cv2.COLOR_BGR2RGB)
        if self.augment is not None:
            rgb = self.augment(image=rgb)["image"]
        tensor = torch.from_numpy(normalize(rgb)).permute(2, 0, 1).contiguous()
        return tensor, label


def make_dataloader(split, batch_size=32, root="data/classification", num_workers=0):
    """DataLoader for one split. Augmentation and shuffling only for 'train'."""
    is_train = split == "train"
    dataset = ParkingCropDataset(
        root=root,
        split=split,
        augment=build_train_augmentation() if is_train else None,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
    )
