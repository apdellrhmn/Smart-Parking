"""Before/after figures for the report and the slides (owner: Member 3).

Usage:
    python -m preprocessing.show_steps --image path/to/crop.jpg
    python -m preprocessing.show_steps            # picks the first crop it finds

Writes into report/figures/:
    preprocessing_steps.png       each step on one image, with its name
    augmentation_examples.png     one train crop and 6 augmented versions
    (needs albumentations for the second figure; skipped with a message if missing)
"""
import argparse
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")  # no window, we only save files
import matplotlib.pyplot as plt

from preprocessing.steps import (
    apply_clahe, denoise, resize_square, preprocess_crop,
)

OUT_DIR = os.path.join("report", "figures")


def find_sample():
    """First crop in data/classification/train, if the data is present."""
    hits = sorted(glob.glob(os.path.join("data", "classification", "train", "*", "*.jpg")))
    if not hits:
        raise FileNotFoundError("No crop found. Pass --image or build the data first.")
    return hits[0]


def save_steps_figure(bgr, path):
    """Show: original, resized, +blur, +CLAHE (final). Also print what changed."""
    steps = [
        ("1. Original", bgr),
        ("2. Resize 224x224", resize_square(bgr)),
        ("3. + Gaussian blur", denoise(resize_square(bgr))),
        ("4. + CLAHE (final)", preprocess_crop(bgr)),
    ]
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 4.4))
    for ax, (title, img) in zip(axes, steps):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_augmentation_figure(bgr, path, n=6, seed=0):
    """One crop and n augmented versions of it (fixed seed so it can be reproduced)."""
    try:
        from preprocessing.augmentation import build_train_augmentation
    except ImportError as err:
        print(f"Skipping augmentation figure: {err}")
        return
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    base = preprocess_crop(bgr)
    rgb = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
    aug = build_train_augmentation()
    images = [("Original", rgb)] + [(f"Augmented {i + 1}", aug(image=rgb)["image"]) for i in range(n)]
    cols = n + 1
    fig, axes = plt.subplots(1, cols, figsize=(3 * cols, 3.4))
    for ax, (title, img) in zip(axes, images):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Save before/after preprocessing figures")
    parser.add_argument("--image", help="a parking-space crop (jpg)")
    args = parser.parse_args()

    image_path = args.image or find_sample()
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(image_path)

    os.makedirs(OUT_DIR, exist_ok=True)
    steps_path = os.path.join(OUT_DIR, "preprocessing_steps.png")
    aug_path = os.path.join(OUT_DIR, "augmentation_examples.png")
    save_steps_figure(bgr, steps_path)
    save_augmentation_figure(bgr, aug_path)
    print(f"Saved {steps_path}")
    if os.path.exists(aug_path):
        print(f"Saved {aug_path}")


if __name__ == "__main__":
    main()
