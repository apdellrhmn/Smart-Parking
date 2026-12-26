"""Fit on the training split only. Use a separate directory for unverified data."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import joblib
from sklearn.svm import LinearSVC
from models.classical.predict_classical import features, WEIGHTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/classification/train"))
    args = parser.parse_args()
    samples, labels = [], []
    for label in ("empty", "occupied"):
        files = sorted((args.root / label).glob("*.jpg"))
        if not files:
            raise ValueError(f"Missing training class: {label}")
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable: {path}")
            samples.append(features(image))
            labels.append(label)
    model = LinearSVC(C=1, random_state=42, max_iter=10000).fit(np.stack(samples), labels)
    joblib.dump(model, WEIGHTS)
    print(f"Trained on {len(labels)} crops. Saved {WEIGHTS}")


if __name__ == "__main__":
    main()
