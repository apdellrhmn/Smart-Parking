"""HOG with unsigned gradients, 8x8 cells, overlapping 2x2 blocks and LinearSVC."""
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np

from preprocessing.steps import preprocess_crop

WEIGHTS = Path(__file__).with_name("hog_svm.joblib")


def features(crop):
    gray = cv2.cvtColor(preprocess_crop(crop), cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.floor((angle % 180) / 20).astype(int) % 9
    y, x = np.indices(gray.shape)
    cell = (y // 8) * 8 + x // 8
    hist = np.bincount((cell * 9 + bins).ravel(), weights=magnitude.ravel(), minlength=576)
    hist = hist.reshape(8, 8, 9)
    blocks = np.concatenate([hist[:-1, :-1], hist[:-1, 1:], hist[1:, :-1], hist[1:, 1:]], axis=2)
    length = np.sqrt((blocks ** 2).sum(axis=2, keepdims=True) + 1e-6)
    return (blocks / length).ravel().astype(np.float32)


@lru_cache(maxsize=1)
def load():
    if not WEIGHTS.exists():
        raise FileNotFoundError("Train first: python -m models.classical.train")
    return joblib.load(WEIGHTS)


def predict(crop_bgr):
    return str(load().predict([features(crop_bgr)])[0])
