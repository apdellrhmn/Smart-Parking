"""Quick checks for the preprocessing steps. Run: python -m preprocessing.test_preprocessing

Only uses numpy and OpenCV, so it runs without torch or albumentations.
"""
import numpy as np

from preprocessing.steps import (
    CLS_SIZE, YOLO_SIZE, letterbox, normalize, preprocess_crop, prepare_for_model,
)


def synthetic_crop(h=90, w=60, seed=0):
    """A random BGR image that stands in for a parking-space crop."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_crop_shape_and_dtype():
    out = preprocess_crop(synthetic_crop())
    assert out.shape == (CLS_SIZE, CLS_SIZE, 3), out.shape
    assert out.dtype == np.uint8


def test_letterbox_maps_back_to_original():
    frame = synthetic_crop(h=720, w=1280)
    canvas, scale, (pad_left, pad_top) = letterbox(frame, YOLO_SIZE)
    assert canvas.shape == (YOLO_SIZE, YOLO_SIZE, 3)
    # a point at the centre of the original frame must land at the centre of the canvas
    cx_canvas = pad_left + 1280 * scale / 2
    cy_canvas = pad_top + 720 * scale / 2
    assert abs(cx_canvas - YOLO_SIZE / 2) < 1.5
    assert abs(cy_canvas - YOLO_SIZE / 2) < 1.5


def test_normalize_range():
    x = normalize(np.full((4, 4, 3), 255, dtype=np.uint8))
    assert x.dtype == np.float32
    assert np.all(x > 1.0) and np.all(x < 3.0)  # (1 - mean) / std is about 2 for each channel


def test_prepare_for_model_shape():
    x = prepare_for_model(synthetic_crop())
    assert x.shape == (CLS_SIZE, CLS_SIZE, 3)
    assert x.dtype == np.float32


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all preprocessing checks passed")
