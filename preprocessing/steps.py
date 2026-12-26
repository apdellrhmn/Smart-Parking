"""Preprocessing steps shared by every model (owner: Member 3).

All functions take OpenCV images: BGR, uint8, exactly as cv2.imread returns them.
Training (preprocessing/dataset.py) and inference (predict_*.py, process_frame)
must call the same functions, otherwise the models see different pictures.

Sizes come from CONVENTIONS.md: classification 224x224, YOLO 640.
"""
import cv2
import numpy as np

CLS_SIZE = 224   # classification input size (CONVENTIONS.md)
YOLO_SIZE = 640  # YOLO input size (CONVENTIONS.md)

# ImageNet statistics. This build uses the same values for
# every classification model to keep one convention for the whole team.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize_square(bgr, size=CLS_SIZE):
    """Resize to size x size. INTER_AREA is the best choice when shrinking."""
    return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)


def denoise(bgr, kernel=3):
    """Gaussian blur against sensor noise. A 3x3 kernel keeps the car edges sharp."""
    return cv2.GaussianBlur(bgr, (kernel, kernel), 0)


def apply_clahe(bgr, clip_limit=2.0, tile=(8, 8)):
    """Local contrast equalisation on the lightness channel only.

    We work in LAB and touch only L, so the colours stay the same. This helps
    cloudy and dim parking images where empty and occupied spaces look alike.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_crop(bgr, size=CLS_SIZE, use_blur=True, use_clahe=True):
    """Full preprocessing for one parking-space crop. Returns uint8 BGR size x size.

    Order: resize (cheap, and blur/CLAHE then work on the final resolution),
    then blur for noise, then CLAHE for contrast.
    """
    out = resize_square(bgr, size)
    if use_blur:
        out = denoise(out)
    if use_clahe:
        out = apply_clahe(out)
    return out


def letterbox(bgr, size=YOLO_SIZE, color=(114, 114, 114)):
    """Resize keeping the aspect ratio and pad the rest (YOLO input).

    Returns (canvas, scale, (pad_left, pad_top)). With scale and the padding,
    a box found on the canvas can be mapped back to the original frame:
        x_orig = (x_canvas - pad_left) / scale
        y_orig = (y_canvas - pad_top) / scale
    """
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = round(w * scale), round(h * scale)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    pad_left = (size - new_w) // 2
    pad_top = (size - new_h) // 2
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return canvas, scale, (pad_left, pad_top)


def normalize(rgb_uint8):
    """uint8 RGB HxWx3 -> float32 HxWx3 in [0, 1], ImageNet mean/std applied."""
    x = rgb_uint8.astype(np.float32) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def prepare_for_model(bgr_crop):
    """What the models receive at inference time: normalised float32 RGB 224x224.

    predict_classical.py does not need this (it uses the uint8 image), but
    predict_cnn.py and predict_mobilenet should call it.
    """
    bgr = preprocess_crop(bgr_crop, CLS_SIZE)
    return normalize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
