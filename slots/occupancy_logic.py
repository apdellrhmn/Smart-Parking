"""Shared slot geometry: cropping and IoU (owner: Member 4).

Dataset building, the pipeline and the benchmark all use these functions, so the
models see the same kind of picture in training and at run time.
"""
import cv2
import numpy as np

CROP_SIZE = 224    # classification input size (CONVENTIONS.md)
CROP_PAD = 0.04    # margin around a parking space
AREA_MARGIN = 15   # pixels kept around all spaces for YOLO


def slot_box(slot):
    """Rectangle (x1, y1, x2, y2) around a slot polygon from slots.json."""
    pts = np.array(slot["polygon"], dtype=np.int32)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return int(x1), int(y1), int(x2), int(y2)


def crop_box(image, box, size=CROP_SIZE):
    """Cut a box (plus the margin) out of the image and resize it to size x size.

    Returns None if the box falls outside the image.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * CROP_PAD)
    pad_y = int((y2 - y1) * CROP_PAD)
    crop = image[max(0, y1 - pad_y):max(0, min(h, y2 + pad_y)),
                 max(0, x1 - pad_x):max(0, min(w, x2 + pad_x))]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def crop_slot(frame, slot):
    """The crop of one parking space, as the classification models expect it."""
    if slot.get("extension"):
        # Perspective-correct the interior, keeping neighbouring cars out of
        # slanted spaces. The original PKLot training pipeline stays unchanged.
        points = np.float32(slot["polygon"])
        target = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
        transform = cv2.getPerspectiveTransform(points, target)
        square = cv2.warpPerspective(frame, transform, (64, 64),
                                     borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(square, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    crop = crop_box(frame, slot_box(slot))
    if crop is None:
        raise ValueError("slot %s is outside the image" % slot["id"])
    return crop


def crop_to_area(image, boxes, margin=AREA_MARGIN):
    """Cut the image to the area holding all boxes, rounded outward to 16 px.

    Returns (cropped_image, (offset_x, offset_y)).
    """
    height, width = image.shape[:2]
    x1 = max(0, ((min(b[0] for b in boxes) - margin) // 16) * 16)
    y1 = max(0, ((min(b[1] for b in boxes) - margin) // 16) * 16)
    x2 = min(width, -(-(max(b[2] for b in boxes) + margin) // 16) * 16)
    y2 = min(height, -(-(max(b[3] for b in boxes) + margin) // 16) * 16)
    return image[y1:y2, x1:x2], (x1, y1)


def detect_in_slot_area(detect, frame, slots):
    """Run detect() on the parking area only and return boxes in frame pixels."""
    area, (dx, dy) = crop_to_area(frame, [slot_box(s) for s in slots])
    return [(x1 + dx, y1 + dy, x2 + dx, y2 + dy, conf)
            for x1, y1, x2, y2, conf in detect(area)]


def iou(a, b):
    """Intersection over union of two boxes (x1, y1, x2, y2)."""
    inter = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
             * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union if union > 0 else 0.0
