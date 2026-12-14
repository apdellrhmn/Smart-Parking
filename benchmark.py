"""Speed benchmark for the four occupancy methods (owner: Member 6, tables: Member 7).

Methods compared (interfaces from CONVENTIONS.md):
    classical   models/classical/predict_classical.py   predict(crop_bgr) -> "empty" | "occupied"
    cnn         models/classification/predict_cnn.py    predict(crop_bgr) -> "empty" | "occupied"
    mobilenet   models/classification/predict_mobilenet.py  predict(crop_bgr) -> "empty" | "occupied"
    yolo        models/yolo/detect.py                   detect(frame_bgr) -> [(x1, y1, x2, y2, conf), ...]
    mock        built-in fake model, only to check this script runs

Timing rules (from the team plan):
  * The clock starts when the frame is already in memory and stops when the last
    slot state is known. Reading the image from disk and drawing the GUI are NOT timed.
  * Classification methods include cropping every slot and classifying it.
  * YOLO includes detection and linking the cars to the slots (IoU > threshold).
  * Each model runs a few untimed warm-up calls first.

Usage:
    python benchmark.py --images data/own_samples --slots slots/slots_example.json \
        --models classical,cnn,mobilenet,yolo --runs 3

Output:
    report/benchmark_results.csv   one row per model
    printed markdown table with: mean ms per image, images per second, model file size (MB)
"""
import argparse
import csv
import glob
import importlib
import json
import os
import platform
import statistics
import time

import cv2
import numpy as np

IOU_THRESHOLD = 0.3  # team plan: a car occupies a slot if IoU > 0.3
WARMUP_CALLS = 3
OUT_CSV = os.path.join("report", "benchmark_results.csv")

# Use the team's shared functions when they are in the repo (Member 4's slots code),
# so the benchmark measures the same logic as the final system.
try:
    from slots.occupancy_logic import iou as TEAM_IOU
except ImportError:
    TEAM_IOU = None
try:
    from slots.occupancy_logic import crop_slot as TEAM_CROP
except ImportError:
    TEAM_CROP = None

try:
    import torch as _torch
except ImportError:
    _torch = None


# ---------------------------------------------------------------- slots & crops

def load_slots(path):
    """Return (slots, image_size) from a slots.json file (CONVENTIONS.md format)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["slots"], data.get("image_size")


def slot_rect(slot):
    """Axis-aligned rectangle (x1, y1, x2, y2) around a slot polygon."""
    pts = np.array(slot["polygon"], dtype=np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    return x, y, x + w, y + h


def crop_perspective(frame, slot, size=224):
    """Fallback crop: perspective-warp a (possibly tilted) slot to a size x size square.

    Points are clockwise from the top-left corner (CONVENTIONS.md).
    Used only if the team's own crop function (slots/occupancy_logic.py) is missing.
    """
    src = np.array(slot["polygon"], dtype=np.float32)
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, matrix, (size, size))


def crop_slots(frame, slots):
    """Crop every slot: uses the team's crop function when it exists, else the fallback."""
    if TEAM_CROP is not None:
        return [TEAM_CROP(frame, slot) for slot in slots]
    return [crop_perspective(frame, slot) for slot in slots]


def iou(a, b):
    """Intersection over union of two boxes (x1, y1, x2, y2).

    Uses the team's version from slots/occupancy_logic.py when it exists,
    so the benchmark and the final system use the same rule.
    """
    if TEAM_IOU is not None:
        return TEAM_IOU(a, b)
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def sync_device():
    """Wait until queued GPU work is finished, so the timer measures real compute."""
    if _torch is not None and _torch.cuda.is_available():
        _torch.cuda.synchronize()


# ---------------------------------------------------------------- model adapters
# Each adapter returns (predict_fn, model_file_paths).
# predict_fn(frame, slots) -> dict {slot_id: "empty" | "occupied"}, and does the whole job.

def classification_adapter(module_name, model_dir, weight_patterns):
    """Adapter for models that classify each cropped slot.

    The module is imported once here (outside the timing), so predict() does not
    reload the weights on every call. weight_patterns picks this model's own files.
    """
    module = importlib.import_module(module_name)
    predict = module.predict

    def run(frame, slots):
        crops = crop_slots(frame, slots)
        return {slot["id"]: predict(crop) for slot, crop in zip(slots, crops)}

    return run, model_files(model_dir, weight_patterns)


def yolo_adapter(model_dir):
    """Adapter for YOLO: detect cars, then mark a slot occupied if any car has IoU > 0.3."""
    detect = importlib.import_module("models.yolo.detect").detect

    def run(frame, slots):
        boxes = detect(frame)  # [(x1, y1, x2, y2, conf), ...]
        states = {}
        for slot in slots:
            rect = slot_rect(slot)
            occupied = any(iou(rect, box[:4]) > IOU_THRESHOLD for box in boxes)
            states[slot["id"]] = "occupied" if occupied else "empty"
        return states

    return run, model_files(model_dir, ["*.pt"])


def mock_adapter():
    """Fake model used only to test this script. It alternates empty/occupied."""

    def run(frame, slots):
        return {s["id"]: ("occupied" if s["id"] % 2 else "empty") for s in slots}

    return run, []


def model_files(model_dir, patterns):
    """Weight files of ONE model in a folder, for the size column.

    patterns is per model (e.g. ["*cnn*"]) so CNN and MobileNet are not added together.
    """
    if not os.path.isdir(model_dir):
        return []
    files = []
    for pattern in patterns:
        files += glob.glob(os.path.join(model_dir, pattern))
    return sorted(set(files))


REGISTRY = {
    "classical": lambda: classification_adapter(
        "models.classical.predict_classical", os.path.join("models", "classical"),
        ["*.joblib", "*.pkl"]),
    "cnn": lambda: classification_adapter(
        "models.classification.predict_cnn", os.path.join("models", "classification"),
        ["*cnn*.pt", "*cnn*.pth", "*cnn*.h5", "*cnn*.keras"]),
    "mobilenet": lambda: classification_adapter(
        "models.classification.predict_mobilenet", os.path.join("models", "classification"),
        ["*mobilenet*.pt", "*mobilenet*.pth", "*mobilenet*.h5", "*mobilenet*.keras"]),
    "yolo": lambda: yolo_adapter(os.path.join("models", "yolo")),
    "mock": mock_adapter,
}


# ---------------------------------------------------------------- measuring

def load_images(folder):
    """Every jpg/png in a folder, read once, so disk time is not measured."""
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    frames = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(p)
        frames.append(img)
    return paths, frames


def benchmark_model(name, frames, slots, runs):
    """Return a dict with mean ms per image, images per second and model size (MB)."""
    run, files = REGISTRY[name]()

    # warm-up: load caches, JIT and lazy imports happen here, not in the timing
    for _ in range(WARMUP_CALLS):
        run(frames[0], slots)

    timings_ms = []
    for _ in range(runs):
        for frame in frames:
            sync_device()
            start = time.perf_counter()
            run(frame, slots)
            sync_device()  # GPU work is async: wait for it before stopping the clock
            timings_ms.append((time.perf_counter() - start) * 1000.0)

    mean_ms = statistics.mean(timings_ms)
    size_mb = sum(os.path.getsize(f) for f in files) / (1024 * 1024) if files else 0.0
    return {
        "model": name,
        "mean_ms_per_image": round(mean_ms, 2),
        "median_ms_per_image": round(statistics.median(timings_ms), 2),
        "images_per_second": round(1000.0 / mean_ms, 2),
        "model_size_mb": round(size_mb, 2),
        "samples": len(timings_ms),
    }


def print_table(rows):
    print("| model | mean ms / image | median ms / image | images / second | model size (MB) |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['mean_ms_per_image']} | {r['median_ms_per_image']} | "
              f"{r['images_per_second']} | {r['model_size_mb']} |")


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Speed benchmark of the occupancy methods")
    parser.add_argument("--images", required=True, help="folder with the full garage images")
    parser.add_argument("--slots", required=True, help="slots.json for these images")
    parser.add_argument("--models", default="classical,cnn,mobilenet,yolo",
                        help="comma-separated: " + ", ".join(REGISTRY))
    parser.add_argument("--runs", type=int, default=3, help="passes over all images")
    parser.add_argument("--out", default=OUT_CSV)
    args = parser.parse_args()

    slots, image_size = load_slots(args.slots)
    paths, frames = load_images(args.images)
    print(f"Machine: {platform.platform()} | Python {platform.python_version()} | "
          f"OpenCV {cv2.__version__}")
    print(f"Images: {len(frames)} | slots per image: {len(slots)} | runs: {args.runs}")

    rows = []
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if name not in REGISTRY:
            raise SystemExit(f"Unknown model '{name}'. Choose from: {', '.join(REGISTRY)}")
        print(f"Benchmarking {name} ...")
        try:
            rows.append(benchmark_model(name, frames, slots, args.runs))
        except ModuleNotFoundError as err:
            # the model file is not in the repo yet: skip it, keep the others
            print(f"  skipped {name}: {err.name} not found (not pushed yet?)")

    if not rows:
        raise SystemExit("No model could be benchmarked.")

    print()
    print_table(rows)
    write_csv(rows, args.out)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
