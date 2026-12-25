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

from slots.occupancy_logic import crop_slot, detect_in_slot_area, iou, slot_box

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
        crops = [crop_slot(frame, slot) for slot in slots]
        return {slot["id"]: predict(crop) for slot, crop in zip(slots, crops)}

    return run, model_files(model_dir, weight_patterns)


def yolo_adapter(model_dir):
    """Adapter for YOLO: detect cars, then mark a slot occupied if any car has IoU > 0.3."""
    detect = importlib.import_module("models.yolo.detect").detect

    def run(frame, slots):
        boxes = detect_in_slot_area(detect, frame, slots)
        states = {}
        for slot in slots:
            rect = slot_box(slot)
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
