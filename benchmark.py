"""Speed benchmark for the four occupancy methods (owner: Member 3, tables: Member 7).

Methods compared (interfaces from CONVENTIONS.md):
    classical   models/classical/predict_classical.py   predict(crop_bgr) -> "empty" | "occupied"
    cnn32       models/classification/predict_small.py    predict(crop_bgr) -> "empty" | "occupied"
    mobile32    models/classification/predict_mobile32.py  predict(crop_bgr) -> "empty" | "occupied"
    yolo        models/yolo/onnx_detector.py                   detect(frame_bgr) -> [(x1, y1, x2, y2, conf), ...]
    mock        built-in fake model, only to check this script runs

Timing rules (from the team plan):
  * The clock starts when the frame is already in memory and stops when the last
    slot state is known. Reading the image from disk and drawing the GUI are NOT timed.
  * Classification methods include cropping every slot and classifying it.
  * YOLO includes detection and linking the cars to the slots (IoU > threshold).
  * Each model runs a few untimed warm-up calls first.

Usage:
    python benchmark.py --images data/own_samples --slots auto \
        --models classical,cnn32,mobile32,yolo --runs 3

Output:
    report/benchmark_results.csv   one row per model
    printed markdown table with: mean ms per image, images per second, model file size (MB)
"""
import argparse
import csv
import glob
from pathlib import Path
import os
import platform
import statistics
import time

import cv2
import numpy as np


WARMUP_CALLS = 3
OUT_CSV = os.path.join("report", "benchmark_results.csv")

from inference import MODELS, predictor, read_layout, layout_path

try:
    import torch as _torch
except ImportError:
    _torch = None


# ---------------------------------------------------------------- slots & crops

def sync_device():
    """Wait until queued GPU work is finished, so the timer measures real compute."""
    if _torch is not None and _torch.cuda.is_available():
        _torch.cuda.synchronize()


# ---------------------------------------------------------------- model adapters
# Each adapter returns (predict_fn, model_file_paths).
# predict_fn(frame, slots) -> dict {slot_id: "empty" | "occupied"}, and does the whole job.

def mock_adapter():
    """Fake model used only to test this script. It alternates empty/occupied."""

    def run(frame, slots):
        return {s["id"]: ("occupied" if s["id"] % 2 else "empty") for s in slots}

    return run, []


def model_adapter(name):
    path = Path(MODELS[name][1])
    return predictor(name), [path] if path.is_file() else []


REGISTRY = {name: (lambda key=name: model_adapter(key)) for name in MODELS}
REGISTRY["mock"] = mock_adapter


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
        run(frames[0], slots[0])

    timings_ms = []
    for _ in range(runs):
        for frame, layout in zip(frames, slots):
            sync_device()
            start = time.perf_counter()
            run(frame, layout)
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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Speed benchmark of the occupancy methods")
    parser.add_argument("--images", required=True, help="folder with the full garage images")
    parser.add_argument("--slots", required=True, help="slots.json for these images")
    parser.add_argument("--models", default="classical,cnn32,mobile32,yolo",
                        help="comma-separated: " + ", ".join(REGISTRY))
    parser.add_argument("--runs", type=int, default=3, help="passes over all images")
    parser.add_argument("--out", default=OUT_CSV)
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("runs must be positive")
    paths, frames = load_images(args.images)
    fixed = None if args.slots == "auto" else args.slots
    slots = [read_layout(layout_path(p, fixed), frame) for p, frame in zip(paths, frames)]
    print(f"Machine: {platform.platform()} | Python {platform.python_version()} | "
          f"OpenCV {cv2.__version__}")
    print(f"Images: {len(frames)} | slot counts: {sorted(set(map(len, slots)))} | runs: {args.runs}")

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
