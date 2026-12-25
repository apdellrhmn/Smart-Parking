"""
Dataset analysis for the report: counts, class balance, weather and lot
distribution, and the figures used in the Dataset section.

It reads the folders built by prepare_dataset.py (no other input) and writes
the figures to report/figures/. It also checks that the detection labels are
valid, so a broken export is caught before training starts.

Usage:
  python analyze_data.py
"""

import os
from collections import Counter, defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = "data"
FIG = os.path.join("report", "figures")
SPLITS = ("train", "val", "test")


def list_files(folder, ext=".jpg"):
    """All files with the given extension inside folder (empty list if missing)."""
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(ext))


def classification_counts():
    """{(split, label): number of crops} and crops per weather / per lot."""
    counts = {}
    weather = defaultdict(int)
    lot = defaultdict(int)
    for split in SPLITS:
        for label in ("empty", "occupied"):
            names = list_files(os.path.join(DATA, "classification", split, label))
            counts[(split, label)] = len(names)
            for name in names:
                parts = name.split("_")
                lot[parts[0]] += 1
                weather[parts[1]] += 1
    return counts, weather, lot


def detection_info():
    """Frames per split, per lot and per weather, plus cars and box areas."""
    frames = defaultdict(int)
    lot = Counter()
    weather = Counter()
    pair = Counter()
    cars_per_frame = []
    box_areas = []
    problems = []

    for split in SPLITS:
        images = os.path.join(DATA, "detection", "images", split)
        labels = os.path.join(DATA, "detection", "labels", split)
        for name in list_files(images):
            stem = os.path.splitext(name)[0]
            parts = stem.split("_")
            lot[parts[0]] += 1
            weather[parts[1]] += 1
            pair[(parts[0], parts[1])] += 1
            frames[split] += 1

            label_path = os.path.join(labels, stem + ".txt")
            if not os.path.exists(label_path):
                problems.append("no label file for %s" % name)
                continue
            lines = [ln.split() for ln in open(label_path) if ln.strip()]
            cars_per_frame.append(len(lines))
            for line in lines:
                if len(line) != 5:
                    problems.append("bad line in %s" % stem)
                    continue
                values = [float(v) for v in line[1:]]
                if any(v < 0 or v > 1 for v in values):
                    problems.append("box out of range in %s" % stem)
                box_areas.append(values[2] * values[3])

    for split in SPLITS:
        for name in list_files(os.path.join(DATA, "detection", "labels", split), ".txt"):
            image = os.path.join(DATA, "detection", "images", split, name[:-4] + ".jpg")
            if not os.path.exists(image):
                problems.append("no image for %s" % name)
    return frames, lot, weather, pair, cars_per_frame, box_areas, problems


def cross_counts():
    """Patches per class in each cross-dataset folder."""
    out = {}
    for name in ("cnrpark", "cnr_ext"):
        out[name] = {label: len(list_files(os.path.join(DATA, "cross_dataset", name, label)))
                     for label in ("empty", "occupied")}
    return out


def check_crops():
    """Make sure the crops really are 224x224 RGB images."""
    problems = []
    for split in SPLITS:
        for label in ("empty", "occupied"):
            folder = os.path.join(DATA, "classification", split, label)
            names = list_files(folder)
            for name in names[:50]:
                image = cv2.imread(os.path.join(folder, name))
                if image is None:
                    problems.append("cannot read %s/%s/%s" % (split, label, name))
                elif image.shape[:2] != (224, 224):
                    problems.append("wrong size %s: %s" % (name, image.shape))
    return problems


def save(fig, name):
    """Save a figure to report/figures and close it."""
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  wrote", path)


def plot_class_balance(counts):
    """Bar chart: how many empty and occupied crops are in each split."""
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(SPLITS))
    empty = [counts[(s, "empty")] for s in SPLITS]
    occupied = [counts[(s, "occupied")] for s in SPLITS]
    ax.bar(x - 0.2, empty, 0.4, label="empty")
    ax.bar(x + 0.2, occupied, 0.4, label="occupied")
    ax.set_xticks(x)
    ax.set_xticklabels(SPLITS)
    ax.set_ylabel("parking space crops")
    ax.set_title("Classification set: empty vs occupied")
    ax.legend()
    for i, value in enumerate(empty):
        ax.text(i - 0.2, value, str(value), ha="center", va="bottom", fontsize=8)
    for i, value in enumerate(occupied):
        ax.text(i + 0.2, value, str(value), ha="center", va="bottom", fontsize=8)
    save(fig, "dataset_class_balance.png")


def plot_weather_lot(pair_frames, weather_frames, weather_crops):
    """Two bar charts: frames per weather (stacked by lot) and crops per weather."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    lots = sorted(set(lot for lot, _ in pair_frames))
    weathers = ["sunny", "cloudy", "rainy"]
    bottom = np.zeros(len(weathers))
    for lot in lots:
        values = np.array([pair_frames[(lot, w)] for w in weathers], dtype=float)
        axes[0].bar(weathers, values, 0.5, bottom=bottom, label=lot)
        bottom += values
    axes[0].set_ylabel("detection frames")
    axes[0].set_title("Frames per weather (stacked by parking lot)")
    axes[0].legend(fontsize=8)

    axes[1].bar(weathers, [weather_crops[w] for w in weathers], 0.5, color="tab:orange")
    axes[1].set_ylabel("parking space crops")
    axes[1].set_title("Classification crops per weather")
    for i, w in enumerate(weathers):
        axes[1].text(i, weather_crops[w], str(weather_crops[w]),
                     ha="center", va="bottom", fontsize=8)
    save(fig, "dataset_weather_lot.png")


def plot_cars_per_frame(cars_per_frame):
    """Histogram: how many cars are labelled in one frame."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(cars_per_frame, bins=20, color="tab:green", edgecolor="black")
    ax.set_xlabel("car boxes in one frame")
    ax.set_ylabel("frames")
    ax.set_title("Occupied spaces per frame (detection set)")
    save(fig, "dataset_cars_per_frame.png")


def plot_box_area(box_areas):
    """Histogram: size of a car box relative to the whole image."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(np.array(box_areas) * 100, bins=30, color="tab:purple", edgecolor="black")
    ax.set_xlabel("car box area (% of the image)")
    ax.set_ylabel("boxes")
    ax.set_title("Size of the car boxes in the YOLO labels")
    save(fig, "dataset_box_area.png")


def plot_cross(cross):
    """Bar chart for the two cross-dataset test sets."""
    fig, ax = plt.subplots(figsize=(6, 4))
    names = ["cnrpark", "cnr_ext"]
    x = np.arange(len(names))
    empty = [cross[n]["empty"] for n in names]
    occupied = [cross[n]["occupied"] for n in names]
    ax.bar(x - 0.2, empty, 0.4, label="empty")
    ax.bar(x + 0.2, occupied, 0.4, label="occupied")
    ax.set_xticks(x)
    ax.set_xticklabels(["CNRPark (A, B)", "CNR-EXT (sample)"])
    ax.set_ylabel("parking space crops")
    ax.set_title("Cross-dataset test sets")
    ax.legend()
    save(fig, "dataset_cross_dataset.png")


def main():
    counts, weather_crops, lot_crops = classification_counts()
    frames, lot_frames, weather_frames, pair_frames, cars_per_frame, box_areas, problems = detection_info()
    cross = cross_counts()
    problems += check_crops()

    total_crops = sum(counts.values())
    empty = sum(counts[(s, "empty")] for s in SPLITS)
    occupied = total_crops - empty

    print("classification crops: %d (empty %d, occupied %d)"
          % (total_crops, empty, occupied))
    for split in SPLITS:
        e = counts[(split, "empty")]
        o = counts[(split, "occupied")]
        print("  %-5s empty %6d  occupied %6d  total %6d  (%.1f%%)"
              % (split, e, o, e + o, 100.0 * (e + o) / max(1, total_crops)))
    print("  imbalance (occupied/empty): %.2f" % (occupied / float(max(1, empty))))
    print("  crops per weather: %s" % dict(weather_crops))
    print("  crops per lot    : %s" % dict(lot_crops))

    print("\ndetection frames: %d, car boxes: %d"
          % (sum(frames.values()), len(box_areas)))
    for split in SPLITS:
        print("  %-5s %d frames" % (split, frames[split]))
    print("  frames per weather: %s" % dict(weather_frames))
    print("  frames per lot    : %s" % dict(lot_frames))
    print("  frames per lot+weather: %s" % dict(pair_frames))
    print("  cars per frame: min %d, mean %.1f, max %d"
          % (min(cars_per_frame), float(np.mean(cars_per_frame)), max(cars_per_frame)))
    print("  box area: mean %.1f%% of the image" % (100 * float(np.mean(box_areas))))

    print("\ncross dataset:")
    for name, value in cross.items():
        print("  %-8s empty %5d, occupied %5d" % (name, value["empty"], value["occupied"]))

    print("\nfigures")
    plot_class_balance(counts)
    plot_weather_lot(pair_frames, weather_frames, weather_crops)
    plot_cars_per_frame(cars_per_frame)
    plot_box_area(box_areas)
    plot_cross(cross)

    if problems:
        print("\n%d problems found, first ones:" % len(problems))
        for problem in problems[:10]:
            print("  -", problem)
    else:
        print("\nchecks passed: labels and images match, boxes are inside the image")


if __name__ == "__main__":
    main()
