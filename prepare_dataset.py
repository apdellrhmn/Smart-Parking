"""
Build the dataset folders of CONVENTIONS.md from the raw files in data/raw.

Run download_data.py first.

What it writes:

  data/classification/{train,val,test}/{empty,occupied}/*.jpg   224x224 RGB
  data/detection/images/{train,val,test}/*.jpg                  full frames
  data/detection/labels/{train,val,test}/*.txt                  YOLO, class 0 = car
  data/detection/data.yaml
  data/cross_dataset/cnrpark/{empty,occupied}/*.jpg             CNRPark test set
  data/cross_dataset/cnr_ext/{empty,occupied}/*.jpg             CNR-EXT test set
  data/own_samples/*.jpg                                        a few frames for the GUI
  data/splits/split_by_day.csv                                  which day went where
  data/analysis/dataset_stats.json

How the split works
-------------------
The unit of the split is one day of one parking lot in one weather condition.
Every frame of a day goes to the same split, so a parked car is never seen in
train and again in test (that would be data leakage: frames of the same day are
only 5 minutes apart and almost identical). Per group (lot, weather) the days
are shuffled with a fixed seed and then split 4 / 1 / 1, which gives about
70% / 15% / 15% of the frames.

For the classification set we only crop a few frames of each day (every 6th
frame) because the frames of one day are nearly identical and cropping all of
them would give 100k+ very similar images.

Usage:
  python prepare_dataset.py
  python prepare_dataset.py --balance   # make empty/occupied equal in train
"""

import argparse
import csv
import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np

RAW = os.path.join("data", "raw")
OUT = "data"
CROP_SIZE = 224          # CONVENTIONS.md: classification input is 224x224 RGB
CROP_EVERY = 6           # one crop frame every 6 frames of the day
MAX_CROP_FRAMES = 5      # ... but at most 5 frames per day
PAD = 0.04               # small margin around a parking space
SPLIT_SEED = 42
OWN_SAMPLES = 6


def read_spaces(xml_path):
    """Read the parking spaces of one PKLot frame.

    Returns a list of (slot_id, occupied, (x1, y1, x2, y2)) in image pixels.
    The XML gives a polygon (contour) for every space, so the box is just the
    minimum and maximum of the polygon points.
    """
    root = ET.parse(xml_path).getroot()
    spaces = []
    for space in root.findall("space"):
        points = [(int(p.get("x")), int(p.get("y")))
                  for p in space.findall("contour/point")]
        if len(points) < 3:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        spaces.append((int(space.get("id")), space.get("occupied") == "1",
                       (min(xs), min(ys), max(xs), max(ys))))
    return spaces


def crop_slot(image, box, size=CROP_SIZE):
    """Cut one parking space out of the frame and resize it to size x size."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * PAD)
    pad_y = int((y2 - y1) * PAD)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def yolo_box(box, width, height):
    """Convert a pixel box to the YOLO format (centre x, centre y, w, h / 0..1)."""
    x1, y1, x2, y2 = box
    x1 = min(max(x1, 0), width)
    x2 = min(max(x2, 0), width)
    y1 = min(max(y1, 0), height)
    y2 = min(max(y2, 0), height)
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    bw = (x2 - x1) / float(width)
    bh = (y2 - y1) / float(height)
    return cx, cy, bw, bh


def day_splits(pklot_dir):
    """Assign every (lot, weather, day) to train, val or test."""
    rng = random.Random(SPLIT_SEED)
    assignment = {}
    for lot in sorted(os.listdir(pklot_dir)):
        for weather in sorted(os.listdir(os.path.join(pklot_dir, lot))):
            folder = os.path.join(pklot_dir, lot, weather)
            days = sorted(d for d in os.listdir(folder)
                          if os.path.isdir(os.path.join(folder, d)))
            rng.shuffle(days)
            n_val = max(1, int(round(len(days) * 0.15)))
            n_test = max(1, int(round(len(days) * 0.15)))
            for i, day in enumerate(days):
                if i < len(days) - n_val - n_test:
                    assignment[(lot, weather, day)] = "train"
                elif i < len(days) - n_test:
                    assignment[(lot, weather, day)] = "val"
                else:
                    assignment[(lot, weather, day)] = "test"
    return assignment


def frame_stem(lot, weather, day, filename):
    """Name used inside the dataset folders: ufpr04_rainy_2013-01-17_12-40-07."""
    time_part = os.path.splitext(filename)[0].split("_", 1)[-1].replace("_", "-")
    return "%s_%s_%s_%s" % (lot.lower(), weather.lower(), day, time_part)


def make_dirs():
    """Create the empty folder tree so the paths below always exist."""
    for split in ("train", "val", "test"):
        for label in ("empty", "occupied"):
            os.makedirs(os.path.join(OUT, "classification", split, label), exist_ok=True)
        os.makedirs(os.path.join(OUT, "detection", "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUT, "detection", "labels", split), exist_ok=True)
    for name in ("cnrpark", "cnr_ext"):
        for label in ("empty", "occupied"):
            os.makedirs(os.path.join(OUT, "cross_dataset", name, label), exist_ok=True)
    os.makedirs(os.path.join(OUT, "own_samples"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "splits"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "analysis"), exist_ok=True)


def crop_to_slots(image, spaces, margin=15):
    """Cut the frame down to the annotated parking area.

    PKLot only labels one part of the picture: in the rest of the image there
    are cars that are not annotated, and the model would learn them as
    background. So we keep only the area around the labelled spaces.
    The box is rounded outward to a multiple of 16 pixels, the smallest step
    the CNN inside YOLO uses.
    Returns the cropped image and the offset of the crop inside the frame.
    """
    height, width = image.shape[:2]
    x1 = min(box[0] for _, _, box in spaces) - margin
    y1 = min(box[1] for _, _, box in spaces) - margin
    x2 = max(box[2] for _, _, box in spaces) + margin
    y2 = max(box[3] for _, _, box in spaces) + margin
    x1 = max(0, (x1 // 16) * 16)
    y1 = max(0, (y1 // 16) * 16)
    x2 = min(width, -(-x2 // 16) * 16)
    y2 = min(height, -(-y2 // 16) * 16)
    return image[y1:y2, x1:x2], (x1, y1)


def build_detection(pklot_dir, assignment, stats):
    """Copy the frames into data/detection and write one YOLO txt per frame."""
    rows = []
    for (lot, weather, day), split in sorted(assignment.items()):
        folder = os.path.join(pklot_dir, lot, weather, day)
        frames = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
        cars = []
        for frame in frames:
            xml_path = os.path.join(folder, os.path.splitext(frame)[0] + ".xml")
            if not os.path.exists(xml_path):
                continue
            image = cv2.imread(os.path.join(folder, frame))
            if image is None:
                continue
            spaces = read_spaces(xml_path)
            if not spaces:
                continue
            image, (dx, dy) = crop_to_slots(image, spaces)
            height, width = image.shape[:2]
            name = frame_stem(lot, weather, day, frame)
            lines = []
            for slot_id, occupied, box in spaces:
                if not occupied:
                    continue        # detection only learns the car boxes
                moved = (box[0] - dx, box[1] - dy, box[2] - dx, box[3] - dy)
                cx, cy, bw, bh = yolo_box(moved, width, height)
                if bw <= 0 or bh <= 0:
                    continue
                lines.append("0 %.6f %.6f %.6f %.6f" % (cx, cy, bw, bh))
                cars.append(bw * bh)
            cv2.imwrite(os.path.join(OUT, "detection", "images", split, name + ".jpg"),
                        image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(OUT, "detection", "labels", split, name + ".txt"), "w") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))
            rows.append({"lot": lot, "weather": weather, "day": day, "split": split,
                         "frame": name, "file": frame, "cars": len(lines),
                         "slots": len(spaces), "width": width, "height": height})
        print("  %-6s %-6s %-10s %-5s %3d frames, %5d car boxes"
              % (lot, weather, day, split, len(frames), len(cars)))
    stats["detection"]["box_areas"] = cars
    return rows


def build_classification(pklot_dir, assignment):
    """Cut every parking space of a few frames per day into 224x224 crops."""
    for (lot, weather, day), split in sorted(assignment.items()):
        folder = os.path.join(pklot_dir, lot, weather, day)
        frames = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
        chosen = frames[::CROP_EVERY][:MAX_CROP_FRAMES]
        written = 0
        for frame in chosen:
            xml_path = os.path.join(folder, os.path.splitext(frame)[0] + ".xml")
            if not os.path.exists(xml_path):
                continue
            image = cv2.imread(os.path.join(folder, frame))
            if image is None:
                continue
            stem = frame_stem(lot, weather, day, frame)
            for slot_id, occupied, box in read_spaces(xml_path):
                crop = crop_slot(image, box)
                if crop is None:
                    continue
                label = "occupied" if occupied else "empty"
                name = "%s_s%03d.jpg" % (stem, slot_id)
                cv2.imwrite(os.path.join(OUT, "classification", split, label, name),
                            crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                written += 1
        print("  %-6s %-6s %-10s %-5s %2d frames, %4d crops"
              % (lot, weather, day, split, len(chosen), written))


def balance_train():
    """Delete random crops of the majority class in train until both are equal."""
    folder = os.path.join(OUT, "classification", "train")
    empty = sorted(os.listdir(os.path.join(folder, "empty")))
    occupied = sorted(os.listdir(os.path.join(folder, "occupied")))
    keep = min(len(empty), len(occupied))
    majority, drop = ("empty", empty) if len(empty) > len(occupied) else ("occupied", occupied)
    random.Random(SPLIT_SEED).shuffle(drop)
    for name in drop[keep:]:
        os.remove(os.path.join(folder, majority, name))
    print("  balance: removed %d %s crops from train, %d left per class"
          % (len(drop) - keep, majority, keep))


def count_classification():
    """Count the crops per split and class by looking at the folders."""
    counts = {}
    for split in ("train", "val", "test"):
        counts[split] = {}
        for label in ("empty", "occupied"):
            path = os.path.join(OUT, "classification", split, label)
            counts[split][label] = len([f for f in os.listdir(path)
                                        if f.lower().endswith(".jpg")])
    return counts


def build_cross_dataset(stats):
    """Copy the CNRPark and CNR-EXT patches into data/cross_dataset."""
    patches = os.path.join(RAW, "cnrpark_ext", "patches")
    cameras = sorted(os.listdir(patches)) if os.path.isdir(patches) else []
    for camera in cameras:
        for folder in ("busy", "free"):
            src_dir = os.path.join(patches, camera, folder)
            if not os.path.isdir(src_dir):
                continue
            label = "occupied" if folder == "busy" else "empty"
            for name in sorted(os.listdir(src_dir)):
                if not name.lower().endswith(".jpg"):
                    continue
                date_time, slot = os.path.splitext(name)[0].rsplit("_", 1)
                out_name = "cnrpark_%s_%s_s%s.jpg" % (camera.lower(),
                                                      date_time.replace("_", "-"), slot)
                save_crop(os.path.join(src_dir, name),
                          os.path.join(OUT, "cross_dataset", "cnrpark", label, out_name))
                stats["cross_dataset"]["cnrpark"][label] += 1

    ext_dir = os.path.join(RAW, "cnrpark_ext", "patches_ext")
    labels_file = os.path.join(RAW, "cnrpark_ext", "patches_ext_labels.txt")
    if os.path.isdir(ext_dir) and os.path.exists(labels_file):
        for line in open(labels_file):
            rel, label = line.rsplit(" ", 1)
            weather, day, camera, name = rel.strip().split("/")
            src = os.path.join(ext_dir, rel.strip())
            if not os.path.exists(src):
                continue
            base = os.path.splitext(name)[0]              # S_2016-01-15_09.41_C07_284
            parts = base.split("_")
            time_part = parts[2].replace(".", "-")
            slot = parts[-1]
            out_name = "cnrext_%s_%s_%s_%s_s%s.jpg" % (camera.lower(), weather.lower(),
                                                       day, time_part, slot)
            out_label = "occupied" if label.strip() == "1" else "empty"
            save_crop(src, os.path.join(OUT, "cross_dataset", "cnr_ext", out_label, out_name))
            stats["cross_dataset"]["cnr_ext"][out_label] += 1
            stats["cross_dataset"]["cnr_ext"]["weather"][weather.lower()] += 1
    print("  cross dataset: %d CNRPark patches, %d CNR-EXT patches"
          % (sum(stats["cross_dataset"]["cnrpark"][k] for k in ("empty", "occupied")),
             sum(stats["cross_dataset"]["cnr_ext"][k] for k in ("empty", "occupied"))))


def save_crop(src, dst):
    """Read a patch, resize it to CROP_SIZE and save it (RGB, JPEG)."""
    image = cv2.imread(src)
    if image is None:
        return
    image = cv2.resize(image, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, image, [cv2.IMWRITE_JPEG_QUALITY, 92])


def build_own_samples(rows):
    """Copy a few frames to data/own_samples, for quick tests and the GUI."""
    picked = []
    used = set()
    for row in rows:
        key = (row["lot"], row["weather"])
        if key in used:
            continue
        used.add(key)
        picked.append(row)
    for row in picked[:OWN_SAMPLES]:
        # the full frame from data/raw, not the cropped training image
        src = os.path.join(RAW, "pklot", row["lot"], row["weather"], row["day"],
                           row["file"])
        shutil.copyfile(src, os.path.join(OUT, "own_samples", row["frame"] + ".jpg"))
    print("  own_samples: %d frames" % min(len(picked), OWN_SAMPLES))


def write_data_yaml():
    """Write data/detection/data.yaml (paths are relative to this file)."""
    text = ("# YOLO dataset for the Smart Parking project.\n"
            "# Paths are relative to this folder (data/detection).\n"
            "# Train with imgsz=640, see CONVENTIONS.md.\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "nc: 1\n"
            "names: ['car']\n")
    with open(os.path.join(OUT, "detection", "data.yaml"), "w") as fh:
        fh.write(text)


def write_split_csv(assignment, rows):
    """One line per day, so the report can show exactly how the split was made."""
    frames = defaultdict(int)
    for row in rows:
        frames[(row["lot"], row["weather"], row["day"])] += 1
    path = os.path.join(OUT, "splits", "split_by_day.csv")
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["lot", "weather", "day", "split", "frames"])
        for (lot, weather, day), split in sorted(assignment.items()):
            writer.writerow([lot, weather, day, split, frames[(lot, weather, day)]])
    print("  wrote", path)


def main():
    parser = argparse.ArgumentParser(description="Build the dataset folders")
    parser.add_argument("--balance", action="store_true",
                        help="undersample the majority class of the train split")
    args = parser.parse_args()

    pklot_dir = os.path.join(RAW, "pklot")
    if not os.path.isdir(pklot_dir):
        raise SystemExit("data/raw/pklot is missing, run download_data.py first")

    make_dirs()
    assignment = day_splits(pklot_dir)

    stats = {
        "classification": {},
        "detection": {"frames": 0, "boxes": 0, "box_areas": []},
        "cross_dataset": {"cnrpark": {"empty": 0, "occupied": 0},
                          "cnr_ext": {"empty": 0, "occupied": 0,
                                      "weather": defaultdict(int)}},
    }

    print("detection set")
    rows = build_detection(pklot_dir, assignment, stats)
    print("classification set")
    build_classification(pklot_dir, assignment)
    if args.balance:
        balance_train()
    print("cross dataset")
    build_cross_dataset(stats)
    build_own_samples(rows)
    write_data_yaml()
    write_split_csv(assignment, rows)

    stats["classification"] = count_classification()
    stats["detection"]["frames"] = len(rows)
    stats["detection"]["boxes"] = sum(row["cars"] for row in rows)
    stats["detection"]["cars_per_frame"] = [row["cars"] for row in rows]
    stats["detection"]["slots_per_frame"] = [row["slots"] for row in rows]
    stats["splits"] = {"%s/%s/%s" % k: v for k, v in assignment.items()}
    with open(os.path.join(OUT, "analysis", "dataset_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=1)

    print("\ndetection : %d frames, %d car boxes"
          % (stats["detection"]["frames"], stats["detection"]["boxes"]))
    for split in ("train", "val", "test"):
        part = stats["classification"][split]
        print("classification %-5s: %d empty, %d occupied"
              % (split, part["empty"], part["occupied"]))
    print("done, run analyze_data.py to get the figures")


if __name__ == "__main__":
    main()
