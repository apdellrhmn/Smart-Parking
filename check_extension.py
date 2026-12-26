"""Re-run the added-space visual comparison from the bundled frames.
Usage from Project: python check_extension.py
No labels are used to make predictions. Occupied = 1, empty = 0, uncertain = blank.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path
import csv
import cv2
import numpy as np
from inference import predictor, read_layout
from slots.occupancy_logic import crop_to_area, slot_box

OUT = Path("report/extension")
METHODS = ["cnn32", "classical", "mobile32", "yolo"]


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def geometry():
    canvas = np.zeros((720, 1280, 3), np.uint8)
    base = read_layout("slots/pucpr.json", canvas)
    full = read_layout("slots/pucpr_extended.json", canvas)
    assert full[:100] == base and [s["id"] for s in full] == list(range(1, 303))
    extra = full[100:]
    for s in extra:
        p = np.int32(s["polygon"])
        assert s["extension"] and p.shape == (4, 2) and cv2.isContourConvex(p)
        assert (p >= 0).all() and (p < [1280, 720]).all()
    # This is exactly the ROI used when the team exported detection JPEGs.
    roi, (x, y) = crop_to_area(canvas, [slot_box(s) for s in base])
    h, w = roi.shape[:2]
    assert (x, y, w, h) == (16, 160, 1152, 432)
    visible = [s for s in extra if all(x <= u < x+w and y <= v < y+h for u, v in s["polygon"])]
    assert len(visible) == 28
    return canvas, roi, extra, visible


def predict_frames():
    canvas, roi, extra, visible = geometry()
    with (OUT / "visual_labels.csv").open(encoding="utf-8-sig", newline="") as f:
        refs = list(csv.DictReader(f))
    expected = {(r["set"], r["file"], int(r["id"])): r for r in refs}
    assert len(expected) == len(refs)
    rows = []
    for split, folder, slots, count in [
            ("check", OUT / "frames", visible, 15),
            ("design", Path("data/own_samples"), extra, 3)]:
        files = sorted(folder.glob("pucpr_*.jpg"))
        assert len(files) == count
        for path in files:
            image = cv2.imread(str(path))
            if split == "check":
                assert image.shape == roi.shape
                canvas.fill(0)
                roi[:] = image  # copy into the correct offset of the full canvas
                frame = canvas
            else:
                assert image.shape == canvas.shape
                frame = image
            predictions = {m: predictor(m)(frame, slots) for m in METHODS}
            for s in slots:
                row = expected.pop((split, path.name, s["id"])).copy()
                assert row["occupied"] in ("0", "1", "") and row["zone"] == s["zone"]
                for model in METHODS:
                    pred = predictions[model][s["id"]]
                    assert pred in ("empty", "occupied")
                    row[model] = int(pred == "occupied")
                rows.append(row)
            print("Processed", split, path.name, flush=True)
    assert not expected
    save("predictions.csv", rows)
    return rows


def score(rows):
    results = []
    for split in ("check", "design"):
        part = [r for r in rows if r["set"] == split]
        subsets = [("all", part)]
        for field in ("zone", "file"):
            subsets += [(name, [r for r in part if r[field] == name])
                        for name in sorted(set(r[field] for r in part))]
        for name, group in subsets:
            valid = [r for r in group if r["occupied"] != ""]
            n = len(valid)
            for m in METHODS:
                tn, fp, fn, tp = [sum(int(r["occupied"]) == a and int(r[m]) == b for r in valid)
                                  for a in range(2) for b in range(2)]
                assert tn + fp + fn + tp == n
                result = dict(set=split, subset=name, model=m, n=n, excluded=len(group)-n,
                              correct=tn+tp, accuracy=round((tn+tp)/n, 6) if n else "",
                              F1=round(2*tp/(2*tp+fp+fn),6) if 2*tp+fp+fn else "",
                              TN=tn, FP=fp, FN=fn, TP=tp)
                results.append(result)
                if name == "all":
                    print(result)
    save("results.csv", results)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    score(predict_frames())

