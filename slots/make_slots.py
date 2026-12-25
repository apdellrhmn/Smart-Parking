"""Build one slots.json per parking lot from the PKLot XML annotations.

Run from the project root, after download_data.py:
    python slots/make_slots.py
Writes slots/pucpr.json, slots/ufpr04.json, slots/ufpr05.json.
"""
import glob
import json
import os
import xml.etree.ElementTree as ET

import cv2

RAW = os.path.join("data", "raw", "pklot")


def order_points(points):
    """Order 4 points clockwise, starting from the top-left one."""
    cx = sum(x for x, _ in points) / 4.0
    cy = sum(y for _, y in points) / 4.0
    # in image coordinates (y down), increasing atan2 angle is clockwise
    ordered = sorted(points, key=lambda p: cv2.fastAtan2(p[1] - cy, p[0] - cx))
    start = min(range(4), key=lambda i: sum(ordered[i]))
    return ordered[start:] + ordered[:start]


def read_slots(xml_path):
    """Return the slots of one XML file in the slots.json format."""
    slots = []
    for space in ET.parse(xml_path).getroot().findall("space"):
        points = [[int(p.get("x")), int(p.get("y"))]
                  for p in space.findall("contour/point")]
        if len(points) == 4:
            slots.append({"id": int(space.get("id")), "polygon": order_points(points)})
    return slots


def main():
    for lot in sorted(os.listdir(RAW)):
        files = sorted(glob.glob(os.path.join(RAW, lot, "*", "*", "*.xml")))
        if not files:
            continue
        # some frames miss a few spaces, so take the most complete one
        best = max(files, key=lambda f: len(read_slots(f)))
        height, width = cv2.imread(best[:-4] + ".jpg").shape[:2]
        out = os.path.join("slots", lot.lower() + ".json")
        with open(out, "w") as fh:
            json.dump({"image_size": [width, height], "slots": read_slots(best)}, fh)
        print("%s: %d slots" % (out, len(read_slots(best))))


if __name__ == "__main__":
    main()
