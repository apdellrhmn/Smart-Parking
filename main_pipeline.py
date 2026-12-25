"""Main pipeline: image -> preprocessing -> slots -> model -> occupancy -> annotated image.

Owner: Member 1. This is a STUB with a mock model so that the GUI (Member 3) and the
other members can build against the final interface from day one.
Replace the mock part with the real models when they are ready.
"""
import argparse
import json
import cv2
import numpy as np

from slots.occupancy_logic import crop_slot

GREEN, RED = (0, 200, 0), (0, 0, 220)


def load_slots(path):
    """Read slots.json and return the list of slots."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["slots"]


def predict_slot_mock(crop_bgr, slot_id):
    """MOCK model: alternates empty/occupied. Replace with the real models."""
    return "occupied" if slot_id % 2 == 1 else "empty"


def process_frame(frame, slots, model_name="yolo"):
    """Classify every slot and draw the result.

    Returns (annotated_frame, result) as described in CONVENTIONS.md.
    """
    annotated = frame.copy()
    states = {}
    for slot in slots:
        pts = np.array(slot["polygon"], dtype=np.int32)
        crop = crop_slot(frame, slot)
        # TODO: replace with real model selected by model_name
        states[slot["id"]] = predict_slot_mock(crop, slot["id"])
        color = RED if states[slot["id"]] == "occupied" else GREEN
        cv2.polylines(annotated, [pts], True, color, 2)

    total = len(slots)
    occupied = sum(1 for s in states.values() if s == "occupied")
    result = {"slots": states, "total": total, "occupied": occupied, "empty": total - occupied}
    cv2.putText(annotated, f"Available: {result['empty']} of {total}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return annotated, result


def main():
    parser = argparse.ArgumentParser(description="Smart Parking Occupancy Detection")
    parser.add_argument("--image", required=True, help="path to input image")
    parser.add_argument("--slots", required=True, help="path to slots.json")
    parser.add_argument("--model", default="yolo", choices=["classical", "cnn", "mobilenet", "yolo"])
    parser.add_argument("--out", default="output.jpg", help="where to save the result")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(args.image)
    annotated, result = process_frame(frame, load_slots(args.slots), args.model)
    cv2.imwrite(args.out, annotated)
    print(result)


if __name__ == "__main__":
    main()
