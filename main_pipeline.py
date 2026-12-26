"""Run one selected parking method on a full frame."""
import argparse
import json
import cv2
import numpy as np

from inference import predictor, demo_layout

GREEN, RED = (0, 200, 0), (0, 0, 220)


def load_slots(path):
    """Read slots.json and return the list of slots."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["slots"]


def process_frame(frame, slots, model_name="yolo"):
    """Classify every slot and draw the result.

    Returns (annotated_frame, result) with per-space predictions and counts.
    """
    annotated = frame.copy()
    states = predictor(model_name)(frame, slots)
    extra = [s["id"] for s in slots if s.get("extension")]
    if len(states) != len(slots) or any(x not in {"empty", "occupied"} for x in states.values()):
        raise ValueError("Incomplete predictions")
    for slot in slots:
        pts = np.array(slot["polygon"], dtype=np.int32)
        color = RED if states[slot["id"]] == "occupied" else GREEN
        thin = slot.get("extension") and np.ptp(pts[:, 1]) < 40
        cv2.polylines(annotated, [pts], True, color, 1 if thin else 2, cv2.LINE_AA)

    total = len(slots)
    occupied = sum(1 for s in states.values() if s == "occupied")
    result = {"slots": states, "total": total, "occupied": occupied, "empty": total - occupied}
    if extra:
        free_extra = sum(states[i] == "empty" for i in extra)
        result["added"] = {"empty": free_extra, "occupied": len(extra)-free_extra,
                           "total": len(extra)}
        result["original"] = {k: result[k]-result["added"][k]
                              for k in ("empty", "occupied", "total")}
    else:
        cv2.putText(annotated, f"Available: {result['empty']} of {total}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return annotated, result


def main():
    parser = argparse.ArgumentParser(description="Smart Parking Occupancy Detection")
    parser.add_argument("--image", required=True, help="path to input image")
    parser.add_argument("--slots", help="path to slots.json")
    parser.add_argument("--model", default="cnn32", choices=["mobile32","cnn32","classical", "yolo"])
    parser.add_argument("--out", default="output.jpg", help="where to save the result")
    parser.add_argument("--original", action="store_true", help="Use the 100-space PUCPR map")
    args = parser.parse_args()
    if args.original and args.slots:
        parser.error("Choose --slots or --original")

    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(args.image)
    slots = demo_layout(args.image, frame, args.slots, expanded=not args.original and not args.slots)
    annotated, result = process_frame(frame, slots, args.model)
    if not cv2.imwrite(args.out, annotated):
        raise OSError(args.out)
    print(result)


if __name__ == "__main__":
    main()
