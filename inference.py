"""Model adapters shared by the demo, the benchmark and evaluation."""
from functools import lru_cache
from importlib import import_module
from pathlib import Path
import json

from slots.occupancy_logic import crop_slot, detect_in_slot_area, iou, slot_box

MODELS = {
    "mobile32": ("models.classification.predict_mobile32","models/classification/mobile32.pt"),
    "classical": ("models.classical.predict_classical", "models/classical/hog_svm.joblib"),
    "cnn32": ("models.classification.predict_small","models/classification/cnn32.pt"),
    "yolo": ("models.yolo.onnx_detector", "models/yolo/yolov8n.onnx"),
}
IOU_THRESHOLD = 0.30


def read_layout(path, frame):
    """Check the layout resolution and slot IDs."""
    layout = json.loads(Path(path).read_text(encoding="utf-8"))
    if layout["image_size"] != [frame.shape[1], frame.shape[0]]:
        raise ValueError("Use the original full image and its matching camera layout.")
    slots = layout["slots"]
    if not slots or len({s["id"] for s in slots}) != len(slots):
        raise ValueError("Layout must contain unique, non-empty slot IDs.")
    return slots


def layout_path(image_path, specified=None):
    camera = Path(image_path).stem.split("_")[0].lower()
    known = {"ufpr04", "ufpr05", "pucpr"}
    if specified:
        stem = Path(specified).stem.lower()
        if stem == "pucpr_extended":
            stem = "pucpr"
        if camera in known and stem in known and camera != stem:
            raise ValueError(f"Wrong layout for {camera}: {specified}")
        return Path(specified)
    if camera not in known:
        raise ValueError("Specify --slots for images without a camera prefix.")
    return Path("slots") / (camera + ".json")


def demo_layout(image_path, frame, specified=None, expanded=True):
    """Select the larger PUCPR map only for the live demo and CLI."""
    path = layout_path(image_path, specified)
    if expanded and path.resolve() == Path("slots/pucpr.json").resolve():
        path = path.with_name("pucpr_extended.json")
    return read_layout(path, frame)


@lru_cache(maxsize=None)
def predictor(name):
    module = import_module(MODELS[name][0])
    if name == "yolo":
        def run(frame, slots):
            # Preserve the original camera ROI even when more spaces are added.
            base = [s for s in slots if not s.get("extension")]
            extra = [s for s in slots if s.get("extension")]
            original_boxes = detect_in_slot_area(module.detect, frame, base) if base else []
            extra_boxes = module.detect_extended(frame, extra) if extra else []
            states = {}
            for slot in slots:
                boxes = extra_boxes if slot.get("extension") else original_boxes
                rect = slot_box(slot)
                occupied = any(iou(rect, box[:4]) > IOU_THRESHOLD for box in boxes)
                states[slot["id"]] = "occupied" if occupied else "empty"
            return states
    else:
        def run(frame, slots):
            return {slot["id"]: module.predict(crop_slot(frame, slot)) for slot in slots}
    return run
