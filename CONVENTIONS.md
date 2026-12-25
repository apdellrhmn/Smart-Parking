# Team Conventions (agree on these on day one, change only by team decision)

## Labels
- Classification classes: `empty`, `occupied`.
- Detection class: `car` (class id 0).

## Image sizes
- Classification input: **224x224, RGB** (all classification models use this size).
- YOLO input: 640 (set via `imgsz=640`).

## Folder layout for data (owner: Member 2)
```
data/
  classification/
    train/ empty/  occupied/
    val/   empty/  occupied/
    test/  empty/  occupied/
  detection/
    images/ train/ val/ test/
    labels/ train/ val/ test/      # YOLO txt format
    data.yaml
  own_samples/                      # a few images for quick testing / GUI mock
```
Split by parking lot / day, not randomly (avoid data leakage). Large data and weights go on Google Drive, not on Git.

## slots.json format (owner: Member 4)
One file per camera/lot, coordinates in original image pixels.
Each slot has 4 points, clockwise, starting from the top-left corner.
```json
{
  "image_size": [1280, 720],
  "slots": [
    {"id": 1, "polygon": [[100, 200], [180, 200], [185, 300], [95, 300]]},
    {"id": 2, "polygon": [[190, 200], [270, 200], [275, 300], [185, 300]]}
  ]
}
```

## The shared function (owner: Member 1, used by Members 3, 4, 5, 6)
```python
process_frame(frame, slots, model_name) -> (annotated_frame, result)
```
- `frame`: BGR image (numpy array, as read by OpenCV).
- `slots`: list from `slots.json`.
- `model_name`: `"classical"`, `"cnn"`, `"mobilenet"`, or `"yolo"`.
- `annotated_frame`: image with green/red slots and the counter drawn.
- `result`:
```python
{"slots": {1: "occupied", 2: "empty"}, "total": 2, "occupied": 1, "empty": 1}
```

## Each model exposes one function
- Classification models (`predict_classical.py`, `predict_cnn.py`, `predict_mobilenet.py`): `predict(crop_bgr) -> "empty" | "occupied"`
- YOLO (`detect.py`): `detect(frame_bgr) -> list of (x1, y1, x2, y2, confidence)`

## Cropping
- Always use `slots/occupancy_logic.py`: `crop_slot` for classification, `detect_in_slot_area` for YOLO.

## Git rules
- One branch per member: `member1-pipeline`, `member2-data`, ...
- Never push directly to `main`. Open a Pull Request, Member 1 reviews and merges.
- Commit small and often, with clear messages.
- Add comments and docstrings to every function.
