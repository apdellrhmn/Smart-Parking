# Problem Definition: Smart Parking Occupancy Detection

## Goal
Build a Computer Vision system that looks at an image of a parking lot and decides, for every parking space, whether it is **empty** or **occupied**, then reports how many spaces are available.

## Why it matters
Drivers waste time and fuel searching for a free space, which adds to traffic congestion in places like universities, malls, and hospitals. A single fixed camera with an automatic system avoids installing a sensor in every space.

## Input
- An image of a parking lot from a fixed camera.
- The coordinates of each parking space (defined once per camera in `slots.json`).

## Output
- The same image with each space colored green (empty) or red (occupied).
- A counter, for example "Available: 12 of 50".
- A per-space result (empty / occupied).

## Approach
We implement and compare two approaches:
1. **Classification per space:** crop each space and classify it with a classical method (Canny / HOG + SVM), a small CNN, and MobileNetV2 (transfer learning).
2. **Object detection:** detect cars with YOLOv8, then mark a space occupied if the IoU between a car box and the space exceeds a threshold.

## Data
Public datasets: PKLot and CNRPark+EXT (sources and licenses are listed in `DATA.md`).

## Evaluation
Accuracy, Precision, Recall, F1, Confusion Matrix (classification); mAP, Precision, Recall (YOLO); occupancy accuracy per lot; speed (FPS); cross-dataset testing.
