# Smart Parking Occupancy Detection

A Computer Vision system that marks each parking space in an image as empty or occupied and counts the available spaces.
Course: Computer Vision. See `PROBLEM_DEFINITION.md` for the full idea and `CONVENTIONS.md` for team rules and formats.

## Project structure
```
data/            datasets (not stored in Git)
preprocessing/   preprocessing and augmentation, DataLoader
demo/            Streamlit GUI
slots/           slot annotation tool, slots.json, occupancy logic
models/          classical/, classification/ (CNN + MobileNet), yolo/
evaluation/      evaluate.py, results
report/          report and slides
main_pipeline.py
```

## Setup
```bash
git clone <repo-url>
cd smart-parking
python -m venv .venv
.venv\Scripts\activate        # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Quick test (mock model)
```bash
python main_pipeline.py --image path/to/parking.jpg --slots slots/slots_example.json --model yolo
```

## Run the demo
(to be added by Member 3: `streamlit run demo/app.py`)

## Team
| Member | Role |
|--------|------|
| 1 | Team Leader: Pipeline + Classical Baseline |
| 2 | Data Collection + YOLO Format + Report |
| 3 | Preprocessing & Augmentation + GUI |
| 4 | Slot Annotation + Occupancy + Error Analysis |
| 5 | CNN + MobileNetV2 |
| 6 | YOLO + Speed Benchmark + Slides |
| 7 | Evaluation + Cross-dataset + Results |
