# Smart Parking | Full scene

Extract the complete ZIP. The portable gallery in Demo.html works offline without Python. It includes 273 distinct real PKLot JPEGs, consisting of six full images and 267 cropped test images from the team's regrouped archive. The cropped images contain different fields of view. Test days and nearby frames are correlated.

## Live viewer

Install Python with Tk and the dependencies on the target machine. Run the following from Project, or double-click Start_Demo.cmd after installing the dependencies.

    python -m pip install -r requirements-demo.txt
    python app.py

Select an image or filter by weather or camera. The first view shows predictions saved by the current pipeline. Click Analyze to recompute using the actual image. Open photo runs live automatically. Wheel zoom and drag to inspect details. Hover over a space to see two model scores, which are not calibrated probabilities. Save PNG exports the selected view at the input resolution.

- Combined shows mapped spaces in green (free), red (occupied) and amber (needs review), plus unassigned vehicle detections in cyan. Violet outlines mark possible vehicles at unlined curbs indicated by the classifiers. Those hints are outside both counts.
- Vehicles draws all retained YOLO vehicle boxes, including vehicles on roads. Boxes indicate detections, not unique registered vehicles or legal parking spaces. Some cars can be missed or detected twice. The model classes include cars, buses and trucks.
- Spaces shows only calibrated spaces. Free + occupied + review equals the number of spaces. A space under heavy tree cover is held for review unless the evidence supports occupancy.
- Original shows the raw photo. A lane or a hidden area with no reliable visible markings is not automatically assumed to be a free space.

## New cameras and custom layouts

Known image fingerprints select only the map, never occupancy. Otherwise camera.py aligns a known view by matching SIFT features and rejecting inconsistent homographies. Always check the fit. A camera shift, a different crop or a scene with few features may defeat automatic registration. If a fitted map is unsuitable, use Edit spaces and Clear to replace it.

An unfamiliar photo still goes through the full vehicle detector. A separate heuristic looks for repeated white or yellow painted dividers. Amber proposals are unconfirmed. It may find none and may confuse other markings with parking lines. No availability count is issued without a map. To confirm or correct a map, select Edit spaces. Add line suggestions optionally brings the detected candidates into the editor. Right-click to remove a polygon. Click four corners around a row in perimeter order. The first edge must span the entire row. Enter its number of spaces or 1 for an individual bay. Undo reverses the last draft change. Apply & analyze recomputes occupancy. Save map writes a reusable JSON layout. Load map expects the same resolution and camera pose. Avoid moving the camera after calibration.

For CLI analysis with PNG and per-space JSON output, run

    python analyze_photo.py data/own_samples/ufpr04_sunny_2012-12-07_17-12-25.jpg --out parking.png
    python analyze_photo.py my_photo.jpg --map my_camera.json --out result.png

## Implementation

- scan.py uses the bundled YOLOv8n ONNX model at whole-frame and overlapping tile scales, plus a horizontally flipped contrast-enhanced pass. It merges overlaps and removes weak isolated detections. This is CPU inference. First load can take longer.
- wide.py combines the original CNN 32 and MobileNetV2 0.5 checkpoints with one-to-one box assignment. It uses a weighted classifier score, 0.62 for CNN and 0.38 for MobileNet. The rules and confidence thresholds are heuristics. Weights were not retrained for this release. Additional spaces and likely occlusion are recorded separately. The PUCPR map also masks a visible physical traffic island. Some fixed, unmarked curb regions are checked for vehicle-like appearance without adding to capacity.
- slots/wide contains separate full and cropped maps. PUCPR has 302 full-frame spaces and 128 fully visible in the supplied crop. UFPR04 has 43 full-frame spaces. The alternative UFPR04 view uses 28 polygons fitted to the calibration boxes observed on the validation day plus five manually estimated spaces. UFPR05 has 41 mapped spaces in its supplied crop. The UFPR05 full map is retained for similarly posed images, but no full UFPR05 sample was supplied. The added boundaries are estimates. The reference images in data/references are from validation, separate from the test gallery.
- build_gallery.py computes the saved predictions from the JPEGs without using occupancy labels. evaluate_wide.py reads the evaluation labels only after predictions have been generated. The comparison is not a blind external certification. The camera layouts were checked against the available imagery and the team labels may contain noise.

## Reproduction and evidence

Run from Project. These commands replace only the generated gallery outputs in this copy.

    python app.py --check
    python build_gallery.py
    python evaluate_wide.py
    python make_gallery.py

The test labels were copied from the supplied detection archive. They describe occupied mapped spaces and are matched to the original slot rectangles by IoU. Remaining original slots are taken as vacant. report/wide/test_by_slot.csv contains each comparison. Results exclude all added spaces and road vehicles. Images are from three known cameras. They do not establish performance on arbitrary new parking lots.

| Camera | Frames | Labeled decisions | Correct | Review | False free | False busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PUCPR | 90 | 9000 | 8908 | 81 | 5 | 6 |
| UFPR04 | 87 | 2436 | 2411 | 18 | 0 | 7 |
| UFPR05 | 90 | 3600 | 3380 | 70 | 5 | 145 |
| All | 267 | 15036 | 14699 | 169 | 10 | 158 |

The pipeline answered 14,867 out of 15,036 cases (98.88% coverage). Agreement on answered cases is 98.87%. Counting review cases in the denominator, 97.76% of all labeled decisions were correct. Most false occupied calls occurred on UFPR05. No independent reference exists here for all additional spaces or all vehicles. Vehicle recall, new-camera accuracy and the accuracy of suggested painted rows remain unmeasured.

## Original experiments

Start_Classic.cmd opens the earlier four-method comparison. Classic.html, PUCPR_Review.html and Classic_README.md are earlier results with different scopes. The PDF and slides in Original_study cover the earlier study. The main_pipeline.py CLI and original benchmarks remain for reproducibility. To use this release's full-scene pipeline, run app.py or analyze_photo.py.

Original data and model sources are listed in Classic_README.md. The input archive was the team's PKLot preparation.
