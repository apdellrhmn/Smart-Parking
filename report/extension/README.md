# Extended map evaluation

## What changed

The PUCPR map now contains the 100 original polygons plus 202 estimated polygons in slots/pucpr_extended.json. The numbered map id_map.jpg uses cyan for additions and orange for original spaces. These colors show map membership only. Vehicle lanes, partly visible spaces without reliable boundaries and heavily obscured corners were excluded. Several areas remain challenging, especially tree cover, small distant cars and the right curb. These coordinates are specific to the supplied fixed camera.

The trained weights are unchanged. The three classifiers use a perspective warp to a 64 x 64 square inside each added polygon followed by resizing to 224 x 224 and the existing model preprocessing. The original slots retain the original crops. For each original YOLO decision the original ROI remains intact. For added spaces the detector processes overlapping tiles at three scales, suppresses duplicates, then uses the existing IoU threshold of 0.30. The exported sample generator checks the first 100 predictions one by one for the four models on all three full PUCPR frames. The original benchmark continues to use the original layouts.

## Scope and references

The new polygons have no official occupancy labels in the supplied data. The file visual_labels.csv contains AI-assisted visual readings of the photographs recorded before running predictions. These references are provisional and may be wrong. A blank means the vehicle or space could not be read reliably. The labels use 1 for occupied and 0 for vacant. The denominators count observations of spaces across frames, not unique physical locations. Multiple observations may show the same vehicle.

| Set | Frames | Added spaces visible per frame | Scored | Excluded |
| --- | ---: | ---: | ---: | ---: |
| check | 15 | 28 | 417 | 3 |
| design | 3 | 202 | 604 | 2 |

The check images come from data/detection/images/test in the team's regrouped archive. They cover 21 September, 11 November and 20 November 2012, with five images per day. These dates are distinct from the three frames used to draw the map. Each JPEG is a 1152 x 432 crop with origin (16,160) in the 1280 x 720 frame. The test script restores the crop at this offset, fills the missing margins with zeros and considers only polygons fully within the crop. The detector has limited context near the edges. Only West A through D and Lower can be checked on these days. No estimate for the other 174 additions can be inferred from this subset.

The design images were used to lay out the polygons and select the rectification method. They show all 202 extra spaces and are provided for inspection only. Two of the frames contain very few parked vehicles. Agreement on these frames does not measure generalization. On the sunny 11 September image the CNN agrees in 190 of 200 scored added spaces, with eight false vacancies, two false occupied and two excluded. Over all three design frames it agrees in 580 of 604 cases. Do not pool the design results with the check scores or with the original archived labels.

## Separate check on 28 additional spaces

| Model | Agreement | Correct | False vacancies | False occupied |
| --- | ---: | ---: | ---: | ---: |
| CNN 32 | 95.92% | 400/417 | 6 | 11 |
| MobileNetV2 0.5 | 96.16% | 401/417 | 9 | 7 |
| HOG + SVM | 82.73% | 345/417 | 58 | 14 |
| YOLOv8n | 93.53% | 390/417 | 21 | 6 |

The check reference contains 178 occupied and 239 vacant observations. CNN 32 agrees on all 314 scored observations in the 21 left-side spaces and on 86 of 103 observations in the seven lower spaces (83.50%). All 17 disagreements are in the lower row, which is partly covered by trees. Do not generalize perfect agreement on the left to new days or new cameras. The small difference between the two neural classifiers is one decision.

## Audit and reproduce

From the Project folder, with requirements-demo.txt installed, run

    python check_extension.py
    python make_review.py
    python refresh_samples.py
    python make_demo.py

The check uses only the included frames and model files. predictions.csv contains each visual reference alongside every model decision, including excluded cases. results.csv contains overall, per-zone and per-frame summaries for each set. FN is an occupied space called free. FP is a vacant space called occupied. F1 treats occupied as positive. Undefined F1 is blank.

To verify labels independently, have two reviewers inspect the unmarked photos and numbered map before seeing the outputs. Work on a separate copy, record any changes and leave ambiguous cases blank. Re-run the scripts after updating visual_labels.csv in that copy. Regenerated CSV and HTML are authoritative for the revised labels. This note records the supplied baseline only.
