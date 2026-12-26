# Smart Parking Occupancy Detection

The application classifies each marked space from a fixed camera, draws its status and counts available spaces. Green means available and red means occupied. The package includes trained weights, six example frames and three camera layouts. A new camera position requires a new map.

## Extended PUCPR map

The live demo opens in extended mode on PUCPR. The 100 original spaces keep their original IDs, geometry and inference. A further 202 polygons were drawn using parking markings and perspective in three full camera frames. The resulting fixed 302-space map is specific to this 1280 x 720 camera. The program does not discover parking markings in arbitrary photos. Vehicle lanes, obscured corners and unsupported edge positions are left out. The UFPR04 and UFPR05 maps are unchanged.

- Open PUCPR_Review.html in a browser for the standalone Arabic error viewer. It contains all 18 review images. Choose a model and a frame, then click a polygon. Colors on the review page describe agreement and errors. The live demo uses green for available and red for occupied.
- See report/extension/README.md for method, limitations and reproduction. The 99% CNN result in the original study only applies to the original PUCPR map. The new results reflect comparison with provisional AI visual labels.
- Reproduce the original study's demo counts by clearing Extended PUCPR. The original PDF and presentation are preserved under Original_study in the archive and describe the earlier map and timings.

## Live demo on Windows

Extract the entire archive first. In a terminal inside Project, run the following commands. Python must include Tkinter. Installation needs internet access. Inference runs offline.

    python -m pip install -r requirements-demo.txt
    python classic_app.py

On the tested Windows machine you can also double-click Start_Classic.cmd. Select the PUCPR sunny frame from 11 September 2012 at 15:16:58, keep the pucpr layout and select CNN 32. Press Analyze and then Save PNG. On the extended map the CNN predicts 152 available and 150 occupied. The original group has 33 available of 100 and the additions have 119 available of 202. With Extended PUCPR off, the CNN predicts 33 available of 100, and YOLOv8n predicts 37. These are model outputs.

For a command-line run from this folder use

    python main_pipeline.py --image data/own_samples/pucpr_sunny_2012-09-11_15-16-58.jpg --model cnn32 --out example.jpg

Append --original to use only the initial map. An explicit --slots path takes precedence over automatic selection. Other keys are classical, mobile32 and yolo. Classic.html displays saved results offline and links to the error gallery. It does not perform live inference.

Tested on Windows 11, Python 3.15, torch 2.15.0 CPU, torchvision 0.29.2, OpenCV 5.0, NumPy 2.5.4, scikit-learn 1.9.1, Pillow 13 and joblib 1.6. Load only trusted model files.

## Project map

- app.py handles the interface. main_pipeline.py draws the overlay and counts the decisions.
- inference.py validates layouts and connects the selected model. slots/occupancy_logic.py implements cropping and intersection over union.
- preprocessing/steps.py adjusts local contrast and normalizes RGB. models/ contains inference code and trained checkpoints.
- report/ holds predictions, metrics, sample outputs and examples of each CNN mistake. The original report and presentation are under Original_study.

## Sources

- PKLot, Federal University of Parana. https://web.inf.ufpr.br/vri/databases/parking-lot-database/
- YOLOv8n ONNX. https://huggingface.co/webml/yolov8n/blob/main/onnx/yolov8n.onnx
- Upstream detector. https://github.com/ultralytics/ultralytics

The team's prepared parking_data.zip is required only for retraining and reproducing the original study. All frames for the extension review are included. The regrouping manifest preserves the original folder key 2013-14-16 as an unverified identifier. The four demo models use the revised split or external pretraining. The YOLO adapter uses class IDs 2, 5 and 7 with confidence above 0.15. It runs three overlapping crops on wide, short parking areas and suppresses duplicate boxes. A slot is occupied when its bounding rectangle and a vehicle box have IoU above 0.30.

## Which numbers to present

* report/test_results.csv is the test comparison. The PUCPR rows cover exactly the same 1,500 spaces in 15 frames from three test days for all four methods. The three classifiers also have a second evaluation on all 2,520 test crops. Do not rank across different scopes. Detection uses archived parking-area JPEGs and fixed slot maps. The UFPR04 images can have a different crop, so YOLO was limited to PUCPR for the comparison.
* report/test_predictions.csv holds every test decision. Blank YOLO fields mean unscored. Occupied is positive. FN means false vacancy, FP means an empty space incorrectly blocked. Adjacent slots and frames are correlated. These numbers do not imply performance on new camera positions.
* report/timing_v5.csv measures three passes over the same six demo images per model after three warmups. Includes cropping or box assignment and excludes rendering and disk input. OMP_NUM_THREADS and MKL_NUM_THREADS are both 2. Results vary by machine.
* report/visual_review.csv records 500 AI visual suggestions from the validation date 2012-11-06. 402 disagree with archived labels. Check these against source XML and a second reviewer before any revision. They did not influence training labels or test scoring. See report/flagged_frames for context. The original labels remain in place.
* report/comparison.csv and validation.csv are development analyses only.

## Reproduction

Keep original files separate. Run the following in a fresh extracted copy, using the team's parking_data.zip as input. Model training replaces the corresponding checkpoints in this copy.

    python regroup.py parking_data.zip
    python run_review.py parking_regrouped.zip
    python train_small.py parking_regrouped.zip
    python train_mobile.py parking_regrouped.zip
    python test_fixed.py parking_regrouped.zip
    python benchmark.py --images data/own_samples --slots auto --runs 3 --out report/timing_v5.csv
    python refresh_samples.py
    python check_extension.py
    python make_review.py
    python make_demo.py

MobileNetV2 uses width multiplier 0.5 with a two-class output. Trained from scratch on 9,816 crops for 10 epochs with Adam at 0.001, batch size 128, seed 42. Its input is resized to 32 by 32 after shared preprocessing. No original classifier weights were reused. The source dataset and the original XML archive are separate from this project package.

