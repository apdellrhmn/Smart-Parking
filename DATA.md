# Dataset

Owner: Member 2 (Data Collection + YOLO Format + Report).
Everything in this file is produced by three scripts:

```bash
python download_data.py       # downloads the raw data into data/raw/ (~15 min, 5.5 GB)
python prepare_dataset.py     # builds data/classification, data/detection, data/cross_dataset
python analyze_data.py        # writes the figures to report/figures/
```

The data itself is not in Git (see `.gitignore`). `data/` goes to Google Drive,
the scripts go to the repo so anybody can rebuild the same folders.

## 1. Which datasets and why

| dataset | what it gives us | how we use it |
|---|---|---|
| **PKLot** | full parking lot pictures, 1280x720, each picture comes with an XML file that gives the polygon of every parking space and whether it is occupied | the main dataset: classification crops + YOLO detection labels |
| **CNRPark+EXT** | one small picture (150x150) per parking space, already labelled | independent test set for the cross-dataset experiment |

We chose PKLot because it is the only public set we found where the annotation
is per parking space and not only per picture. That means one download gives us
both formats the project needs: a crop per space (classification) and a box per
occupied space (detection). It also covers three different parking lots and the
three weather conditions the project asks about.

CNRPark+EXT comes from another country, another camera and another point of
view, so a model trained on PKLot and tested on it shows how well the model
generalises. That is the cross-dataset test of Member 7.

## 2. Sources and licenses

**PKLot** (Universidade Federal do Parana, Vision, Robotics and Imaging lab)
- 12,417 images, 1280x720, three parking lots: `PUCPR` (parking 1a),
  `UFPR04` (parking 1b) and `UFPR05` (parking 2), each in Sunny, Cloudy and
  Rainy days. Every image has an XML file with the contour of each space and
  `occupied="0"` or `occupied="1"`.
- page: https://web.inf.ufpr.br/vri/databases/parking-lot-database/
- archive: https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz (4.9 GB)
- license: **Creative Commons Attribution 4.0 (CC BY 4.0)**
- citation: Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich,
  A. *PKLot, a robust dataset for parking lot classification.* Expert Systems
  with Applications, 42(11):4937-4949, 2015.

**CNRPark+EXT** (National Research Council of Italy, Pisa)
- patches of single parking spaces, 150x150. CNRPark uses cameras A and B,
  CNR-EXT uses cameras 1 to 9 over about six months.
- page: http://cnrpark.it/
- files: `CNRPark+EXT.csv` (label of every patch), `CNRPark-Patches-150x150.zip`
  (12,584 patches), `CNR-EXT-Patches-150x150.zip` (145,216 patches).
  They are hosted at https://github.com/fabiocarrara/deep-parking/releases
- license: **Open Data Commons Open Database License (ODbL) v1.0**
- citations: Amato, G., Carrara, F., Falchi, F., Gennaro, C., Vairo, C.
  *Car parking occupancy detection using smart camera networks and deep
  learning.* IEEE ISCC 2016. And Amato et al., *Deep learning for decentralized
  parking lot occupancy detection*, Expert Systems with Applications 72, 2017.

## 3. What we actually downloaded (a subset)

The full PKLot archive is 4.9 GB and contains about 695,000 space crops, and
CNR-EXT has 145,000 patches. That is far more than a course project needs, and
most of the pictures of one day are five minutes apart and look almost the
same. So `download_data.py` keeps a part of both:

- **PKLot**: 9 groups (3 lots x 3 weather), **6 days per group**, up to **30
  frames per day** with their XML files. The frames are picked evenly over the
  day (early morning to evening) and the days are picked evenly over the
  recording period. Result: **1,558 frames**.
- **CNRPark+EXT**: all **12,584 CNRPark patches** (cameras A and B) with the
  CSV file, and a **3,000 patch sample** of CNR-EXT taken evenly over the
  archive. The full CNR-EXT set stays available if we need more later.

Sizes on disk:

| folder | size |
|---|---|
| `data/raw/pklot` (1,558 frames + 1,558 XML) | 515 MB |
| `data/raw/cnrpark_ext` (patches + CSV) | 85 MB |
| `data/classification` (14,856 crops, 224x224) | 167 MB |
| `data/detection` (1,558 images + labels) | 293 MB |
| `data/cross_dataset` (15,584 crops, 224x224) | 156 MB |
| `data/own_samples` (6 full frames) | 2 MB |

The archives themselves (`data/raw/_downloads`, 5.1 GB) can be deleted after
the first run: `python download_data.py --clean`.

## 4. Folder structure

Same as `CONVENTIONS.md`:

```
data/
  classification/
    train/ empty/  occupied/      9,856 crops
    val/   empty/  occupied/      2,520 crops
    test/  empty/  occupied/      2,480 crops
  detection/
    images/ train/ val/ test/     1,558 jpg
    labels/ train/ val/ test/     1,558 txt (YOLO, class 0 = car)
    data.yaml
  cross_dataset/                  extra, for the cross-dataset test (Member 7)
    cnrpark/ empty/ occupied/     12,584 crops
    cnr_ext/ empty/ occupied/      3,000 crops
  own_samples/                    6 full frames for the GUI
  splits/split_by_day.csv         which day went to which split
  analysis/dataset_stats.json     the numbers below, as json
  raw/                            the downloaded files (not needed after the build)
```

## 5. How the labels are made

**Classification crops.** For every annotated space we cut a rectangle around
its polygon, add a 4% margin, resize to **224x224 RGB** (the size in
`CONVENTIONS.md`) and save it as JPEG quality 92. The label comes from the XML
attribute: `occupied="0"` goes to `empty/`, `occupied="1"` goes to
`occupied/`. The file name keeps the origin of the crop:

```
ufpr04_rainy_2013-01-17_12-40-07_s023.jpg
  lot   weather  day        time    space id
```

**Detection labels.** One txt per frame in YOLO format
(`class cx cy w h`, all normalised to 0..1). Only occupied spaces are written,
because the model only has to learn cars. Class id 0, name `car`, as agreed in
`CONVENTIONS.md`. `data/detection/data.yaml` points to `images/train` and so
on, relative to the yaml file, and training uses `imgsz=640`.

**Cropping the frames to the annotated area.** PKLot labels only one part of
the picture. In the rest of the image there are cars that are not annotated
(a second row of the same lot, the neighbouring lot), and if we train on the
whole 1280x720 frame the model learns those cars as background. So each frame
is cropped to the box that contains all the labelled spaces plus 15 pixels, and
the boxes are recalculated inside the crop. A few unlabelled cars are still
visible in a corner of some frames; they are outside the spaces we measure and
we left them, because cutting them out by hand is not possible for 1,558
frames.

Note that the box of an occupied space is the parking space itself, so it is a
bit larger than the car inside it (the average box covers 0.8% of the image).
For occupancy this is what we want, because Member 4 compares these boxes with
the slots by IoU.

## 6. The split (70 / 15 / 15, by lot and day)

A random split would leak: frames of the same day are five minutes apart, so
the same car, the same shadows and the same weather appear in train and in
test, and the accuracy we measure would be fake. Splitting by day prevents
this. The three parking lots (and their fixed cameras) do appear in all three
splits, so the PKLot test set measures performance on **known lots on new
days**. Generalisation to a new lot and camera is measured separately with
CNRPark+EXT.

So the unit of the split is **one day of one parking lot in one weather
condition**, and all the frames of a day go to the same split. Per group (lot,
weather) the six days are shuffled with a fixed seed (`random.seed(42)`) and
then split **4 days train / 1 day val / 1 day test**, which gives about 70 /
15 / 15. Every lot and every weather condition is in the three splits, so no
split is "all rainy" or "only PUCPR".

| group | train days | val days | test days |
|---|---|---|---|
| PUCPR Sunny / Cloudy / Rainy | 4 / 4 / 4 | 1 / 1 / 1 | 1 / 1 / 1 |
| UFPR04 Sunny / Cloudy / Rainy | 4 / 4 / 4 | 1 / 1 / 1 | 1 / 1 / 1 |
| UFPR05 Sunny / Cloudy / Rainy | 4 / 4 / 4 | 1 / 1 / 1 | 1 / 1 / 1 |
| **total** | **36 days** | **9 days** | **9 days** |

What that gives:

| split | detection frames | car boxes | classification crops | share of crops |
|---|---|---|---|---|
| train | 1,032 | 29,337 | 9,856 | 66.3% |
| val | 270 | 7,117 | 2,520 | 17.0% |
| test | 256 | 7,892 | 2,480 | 16.7% |
| total | 1,558 | 44,346 | 14,856 | 100% |

The exact day list is in `data/splits/split_by_day.csv` so the report and the
other members can check it.

## 7. Statistics

**Classification crops: 14,856 (7,728 empty, 7,128 occupied)**

| split | empty | occupied | total | occupied / empty |
|---|---|---|---|---|
| train | 5,095 | 4,761 | 9,856 | 0.93 |
| val | 1,452 | 1,068 | 2,520 | 0.74 |
| test | 1,181 | 1,299 | 2,480 | 1.10 |
| total | 7,728 | 7,128 | 14,856 | 0.92 |

Crops per weather: sunny 5,040, cloudy 5,000, rainy 4,816.
Crops per lot: PUCPR 8,900, UFPR05 3,520, UFPR04 2,436.

**Detection set: 1,558 frames, 44,346 car boxes**

| | frames | car boxes |
|---|---|---|
| sunny | 537 | 17,232 |
| cloudy | 528 | 11,732 |
| rainy | 493 | 15,382 |
| PUCPR | 534 | 24,189 |
| UFPR04 | 503 | 7,619 |
| UFPR05 | 521 | 12,538 |

Cars in one frame: minimum 0, mean 28.5, maximum 100. 249 frames (16%) have no
car at all, they are early morning frames of a lot that is still empty; we kept
them as background images, which helps the model to not invent boxes.

**Cross-dataset sets**: CNRPark 4,182 empty / 8,402 occupied, CNR-EXT 1,368
empty / 1,632 occupied.

Figures (in `report/figures/`, written by `analyze_data.py`):

- `dataset_class_balance.png` empty vs occupied per split
- `dataset_weather_lot.png` frames per weather (stacked by lot) and crops per weather
- `dataset_cars_per_frame.png` how many cars are labelled in one frame
- `dataset_box_area.png` size of the car boxes
- `dataset_cross_dataset.png` the two cross-dataset test sets

## 8. Class imbalance

The classification set is almost balanced (7,728 empty against 7,128 occupied,
ratio 0.92), so we did not need to resample it for training. The small
differences between splits are natural: a test day can be a busy day.

Two imbalances are worth knowing:

1. **Per lot.** PUCPR gives 60% of the crops and UFPR04 only 16%, because
   UFPR04 has 28 spaces per frame and PUCPR has 100. A model can therefore be
   better on PUCPR than on UFPR04. If Member 5 wants to check this, the file
   names make it easy to build a per-lot test.
2. **Cross-dataset set.** CNRPark has twice as many occupied patches as empty
   ones (ratio 0.50), so on that test set accuracy alone is misleading and
   Member 7 should report precision, recall and F1 per class.

If a model overfits to `occupied`, `prepare_dataset.py --balance` removes
random crops of the majority class from the train split only (the val and test
splits are never touched).

## 9. Running it again

| command | what it does | time | disk |
|---|---|---|---|
| `python download_data.py` | downloads both datasets and keeps the subset | 10-20 min (depends on the connection) | 5.5 GB, then 0.6 GB after `--clean` |
| `python prepare_dataset.py` | builds the three data folders, the yaml and the split csv | about 15 s | 0.6 GB |
| `python analyze_data.py` | checks the labels and draws the figures | a few seconds | a few hundred KB |

`download_data.py` can be stopped and started again: the archive continues from
where it stopped and the frames that were already extracted are skipped. The
list of files inside the PKLot archive is cached in
`data/raw/_downloads/pklot_files.json`, so the second run does not scan 4.9 GB
again.

## 10. Notes and known problems

- One PKLot folder is called `2013-14-16` (month 14). It is a typo in the
  dataset, not in our code, and we kept the name as it is.
- UFPR04 was recorded with two different zoom levels, so its frames are not all
  the same size after the crop (848x640 and 1024x672 for example). YOLO
  resizes to 640 anyway.
- Rainy days are fewer in the original dataset, so some rainy days give 4 crop
  frames instead of 5.
- The images in `data/detection/images` are the cropped frames, so their pixel
  coordinates are not the original 1280x720 coordinates. The full frames are in
  `data/own_samples` and in `data/raw/pklot`.
- `data/cross_dataset` is an addition to `CONVENTIONS.md`. The team needs one
  test set per source for the cross-dataset experiment of Member 7; it does not
  change the folders the other members use.

## 11. References

1. P. Almeida, L. S. Oliveira, E. Silva Jr, A. Britto Jr, A. Koerich. PKLot, a
   robust dataset for parking lot classification. Expert Systems with
   Applications, 42(11):4937-4949, 2015.
2. G. Amato, F. Carrara, F. Falchi, C. Gennaro, C. Vairo. Car parking occupancy
   detection using smart camera networks and deep learning. IEEE ISCC, 2016.
3. G. Amato, F. Carrara, F. Falchi, C. Gennaro, C. Meghini, C. Vairo. Deep
   learning for decentralized parking lot occupancy detection. Expert Systems
   with Applications, 72:327-334, 2017.
4. J. Redmon, A. Farhadi. YOLOv3: an incremental improvement. arXiv:1804.02767,
   2018. (format of the label files)
