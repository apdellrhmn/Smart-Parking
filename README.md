# preprocessing/ (Member 3)

Preprocessing and augmentation shared by all models.

| file | what it does |
|---|---|
| `steps.py` | resize, blur, CLAHE, letterbox for YOLO, normalisation. Used by training and inference. |
| `augmentation.py` | albumentations pipeline for the **train** split only. |
| `dataset.py` | `ParkingCropDataset` and `make_dataloader(split)` for PyTorch. |
| `show_steps.py` | saves before/after figures to `report/figures/`. |
| `test_preprocessing.py` | quick checks (numpy and OpenCV only). |

## Usage

```bash
python -m preprocessing.test_preprocessing     # checks
python -m preprocessing.show_steps             # figures for the report
```

```python
from preprocessing.steps import preprocess_crop, prepare_for_model, letterbox
from preprocessing.dataset import make_dataloader

crop = preprocess_crop(bgr_crop)           # uint8 BGR 224x224, used by the classical model
tensor_input = prepare_for_model(bgr_crop) # float32 RGB 224x224, normalised, used by CNN / MobileNet
train_loader = make_dataloader("train", batch_size=32)
```

## Decisions to confirm with the team

- Crops are saved as JPG and read with OpenCV (BGR). The dataset converts to RGB.
- Normalisation uses ImageNet mean and std for every classification model.
- Augmentation is applied to `train` only.
