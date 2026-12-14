"""Augmentation for the TRAIN split only (owner: Member 3).

Augmentation makes the training pictures harder and more varied (lighting,
shadows, small rotations, noise), so the model learns to ignore them instead of
memorising the exact pictures. Val and test are never augmented: they must
show what the real camera shows.

Needs albumentations (already in requirements.txt).
"""
import cv2
import albumentations as A


def build_train_augmentation():
    """Return an albumentations pipeline. Call it as aug(image=rgb_uint8)["image"]."""
    return A.Compose([
        A.RandomBrightnessContrast(p=0.7),      # sunny vs cloudy light
        A.HorizontalFlip(p=0.5),                # a car is still a car when mirrored
        A.Rotate(limit=5, border_mode=cv2.BORDER_REFLECT_101, p=0.3),  # small camera tilt
        A.Perspective(scale=(0.02, 0.05), p=0.2),  # small viewpoint change
        A.RandomShadow(p=0.3),                  # tree and building shadows
        A.RandomFog(p=0.1),                     # haze / rain
        A.GaussNoise(p=0.2),                    # sensor noise
    ])
