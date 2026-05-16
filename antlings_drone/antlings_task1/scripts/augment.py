"""
Preprocessing + augmentation pipeline for VisDrone-DET.

Design notes
------------
VisDrone is *not* a typical COCO-style dataset:
  - Most objects are SMALL (< 32×32 px on the original image).
  - Images are HIGH-RES (≈ 1400–2000 px wide).
  - Scenes are DENSE (median ~30–40 boxes, max ~500+).
  - Camera is always TOP-DOWN / oblique — there's no canonical "ground plane",
    so horizontal flips are safe but vertical flips can flip-orient cars and
    rarely match real-world drone perspectives. We allow them anyway because
    drones do rotate freely. Vertical flip prob is kept low.

What we do
----------
Train-time:
  • LongestMaxSize → resize keeping aspect (target 1280, downsampled to 640
    by the model loader for speed; can bump to 1280 for final runs)
  • PadIfNeeded   → letterbox so YOLO sees square input
  • Geometric:    HorizontalFlip(p=0.5), VerticalFlip(p=0.1),
                  Affine(rotate=±5°, scale=0.9–1.1, translate=±5%, p=0.5)
  • Photometric:  RandomBrightnessContrast, HueSaturationValue, CLAHE
                  → covers day / overcast / dusk variation in the dataset.
  • Mosaic / MixUp are handled inside the Ultralytics trainer in Task 2;
    we don't reimplement them here.
  • min_visibility=0.3 in bbox params → discards boxes that are clipped to
    less than 30% of their original area by a crop or rotation. Important
    for small drone objects, which vanish quickly.

Val / Test:
  • LongestMaxSize + PadIfNeeded only. No augmentation.

Usage
-----
    from augment import build_train_tf, build_val_tf

    tf = build_train_tf(imgsz=640)
    out = tf(image=img_np, bboxes=boxes_xywhn, class_labels=cls_list)
    aug_img      = out["image"]
    aug_bboxes   = out["bboxes"]       # still YOLO xywh normalized
    aug_classes  = out["class_labels"]
"""

from __future__ import annotations

import albumentations as A


def build_train_tf(imgsz: int = 640) -> A.Compose:
    return A.Compose(
        [
            A.LongestMaxSize(max_size=imgsz, interpolation=1),
            A.PadIfNeeded(
                min_height=imgsz, min_width=imgsz,
                border_mode=0, value=(114, 114, 114),  # YOLO grey letterbox
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Affine(
                rotate=(-5, 5),
                scale=(0.9, 1.1),
                translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                p=0.5,
                fit_output=False,
                keep_ratio=True,
                mode=0,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(
                        brightness_limit=0.2, contrast_limit=0.2, p=1.0,
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=10,
                        sat_shift_limit=20,
                        val_shift_limit=15,
                        p=1.0,
                    ),
                    A.CLAHE(clip_limit=2.0, p=1.0),
                ],
                p=0.5,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MotionBlur(blur_limit=5, p=1.0),  # drones move; mild blur is realistic
                ],
                p=0.15,
            ),
            A.ImageCompression(quality_lower=70, quality_upper=95, p=0.2),
        ],
        bbox_params=A.BboxParams(
            format="yolo",            # x_center, y_center, w, h, normalized
            label_fields=["class_labels"],
            min_visibility=0.3,
            min_area=4.0,             # px² post-resize — drops sub-pixel boxes
        ),
    )


def build_val_tf(imgsz: int = 640) -> A.Compose:
    return A.Compose(
        [
            A.LongestMaxSize(max_size=imgsz, interpolation=1),
            A.PadIfNeeded(
                min_height=imgsz, min_width=imgsz,
                border_mode=0, value=(114, 114, 114),
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.0,
        ),
    )
