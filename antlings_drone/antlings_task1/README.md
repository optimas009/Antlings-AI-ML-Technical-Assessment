# Task 1 — Dataset Understanding & Preprocessing



---

## 1. Dataset

**Source.** [VisDrone2019-DET on Kaggle (banuprasadb)](https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset).
This is the **DET (image detection) subset** of the VisDrone benchmark by Tianjin University, originally released for the ICCV 2019 VisDrone Challenge. It contains static drone-captured images annotated with 10 object classes.

**Critical detail about this particular upload.** The Kaggle version is **already pre-converted to YOLO format**. Official VisDrone ships annotations as CSV (`x,y,w,h,score,class_id,truncation,occlusion`), but the files we have here are normalized YOLO lines:

```
<class_id> <x_center_norm> <y_center_norm> <w_norm> <h_norm>
```

This saves us the standard `visdrone2yolo` conversion step and means we can train with `ultralytics` directly on these labels.

## 2. Structure

```
VisDrone_Dataset/
├── visdrone.yaml                            # ready-made data config
├── VisDrone2019-DET-train/                  # 6,471 images   (labeled)
│   ├── images/
│   └── labels/
├── VisDrone2019-DET-val/                    #   548 images   (labeled)
│   ├── images/
│   └── labels/
├── VisDrone2019-DET-test-dev/               # 1,610 images   (labeled)
│   ├── images/
│   └── labels/
└── VisDrone2019-DET-test-challenge/         # 1,580 images   (UNLABELED)
    └── images/                              # held out by benchmark — no labels
```

The four-split convention is standard for the VisDrone benchmark. `test-challenge` is the held-out evaluation set: labels were never released publicly, so we **cannot use it for any metric**. We treat `test-dev` as our final test set.

## 3. Classes

Per the official Ultralytics `VisDrone.yaml`, the class IDs are:

| ID | Name | Used for assessment |
|----|------|---------------------|
| 0  | pedestrian       | **human** ✅ |
| 1  | people           | **human** ✅ |
| 2  | bicycle          | dropped |
| 3  | car              | **car** ✅ |
| 4  | van              | dropped |
| 5  | truck            | dropped |
| 6  | tricycle         | dropped |
| 7  | awning-tricycle  | dropped |
| 8  | bus              | dropped |
| 9  | motor            | dropped |

> **Why merge `pedestrian` + `people`?** VisDrone's distinction is pose-based: `pedestrian` is a person walking / standing upright, `people` is a person sitting / crouching / in a non-standard pose. For human counting they are interchangeable. The task PDF asks for "humans" — a single class is the right target.

**Downstream remap** (2-class, used in Task 2), matching the brief literally:

```
0  → human   (merged from pedestrian + people)
1  → car
```

Everything else is dropped before training. The script writes this to `outputs/visdrone_2cls.yaml`.

## 4. Preprocessing

The dataset is already YOLO-formatted, so preprocessing is minimal:

1. **Verify structure** — confirm every image has a matching label (test-challenge excluded).
2. **Class remap** — collapse 10 → 2 classes (script `--emit-remapped-labels`).
3. **Letterbox to 640×640** at training time via Albumentations (`LongestMaxSize` + `PadIfNeeded` with grey 114).
4. **No image re-encoding** — original JPGs are kept on disk and read lazily by the dataloader.

## 5. Augmentation strategy

Implemented in `scripts/augment.py` (Albumentations). The pipeline is tuned for VisDrone's specific quirks, not copied from a general-purpose YOLO recipe.

| Augmentation | Probability | Rationale |
|---|---|---|
| `HorizontalFlip` | 0.5 | Always safe — drone view has no canonical left/right. |
| `VerticalFlip` | **0.1** | Drones rotate, but most images are roughly nadir or oblique-forward. Low prob keeps a tiny amount of orientation diversity without flipping every car upside-down. |
| `Affine` (rotate ±5°, scale 0.9–1.1, translate ±5%) | 0.5 | Mild rotations only — large rotations clip the already-tiny objects. |
| `RandomBrightnessContrast` / `HueSaturationValue` / `CLAHE` | one-of, p=0.5 | The dataset has overcast, sunny, and dusk images — photometric jitter helps generalize. CLAHE specifically helps low-contrast shadows where pedestrians sit. |
| `GaussianBlur` / `MotionBlur` | one-of, p=0.15 | Drones move; mild motion blur is realistic and improves robustness. |
| `ImageCompression` | 0.2 | The Kaggle JPGs already have compression artifacts — a small extra dose helps the model not over-fit to clean edges. |
| **Mosaic + MixUp** | (in Task 2) | Handled by Ultralytics trainer, not Albumentations. Mosaic is *especially* useful here because it densifies small-object samples per batch. |

**`min_visibility=0.3`** on bbox params: after a crop or rotation, if a box is clipped to less than 30% of its original area, drop it. Crucial for VisDrone — tiny boxes vanish to a few pixels and become noisy labels.

## 6. Challenges noticed in the dataset

These are the failure modes that will dominate Task 2 and Task 3.

### 6.1 Tiny objects
Median bounding-box area is **far below the COCO "small" threshold (32×32 px²)**. A large fraction of pedestrians are 8–15 px tall. Standard YOLO anchors / strides are tuned for medium-large COCO objects and **systematically miss the smallest VisDrone targets**. Mitigations: (a) train at higher input resolution (1280 instead of 640 in final runs), (b) enable mosaic + copy-paste, (c) use a P2 detection head if compute allows.

See `outputs/bbox_size_distribution.png`.

### 6.2 Extreme density / occlusion
A single VisDrone image can have **300–500 annotated objects**. Median is ~30. Implications:
- **NMS becomes a hot path** — default IoU threshold of 0.7 often suppresses valid neighbors. Lower it to ~0.5 for dense classes.
- **Counting via raw detection count is noisy** — duplicates from overlapping anchors and partial occlusion both bias the count. Counting accuracy will be the main quality lever in Task 3.

See `outputs/objects_per_image.png` and the "crowded scene" panel in `outputs/challenges_panel.png`.

### 6.3 Severe class imbalance
`car` and `pedestrian` together account for the majority of instances. `awning-tricycle` is two orders of magnitude rarer. For the binary human-vs-car formulation we're using, this *helps* — both target classes are well-represented. For the original 10-class problem it would require class-weighted loss.

See `outputs/class_distribution.png` (log scale).

### 6.4 Variable resolution
Images range roughly 1400×800 → 2000×1500. Direct training at native resolution is GPU-prohibitive; letterboxing to 640 throws away most of the small-object signal. The compromise is **640 for fast iteration, 1280 for the final reported metrics**.

### 6.5 Domain quirks
- **Camera angle drifts** between near-nadir (top-down) and forward-oblique within the same split — same class looks very different.
- **Ignored regions** — the original VisDrone CSV had a "ignored" class (CSV col 4 = 0); the YOLO-converted version in our Kaggle dump has already dropped these, which is good.
- **No semantic gap between `pedestrian` and `people` for our task** — handled by the class remap.

### 6.6 `test-challenge` has no labels
A naive `glob('**/labels')` will return empty for this split. The verification step in `task1_eda.py` flags this explicitly so we don't accidentally try to evaluate on it.

## 7. Sample visualizations

All written to `outputs/`:

| File | Content |
|---|---|
| `sample_grid.png` | 9 random train images with all GT boxes overlaid |
| `class_distribution.png` | Per-class instance counts across splits (log scale) |
| `bbox_size_distribution.png` | Area histogram + COCO small/medium/large breakdown |
| `objects_per_image.png` | Object-density distribution (shows how dense the scenes get) |
| `challenges_panel.png` | Three hand-picked images showing crowding, tiny objects, and human density |
| `stats_summary.json` | Machine-readable summary of all the numbers above |
| `visdrone_2cls.yaml` | (with `--emit-remapped-labels`) data yaml for Task 2 |

## 8. How to run

```bash
# from antlings_task1/
pip install -r requirements.txt

# EDA only — assumes the dataset is at D:/VisDrone_Dataset (or one of the
# fallbacks in CANDIDATE_ROOTS inside the script)
python scripts/task1_eda.py

# If you don't have the dataset locally yet:
python scripts/task1_eda.py --download           # needs kaggle.json

# Also write the 2-class labels for Task 2:
python scripts/task1_eda.py --emit-remapped-labels

# Quick smoke run on a few hundred images per split:
python scripts/task1_eda.py --max-imgs 200
```

## 9. What this sets up for Task 2

- `visdrone_2cls.yaml` — drop-in data config for `yolo train`.
- `labels_2cls/` directories — already remapped to {human, car}, everything else dropped.
- `augment.py` — augmentation pipeline ready to plug into a custom dataloader (or to inform the trainer's hyp file).
- Concrete numbers (class counts, size distribution, density) in `stats_summary.json` to inform hyperparameter choices: higher imgsz, lower NMS-IoU, mosaic on.
