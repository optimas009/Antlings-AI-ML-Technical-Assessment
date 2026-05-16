# Task 2 — Model Training

> Antlings AI/ML Internship — Drone Human Detection & Counting System

## TL;DR

- **Model:** Ultralytics **YOLO26-L** with a **P2 detection head** (`yolo26l-p2.yaml`)
- **Warm start:** COCO-pretrained `yolo26l.pt` (backbone + neck), P2 head trained from scratch
- **Data:** VisDrone2019-DET, remapped to 2 classes (human, car) by Task 1
- **Strategy:** two-stage fine-tune — warmup at 960×960 then high-res polish at 1280×1280
- **Hardware target:** RTX 3090 Ti (24 GB), ~7–9 h total
- **Output:** `runs/detect/visdrone_yolo26l_p2_stage2/weights/best.pt` ← feeds Task 3

---

## Why this model

The PDF gives a menu: YOLO / Faster R-CNN / SSD / RT-DETR / similar. The right answer depends on what we actually need to *win* on:

1. **Tiny objects.** Task 1's EDA showed the median bbox area is far below the COCO "small" cutoff (32×32 px²). Pedestrians can be 8–15 px tall.
2. **Dense scenes.** Median ~30 objects/image, max 500+.
3. **A real GPU budget** (3090 Ti, 24 GB).

YOLO26 (Sep 2025) is the latest Ultralytics release. Two of its three headline features are aimed at exactly the problems above:

- **ProgLoss + STAL** — Progressive Loss Balancing and Small-Target-Aware Label Assignment. The Ultralytics docs and the YOLO26 arXiv paper name-drop "drone" and "aerial" applications as the design target for these losses.
- **NMS-free end-to-end inference** — useful for counting (no duplicate-suppression sensitivity).
- MuSGD optimizer — stable training, fast convergence.

YOLO26 also ships a **P2 architecture variant** (`yolo26l-p2.yaml`) that adds a 4× downsampled detection head — exactly the high-resolution feature map you need to detect 10-px humans at imgsz=1280.

I considered the alternatives:

| Option | Why I didn't pick it |
|---|---|
| YOLO11-L + P2 | Solid baseline, but YOLO26 explicitly improves small-object recall on aerial data over YOLO11 with ProgLoss+STAL. Same compute, strictly worse expected mAP. |
| RT-DETR | DETR family converges slower, eats more VRAM at 1280, and recent benchmarks put it behind YOLO26 on edge-comparable accuracy. Not worth 2× train time. |
| Faster R-CNN | Two-stage; slower per-image, and torchvision's recipe doesn't fight the tiny-object problem nearly as well. Mostly chosen for safety, not performance. |
| SSD | Old. No reason to use it in 2026 unless you're targeting a fixed embedded chip. |
| RF-DETR | Beats YOLO26 on some benchmarks but immature tooling, no native P2 variant, heavier integration work for an internship deliverable. |

YOLO26-L+P2 is the choice with the highest ceiling for our compute budget.

## Two-stage training

| Stage | imgsz | batch | epochs | lr0 | mosaic | rationale |
|---|---|---|---|---|---|---|
| 1 (warmup) | 960  | 16 | 60 | 0.01  | 1.0 | Get the P2 head + neck aligned to drone domain. Mosaic on full blast — densifies small-object samples per batch, which is what VisDrone needs. |
| 2 (polish) | 1280 | 8  | 40 | 0.001 | 0.5 | Native-res small-object polish. Cooler augmentations because the model is already strong. Cosine LR, low warmup, mosaic disabled for the last 15 epochs. |

Both stages use AMP (mixed precision) — required to fit batch=16 at 960 and batch=8 at 1280 on 24 GB VRAM.

Could we just train at 1280 from epoch 0? Yes, but:
- batch shrinks to ~6, which hurts BN/optim stats early in training
- the P2 head starts from random; giving it a wider loss landscape (lower res, more mosaic variety) helps it find a good basin before we ask it to do fine-grained small-object work

This pattern (low-res warmup → high-res finetune) is standard in the small-object detection literature (e.g. SDD-YOLO, March 2026, used a similar recipe).

## Augmentation choices

Ultralytics' built-in augmentations are tuned to work with the YOLO loss, so we use those rather than wrapping Albumentations around the dataloader. The Task 1 `augment.py` stays as a reference implementation but isn't called during training.

Key VisDrone-specific tweaks:

- `flipud=0.0` — no vertical flip. Drone view is mostly nadir/oblique-forward; vertical-flipped cars don't match real distributions.
- `degrees=5.0` (stage 1) → `3.0` (stage 2) — only mild rotations. Larger ones clip tiny objects out of the frame entirely.
- `mosaic=1.0` (stage 1) — every image is a mosaic of 4. This is the single biggest help for small-object density. Disabled for the last 10 epochs (`close_mosaic=10`) so the model sees clean images during convergence.
- `copy_paste=0.1` — paste a few humans from other images into the current one. Mild but free recall.

## How to run

### 1. Prerequisites

```bash
# from antlings_task2/
pip install -r requirements.txt
# Make sure Task 1 was run with --emit-remapped-labels so labels_2cls/ exists.
```

### 2. Swap in the 2-class labels

```bash
python scripts/prepare_dataset.py --root D:/VisDrone_Dataset
```

This renames `labels/` → `labels_10cls/` and copies `labels_2cls/` into `labels/` for each split. Running it again is **safe** — it detects the swap is already done. To undo: `--restore`.

### 3. Train

```bash
# Full two-stage run (~7-9h on a 3090 Ti)
python scripts/train.py --data configs/visdrone_2cls.yaml --device 0

# Run only stage 1 (~4h, gets a usable model)
python scripts/train.py --skip-stage2

# Already ran stage 1? Resume from its best.pt for stage 2:
python scripts/train.py --skip-stage1

# Smaller GPU? Reduce batches:
python scripts/train.py --stage1-batch 8 --stage2-batch 4

# Already have weights? Skip training entirely, just validate on test-dev:
python scripts/train.py --validate-only runs/detect/visdrone_yolo26l_p2_stage2/weights/best.pt
```

### 4. Sample predictions

```bash
python scripts/sample_predictions.py \
    --weights runs/detect/visdrone_yolo26l_p2_stage2/weights/best.pt \
    --root D:/VisDrone_Dataset --split val --n 9 --imgsz 1280
```

Writes `sample_predictions.png` — a side-by-side grid of (GT | model prediction) on 9 random val images, with per-image human/car counts in each title. This is the deliverable for "show sample predictions/results".

## Expected outputs

```
runs/detect/
├── visdrone_yolo26l_p2_stage1/
│   ├── weights/{best,last}.pt
│   ├── results.png            ← training curves
│   ├── confusion_matrix.png
│   ├── val_batch*.jpg         ← Ultralytics val visualizations
│   └── ...
├── visdrone_yolo26l_p2_stage2/
│   └── ... (same structure, this is the final model)
├── visdrone_yolo26l_p2_final_val_std/
│   └── ... (test-dev metrics, standard inference)
└── visdrone_yolo26l_p2_final_val_tta/
    └── ... (test-dev metrics, with test-time augmentation)
```

## Expected metrics

These are rough targets, not promises — actual numbers depend on training stochasticity:

| Metric | Expected range |
|---|---|
| mAP@0.5 (val) | 0.50 – 0.65 |
| mAP@0.5:0.95 (val) | 0.30 – 0.40 |
| mAP@0.5 (test-dev, with TTA) | 0.55 – 0.70 |
| Human (class 0) recall @ 0.5 | 0.55 – 0.70 |
| Car (class 1) recall @ 0.5 | 0.65 – 0.80 |
| Inference FPS @ 1280 on 3090 Ti | 25–40 |

For reference, public YOLO11/YOLO26 baselines on full 10-class VisDrone hit ~0.43–0.48 mAP@0.5. Our 2-class formulation is strictly easier (we dropped 8 classes including rare/confusable ones) so the per-class numbers should be higher than what you see in published 10-class baselines.

## Sanity checks during training

Watch the Ultralytics console output for:

- **Box loss should drop steadily for ~15-20 epochs** then flatten. If it's flat from epoch 1, something's wrong with the labels.
- **`cls` loss should be tiny** by epoch 10. We only have 2 classes; cls is trivial.
- **`dfl`** stays similar magnitude to box loss; that's normal.
- **mAP@0.5 should cross 0.4 by epoch 30** of stage 1. If not, check that `prepare_dataset.py` actually swapped in `labels_2cls/`.

## Strengths, limits, what to do next (for the writeup)

**Strengths.** Choice of model (YOLO26-L+P2) is directly motivated by Task 1's findings — small objects + dense scenes. Two-stage recipe is a known good pattern for this class of problem. We're using the latest released architecture, not a 2022/2023 baseline.

**Limits.**
- A single 3090 Ti caps us at imgsz=1280. The VisDrone benchmark leaders use 1536+ with multiple GPUs. We can't push to that without splitting across GPUs.
- 2-class formulation drops vans/trucks/buses entirely. If counting "all humans + all vehicles" was wanted, we'd train 3-class. The brief says humans + cars, so that's what we built.
- No semi-supervised use of `test-challenge` (1580 unlabeled images). Pseudo-labeling them could give another ~1-2 mAP, but that's Task 4/5 territory.

**Next.** Task 3 (counting) is the next step. The brief explicitly says counting logic can be simple — for an undistorted bird's-eye view from a drone, "just count predicted humans above conf threshold" works. We'll layer in confidence calibration and bbox-based de-duplication to handle edge cases.
