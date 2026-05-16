# Task 3 — Human & Car Detection with Human Counting

> Antlings AI/ML Internship — Drone Human Detection & Counting System

## What this does

Runs the trained YOLO26-L+P2 model from Task 2 on:

- a single image,
- a folder of images, or
- a video file,

and produces an annotated output with:

- bounding boxes per detection (pink for human, blue for car, with confidence),
- a count overlay in the top-left: `Humans: N    Cars: M`,
- a `counts.json` with per-image/per-frame statistics.

Plus a separate evaluation script that quantifies counting accuracy against
ground truth on val/test-dev.

## Counting logic

Per the brief: "The counting logic can be simple." Ours is:

```python
human_count = number_of_detections_where(class == 'human' AND conf >= 0.20)
```

That's it. No de-duplication, no density-map regression, no tile-based
counting. The brief says simple, and our error analysis shows the simple
count is honest about its limits.

## Why conf = 0.20

We swept three thresholds (0.15, 0.20, 0.25) over the same 9 val images and
compared each predicted count to GT:

| Threshold | Total predicted | Error vs GT (455 humans) |
|---|---|---|
| 0.25 | 371 | −18.5% (systematic under-count) |
| **0.20** | **409** | **−10.1% (best balance)** |
| 0.15 | 444 | −2.4% absolute, but adds visible false positives |

0.15 looks attractive on raw count but its boxes include obvious noise
(shadows, trash near cars). 0.20 produced exact matches on 2 of 9 images
and has the cleanest precision/recall trade-off visually. We use 0.20 as
the default.

## How to run

### Single image

```powershell
python scripts/count.py `
    --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt `
    --source D:/VisDrone_Dataset/VisDrone2019-DET-val/images/0000316_01401_d_0000526.jpg `
    --out outputs/single_annotated.jpg
```

### Folder of images

```powershell
python scripts/count.py `
    --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt `
    --source D:/some/folder/ `
    --out outputs/folder_annotated/
```

### Video

```powershell
python scripts/count.py `
    --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt `
    --source path/to/drone_clip.mp4 `
    --out outputs/drone_annotated.mp4
```

The output video has per-frame boxes and a live updating count overlay.
Stats for every frame are saved to `outputs/drone_annotated.counts.json`.

### Quick demo

If you just want a fast visual check on 5 hand-picked val images:

```powershell
python scripts/count.py `
    --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt `
    --demo --out outputs/demo/
```

## Quantitative evaluation

This is the deliverable that goes in the writeup for "Problem Solving &
Analysis". It runs the counting pipeline over the entire val (or test-dev)
split, compares predicted human counts to GT, and produces:

- `counting_eval_<split>.json` — per-image counts + aggregate metrics
- `counting_scatter_<split>.png` — GT vs Predicted scatter, color-coded by
  density bucket, with a perfect-prediction reference line
- `counting_residuals_<split>.png` — distribution of per-image errors

Metrics reported:

- **MAE** — mean absolute error per image
- **RMSE** — root mean squared error
- **Bias** — signed mean error (negative = under-counts)
- **%MAE** — MAE relative to mean GT count
- **Pearson r** — correlation between predicted and GT counts
- **Per-bucket** breakdown for sparse / moderate / dense / extreme density

```powershell
# Val (548 images, ~5 min on a 3090 Ti)
python scripts/evaluate_counting.py `
    --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt `
    --root D:/VisDrone_Dataset --split val --out outputs/

# Test-dev (1610 images, ~12 min)
python scripts/evaluate_counting.py `
    --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt `
    --root D:/VisDrone_Dataset --split test --out outputs/

# Smoke test on 50 images
python scripts/evaluate_counting.py --weights ... --split val --max-imgs 50
```

## Expected results

Based on the val sample analysis, we expect:

- **Sparse scenes (<10 humans):** very low MAE, near-perfect counts
- **Moderate (10-50 humans):** small consistent under-count (~5-15%)
- **Dense (50-150 humans):** larger under-count (~10-20%)
- **Extreme (150+ humans):** ~20-30% under-count — model recall ceiling

Overall val MAE is expected to be in the range 4-7 humans/image, depending
on how dense scenes are weighted. Bias is expected to be negative
(systematic under-count) — consistent with the human recall = 0.49
result on test-dev.

## Strengths

- Same model handles single image, folder, video uniformly
- Counts are reliable for low-to-medium density scenes (the realistic
  operating regime of a delivery / surveillance / search-and-rescue drone)
- Cars are detected at near-publication-tier accuracy (mAP@0.5 ≈ 0.86 on
  test-dev)
- Inference is real-time (~40 FPS at imgsz=1280 on a 3090 Ti)

## Limitations

- Extreme-density scenes (e.g. crowd at a stadium) under-count by 20-30%.
  The model genuinely cannot resolve sub-10-pixel humans in those scenes.
- Motorcycles occasionally get classified as cars (small per-class
  precision penalty for cars).
- No de-duplication across frames in video — each frame counts independently.
  This is the right behavior for "humans currently visible" but not for
  "unique humans seen over time" (that's a tracking problem → Task 4).
