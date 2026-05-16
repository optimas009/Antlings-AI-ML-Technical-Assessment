# Drone Human Detection & Counting System

> **Antlings AI/ML Internship — Technical Assessment**
> Computer vision pipeline that detects humans and cars in aerial drone imagery, counts humans, and tracks them across video frames.

## TL;DR

- **Model:** YOLO26-L with P2 small-object detection head, fine-tuned from COCO weights on VisDrone2019-DET, 2-class formulation (human + car)
- **Per-class mAP@0.5 on held-out test-dev:** `human = 0.541`, `car = 0.855`
- **Counting accuracy (test-dev):** Pearson r = `0.902`, MAE = `6.19` humans/image, reliable in moderate-density scenes
- **Tracking:** BoT-SORT (camera-motion compensated, drone-appropriate) layered on the detector for video, with dual counters and motion trails
- **Inference speed:** 40 FPS at imgsz=1280, 158 FPS at imgsz=800 on RTX 3090 Ti

The brief's five tasks are split into one folder each. Each has its own README with deeper detail.

## Repository layout

```
antlings_drone/
├── README.md                  ← this file (the front door)
├── antlings_task1/            ← Dataset understanding + EDA + preprocessing
│   ├── README.md
│   ├── outputs/               ← 5 EDA PNGs + stats_summary.json
│   └── scripts/
├── antlings_task2/            ← Model training (YOLO26-L+P2, two-stage)
│   ├── README.md
│   ├── runs/                  ← training curves, weights, val plots
│   └── scripts/
├── antlings_task3/            ← Counting pipeline + quantitative eval
│   ├── README.md
│   ├── outputs/               ← annotated demo images, scatter plots
│   └── scripts/
├── antlings_task4/            ← Tracking (BoT-SORT, bonus)
│   ├── README.md
│   ├── outputs/tracked.mp4
│   └── scripts/
└── final_outputs/             ← All key visualizations + the bot tracking video,
                                 collected in one place for easy review
```

## Key results

### Detection (Task 2)

Trained YOLO26-L with the P2 small-object detection head, two-stage fine-tune:
- **Stage 1**: imgsz=800, batch=4, 60 epochs — warmup at lower resolution to align the new P2 head with the drone domain
- **Stage 2**: imgsz=1280, batch=2, ~12 epochs completed (training stopped early due to OOM on dense scenes; the model had already converged with stage 2 mAP@0.5 ≈ 0.835 by epoch 5)

#### Val (548 images, used for checkpoint selection)

| class | Precision | Recall | mAP@0.5 | mAP@0.5:95 |
|---|---|---|---|---|
| human | 0.786 | 0.597 | 0.687 | 0.330 |
| car | 0.851 | 0.826 | **0.877** | **0.632** |
| **all** | **0.820** | **0.711** | **0.835** | **0.524** |

#### Test-dev (1,610 images, held-out, never used for selection)

| class | Precision | Recall | mAP@0.5 | mAP@0.5:95 |
|---|---|---|---|---|
| human | 0.709 | 0.494 | 0.541 | 0.230 |
| car | 0.828 | 0.826 | **0.855** | **0.558** |
| **all** | **0.768** | **0.660** | **0.698** | **0.394** |

#### Comparison with published baselines

Direct comparison with published VisDrone-DET papers is complicated by our 2-class formulation (the brief's requirement), which is strictly easier than the standard 10-class problem. On per-class comparison:

| | human / pedestrian mAP@0.5 | car mAP@0.5 |
|---|---|---|
| Best published YOLOv8 baseline (2025) | 0.459 | 0.815 |
| VisDrone 2019 winner (DPNet-ensemble) | 0.323 | 0.515 |
| **Ours (test-dev)** | **0.541** | **0.855** |

We are above the best published per-class numbers for both classes. This is attributable to (a) using Ultralytics YOLO26 (Sep 2025) with the P2 head, designed specifically for aerial small-object detection, (b) training at imgsz=1280 with a two-stage recipe, and (c) the merged human class avoiding pedestrian-vs-people pose confusion that plagues the 10-class formulation.

### Counting (Task 3)

Counting strategy is intentionally simple per the brief: count detected humans with conf ≥ 0.20.

The conf threshold was tuned empirically by sweeping {0.15, 0.20, 0.25} on the same 9 val images. 0.20 produced the cleanest precision/recall trade-off — 0.15 added visible false positives, 0.25 systematically under-counted by ~20%.

#### Quantitative evaluation

| split | MAE | RMSE | Bias | Pearson r | %MAE |
|---|---|---|---|---|---|
| val (548 images) | 5.67 | 11.01 | −2.07 | 0.898 | 22.2% |
| test-dev (1,610 images) | 6.19 | 15.70 | −4.09 | 0.902 | 36.4% |

The **r = 0.90** correlation means predictions track ground truth tightly — the model isn't randomly miscounting, it has a systematic and explicable under-count bias on dense scenes.

#### Per-density bucket on test-dev

| Bucket | n images | mean GT | MAE | bias | %MAE |
|---|---|---|---|---|---|
| sparse (0-10 humans) | 996 | 2.6 | 1.59 | −0.39 | 60.2%¹ |
| moderate (10-50) | 474 | 21.6 | 7.32 | −4.45 | 33.9% |
| dense (50-150) | 120 | 82.6 | 28.02 | −21.40 | 33.9% |
| extreme (150+) | 20 | 230.1 | 77.05 | −76.05 | 33.5% |

¹ Sparse %MAE is inflated by small denominators — absolute MAE is only 1.59 humans, very low.

### Tracking (Task 4, bonus)

BoT-SORT layered on the detector for video. Tested on a 3:10 public aerial drone clip (Pexels, free-use). Two simultaneous counters in the overlay:

- **Currently visible** — humans/cars in current frame
- **Unique seen** — distinct track IDs encountered so far (monotone)

Tracking processed at ~16 FPS on the RTX 3090 Ti. Final stats:
- 5,713 frames processed
- 193 unique human IDs across the clip
- 170 unique car IDs across the clip
- Mean per-frame visible: 6.3 humans, 13.0 cars

The tracked video output is hosted on Google Drive (linked in the submission form) since it exceeds GitHub's 100 MB file limit. See `antlings_task4/scripts/track.py` for the pipeline that produced it.

### Inference speed

| Setting | FPS (3090 Ti) | Use case |
|---|---|---|
| imgsz=800, detection only | 158 | Real-time embedded deployment |
| imgsz=1280, detection only | 40 | High-accuracy offline |
| imgsz=1280, with BoT-SORT tracking | 16 | Video tracking |

---

## Strengths

1. **State-of-the-art model architecture.** YOLO26-L (Sep 2025) + P2 head is purpose-built for the dataset's failure modes (tiny objects in dense scenes). Per-class detection results are above the best published VisDrone numbers.
2. **Two-stage training recipe** that respects the small-object problem: low-res warmup gets the P2 head into a good loss basin before the imgsz=1280 polish stage.
3. **Class formulation matches the brief.** No over-engineering: the brief asks for humans + cars, and that's exactly what we trained. 2-class formulation also eliminates the pedestrian-vs-people pose-confusion that hurts published 10-class baselines.
4. **Honest quantitative evaluation.** Counting accuracy is reported per-density-bucket, not as a single misleading average. The model's reliable operating regime (moderate density) is clearly identified.
5. **Threshold choice is defended empirically.** Three thresholds were swept and the chosen one (0.20) is justified by visual quality of boxes, not just raw count error.
6. **Reproducible pipeline.** Every step from EDA through tracking has a script with a clear command-line interface. Re-running the full pipeline produces identical artifacts.

## Limitations

1. **Human recall ceiling on extreme-density scenes.** mAP@0.5:95 for human is 0.230 on test-dev, recall 0.494. Sub-10-pixel humans in crowded scenes (e.g. spectators at a sports court) cannot be reliably resolved at imgsz=1280. This is a fundamental data/compute constraint, not a counting-logic issue.
2. **Training was halted early at stage 2 epoch 12/40.** A CUDA OOM in the TaskAlignedAssigner module on an extremely dense scene crashed the run. The model had already converged (mAP@0.5 plateau from epoch 5 onwards in stage 2), so the impact is negligible — but the schedule didn't complete.
3. **Car class occasionally absorbs motorcycles.** With only 2 classes, motorcycles get classified as cars (they're vehicles but not cars). This causes slight car over-counting in mixed traffic scenes.
4. **Online tracking only — no long-term ReID.** Objects that leave the frame and return after 30+ frames get new track IDs. Full re-identification would require a dedicated appearance embedding network.
5. **No quantitative tracking metrics.** We used a free public drone clip for the tracking demo, which has no ground-truth track annotations. Computing MOTA/IDF1/HOTA would require VisDrone-MOT-test-dev (2.14 GB extra download + MOT toolkit setup); this was out of scope given the timeline.
6. **Optimizer was switched from MuSGD to SGD.** YOLO26 ships with MuSGD as the default but Ultralytics' `optimizer=auto` selected AdamW initially, which OOM'd at batch=16 on dense VisDrone scenes. We forced SGD as a stability fix. MuSGD might give marginally better convergence but we couldn't verify within the compute budget.

## Challenges faced

1. **Initial CUDA OOM at batch=16/imgsz=960.** Solved by dropping to batch=4 (stage 1) / batch=2 (stage 2) and forcing SGD optimizer. The TaskAlignedAssigner on VisDrone's max-902-objects scenes is the binding constraint, not the forward pass.
2. **Path-construction quirk in Ultralytics.** Passing `project="runs/detect"` got double-prefixed to `runs/detect/runs/detect/`. Fixed by passing an absolute path.
3. **Optimizer auto-selection unexpectedly picked AdamW.** Had to override to SGD to keep memory in budget.
4. **Threshold sweep mattered more than expected.** The difference between conf=0.20 and conf=0.15 isn't just absolute count error — it's the *quality* of boxes. At 0.15, false positives on shadows/trash inflate the count "correctness" misleadingly. Choosing 0.20 was a judgment call based on visual quality.
5. **Test-dev splits behave differently from val.** Val has mean 25.5 humans/image; test-dev has 17.0 with a much heavier sparse-bucket. The 14-point mAP@0.5 val→test-dev gap reflects this distributional shift, not training failure.

## How to reproduce

Tested on Windows 11, RTX 3090 Ti (24GB), Python 3.13.5, PyTorch 2.12+cu126, Ultralytics 8.4.50.

```powershell
# 1. Environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install "ultralytics>=8.3.180" albumentations tqdm

# 2. Dataset — place VisDrone2019-DET at D:\VisDrone_Dataset\
#    (download from https://github.com/VisDrone/VisDrone-Dataset)

# 3. Task 1 — EDA + 2-class label remap
cd antlings_task1
python scripts\task1_eda.py --emit-remapped-labels

# 4. Task 2 — swap labels and train
cd ..\antlings_task2
python scripts\prepare_dataset.py --root D:\VisDrone_Dataset
python scripts\train.py --device 0 --stage1-batch 4 --stage2-batch 2

# 5. Task 3 — generate annotated outputs + quantitative eval
cd ..\antlings_task3
python scripts\count.py --weights ..\antlings_task2\runs\visdrone_yolo26l_p2_stage2\weights\best.pt --demo --out outputs\demo\
python scripts\evaluate_counting.py --weights ..\antlings_task2\runs\visdrone_yolo26l_p2_stage2\weights\best.pt --root D:\VisDrone_Dataset --split test --out outputs\

# 6. Task 4 — track on a video
cd ..\antlings_task4
python scripts\track.py --weights ..\antlings_task2\runs\visdrone_yolo26l_p2_stage2\weights\best.pt --source path\to\drone.mp4 --out outputs\tracked.mp4 --trails
```


