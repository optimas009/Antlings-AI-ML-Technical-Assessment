"""
train.py — Task 2 training pipeline
====================================

Two-stage fine-tune of YOLO26-L with a P2 detection head on VisDrone-DET,
remapped to 2 classes (human + car).

Why YOLO26-L + P2?
------------------
- YOLO26 (Sep 2025) is the latest Ultralytics YOLO. Its ProgLoss + STAL loss
  was designed specifically for small-object recognition in aerial imagery —
  the *exact* failure mode we identified in Task 1.
- The P2 detection head adds a 4× downsampling output (vs the default 8× P3),
  so the model sees a 320×320 feature map at imgsz=1280. That's the granularity
  needed for 10–15 px pedestrians.
- L scale gives us the best mAP we can afford on a 24GB 3090 Ti.
- The COCO-pretrained yolo26l.pt weights warm-start the backbone; the P2 head
  is randomly initialized and learns from scratch (it's a few layers, fine).

Two-stage strategy
------------------
We can't use imgsz=1280 from epoch 0 because:
  (a) the P2 head needs a wide loss-landscape to find a good basin,
  (b) batch size shrinks at 1280, hurting BN/optim stability.

So:
  Stage 1 — imgsz=960, batch=16, ~60 epochs, full augmentation
            → gets P2 head + neck aligned to drone domain
  Stage 2 — imgsz=1280, batch=8,  ~40 epochs, augmentation cooled (no mosaic last 10)
            → squeezes mAP, focuses on small objects at native res

Total budget: ~7-9h on a 3090 Ti for the full ~6500 training images.

Resume
------
The script writes to runs/detect/visdrone_yolo26l_p2_stageN/. If interrupted,
re-run with --resume to pick up the most recent stage.

Outputs
-------
- runs/detect/visdrone_yolo26l_p2_stage1/weights/{best,last}.pt
- runs/detect/visdrone_yolo26l_p2_stage2/weights/{best,last}.pt   ← use this for inference
- runs/detect/visdrone_yolo26l_p2_stage*/  ← contains plots, confusion matrix, val preds
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ultralytics imports lazily — we want a clear error if it's missing
try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("ultralytics not installed.  pip install ultralytics>=8.3.180")


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATA = ROOT / "configs" / "visdrone_2cls.yaml"

# Project name in runs/detect/<project>/<name>/
PROJECT = "visdrone_yolo26l_p2"


def stage1(data_yaml: Path, epochs: int, device: str | int, batch: int) -> Path:
    """Stage 1: warmup at imgsz=960. Returns path to best.pt."""
    print("\n" + "=" * 70)
    print(" STAGE 1 — warmup @ imgsz=960")
    print("=" * 70)

    # Use the yolo26l-p2 *architecture* YAML, but seed from yolo26l.pt COCO weights.
    # Ultralytics handles the size mismatch (P2 head has no pretrained weights —
    # it's initialized fresh, which is what we want).
    model = YOLO("yolo26l-p2.yaml").load("yolo26l.pt")

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=800,
        batch=batch,
        device=device,
        workers=8,
        project=str(ROOT / "runs"),
        name=f"{PROJECT}_stage1",
        exist_ok=True,

        # Optimizer — YOLO26's default MuSGD is best; let auto-select pick it
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,            # final LR = lr0 * lrf
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        cos_lr=True,

        # Augmentation — VisDrone-tuned
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,         # keep small — drone targets are tiny, big rotations clip them
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,          # vertical flip rarely helps for top-down aerial
        fliplr=0.5,
        mosaic=1.0,          # critical for small-object density
        mixup=0.15,
        copy_paste=0.1,
        close_mosaic=10,     # disable mosaic for the last 10 epochs (cleaner convergence)

        # Detection-side
        box=7.5,
        cls=0.5,
        dfl=1.5,             # YOLO26 keeps DFL off by default; harmless to set

        # Logging
        save=True,
        save_period=10,
        plots=True,
        val=True,
        patience=30,         # early-stop if no val improvement for 30 epochs

        # Misc
        amp=True,            # mixed precision — required for 24GB VRAM at batch 16
        verbose=True,
        seed=0,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[stage 1] best weights: {best}")
    return best


def stage2(stage1_best: Path, data_yaml: Path, epochs: int,
           device: str | int, batch: int) -> Path:
    """Stage 2: high-res finetune from stage 1 best. Returns path to best.pt."""
    print("\n" + "=" * 70)
    print(" STAGE 2 — high-res finetune @ imgsz=1280")
    print("=" * 70)

    if not stage1_best.exists():
        raise SystemExit(f"stage 1 best not found: {stage1_best}")

    model = YOLO(str(stage1_best))

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=1280,
        batch=batch,
        device=device,
        workers=6,           # higher res = more decode work per item, reduce workers
        project=str(ROOT / "runs"),
        name=f"{PROJECT}_stage2",
        exist_ok=True,

        # Lower LR for finetune
        optimizer="SGD",
        lr0=0.001,     # 10x lower than stage 1
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=1,
        cos_lr=True,

        # Cooler augmentation — model is already strong, we just polish
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=3.0,
        translate=0.05,
        scale=0.3,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,          # less mosaic at high res — full images are info-rich
        mixup=0.05,
        copy_paste=0.05,
        close_mosaic=15,     # last 15 epochs no mosaic at all

        box=7.5,
        cls=0.5,
        dfl=1.5,

        save=True,
        save_period=5,
        plots=True,
        val=True,
        patience=15,

        amp=True,
        verbose=True,
        seed=0,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n[stage 2] best weights: {best}")
    return best


def validate_final(weights: Path, data_yaml: Path, device: str | int):
    """Run a clean val pass on test-dev with TTA off, then on with TTA, and report both."""
    print("\n" + "=" * 70)
    print(" FINAL VALIDATION on test-dev")
    print("=" * 70)
    model = YOLO(str(weights))

    print("\n[a] standard inference")
    m_std = model.val(
        data=str(data_yaml), split="test", imgsz=1280, batch=8,
        device=device, plots=True, save_json=True,
        project=str(ROOT / "runs"), name=f"{PROJECT}_final_val_std", exist_ok=True,
    )

    print("\n[b] test-time augmentation (TTA)")
    m_tta = model.val(
        data=str(data_yaml), split="test", imgsz=1280, batch=4,
        device=device, augment=True, plots=False,
        project=str(ROOT / "runs"), name=f"{PROJECT}_final_val_tta", exist_ok=True,
    )

    print("\n--- summary ---")
    print(f"  standard: mAP50={m_std.box.map50:.4f}  mAP50-95={m_std.box.map:.4f}")
    print(f"  TTA     : mAP50={m_tta.box.map50:.4f}  mAP50-95={m_tta.box.map:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--device", default=0,
                    help="GPU id (e.g. 0), or 'cpu'")
    ap.add_argument("--stage1-epochs", type=int, default=60)
    ap.add_argument("--stage2-epochs", type=int, default=40)
    ap.add_argument("--stage1-batch", type=int, default=16)
    ap.add_argument("--stage2-batch", type=int, default=8)
    ap.add_argument("--skip-stage1", action="store_true",
                    help="use existing stage1 best.pt and jump to stage 2")
    ap.add_argument("--skip-stage2", action="store_true",
                    help="run only stage 1")
    ap.add_argument("--validate-only", type=Path, default=None,
                    help="path to a .pt weights file; skip training, just val on test-dev")
    args = ap.parse_args()

    # device coercion: "0" → 0, "cpu" stays
    device = 0 if str(args.device) == "0" else args.device
    try: device = int(device)
    except (ValueError, TypeError): pass

    if not args.data.exists():
        sys.exit(f"data yaml not found: {args.data}")

    if args.validate_only:
        validate_final(args.validate_only, args.data, device)
        return

    # ----- stage 1 -----
    stage1_best = ROOT / "runs" / f"{PROJECT}_stage1" / "weights" / "best.pt"
    if args.skip_stage1:
        if not stage1_best.exists():
            sys.exit(f"--skip-stage1 set but {stage1_best} doesn't exist")
        print(f"[skip stage 1] reusing {stage1_best}")
    else:
        stage1_best = stage1(args.data, args.stage1_epochs, device, args.stage1_batch)

    if args.skip_stage2:
        print("[skip stage 2] — done.")
        return

    # ----- stage 2 -----
    stage2_best = stage2(stage1_best, args.data, args.stage2_epochs,
                         device, args.stage2_batch)

    # ----- final val -----
    validate_final(stage2_best, args.data, device)

    print("\n[done] Final weights:", stage2_best)
    print("       Use this path in Task 3 for inference + counting.")


if __name__ == "__main__":
    main()
