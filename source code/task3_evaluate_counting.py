"""
evaluate_counting.py — Task 3 / 5 quantitative evaluation
==========================================================

For every image in val (or test-dev), compute:
  - GT human count   (from labels/*.txt, class 0)
  - PRED human count (from running the model at conf=0.20)

Then produce:
  - counting_eval.json  — per-image counts + aggregate metrics
  - counting_scatter.png — GT vs predicted count, points colored by density bucket
  - counting_residuals.png — histogram of (pred - gt) errors

Metrics reported:
  - MAE   — mean absolute error per image
  - RMSE  — root mean squared error per image
  - Bias  — signed mean error (negative = under-counts, positive = over-counts)
  - %MAE  — MAE divided by mean GT count (relative error)
  - Per-density bucket (sparse / moderate / dense / extreme)

Why per-bucket? The val sample analysis in Task 2 showed counting works fine
in sparse-to-moderate scenes (<50 humans) and gradually breaks down in dense
scenes. Reporting bucketed metrics is honest and informative — far better than
a single average that hides this structure.

Usage
-----
    python evaluate_counting.py \
        --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt \
        --root D:/VisDrone_Dataset --split val --out outputs/

    # Smaller smoke run on first 50 images
    python evaluate_counting.py --weights ... --split val --max-imgs 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("ultralytics not installed. pip install ultralytics>=8.3.180")


SPLIT_DIRS = {
    "val":  "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}

# Density buckets (by GT human count per image)
BUCKETS = [
    ("sparse",   0,    10),
    ("moderate", 10,   50),
    ("dense",    50,  150),
    ("extreme",  150, float("inf")),
]


def parse_yolo_label(p: Path) -> list[int]:
    """Return list of class IDs from a YOLO label file."""
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            out.append(int(parts[0]))
        except ValueError:
            continue
    return out


def bucket_for(n: int) -> str:
    for name, lo, hi in BUCKETS:
        if lo <= n < hi:
            return name
    return BUCKETS[-1][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True,
                    help="VisDrone_Dataset root")
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--max-imgs", type=int, default=None,
                    help="cap number of images (useful for quick checks)")
    args = ap.parse_args()

    split_dir = args.root / SPLIT_DIRS[args.split]
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    if not images_dir.exists():
        sys.exit(f"images dir not found: {images_dir}")
    if not labels_dir.exists():
        sys.exit(f"labels dir not found: {labels_dir}")

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[+] loading model from {args.weights}")
    model = YOLO(str(args.weights))

    image_paths = sorted(images_dir.glob("*.jpg"))
    if args.max_imgs:
        image_paths = image_paths[:args.max_imgs]
    print(f"[+] evaluating on {len(image_paths)} images from {args.split}")

    rows = []  # per-image dict
    for ip in tqdm(image_paths, desc="  scoring"):
        # GT
        gt_classes = parse_yolo_label(labels_dir / (ip.stem + ".txt"))
        gt_humans = sum(1 for c in gt_classes if c == 0)
        gt_cars   = sum(1 for c in gt_classes if c == 1)

        # Pred — run model
        res = model.predict(
            source=str(ip), conf=args.conf, iou=args.iou,
            imgsz=args.imgsz, verbose=False,
        )[0]
        pred_humans = pred_cars = 0
        if res.boxes is not None and len(res.boxes):
            clses = res.boxes.cls.cpu().numpy().astype(int)
            pred_humans = int((clses == 0).sum())
            pred_cars   = int((clses == 1).sum())

        rows.append({
            "image": ip.name,
            "gt_humans": gt_humans,
            "gt_cars": gt_cars,
            "pred_humans": pred_humans,
            "pred_cars": pred_cars,
            "err_humans": pred_humans - gt_humans,
            "bucket": bucket_for(gt_humans),
        })

    # ----- aggregate ----- #
    gt = np.array([r["gt_humans"]   for r in rows])
    pr = np.array([r["pred_humans"] for r in rows])
    err = pr - gt
    abs_err = np.abs(err)

    overall = {
        "n_images": len(rows),
        "mae":         float(abs_err.mean()),
        "rmse":        float(np.sqrt((err ** 2).mean())),
        "bias":        float(err.mean()),
        "mean_gt":     float(gt.mean()),
        "mean_pred":   float(pr.mean()),
        "pct_mae":     float(100 * abs_err.mean() / max(gt.mean(), 1e-6)),
        "pearson_r":   float(np.corrcoef(gt, pr)[0, 1]) if len(gt) > 1 else 0.0,
    }

    per_bucket = {}
    for name, lo, hi in BUCKETS:
        mask = np.array([r["bucket"] == name for r in rows])
        if mask.sum() == 0:
            per_bucket[name] = {"n": 0}
            continue
        b_err = err[mask]; b_abs = abs_err[mask]; b_gt = gt[mask]
        per_bucket[name] = {
            "n_images":    int(mask.sum()),
            "gt_range":    [int(lo), (None if hi == float('inf') else int(hi))],
            "mean_gt":     float(b_gt.mean()),
            "mae":         float(b_abs.mean()),
            "bias":        float(b_err.mean()),
            "pct_mae":     float(100 * b_abs.mean() / max(b_gt.mean(), 1e-6)),
        }

    summary = {
        "split":   args.split,
        "conf":    args.conf,
        "imgsz":   args.imgsz,
        "overall": overall,
        "per_bucket": per_bucket,
        "per_image": rows,
    }

    # ----- write JSON ----- #
    json_path = args.out / f"counting_eval_{args.split}.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[+] wrote {json_path}")

    # ----- console summary ----- #
    print(f"\n=== Counting Evaluation — {args.split} (n={len(rows)} images) ===")
    print(f"  Overall:  MAE={overall['mae']:.2f}  RMSE={overall['rmse']:.2f}  "
          f"Bias={overall['bias']:+.2f}  %MAE={overall['pct_mae']:.1f}%  "
          f"r={overall['pearson_r']:.3f}")
    print(f"  Mean GT humans / image: {overall['mean_gt']:.1f}")
    print(f"  Mean Pred humans / image: {overall['mean_pred']:.1f}")
    print("\n  Per density bucket:")
    print(f"    {'bucket':10s}  {'n':>5s}  {'mean GT':>8s}  {'MAE':>6s}  "
          f"{'bias':>7s}  {'%MAE':>6s}")
    for name, _, _ in BUCKETS:
        b = per_bucket[name]
        if b.get("n_images", 0) == 0:
            continue
        print(f"    {name:10s}  {b['n_images']:>5d}  {b['mean_gt']:>8.1f}  "
              f"{b['mae']:>6.2f}  {b['bias']:>+7.2f}  {b['pct_mae']:>5.1f}%")

    # ----- scatter plot ----- #
    fig, ax = plt.subplots(figsize=(8, 7))
    bucket_colors = {
        "sparse":   "#22aa66",
        "moderate": "#3377cc",
        "dense":    "#dd7722",
        "extreme":  "#cc2244",
    }
    for name, _, _ in BUCKETS:
        m = np.array([r["bucket"] == name for r in rows])
        if not m.any(): continue
        ax.scatter(gt[m], pr[m], s=18, alpha=0.55, c=bucket_colors[name],
                   label=f"{name} (n={int(m.sum())})", edgecolor="none")
    lim = max(gt.max(), pr.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="k", linestyle="--", linewidth=1, label="y = x (perfect)")
    ax.set_xlabel("Ground-truth human count")
    ax.set_ylabel("Predicted human count")
    ax.set_title(f"Counting accuracy on {args.split} "
                 f"(conf={args.conf}, imgsz={args.imgsz})\n"
                 f"MAE={overall['mae']:.2f}  Bias={overall['bias']:+.2f}  "
                 f"r={overall['pearson_r']:.3f}")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_scatter = args.out / f"counting_scatter_{args.split}.png"
    plt.savefig(out_scatter, dpi=140)
    plt.close()
    print(f"[+] wrote {out_scatter}")

    # ----- residuals histogram ----- #
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(err, bins=50, color="#3377cc", alpha=0.8, edgecolor="white")
    ax.axvline(0, color="k", linestyle="--", linewidth=1)
    ax.axvline(overall["bias"], color="red", linestyle="-", linewidth=1.5,
               label=f"mean bias = {overall['bias']:+.2f}")
    ax.set_xlabel("Error = predicted − GT humans (per image)")
    ax.set_ylabel("Number of images")
    ax.set_title(f"Counting error distribution on {args.split}")
    ax.legend()
    plt.tight_layout()
    out_resid = args.out / f"counting_residuals_{args.split}.png"
    plt.savefig(out_resid, dpi=140)
    plt.close()
    print(f"[+] wrote {out_resid}")


if __name__ == "__main__":
    main()
