"""
sample_predictions.py
=====================

Run the trained YOLO26-L+P2 model on a handful of val/test-dev images and
save side-by-side panels: (ground truth) | (prediction). Satisfies Task 2's
"show sample predictions/results" requirement.

Usage:
    python sample_predictions.py \
        --weights runs/detect/visdrone_yolo26l_p2_stage2/weights/best.pt \
        --root D:/VisDrone_Dataset --split val --n 9
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from ultralytics import YOLO

CLASS_NAMES = {0: "human", 1: "car"}
COLORS = {0: "#ff5577", 1: "#55aaff"}

SPLIT_DIRS = {
    "train": "VisDrone2019-DET-train",
    "val":   "VisDrone2019-DET-val",
    "test":  "VisDrone2019-DET-test-dev",
}


def parse_yolo_label(p: Path):
    if not p.exists(): return []
    out = []
    for line in p.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5: continue
        try:
            out.append((int(parts[0]), *map(float, parts[1:])))
        except ValueError:
            pass
    return out


def draw(ax, img, boxes_xywhn, classes, title):
    W, H = img.size
    ax.imshow(img)
    for (cls, *_), (xc, yc, w, h) in zip(boxes_xywhn, [b[1:] for b in boxes_xywhn]):
        pass  # placeholder; we'll rewrite cleanly below


def draw_boxes(ax, img: Image.Image, items, label_prefix=""):
    """items: list of (cls, xc, yc, w, h) normalized."""
    W, H = img.size
    ax.imshow(img)
    counts = {0: 0, 1: 0}
    for cls, xc, yc, w, h in items:
        counts[cls] = counts.get(cls, 0) + 1
        x = (xc - w/2) * W; y = (yc - h/2) * H
        rect = Rectangle((x, y), w*W, h*H, linewidth=1.2,
                         edgecolor=COLORS.get(cls, "yellow"), facecolor="none")
        ax.add_patch(rect)
    ax.set_xticks([]); ax.set_yticks([])
    summary = f"{label_prefix}humans={counts.get(0,0)}  cars={counts.get(1,0)}"
    ax.set_title(summary, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("sample_predictions.png"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    split_dir = args.root / SPLIT_DIRS[args.split]
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"  # already remapped to 2-class by prepare_dataset.py

    img_paths = sorted(images_dir.glob("*.jpg"))
    random.seed(args.seed)
    sample = random.sample(img_paths, k=min(args.n, len(img_paths)))

    model = YOLO(str(args.weights))

    cols = 2  # GT | Pred
    rows = len(sample)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 7, rows * 4.5))
    if rows == 1: axes = np.array([axes])

    for i, ip in enumerate(sample):
        gt = parse_yolo_label(labels_dir / (ip.stem + ".txt"))

        # YOLO inference
        res = model.predict(source=str(ip), imgsz=args.imgsz,
                            conf=args.conf, iou=args.iou, verbose=False)[0]
        # Convert predictions to (cls, xc, yc, w, h) normalized
        pred = []
        if res.boxes is not None and len(res.boxes):
            xywhn = res.boxes.xywhn.cpu().numpy()
            cls   = res.boxes.cls.cpu().numpy().astype(int)
            for c, (xc, yc, w, h) in zip(cls, xywhn):
                pred.append((int(c), float(xc), float(yc), float(w), float(h)))

        with Image.open(ip) as im:
            im = im.copy()
            draw_boxes(axes[i, 0], im, gt,   label_prefix=f"GT  ·  {ip.name}\n")
            draw_boxes(axes[i, 1], im, pred, label_prefix=f"PRED\n")

    plt.suptitle(f"YOLO26-L+P2 — {args.split} predictions (conf={args.conf}, iou={args.iou})",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"[+] wrote {args.out}")


if __name__ == "__main__":
    main()
