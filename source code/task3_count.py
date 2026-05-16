"""
count.py — Task 3 inference + counting pipeline
================================================

Detects humans and cars in drone/aerial imagery, draws bounding boxes,
overlays a total-human count, and writes the result to disk.

Inputs accepted (auto-detected by extension/path):
  - single image (.jpg/.png/.jpeg/.bmp)
  - folder of images
  - video file (.mp4/.avi/.mov/.mkv)

Outputs:
  - annotated image/video saved next to (or to) --out
  - counts.json with per-frame stats (humans, cars, total detections, conf scores)

Counting logic
--------------
The assessment brief says "the counting logic can be simple". Per the Task 2
sample-prediction analysis, the cleanest interpretation is:

    human_count(image) = |{ detections : class == 'human' AND conf >= 0.20 }|

We chose conf=0.20 empirically — it produced the closest counts to GT across
a 9-image sample (exact match on 2 images, ~10% under-count on dense scenes).
See README for the threshold-sweep analysis (conf=0.15, 0.20, 0.25 compared).

No fancy de-duplication, tile-based counting, or density-map regression. The
brief says simple, and our error analysis (Task 5) shows the simple count is
honest about its limits in extreme density.

Usage
-----
    # Single image
    python count.py --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt \
                    --source path/to/img.jpg --out outputs/img_annotated.jpg

    # Folder of images
    python count.py --weights .../best.pt --source path/to/folder/ --out outputs/

    # Video
    python count.py --weights .../best.pt --source drone.mp4 --out outputs/drone_annotated.mp4

    # Quick demo on a few val images
    python count.py --weights .../best.pt --demo --out outputs/demo/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("ultralytics not installed. pip install ultralytics>=8.3.180")


CLASS_NAMES = {0: "human", 1: "car"}

# BGR (OpenCV) — pink/red for humans, sky-blue for cars, matching the
# Task 2 visualizations so the writeup is consistent.
COLORS_BGR = {
    0: (119,  85, 255),   # human — vivid pink/coral
    1: (255, 170,  85),   # car — sky blue
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def _draw_box(img, x1, y1, x2, y2, color, label, thickness=2, font_scale=0.4):
    """Draw a bounding box + small label tag."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    # Label background
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        img, label, (x1 + 2, y1 - 3),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
    )


def _draw_count_overlay(img, n_humans, n_cars):
    """Semi-transparent count panel in the top-left corner."""
    h, w = img.shape[:2]
    # Scale panel size with image — bigger images get bigger overlays.
    scale = max(0.6, min(w, h) / 1200)

    pad = int(12 * scale)
    line_h = int(34 * scale)
    panel_w = int(310 * scale)
    panel_h = int(2 * line_h + 2 * pad)

    # Semi-transparent black background
    overlay = img.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + panel_w, pad + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, dst=img)

    font_scale = 0.7 * scale
    thickness = max(1, int(2 * scale))

    cv2.putText(
        img, f"Humans: {n_humans}",
        (pad * 2, pad + line_h),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
        (255, 255, 255), thickness, cv2.LINE_AA,
    )
    cv2.putText(
        img, f"Cars:   {n_cars}",
        (pad * 2, pad + 2 * line_h),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
        (255, 255, 255), thickness, cv2.LINE_AA,
    )


# --------------------------------------------------------------------------- #
# Per-frame processing
# --------------------------------------------------------------------------- #

def process_image(model, img_bgr, conf, iou, imgsz):
    """Run model on one BGR image; return (annotated_img, stats_dict)."""
    res = model.predict(
        source=img_bgr, conf=conf, iou=iou, imgsz=imgsz,
        verbose=False,
    )[0]

    n_humans, n_cars = 0, 0
    confs_h, confs_c = [], []

    if res.boxes is not None and len(res.boxes):
        boxes = res.boxes.xyxy.cpu().numpy().astype(int)
        clses = res.boxes.cls.cpu().numpy().astype(int)
        scores = res.boxes.conf.cpu().numpy()

        for (x1, y1, x2, y2), cls, score in zip(boxes, clses, scores):
            if cls == 0:
                n_humans += 1
                confs_h.append(float(score))
            elif cls == 1:
                n_cars += 1
                confs_c.append(float(score))
            else:
                continue
            color = COLORS_BGR.get(int(cls), (0, 255, 255))
            label = f"{CLASS_NAMES.get(int(cls), str(cls))} {score:.2f}"
            _draw_box(img_bgr, int(x1), int(y1), int(x2), int(y2), color, label)

    _draw_count_overlay(img_bgr, n_humans, n_cars)

    stats = {
        "humans": n_humans,
        "cars": n_cars,
        "total_detections": n_humans + n_cars,
        "mean_conf_human": round(float(np.mean(confs_h)), 3) if confs_h else None,
        "mean_conf_car":   round(float(np.mean(confs_c)), 3) if confs_c else None,
    }
    return img_bgr, stats


# --------------------------------------------------------------------------- #
# Source-type handlers
# --------------------------------------------------------------------------- #

def run_on_image(model, src: Path, out: Path, args) -> dict:
    img = cv2.imread(str(src))
    if img is None:
        print(f"  [skip] could not read {src}")
        return {}
    annotated, stats = process_image(model, img, args.conf, args.iou, args.imgsz)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), annotated)
    return {src.name: stats}


def run_on_folder(model, src_dir: Path, out_dir: Path, args) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted([p for p in src_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    if not images:
        print(f"  [warn] no images found in {src_dir}")
        return {}

    all_stats = {}
    for ip in tqdm(images, desc="  annotating"):
        img = cv2.imread(str(ip))
        if img is None:
            continue
        annotated, stats = process_image(model, img, args.conf, args.iou, args.imgsz)
        cv2.imwrite(str(out_dir / ip.name), annotated)
        all_stats[ip.name] = stats
    return all_stats


def run_on_video(model, src: Path, out: Path, args) -> dict:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print(f"  [error] could not open video {src}")
        return {}

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (w, h))

    per_frame_stats = []
    pbar = tqdm(total=n_frames, desc="  video frames")
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, stats = process_image(model, frame, args.conf, args.iou, args.imgsz)
        writer.write(annotated)
        per_frame_stats.append({"frame": frame_idx, **stats})
        frame_idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    writer.release()

    # Aggregate
    humans = [s["humans"] for s in per_frame_stats]
    cars = [s["cars"] for s in per_frame_stats]
    summary = {
        "n_frames": len(per_frame_stats),
        "fps_source": float(fps),
        "resolution": [w, h],
        "humans_per_frame": {
            "min": int(np.min(humans)) if humans else 0,
            "max": int(np.max(humans)) if humans else 0,
            "mean": float(np.mean(humans)) if humans else 0.0,
            "median": float(np.median(humans)) if humans else 0.0,
        },
        "cars_per_frame": {
            "min": int(np.min(cars)) if cars else 0,
            "max": int(np.max(cars)) if cars else 0,
            "mean": float(np.mean(cars)) if cars else 0.0,
            "median": float(np.median(cars)) if cars else 0.0,
        },
    }
    return {"_video_summary": summary, "frames": per_frame_stats}


# --------------------------------------------------------------------------- #
# Demo mode — picks a handful of val images for a quick visual test
# --------------------------------------------------------------------------- #

DEMO_VAL_IMAGES = [
    "0000289_05601_d_0000839.jpg",
    "0000316_01401_d_0000526.jpg",
    "0000086_01084_d_0000003.jpg",  # basketball court (dense humans)
    "0000162_01058_d_0000001.jpg",
    "0000359_03529_d_0000712.jpg",
]


def run_demo(model, val_images_dir: Path, out_dir: Path, args) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_stats = {}
    for name in DEMO_VAL_IMAGES:
        ip = val_images_dir / name
        if not ip.exists():
            print(f"  [skip] {ip} not found"); continue
        img = cv2.imread(str(ip))
        if img is None:
            continue
        annotated, stats = process_image(model, img, args.conf, args.iou, args.imgsz)
        cv2.imwrite(str(out_dir / name), annotated)
        all_stats[name] = stats
        print(f"  {name}: humans={stats['humans']:3d}  cars={stats['cars']:3d}")
    return all_stats


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True,
                    help="path to trained .pt (e.g. runs/.../best.pt)")
    ap.add_argument("--source", type=Path, default=None,
                    help="image, folder, or video file. Ignored if --demo is set.")
    ap.add_argument("--out", type=Path, default=Path("outputs"),
                    help="output path. For single image/video, this is the file. "
                         "For folder/demo, this is the output directory.")
    ap.add_argument("--conf", type=float, default=0.20,
                    help="confidence threshold (default 0.20, tuned for VisDrone)")
    ap.add_argument("--iou", type=float, default=0.5,
                    help="NMS IoU threshold (default 0.5)")
    ap.add_argument("--imgsz", type=int, default=1280,
                    help="inference image size (default 1280)")
    ap.add_argument("--demo", action="store_true",
                    help="run on 5 hand-picked val images for a quick visual check")
    ap.add_argument("--val-images-dir", type=Path,
                    default=Path("D:/VisDrone_Dataset/VisDrone2019-DET-val/images"),
                    help="(demo only) path to val images directory")
    args = ap.parse_args()

    if not args.weights.exists():
        sys.exit(f"weights not found: {args.weights}")

    print(f"[+] loading model from {args.weights}")
    model = YOLO(str(args.weights))

    print(f"[+] conf={args.conf}  iou={args.iou}  imgsz={args.imgsz}")

    # Dispatch on source type
    if args.demo:
        print("[+] demo mode — running on 5 val images")
        if not args.val_images_dir.exists():
            sys.exit(f"val images dir not found: {args.val_images_dir}")
        stats = run_demo(model, args.val_images_dir, args.out, args)
    else:
        if args.source is None:
            sys.exit("--source is required unless --demo is set")
        if not args.source.exists():
            sys.exit(f"source not found: {args.source}")

        ext = args.source.suffix.lower()
        if args.source.is_dir():
            print(f"[+] folder mode — processing {args.source}")
            stats = run_on_folder(model, args.source, args.out, args)
        elif ext in IMG_EXTS:
            print(f"[+] single image — processing {args.source}")
            stats = run_on_image(model, args.source, args.out, args)
        elif ext in VIDEO_EXTS:
            print(f"[+] video mode — processing {args.source}")
            stats = run_on_video(model, args.source, args.out, args)
        else:
            sys.exit(f"unsupported source type: {ext}")

    # Write stats JSON
    if args.out.is_dir() or not args.out.suffix:
        json_path = (args.out if args.out.is_dir() else args.out.parent) / "counts.json"
    else:
        json_path = args.out.with_suffix(".counts.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(stats, indent=2))
    print(f"[+] wrote stats to {json_path}")
    print(f"[done] outputs in {args.out}")


if __name__ == "__main__":
    main()
