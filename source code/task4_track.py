"""
track.py — Task 4 tracking pipeline (BONUS)
============================================

Track humans and cars in a drone video, persisting IDs across frames,
and overlay two counters:
  • "Currently visible"  — humans/cars in the current frame
  • "Unique seen"        — distinct track IDs encountered so far

Default tracker: BoT-SORT (camera-motion compensated, recommended for drone
footage). Switch with --tracker bytetrack for the lighter ByteTrack alternative.

Tracking trails (optional via --trails) draw a fading line of recent positions
behind each tracked object, last N frames.

Usage
-----
    # Default: BoT-SORT, no trails
    python track.py \
        --weights ../antlings_task2/runs/visdrone_yolo26l_p2_stage2/weights/best.pt \
        --source D:/antlings_drone/input_video.mp4 \
        --out outputs/tracked.mp4

    # With trails
    python track.py --weights ... --source ... --out ... --trails

    # ByteTrack instead
    python track.py --weights ... --source ... --out ... --tracker bytetrack

    # Clip to first N seconds (good for quick demos)
    python track.py --weights ... --source ... --out ... --max-seconds 60
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque, defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("ultralytics not installed. pip install ultralytics>=8.3.180")


CLASS_NAMES = {0: "human", 1: "car"}

# BGR colors
COLORS_BGR = {
    0: (119,  85, 255),   # human — pink/coral
    1: (255, 170,  85),   # car — sky blue
}

# Trail color = same per-class, just thinner line
TRAIL_LEN = 30  # frames of trail history


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #

def _draw_tracked_box(img, x1, y1, x2, y2, color, label, thickness=2, font_scale=0.4):
    """Draw a tracked bounding box with ID + class + conf label."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.rectangle(img, (x1, max(0, y1 - th - 4)), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        img, label, (x1 + 2, y1 - 3),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
    )


def _draw_trails(img, trails, colors_by_id):
    """Draw a fading polyline behind each tracked object's recent positions."""
    for tid, positions in trails.items():
        if len(positions) < 2: continue
        color = colors_by_id.get(tid, (200, 200, 200))
        pts = list(positions)
        for i in range(1, len(pts)):
            # Fade thickness/alpha by recency
            ratio = i / len(pts)
            thickness = max(1, int(2 * ratio))
            cv2.line(img, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)


def _draw_overlay(img, current_h, current_c, unique_h, unique_c, frame_idx, n_frames):
    """Top-left overlay panel with both counters + progress."""
    h, w = img.shape[:2]
    scale = max(0.6, min(w, h) / 1200)

    pad = int(12 * scale)
    line_h = int(28 * scale)
    panel_w = int(420 * scale)
    panel_h = int(5 * line_h + 2 * pad)

    # Semi-transparent black panel
    overlay = img.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + panel_w, pad + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, dst=img)

    font_scale = 0.55 * scale
    thickness = max(1, int(2 * scale))

    lines = [
        ("Currently visible", (180, 180, 180)),
        (f"  Humans: {current_h}    Cars: {current_c}", (255, 255, 255)),
        ("Unique seen", (180, 180, 180)),
        (f"  Humans: {unique_h}    Cars: {unique_c}", (255, 255, 255)),
        (f"Frame {frame_idx}/{n_frames}", (160, 160, 160)),
    ]

    for i, (text, color) in enumerate(lines):
        cv2.putText(
            img, text, (pad * 2, pad + (i + 1) * line_h - 4),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA,
        )


# --------------------------------------------------------------------------- #
# Main tracking loop
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True,
                    help="input video (mp4/avi/mov/mkv)")
    ap.add_argument("--out", type=Path, default=Path("outputs/tracked.mp4"))
    ap.add_argument("--conf", type=float, default=0.20,
                    help="confidence threshold (default 0.20, matches Task 3)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--tracker", choices=("botsort", "bytetrack"), default="botsort",
                    help="botsort (default, recommended for drone footage) or bytetrack")
    ap.add_argument("--trails", action="store_true",
                    help="draw fading position trails behind tracked objects")
    ap.add_argument("--trail-len", type=int, default=TRAIL_LEN,
                    help="length of trail in frames (default 30)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="clip input to first N seconds (good for quick demos)")
    args = ap.parse_args()

    if not args.weights.exists():
        sys.exit(f"weights not found: {args.weights}")
    if not args.source.exists():
        sys.exit(f"source video not found: {args.source}")

    print(f"[+] loading model from {args.weights}")
    model = YOLO(str(args.weights))

    # Ultralytics ships these tracker configs by name
    tracker_yaml = f"{args.tracker}.yaml"

    print(f"[+] tracker: {args.tracker}")
    print(f"[+] conf={args.conf}  iou={args.iou}  imgsz={args.imgsz}  trails={args.trails}")

    # Probe source for dimensions / fps / frame count
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        sys.exit(f"could not open video: {args.source}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if args.max_seconds:
        n_frames = min(n_frames_total, int(args.max_seconds * fps))
    else:
        n_frames = n_frames_total

    print(f"[+] input: {src_w}x{src_h} @ {fps:.1f}fps  "
          f"({n_frames}/{n_frames_total} frames will be processed)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(args.out), fourcc, fps, (src_w, src_h))

    # State across frames
    unique_ids_by_cls = {0: set(), 1: set()}     # track IDs ever seen
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=args.trail_len))
    trail_color_by_id: dict[int, tuple] = {}     # so trails stay one color even if class jitters
    per_frame_stats = []

    # Ultralytics' track() is a stream generator over the source.
    # We pass persist=True to keep tracker state across calls (not needed here
    # since we only call once, but harmless), and stream=True for memory.
    results_gen = model.track(
        source=str(args.source),
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        tracker=tracker_yaml,
        persist=False,
        stream=True,
        verbose=False,
        vid_stride=1,
    )

    pbar = tqdm(total=n_frames, desc="  tracking")
    frame_idx = 0
    for res in results_gen:
        if frame_idx >= n_frames:
            break

        # Use the original frame from results
        frame = res.orig_img.copy()

        # Per-frame counts
        current_h, current_c = 0, 0

        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            clses = boxes.cls.cpu().numpy().astype(int)
            scores = boxes.conf.cpu().numpy()

            # Track IDs may be None if tracker hasn't initialized
            if boxes.id is not None:
                ids = boxes.id.cpu().numpy().astype(int)
            else:
                ids = np.full(len(xyxy), -1, dtype=int)

            for (x1, y1, x2, y2), cls, score, tid in zip(xyxy, clses, scores, ids):
                if cls not in CLASS_NAMES:
                    continue
                if cls == 0: current_h += 1
                else:        current_c += 1

                color = COLORS_BGR[int(cls)]
                if tid >= 0:
                    unique_ids_by_cls[int(cls)].add(int(tid))
                    label = f"id{int(tid)} {CLASS_NAMES[int(cls)]} {score:.2f}"

                    if args.trails:
                        cx = (x1 + x2) // 2
                        # Anchor trail at bottom-center of box for humans (foot point),
                        # box center for cars
                        cy = y2 if cls == 0 else (y1 + y2) // 2
                        trails[int(tid)].append((int(cx), int(cy)))
                        trail_color_by_id[int(tid)] = color
                else:
                    label = f"{CLASS_NAMES[int(cls)]} {score:.2f}"

                _draw_tracked_box(frame, int(x1), int(y1), int(x2), int(y2),
                                  color, label)

        # Draw trails before overlay so the overlay sits on top
        if args.trails:
            _draw_trails(frame, trails, trail_color_by_id)

        unique_h = len(unique_ids_by_cls[0])
        unique_c = len(unique_ids_by_cls[1])

        _draw_overlay(frame, current_h, current_c, unique_h, unique_c,
                      frame_idx + 1, n_frames)

        writer.write(frame)
        per_frame_stats.append({
            "frame": frame_idx,
            "current_humans": current_h,
            "current_cars": current_c,
            "unique_humans_so_far": unique_h,
            "unique_cars_so_far": unique_c,
        })

        frame_idx += 1
        pbar.update(1)
    pbar.close()
    writer.release()

    # ---- summary JSON ----
    summary = {
        "source": str(args.source),
        "weights": str(args.weights),
        "tracker": args.tracker,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "trails": args.trails,
        "fps": float(fps),
        "resolution": [src_w, src_h],
        "n_frames_processed": frame_idx,
        "final_unique_humans": len(unique_ids_by_cls[0]),
        "final_unique_cars":   len(unique_ids_by_cls[1]),
        "current_humans_per_frame": {
            "min":    int(np.min([s["current_humans"] for s in per_frame_stats])) if per_frame_stats else 0,
            "max":    int(np.max([s["current_humans"] for s in per_frame_stats])) if per_frame_stats else 0,
            "mean":   float(np.mean([s["current_humans"] for s in per_frame_stats])) if per_frame_stats else 0,
            "median": float(np.median([s["current_humans"] for s in per_frame_stats])) if per_frame_stats else 0,
        },
        "current_cars_per_frame": {
            "min":    int(np.min([s["current_cars"] for s in per_frame_stats])) if per_frame_stats else 0,
            "max":    int(np.max([s["current_cars"] for s in per_frame_stats])) if per_frame_stats else 0,
            "mean":   float(np.mean([s["current_cars"] for s in per_frame_stats])) if per_frame_stats else 0,
            "median": float(np.median([s["current_cars"] for s in per_frame_stats])) if per_frame_stats else 0,
        },
        "per_frame": per_frame_stats,
    }
    json_path = args.out.with_suffix(".tracking.json")
    json_path.write_text(json.dumps(summary, indent=2))

    print(f"\n[+] wrote video to {args.out}")
    print(f"[+] wrote stats to {json_path}")
    print(f"\n=== Tracking summary ===")
    print(f"  Frames processed: {frame_idx}")
    print(f"  Final unique humans seen: {len(unique_ids_by_cls[0])}")
    print(f"  Final unique cars seen:   {len(unique_ids_by_cls[1])}")
    print(f"  Per-frame mean — humans: {summary['current_humans_per_frame']['mean']:.1f}, "
          f"cars: {summary['current_cars_per_frame']['mean']:.1f}")


if __name__ == "__main__":
    main()
