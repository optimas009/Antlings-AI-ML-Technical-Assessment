"""
Task 1 — Dataset Understanding & Preprocessing
==============================================

VisDrone2019-DET (Kaggle pre-converted YOLO variant).

This script:
  1. Locates the dataset (or downloads it from Kaggle if not present locally)
  2. Verifies its YOLO-format structure
  3. Computes summary statistics:
       - per-split image count
       - per-class instance counts
       - bounding-box size distribution (small / medium / large)
       - objects-per-image distribution
       - image-resolution distribution
  4. Produces visualizations saved to ../outputs/:
       - sample_grid.png         (raw images with GT boxes overlaid)
       - class_distribution.png
       - bbox_size_distribution.png
       - objects_per_image.png
       - challenges_panel.png    (small objects + crowded scenes + edge cases)
  5. Defines the "human" / "car" remapping used downstream
       human  = pedestrian (0) + people (1)
       car    = car (3)
       everything else is dropped — out of scope per the brief
  6. Writes a remapped 2-class label set for fast training in Task 2 (optional flag)

Run:
    python task1_eda.py                         # local dataset, EDA only
    python task1_eda.py --download              # pulls from Kaggle if missing
    python task1_eda.py --emit-remapped-labels  # also writes labels_2cls/ for Task 2

Author: Arcane
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle
from PIL import Image
from tqdm import tqdm

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

# Official VisDrone class index → name (matches Ultralytics VisDrone.yaml)
VISDRONE_CLASSES = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

# For the assessment, we collapse to 2 classes used downstream — exactly what
# the brief asks for: "detect humans and cars, count total humans".
# Note: VisDrone separates "pedestrian" (walking/standing upright) from "people"
# (sitting / non-standard pose). For human counting, both are humans.
HUMAN_SRC_IDS = {0, 1}
CAR_SRC_IDS   = {3}

# Remapped (2-class) target IDs for Task 2 onwards
REMAP_CLASSES_2 = {"human": 0, "car": 1}

# COCO-style size buckets (areas in pixels² on the resized 640×640 input).
# We use the raw-pixel area here for EDA, but report both.
SIZE_BUCKETS = [
    ("small",  0,       32**2),
    ("medium", 32**2,   96**2),
    ("large",  96**2,   float("inf")),
]

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# 1. Dataset acquisition
# --------------------------------------------------------------------------- #

CANDIDATE_ROOTS = [
    Path("D:/VisDrone_Dataset"),               # Arcane's local Windows path
    Path("/mnt/d/VisDrone_Dataset"),           # WSL view of the same drive
    Path.home() / "datasets" / "VisDrone_Dataset",
    Path("./VisDrone_Dataset"),
]

SPLIT_DIR_NAMES = {
    "train": "VisDrone2019-DET-train",
    "val":   "VisDrone2019-DET-val",
    "test":  "VisDrone2019-DET-test-dev",
    "test_challenge": "VisDrone2019-DET-test-challenge",  # images only, no labels
}


def find_dataset_root() -> Path | None:
    for p in CANDIDATE_ROOTS:
        if p.exists() and (p / SPLIT_DIR_NAMES["train"]).exists():
            return p
    return None


def kaggle_download(target_dir: Path) -> Path:
    """
    Pull the dataset from Kaggle. Requires `kaggle` CLI configured with
    ~/.kaggle/kaggle.json (or env vars KAGGLE_USERNAME / KAGGLE_KEY).
    """
    try:
        import kaggle  # noqa: F401  (import side effect = auth check)
    except (ImportError, OSError):
        print("[!] kaggle package not installed or not authenticated.")
        print("    pip install kaggle  &&  place kaggle.json in ~/.kaggle/")
        sys.exit(1)

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[+] Downloading visdrone-dataset to {target_dir} ...")
    os.system(
        f'kaggle datasets download -d banuprasadb/visdrone-dataset '
        f'-p "{target_dir}" --unzip'
    )
    return target_dir


def resolve_dataset(allow_download: bool) -> Path:
    root = find_dataset_root()
    if root is not None:
        print(f"[+] Found dataset at: {root}")
        return root
    if not allow_download:
        print("[!] Dataset not found in any candidate path.")
        print("    Re-run with --download, or place it at one of:")
        for p in CANDIDATE_ROOTS:
            print(f"      - {p}")
        sys.exit(1)
    return kaggle_download(Path("./VisDrone_Dataset"))


# --------------------------------------------------------------------------- #
# 2. Verify YOLO-format structure
# --------------------------------------------------------------------------- #

def verify_split(root: Path, split_key: str) -> dict:
    """Return summary dict for a single split. Test-challenge has no labels."""
    split_dir = root / SPLIT_DIR_NAMES[split_key]
    info = {"split": split_key, "dir": str(split_dir), "has_labels": False}

    if not split_dir.exists():
        info["error"] = "missing"
        return info

    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    if not images_dir.exists():
        info["error"] = "no images/ subdir"
        return info

    info["n_images"] = sum(1 for _ in images_dir.glob("*.jpg"))
    info["has_labels"] = labels_dir.exists()
    if info["has_labels"]:
        info["n_labels"] = sum(1 for _ in labels_dir.glob("*.txt"))
    return info


# --------------------------------------------------------------------------- #
# 3. EDA: parse labels, gather statistics
# --------------------------------------------------------------------------- #

def parse_yolo_label(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Return list of (cls, xc, yc, w, h) — all normalized to [0, 1]."""
    rows = []
    if not label_path.exists():
        return rows
    with label_path.open() as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, xc, yc, w, h = parts
            try:
                rows.append((int(cls), float(xc), float(yc), float(w), float(h)))
            except ValueError:
                continue
    return rows


def collect_stats(root: Path, split_key: str, max_imgs: int | None = None) -> dict:
    """Walk a labeled split and accumulate per-class & per-bbox statistics."""
    split_dir = root / SPLIT_DIR_NAMES[split_key]
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    class_counts: Counter = Counter()
    bbox_areas_px: list[float] = []
    bbox_areas_norm: list[float] = []
    objects_per_image: list[int] = []
    resolutions: Counter = Counter()
    size_buckets: Counter = Counter()
    empty_images = 0

    image_paths = sorted(images_dir.glob("*.jpg"))
    if max_imgs:
        image_paths = image_paths[:max_imgs]

    for img_path in tqdm(image_paths, desc=f"  scanning {split_key}"):
        label_path = labels_dir / (img_path.stem + ".txt")
        boxes = parse_yolo_label(label_path)

        # Read resolution once
        try:
            with Image.open(img_path) as im:
                W, H = im.size
        except Exception:
            continue
        resolutions[(W, H)] += 1

        if not boxes:
            empty_images += 1
            objects_per_image.append(0)
            continue

        objects_per_image.append(len(boxes))

        for cls, xc, yc, w, h in boxes:
            class_counts[cls] += 1
            area_norm = w * h
            area_px = (w * W) * (h * H)
            bbox_areas_norm.append(area_norm)
            bbox_areas_px.append(area_px)

            for name, lo, hi in SIZE_BUCKETS:
                if lo <= area_px < hi:
                    size_buckets[name] += 1
                    break

    return {
        "split": split_key,
        "n_images": len(image_paths),
        "empty_images": empty_images,
        "class_counts": dict(class_counts),
        "bbox_areas_px": bbox_areas_px,
        "bbox_areas_norm": bbox_areas_norm,
        "objects_per_image": objects_per_image,
        "resolutions": {f"{w}x{h}": c for (w, h), c in resolutions.items()},
        "size_buckets": dict(size_buckets),
    }


# --------------------------------------------------------------------------- #
# 4. Visualizations
# --------------------------------------------------------------------------- #

_COLOR_CYCLE = plt.cm.tab10(np.linspace(0, 1, 10))


def _draw_boxes_on_ax(ax, img: Image.Image, boxes, classes_dict=VISDRONE_CLASSES):
    W, H = img.size
    ax.imshow(img)
    for cls, xc, yc, w, h in boxes:
        x = (xc - w / 2) * W
        y = (yc - h / 2) * H
        rect = Rectangle(
            (x, y), w * W, h * H,
            linewidth=1.2, edgecolor=_COLOR_CYCLE[cls % 10],
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x, max(0, y - 2),
            classes_dict.get(cls, str(cls)),
            color="white", fontsize=6,
            bbox=dict(facecolor=_COLOR_CYCLE[cls % 10], alpha=0.7, pad=1, edgecolor="none"),
        )
    ax.set_xticks([]); ax.set_yticks([])


def viz_sample_grid(root: Path, split_key: str, n: int = 9, seed: int = 7):
    """Random grid of n images with GT boxes drawn."""
    random.seed(seed)
    split_dir = root / SPLIT_DIR_NAMES[split_key]
    img_paths = sorted((split_dir / "images").glob("*.jpg"))
    sample = random.sample(img_paths, k=min(n, len(img_paths)))

    cols = 3
    rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = np.atleast_2d(axes).ravel()
    for ax, ip in zip(axes, sample):
        lp = split_dir / "labels" / (ip.stem + ".txt")
        with Image.open(ip) as im:
            _draw_boxes_on_ax(ax, im.copy(), parse_yolo_label(lp))
        ax.set_title(ip.name, fontsize=8)
    for ax in axes[len(sample):]:
        ax.axis("off")

    plt.suptitle(f"VisDrone {split_key} — random samples with GT boxes", fontsize=12)
    plt.tight_layout()
    out = OUT_DIR / "sample_grid.png"
    plt.savefig(out, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"  saved {out}")


def viz_class_distribution(stats_by_split: dict):
    """Stacked bar chart of class counts across splits."""
    splits = list(stats_by_split.keys())
    class_ids = sorted(VISDRONE_CLASSES.keys())

    counts = np.zeros((len(splits), len(class_ids)), dtype=int)
    for i, s in enumerate(splits):
        for j, c in enumerate(class_ids):
            counts[i, j] = stats_by_split[s]["class_counts"].get(c, 0)

    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(len(class_ids))
    for i, s in enumerate(splits):
        ax.bar(
            [VISDRONE_CLASSES[c] for c in class_ids],
            counts[i],
            bottom=bottom,
            label=s,
        )
        bottom += counts[i]

    # Annotate "human" and "car" groups for clarity
    for j, c in enumerate(class_ids):
        total = counts[:, j].sum()
        ax.text(j, total, f"{total:,}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Instance count")
    ax.set_title("Per-class instance counts across splits (log-friendly)")
    ax.set_yscale("log")
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    out = OUT_DIR / "class_distribution.png"
    plt.savefig(out, dpi=140); plt.close()
    print(f"  saved {out}")


def viz_bbox_size_distribution(stats_by_split: dict):
    """Histogram of bbox areas (px²) on log scale + size-bucket breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # (a) area histogram
    for s, st in stats_by_split.items():
        areas = np.array(st["bbox_areas_px"])
        if len(areas) == 0:
            continue
        ax1.hist(
            np.log10(areas + 1), bins=60, alpha=0.5, label=f"{s} (n={len(areas):,})"
        )
    ax1.axvline(np.log10(32**2), color="k", linestyle="--", linewidth=1)
    ax1.axvline(np.log10(96**2), color="k", linestyle="--", linewidth=1)
    ax1.text(np.log10(32**2), ax1.get_ylim()[1]*0.9, " small | medium",
             fontsize=8, va="top")
    ax1.text(np.log10(96**2), ax1.get_ylim()[1]*0.9, " medium | large",
             fontsize=8, va="top")
    ax1.set_xlabel("log10(bbox area in px²)")
    ax1.set_ylabel("count")
    ax1.set_title("BBox area distribution (COCO size cutoffs marked)")
    ax1.legend()

    # (b) size-bucket bar chart
    bucket_names = [b[0] for b in SIZE_BUCKETS]
    splits = list(stats_by_split.keys())
    x = np.arange(len(bucket_names))
    width = 0.8 / len(splits)
    for i, s in enumerate(splits):
        vals = [stats_by_split[s]["size_buckets"].get(b, 0) for b in bucket_names]
        ax2.bar(x + i * width, vals, width, label=s)
        for xi, v in zip(x + i * width, vals):
            ax2.text(xi, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax2.set_xticks(x + width * (len(splits) - 1) / 2)
    ax2.set_xticklabels(bucket_names)
    ax2.set_title("Objects by size bucket (COCO definition)")
    ax2.legend()

    plt.tight_layout()
    out = OUT_DIR / "bbox_size_distribution.png"
    plt.savefig(out, dpi=140); plt.close()
    print(f"  saved {out}")


def viz_objects_per_image(stats_by_split: dict):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for s, st in stats_by_split.items():
        opi = np.array(st["objects_per_image"])
        if len(opi) == 0:
            continue
        ax.hist(opi, bins=60, alpha=0.55, label=f"{s} (median={int(np.median(opi))}, max={opi.max()})")
    ax.set_xlabel("Number of annotated objects per image")
    ax.set_ylabel("Number of images")
    ax.set_title("Object density per image — VisDrone is dense")
    ax.legend()
    plt.tight_layout()
    out = OUT_DIR / "objects_per_image.png"
    plt.savefig(out, dpi=140); plt.close()
    print(f"  saved {out}")


def viz_challenges_panel(root: Path, split_key: str):
    """Hand-picked panel showing the three main dataset challenges:
       (1) tiny objects, (2) crowded scenes, (3) low-light / occlusion."""
    split_dir = root / SPLIT_DIR_NAMES[split_key]
    img_paths = sorted((split_dir / "images").glob("*.jpg"))

    # Score every image: pick (most-objects), (smallest-median-area), (most-humans).
    scored = []
    for ip in tqdm(img_paths[:1500], desc="  scoring images for challenge panel"):
        boxes = parse_yolo_label(split_dir / "labels" / (ip.stem + ".txt"))
        if not boxes:
            continue
        with Image.open(ip) as im:
            W, H = im.size
        areas = [(w * W) * (h * H) for _, _, _, w, h in boxes]
        n_hum = sum(1 for cls, *_ in boxes if cls in HUMAN_SRC_IDS)
        scored.append({
            "path": ip,
            "n_obj": len(boxes),
            "median_area": float(np.median(areas)),
            "n_humans": n_hum,
        })

    pick_crowded   = max(scored, key=lambda d: d["n_obj"])
    pick_tiny      = min(scored, key=lambda d: d["median_area"])
    pick_humans    = max(scored, key=lambda d: d["n_humans"])

    picks = [
        (pick_crowded, "Crowded scene — many objects"),
        (pick_tiny,    "Tiny objects — small median area"),
        (pick_humans,  "Human-dense — counting target"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (info, title) in zip(axes, picks):
        with Image.open(info["path"]) as im:
            _draw_boxes_on_ax(
                ax, im.copy(),
                parse_yolo_label(split_dir / "labels" / (info["path"].stem + ".txt")),
            )
        ax.set_title(
            f"{title}\n{info['path'].name}  |  objs={info['n_obj']}  humans={info['n_humans']}",
            fontsize=10,
        )
    plt.suptitle("Three core challenges visible in VisDrone-DET", fontsize=13)
    plt.tight_layout()
    out = OUT_DIR / "challenges_panel.png"
    plt.savefig(out, dpi=140, bbox_inches="tight"); plt.close()
    print(f"  saved {out}")


# --------------------------------------------------------------------------- #
# 5. Optional: emit 2-class remapped labels for Task 2
# --------------------------------------------------------------------------- #

def remap_class(cls10: int) -> int | None:
    """Map original 10-class id → 2-class id used for training. None = drop.

    Per the assessment brief: only humans and cars are in scope.
    Everything else (bicycles, vans, trucks, tricycles, buses, motors) is dropped.
    """
    if cls10 in HUMAN_SRC_IDS:
        return REMAP_CLASSES_2["human"]
    if cls10 in CAR_SRC_IDS:
        return REMAP_CLASSES_2["car"]
    return None


def emit_remapped_labels(root: Path, splits=("train", "val", "test")):
    """Write a parallel labels_2cls/ directory next to each split's labels/."""
    for sk in splits:
        split_dir = root / SPLIT_DIR_NAMES[sk]
        src = split_dir / "labels"
        dst = split_dir / "labels_2cls"
        if not src.exists():
            print(f"[!] {sk}: no labels/ — skipping")
            continue
        dst.mkdir(exist_ok=True)
        for lp in tqdm(list(src.glob("*.txt")), desc=f"  remap {sk}"):
            out_lines = []
            for cls, xc, yc, w, h in parse_yolo_label(lp):
                new_cls = remap_class(cls)
                if new_cls is None:
                    continue
                out_lines.append(f"{new_cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
            (dst / lp.name).write_text("".join(out_lines))
    print(f"[+] wrote remapped 2-class labels under each split's labels_2cls/")


def emit_yaml_2cls(root: Path):
    """Write a YOLO-style data yaml for the 2-class task."""
    yml = {
        "path": str(root.resolve()),
        "train": "VisDrone2019-DET-train/images",
        "val":   "VisDrone2019-DET-val/images",
        "test":  "VisDrone2019-DET-test-dev/images",
        "names": {v: k for k, v in REMAP_CLASSES_2.items()},
        # Note: trainers expect labels next to images. We'll either symlink
        # labels_2cls -> labels or pass label_dir via a custom loader in Task 2.
    }
    out = OUT_DIR / "visdrone_2cls.yaml"
    out.write_text(yaml.safe_dump(yml, sort_keys=False))
    print(f"[+] wrote {out}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true",
                    help="download from Kaggle if dataset is missing")
    ap.add_argument("--max-imgs", type=int, default=None,
                    help="limit images per split for a quick smoke run")
    ap.add_argument("--emit-remapped-labels", action="store_true",
                    help="produce 2-class labels_2cls/ dirs for Task 2")
    args = ap.parse_args()

    root = resolve_dataset(args.download)

    # ----- structure verification ----- #
    print("\n=== Step 1. Structure verification ===")
    structure = {sk: verify_split(root, sk) for sk in SPLIT_DIR_NAMES}
    for sk, info in structure.items():
        print(f"  {sk:>15}: {info}")

    # ----- stats ----- #
    print("\n=== Step 2. Per-split statistics ===")
    stats_by_split = {}
    for sk in ("train", "val", "test"):
        if structure[sk].get("has_labels"):
            stats_by_split[sk] = collect_stats(root, sk, max_imgs=args.max_imgs)

    # serialize numbers (drop the big arrays so the JSON stays readable)
    summary_json = {}
    for sk, st in stats_by_split.items():
        summary_json[sk] = {
            "n_images": st["n_images"],
            "empty_images": st["empty_images"],
            "class_counts": {
                VISDRONE_CLASSES[c]: n for c, n in sorted(st["class_counts"].items())
            },
            "size_buckets": st["size_buckets"],
            "resolutions_top5": dict(
                sorted(st["resolutions"].items(), key=lambda kv: -kv[1])[:5]
            ),
            "objects_per_image": {
                "median": int(np.median(st["objects_per_image"])),
                "mean":   float(np.mean(st["objects_per_image"])),
                "max":    int(np.max(st["objects_per_image"])),
            },
        }
    (OUT_DIR / "stats_summary.json").write_text(json.dumps(summary_json, indent=2))
    print(f"[+] wrote {OUT_DIR / 'stats_summary.json'}")

    # ----- visualizations ----- #
    print("\n=== Step 3. Visualizations ===")
    viz_sample_grid(root, "train", n=9)
    viz_class_distribution(stats_by_split)
    viz_bbox_size_distribution(stats_by_split)
    viz_objects_per_image(stats_by_split)
    viz_challenges_panel(root, "train")

    # ----- optional 2-class remap ----- #
    if args.emit_remapped_labels:
        print("\n=== Step 4. 2-class label remap ===")
        emit_remapped_labels(root)
        emit_yaml_2cls(root)

    print("\n[done] All Task 1 artifacts in:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
