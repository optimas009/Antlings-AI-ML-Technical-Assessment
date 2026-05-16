"""
pack_outputs.py — assemble all final deliverables into one folder
==================================================================

Walks the antlings_task1..4 folders and copies every key visualization,
metric file, and the tracking video into a single final_outputs/
directory with sensible names. Makes it trivial to:
  - upload to a GitHub release
  - share with reviewers
  - drop into a demo video / slide deck

Run from the project root (the folder containing antlings_task1/, etc).

Usage:
    python pack_outputs.py
    python pack_outputs.py --out final_outputs/
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


# (source_path_glob, target_filename)
ARTIFACTS = [
    # ----- Task 1: EDA outputs -----
    ("antlings_task1/outputs/sample_grid.png",
     "01_eda_sample_grid.png"),
    ("antlings_task1/outputs/class_distribution.png",
     "01_eda_class_distribution.png"),
    ("antlings_task1/outputs/bbox_size_distribution.png",
     "01_eda_bbox_size_distribution.png"),
    ("antlings_task1/outputs/objects_per_image.png",
     "01_eda_objects_per_image.png"),
    ("antlings_task1/outputs/challenges_panel.png",
     "01_eda_challenges_panel.png"),
    ("antlings_task1/outputs/stats_summary.json",
     "01_eda_stats_summary.json"),

    # ----- Task 2: training & detection -----
    ("antlings_task2/runs/visdrone_yolo26l_p2_stage1/results.png",
     "02_train_stage1_results.png"),
    ("antlings_task2/runs/visdrone_yolo26l_p2_stage2/results.png",
     "02_train_stage2_results.png"),
    ("antlings_task2/runs/visdrone_yolo26l_p2_stage2/confusion_matrix.png",
     "02_confusion_matrix.png"),
    ("antlings_task2/runs/visdrone_yolo26l_p2_stage2/confusion_matrix_normalized.png",
     "02_confusion_matrix_normalized.png"),
    ("antlings_task2/runs/visdrone_yolo26l_p2_stage2/PR_curve.png",
     "02_PR_curve.png"),
    ("antlings_task2/runs/visdrone_yolo26l_p2_stage2/F1_curve.png",
     "02_F1_curve.png"),
    ("antlings_task2/runs/visdrone_yolo26l_p2_stage2/sample_predictions_conf020.png",
     "02_sample_predictions_conf020.png"),

    # ----- Task 3: counting -----
    ("antlings_task3/outputs/counting_scatter_val.png",
     "03_counting_scatter_val.png"),
    ("antlings_task3/outputs/counting_scatter_test.png",
     "03_counting_scatter_test.png"),
    ("antlings_task3/outputs/counting_residuals_val.png",
     "03_counting_residuals_val.png"),
    ("antlings_task3/outputs/counting_residuals_test.png",
     "03_counting_residuals_test.png"),
    ("antlings_task3/outputs/counting_eval_val.json",
     "03_counting_eval_val.json"),
    ("antlings_task3/outputs/counting_eval_test.json",
     "03_counting_eval_test.json"),

    # Demo annotated images from Task 3
    ("antlings_task3/outputs/demo/0000289_05601_d_0000839.jpg",
     "03_demo_annotated_01.jpg"),
    ("antlings_task3/outputs/demo/0000316_01401_d_0000526.jpg",
     "03_demo_annotated_02.jpg"),
    ("antlings_task3/outputs/demo/0000086_01084_d_0000003.jpg",
     "03_demo_annotated_03_dense.jpg"),
    ("antlings_task3/outputs/demo/0000162_01058_d_0000001.jpg",
     "03_demo_annotated_04.jpg"),
    ("antlings_task3/outputs/demo/0000359_03529_d_0000712.jpg",
     "03_demo_annotated_05.jpg"),

    # ----- Task 4: tracking -----
    ("antlings_task4/outputs/tracked.mp4",
     "04_tracking_demo.mp4"),
    ("antlings_task4/outputs/tracked.tracking.json",
     "04_tracking_summary.json"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."),
                    help="project root containing antlings_task1..4 folders")
    ap.add_argument("--out", type=Path, default=Path("final_outputs"),
                    help="output directory")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[+] packaging into {args.out.resolve()}")
    print()

    found = 0
    missing = []
    for src_rel, dst_name in ARTIFACTS:
        src = args.root / src_rel
        if not src.exists():
            missing.append(src_rel)
            print(f"  [skip] {src_rel} (not found)")
            continue
        dst = args.out / dst_name
        shutil.copy2(src, dst)
        size_mb = dst.stat().st_size / 1024 / 1024
        print(f"  [copy] {src_rel} → {dst_name} ({size_mb:.1f} MB)")
        found += 1

    print()
    print(f"[done] copied {found}/{len(ARTIFACTS)} artifacts")
    if missing:
        print(f"[warn] {len(missing)} files were missing:")
        for m in missing:
            print(f"         - {m}")
        print()
        print("       This is OK if you didn't run every task — the script "
              "just skips missing inputs.")


if __name__ == "__main__":
    main()
