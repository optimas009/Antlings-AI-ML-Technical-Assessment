"""
prepare_dataset.py
==================

Ultralytics' dataloader hard-codes label discovery: for an image at
    .../images/train/foo.jpg
it looks for the label at
    .../labels/train/foo.txt

Task 1 wrote remapped labels to a *parallel* directory called labels_2cls/,
so we don't trash the original 10-class labels. This script swaps in the
2-class labels for training by either:

  (a) MOVE mode — rename labels/ → labels_10cls/, labels_2cls/ → labels/
                  (reversible: just run again to swap back)
  (b) SYMLINK mode — create labels/ as a junction/symlink to labels_2cls/
                     (cleaner on Linux; needs admin or dev-mode on Windows)

Default is MOVE because it works everywhere without privileges. It's also
idempotent — running it twice swaps back to the original layout.

Run:
    python prepare_dataset.py --root D:/VisDrone_Dataset
    python prepare_dataset.py --root D:/VisDrone_Dataset --mode symlink
    python prepare_dataset.py --root D:/VisDrone_Dataset --restore     # undo
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

SPLITS = (
    "VisDrone2019-DET-train",
    "VisDrone2019-DET-val",
    "VisDrone2019-DET-test-dev",
)


def swap_labels(split_dir: Path, mode: str) -> None:
    labels_active = split_dir / "labels"          # what Ultralytics reads
    labels_2cls   = split_dir / "labels_2cls"     # written in Task 1
    labels_10cls  = split_dir / "labels_10cls"    # original (after swap)

    if not labels_2cls.exists():
        print(f"  [skip] {split_dir.name}: no labels_2cls/ — run Task 1 with "
              f"--emit-remapped-labels first")
        return

    if labels_10cls.exists() and labels_active.is_symlink():
        # already prepared in symlink mode
        print(f"  [ok]   {split_dir.name}: already active (symlink)")
        return
    if labels_10cls.exists() and labels_active.exists() and not labels_active.is_symlink():
        # already prepared in move mode
        print(f"  [ok]   {split_dir.name}: already active (moved)")
        return

    if mode == "move":
        # Save original 10cls labels aside, promote 2cls to active.
        if labels_active.exists():
            labels_active.rename(labels_10cls)
        shutil.copytree(labels_2cls, labels_active)
        print(f"  [done] {split_dir.name}: labels/ = 2-class (original saved as labels_10cls/)")
    elif mode == "symlink":
        if labels_active.exists():
            labels_active.rename(labels_10cls)
        try:
            # Windows needs target_is_directory=True
            os.symlink(labels_2cls, labels_active, target_is_directory=True)
            print(f"  [done] {split_dir.name}: labels/ → labels_2cls/ (symlink)")
        except OSError as e:
            print(f"  [warn] {split_dir.name}: symlink failed ({e}) — falling back to copy")
            shutil.copytree(labels_2cls, labels_active)
    else:
        raise ValueError(f"unknown mode: {mode}")


def restore(split_dir: Path) -> None:
    labels_active = split_dir / "labels"
    labels_10cls  = split_dir / "labels_10cls"
    if not labels_10cls.exists():
        print(f"  [skip] {split_dir.name}: no labels_10cls/ — nothing to restore")
        return
    if labels_active.is_symlink():
        labels_active.unlink()
    elif labels_active.exists():
        shutil.rmtree(labels_active)
    labels_10cls.rename(labels_active)
    print(f"  [done] {split_dir.name}: restored original 10-class labels")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path,
                    help="VisDrone_Dataset root (contains VisDrone2019-DET-* dirs)")
    ap.add_argument("--mode", choices=("move", "symlink"), default="move")
    ap.add_argument("--restore", action="store_true",
                    help="put original 10-class labels back in labels/")
    args = ap.parse_args()

    if not args.root.exists():
        raise SystemExit(f"root does not exist: {args.root}")

    for split in SPLITS:
        sd = args.root / split
        if not sd.exists():
            print(f"  [skip] {split}: directory missing"); continue
        if args.restore:
            restore(sd)
        else:
            swap_labels(sd, args.mode)


if __name__ == "__main__":
    main()
