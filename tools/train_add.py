#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the single active VSL model from the single data file.

Everything lives in two places:

    data/keypoint.csv                 # public source + collected samples
    model/keypoint_classifier_vi/     # the only model used by the app

Training happens in ``model/keypoint_classifier_vi_next``.  The active model is
replaced only after training finishes successfully, so a failed run never leaves
the app with a half-written model.  No backup copies are kept; the old model is
untouched until the new one is ready.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_DIR = ROOT / "model" / "keypoint_classifier_vi"
NEXT_DIR = ROOT / "model" / "keypoint_classifier_vi_next"
DATASET = ROOT / "data" / "keypoint.csv"


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default=None,
        help="model to start from; defaults to the active model",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def has_model(path: Path) -> bool:
    return (path / "keypoint_classifier.keras").exists()


def run_finetune(source: Path, args):
    command = [
        sys.executable,
        str(ROOT / "tools" / "finetune_keypoint_classifier.py"),
        "--model-dir",
        str(source),
        "--personal",
        str(DATASET),
        "--public",
        "none",
        "--output-dir",
        str(NEXT_DIR),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
    ]
    if args.dry_run:
        command.append("--dry-run")

    print("Running:", " ".join(command))
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main():
    args = get_args()
    source = Path(args.source) if args.source else ACTIVE_DIR
    if not has_model(source):
        raise SystemExit(f"No Keras model found in {source}.")
    if not DATASET.exists():
        raise SystemExit(f"No training data found: {DATASET}")

    print(f"Start from : {source}")
    print(f"Dataset    : {DATASET}")
    print(f"Output     : {NEXT_DIR}")

    if args.dry_run:
        if NEXT_DIR.exists():
            shutil.rmtree(NEXT_DIR)
        run_finetune(source, args)
        return

    if NEXT_DIR.exists():
        shutil.rmtree(NEXT_DIR)

    run_finetune(source, args)
    required = [
        NEXT_DIR / "keypoint_classifier.tflite",
        NEXT_DIR / "keypoint_classifier.keras",
        NEXT_DIR / "keypoint_classifier_label.csv",
        NEXT_DIR / "metadata.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"Training finished but output is incomplete: {missing}")

    if ACTIVE_DIR.exists():
        shutil.rmtree(ACTIVE_DIR)
    shutil.move(str(NEXT_DIR), str(ACTIVE_DIR))

    print("\nDone. The single active model has been updated.")
    print(f"  model: {ACTIVE_DIR}")
    print("Test with a NEW session:")
    print("  run.bat --debug-top3 --smooth-window 9")


if __name__ == "__main__":
    main()
