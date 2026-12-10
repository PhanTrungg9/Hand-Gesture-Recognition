#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audit a keypoint dataset before training.

Examples
--------
python tools/audit_dataset.py --dataset model/keypoint_classifier_vi/keypoint.csv --labels model/keypoint_classifier_vi/keypoint_classifier_label.csv --format raw
python tools/audit_dataset.py --dataset model/keypoint_classifier/keypoint.csv --labels model/keypoint_classifier/keypoint_classifier_label.csv --format legacy
"""

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

# Allow `python tools/audit_dataset.py` from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import (
    FEATURE_DIM,
    configure_console,
    load_labels,
    parse_handedness_code,
)

configure_console()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--format", choices=["raw", "legacy"], default="raw")
    parser.add_argument("--min-per-class", type=int, default=10)
    return parser.parse_args()


def main():
    args = get_args()
    labels = load_labels(args.labels)
    dataset_path = Path(args.dataset)

    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    counts = [0] * len(labels)
    hand_counts = Counter()
    session_counts = Counter()
    column_counts = Counter()
    errors = []
    total_rows = 0

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as file:
        for line_number, row in enumerate(csv.reader(file), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            total_rows += 1
            column_counts[len(row)] += 1

            try:
                class_id = int(float(row[0]))
            except (TypeError, ValueError):
                errors.append(f"line {line_number}: invalid class id {row[0]!r}")
                continue

            if not 0 <= class_id < len(labels):
                errors.append(
                    f"line {line_number}: class id {class_id} outside 0..{len(labels) - 1}"
                )
                continue

            expected_min = 1 + FEATURE_DIM
            if len(row) < expected_min:
                errors.append(
                    f"line {line_number}: {len(row)} columns, expected at least {expected_min}"
                )
                continue

            feature_values = row[1:1 + FEATURE_DIM]
            try:
                values = [float(value) for value in feature_values]
            except ValueError:
                errors.append(f"line {line_number}: non-numeric feature value")
                continue

            if not all(math.isfinite(value) for value in values):
                errors.append(f"line {line_number}: NaN/inf feature value")
                continue

            counts[class_id] += 1

            if args.format == "raw":
                if len(row) >= 1 + FEATURE_DIM + 1:
                    hand = parse_handedness_code(row[1 + FEATURE_DIM])
                    if hand == "Unknown":
                        errors.append(
                            f"line {line_number}: invalid handedness "
                            f"{row[1 + FEATURE_DIM]!r}"
                        )
                    else:
                        hand_counts[hand] += 1
                else:
                    hand_counts["Unknown"] += 1

                if len(row) >= 1 + FEATURE_DIM + 2:
                    session_counts[row[1 + FEATURE_DIM + 1]] += 1
                else:
                    session_counts["<none>"] += 1
            else:
                session_counts["<legacy>"] += 1

    print(f"Dataset : {dataset_path}")
    print(f"Format  : {args.format}")
    print(f"Labels  : {len(labels)}")
    print(f"Rows    : {total_rows}")
    print(f"Columns : {dict(sorted(column_counts.items()))}")
    print()

    print("Samples per class:")
    missing = []
    low = []
    for index, label in enumerate(labels):
        count = counts[index]
        suffix = ""
        if count == 0:
            missing.append(label)
            suffix = "  <-- MISSING"
        elif count < args.min_per_class:
            low.append(label)
            suffix = f"  <-- low (< {args.min_per_class})"
        print(f"  {index:3d}  {label:20s} {count:6d}{suffix}")

    print()
    if args.format == "raw":
        print(f"Handedness: {dict(hand_counts)}")
        print(f"Sessions  : {len(session_counts)}")
        for session, count in sorted(session_counts.items()):
            print(f"  {session}: {count}")
        print()

    if missing:
        print(f"WARNING: missing classes: {missing}")
    if low:
        print(f"WARNING: low-sample classes: {low}")

    if errors:
        print()
        print(f"ERRORS ({len(errors)}):")
        for error in errors[:20]:
            print("  " + error)
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more")
        raise SystemExit(1)

    print("OK: dataset is readable.")


if __name__ == "__main__":
    main()
