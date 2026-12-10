#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge several raw landmark CSVs into one training file.

Raw format (45 columns):
    class_id, x0, y0, ..., x20, y20, handedness, session_id

The tool only concatenates and validates.  It never rewrites labels and never
drops a source silently: every input is listed in ``<output>.manifest.json``
with its SHA256 and row count.

Example
-------
python tools/build_dataset.py `
  --inputs data/derived/ext_vsl_rf/keypoint.csv data/raw/own/ban/*/keypoint.csv `
  --output data/derived/train_all.csv
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import FEATURE_DIM, configure_console, load_labels, parse_handedness_code

configure_console()

RAW_COLUMNS = 1 + FEATURE_DIM + 2


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--labels",
        default="model/keypoint_classifier_vi/keypoint_classifier_label.csv",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_inputs(patterns):
    import glob

    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise SystemExit(f"No file matches: {pattern}")
        paths.extend(Path(match) for match in matches)
    return paths


def validate_row(row, line_number, label_count):
    if len(row) != RAW_COLUMNS:
        return None, f"line {line_number}: {len(row)} columns, need {RAW_COLUMNS}"
    try:
        class_id = int(float(row[0]))
        values = [float(value) for value in row[1:1 + FEATURE_DIM]]
    except ValueError:
        return None, f"line {line_number}: non-numeric value"
    if not 0 <= class_id < label_count:
        return None, f"line {line_number}: class {class_id} outside range"
    if not all(math.isfinite(value) for value in values):
        return None, f"line {line_number}: NaN/inf"
    handedness = parse_handedness_code(row[1 + FEATURE_DIM])
    if handedness == "Unknown":
        return None, f"line {line_number}: bad handedness {row[1 + FEATURE_DIM]!r}"
    session_id = row[1 + FEATURE_DIM + 1].strip() or "unknown"
    return (class_id, values, handedness, session_id), None


def main():
    args = get_args()
    labels = load_labels(args.labels)
    inputs = resolve_inputs(args.inputs)
    output_path = Path(args.output)

    per_input = []
    per_class = Counter()
    sessions = set()
    errors = []
    total = 0

    sinks = []
    if not args.dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        handle = output_path.open("w", encoding="utf-8", newline="")
        writer = csv.writer(handle)
        sinks.append((writer, handle))

    try:
        for path in inputs:
            rows = 0
            with path.open("r", encoding="utf-8-sig", newline="") as file:
                for line_number, row in enumerate(csv.reader(file), start=1):
                    if not row or all(not cell.strip() for cell in row):
                        continue
                    parsed, error = validate_row(row, line_number, len(labels))
                    if error:
                        errors.append(f"{path}: {error}")
                        continue
                    class_id, values, handedness, session_id = parsed
                    sessions.add(session_id)
                    per_class[labels[class_id]] += 1
                    rows += 1
                    total += 1
                    if sinks:
                        sinks[0][0].writerow(
                            [
                                class_id,
                                *[f"{value:.6f}" for value in values],
                                1 if handedness == "Right" else 0,
                                session_id,
                            ]
                        )
            per_input.append(
                {
                    "path": str(path.resolve()),
                    "sha256": sha256(path),
                    "rows": rows,
                }
            )
            print(f"Loaded {rows:6d} rows <- {path}")
    finally:
        for _, handle in sinks:
            handle.close()

    print()
    print(f"Total rows : {total}")
    print(f"Sessions   : {len(sessions)}")
    print(f"Errors     : {len(errors)}")
    for message in errors[:10]:
        print("  " + message)
    if len(errors) > 10:
        print(f"  ... and {len(errors) - 10} more")

    print()
    for index, label in enumerate(labels):
        count = per_class.get(label, 0)
        marker = "  <-- MISSING" if count == 0 else ""
        print(f"  {index:3d}  {label:20s} {count:6d}{marker}")

    if args.dry_run:
        print()
        print("Dry run complete. Nothing written.")
        return

    manifest = {
        "output": str(output_path.resolve()),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "labels_file": str(Path(args.labels).resolve()),
        "labels_sha256": sha256(args.labels),
        "rows": total,
        "sessions": len(sessions),
        "inputs": per_input,
    }
    output_path.with_suffix(output_path.suffix + ".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print()
    print(f"Output   : {output_path}")
    print(f"Manifest : {output_path}.manifest.json")


if __name__ == "__main__":
    main()
