#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert a public image dataset into the project's raw landmark format.

This tool is deliberately explicit: it never guesses labels.  Every source
class must be present in a label-map CSV with ``status=approved``.

Supported inputs
----------------
* Hugging Face image-classification parquet file (``image`` + ``label``)
* Folder of ``<class_name>/*.jpg`` images (Roboflow export layout)
* ZIP of a YOLO/darknet detection export (``train/valid/test`` folders with
  ``<image>.jpg`` + ``<image>.txt`` and ``_darknet.labels``).  The annotated
  class is used; bounding boxes only filter MediaPipe detections.  Every
  matched hand becomes one row, so two-handed signs yield two samples.

Output (raw format, 45 columns)
-------------------------------
    class_id, x0,y0, ..., x20,y20, handedness, session_id

``handedness`` is ``0=Left`` / ``1=Right``.  Landmarks are stored exactly as
detected on the unmirrored image, so training can apply the normal
wrist-origin + palm-scale preprocessing later.

Examples
--------
python tools/ingest_images.py `
  --parquet C:/tmp/asl.parquet `
  --label-map data/manifests/labels/label_map.ext_asl_v03.csv `
  --output data/derived/ext_asl_v03/keypoint.csv `
  --session-id ext_asl_v03

python tools/ingest_images.py `
  --yolo-zip C:/tmp/vsl.zip --max-hands 2 `
  --label-map data/manifests/labels/label_map.ext_vsl_rf.csv `
  --output data/derived/ext_vsl_rf/keypoint.csv `
  --session-id ext_vsl_rf
"""

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import (
    calc_raw_landmarks,
    configure_console,
    handedness_code,
    load_labels,
    resolve_handedness,
)

configure_console()

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_args():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parquet", help="Hugging Face image parquet file")
    source.add_argument("--images-dir", help="folder with one sub-folder per class")
    source.add_argument("--yolo-zip", help="YOLO/darknet export zip (jpg + txt labels)")
    parser.add_argument("--label-map", required=True)
    parser.add_argument("--labels", default="model/keypoint_classifier_vi/keypoint_classifier_label.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--session-id", default=None)
    parser.add_argument(
        "--session-mode",
        choices=["filename", "constant"],
        default="filename",
        help="filename = one group per base image name (avoids augmentation leakage)",
    )
    parser.add_argument(
        "--max-hands",
        type=int,
        default=1,
        help="how many detected hands to write per image (0 = every hand)",
    )
    parser.add_argument("--hand-model", default="model/hand_landmarker/hand_landmarker.task")
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument(
        "--class-names",
        default=None,
        help="comma-separated names for parquet label ids when metadata is missing",
    )
    parser.add_argument("--limit-per-class", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_label_map(path):
    """Return ``{source_class: target_class}`` for approved rows only."""
    mapping = {}
    skipped = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"source_class", "target_class", "status"}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit(
                f"Label map needs columns {sorted(required)}, got {reader.fieldnames}"
            )
        for row in reader:
            source = (row.get("source_class") or "").strip()
            target = (row.get("target_class") or "").strip()
            status = (row.get("status") or "").strip().lower()
            if not source:
                continue
            if status == "approved" and target:
                mapping[source] = target
            else:
                skipped[source] = status or "pending"
    return mapping, skipped


def base_session_name(path_text):
    """Group augmentations of the same source image into one session."""
    stem = Path(str(path_text)).stem
    if ".rf." in stem:
        # Roboflow export: 89_jpg.rf.<hash> -> 89
        stem = stem.split(".rf.")[0]
    for marker in ("_aug_", "-aug-", "_flip_", "_rot_"):
        if marker in stem:
            stem = stem.split(marker)[0]
    if stem.endswith("_jpg"):
        stem = stem[:-4]
    return stem


def parquet_class_names(parquet):
    """Read the class names stored by Hugging Face, if present."""
    metadata = parquet.schema_arrow.metadata or {}
    raw_meta = metadata.get(b"huggingface")
    if not raw_meta:
        return {}
    try:
        info = json.loads(raw_meta.decode("utf-8")).get("info", {})
        label_feature = info.get("features", {}).get("label", {})
        dtype = label_feature.get("dtype", label_feature)
        class_label = dtype.get("class_label", dtype)
        names = class_label.get("names", {})
    except (ValueError, AttributeError, TypeError):
        return {}
    if isinstance(names, list):
        return {index: name for index, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(key): value for key, value in names.items()}
    return {}


def iter_parquet(path, fallback_names=None):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    names = parquet_class_names(parquet) or (fallback_names or {})

    for group_index in range(parquet.num_row_groups):
        table = parquet.read_row_group(group_index)
        for row in table.to_pylist():
            image = row["image"]
            if isinstance(image, dict):
                yield image["bytes"], image.get("path") or "", names.get(
                    int(row["label"]), str(row["label"])
                )
            else:
                raise SystemExit("Unexpected parquet image column type")


def iter_folder(root):
    root = Path(root)
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_SUFFIXES:
                yield image_path.read_bytes(), image_path.name, class_dir.name


def iter_yolo_zip(path):
    """Yield ``(blob, name, class_name, boxes)`` from a YOLO/darknet export.

    ``boxes`` is a list of normalised ``(cx, cy, w, h)`` boxes.  Images whose
    label file references more than one class are transition frames; they are
    yielded with an empty ``class_name`` so the caller counts and skips them.
    """
    import zipfile

    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        member_set = set(members)
        split_names = {}
        for member in members:
            if member.endswith("_darknet.labels"):
                split = member.split("/")[0]
                split_names[split] = [
                    line.strip()
                    for line in archive.read(member).decode("utf-8-sig").splitlines()
                    if line.strip()
                ]
        default_names = split_names.get("train") or next(
            iter(split_names.values()), []
        )

        for member in sorted(members):
            if Path(member).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_member = member.rsplit(".", 1)[0] + ".txt"
            if label_member not in member_set:
                continue

            class_ids = set()
            boxes = []
            for row in archive.read(label_member).decode("utf-8-sig").splitlines():
                fields = row.split()
                if len(fields) < 5:
                    continue
                try:
                    class_ids.add(int(float(fields[0])))
                    boxes.append(tuple(float(value) for value in fields[1:5]))
                except ValueError:
                    continue
            if not class_ids:
                continue

            name = Path(member).name
            blob = archive.read(member)
            split = member.split("/")[0]
            names = split_names.get(split, default_names)
            if len(class_ids) != 1:
                yield blob, name, "", boxes
                continue
            class_id = class_ids.pop()
            if not 0 <= class_id < len(names):
                yield blob, name, "", boxes
                continue
            yield blob, name, names[class_id], boxes


def landmark_box(landmarks):
    """Normalised bounding box of a MediaPipe hand (x1, y1, x2, y2)."""
    xs = [float(point.x) for point in landmarks]
    ys = [float(point.y) for point in landmarks]
    return min(xs), min(ys), max(xs), max(ys)


def box_matches(detected, annotated, min_iou=0.1):
    """True when a detected hand box overlaps an annotated YOLO box."""
    ax1 = annotated[0] - annotated[2] / 2.0
    ay1 = annotated[1] - annotated[3] / 2.0
    ax2 = annotated[0] + annotated[2] / 2.0
    ay2 = annotated[1] + annotated[3] / 2.0

    center_x = (detected[0] + detected[2]) / 2.0
    center_y = (detected[1] + detected[3]) / 2.0
    if ax1 <= center_x <= ax2 and ay1 <= center_y <= ay2:
        return True

    ix1 = max(detected[0], ax1)
    iy1 = max(detected[1], ay1)
    ix2 = min(detected[2], ax2)
    iy2 = min(detected[3], ay2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False

    intersection = (ix2 - ix1) * (iy2 - iy1)
    union = (
        (detected[2] - detected[0]) * (detected[3] - detected[1])
        + annotated[2] * annotated[3]
        - intersection
    )
    return union > 0 and intersection / union >= min_iou


def decode_rgb(blob):
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(blob)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(image)


def main():
    args = get_args()
    labels = load_labels(args.labels)
    label_to_id = {label: index for index, label in enumerate(labels)}
    label_map, skipped_map = load_label_map(args.label_map)

    unknown_targets = sorted(set(label_map.values()) - set(labels))
    if unknown_targets:
        raise SystemExit(
            f"Label map points to labels missing from {args.labels}: {unknown_targets}"
        )

    session_id = args.session_id or "external"
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    handle_model = Path(args.hand_model)
    if not handle_model.exists():
        raise SystemExit(f"Hand model not found: {handle_model}")

    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(handle_model)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=max(1, args.max_hands) if args.max_hands else 2,
        min_hand_detection_confidence=args.min_detection_confidence,
        min_hand_presence_confidence=args.min_detection_confidence,
    )

    stats = Counter()
    per_class = Counter()
    session_ids = set()

    records = []
    fallback_names = {}
    if args.class_names:
        parts = [part.strip() for part in args.class_names.split(",") if part.strip()]
        fallback_names = {index: name for index, name in enumerate(parts)}
    source_iter = (
        iter_parquet(args.parquet, fallback_names)
        if args.parquet
        else iter_folder(args.images_dir)
        if args.images_dir
        else iter_yolo_zip(args.yolo_zip)
    )
    source_name = args.parquet or args.images_dir or args.yolo_zip

    print(f"Scanning source: {source_name}")
    buffered = {}
    for blob, name, source_class, boxes in source_iter:
        stats["seen"] += 1
        if args.max_images and stats["seen"] > args.max_images:
            break
        source_class = str(source_class)
        target = label_map.get(source_class)
        if target is None:
            stats["unmapped"] += 1
            continue
        if args.limit_per_class:
            if buffered.get(source_class, 0) >= args.limit_per_class:
                stats["limit_skipped"] += 1
                continue
            buffered[source_class] = buffered.get(source_class, 0) + 1
        # Keep only the encoded bytes; decoding happens one image at a time so
        # that a 10k-image dataset does not hold gigabytes of RGB arrays in RAM.
        records.append((blob, name, source_class, target, boxes))

    print(f"Images queued : {len(records)}")
    print(f"Unmapped      : {stats['unmapped']}")
    print(f"Limit skipped : {stats['limit_skipped']}")

    if args.dry_run:
        print("Dry run complete. Nothing written.")
        return

    with vision.HandLandmarker.create_from_options(options) as hands, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as output:
        writer = csv.writer(output)
        total = len(records)
        for index, (blob, name, source_class, target, boxes) in enumerate(
            records, start=1
        ):
            if index % 500 == 0 or index == total:
                print(
                    f"  {index}/{total} written={stats['written']} "
                    f"no_hand={stats['no_hand']}",
                    flush=True,
                )
            try:
                rgb = decode_rgb(blob)
            except Exception:
                stats["decode_error"] += 1
                continue
            height, width = rgb.shape[:2]
            result = hands.detect(
                mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb),
                )
            )
            if not result.hand_landmarks:
                stats["no_hand"] += 1
                continue

            detected = list(zip(result.hand_landmarks, result.handedness))
            if boxes:
                matched = [
                    pair
                    for pair in detected
                    if any(box_matches(landmark_box(pair[0]), box) for box in boxes)
                ]
                if matched:
                    detected = matched
                else:
                    stats["no_box_match"] += 1
            if len(detected) > 1:
                stats["multi_hand_images"] += 1
            if args.max_hands:
                detected = detected[: args.max_hands]

            if args.session_mode == "filename":
                group = f"{session_id}:{source_class}:{base_session_name(name)}"
            else:
                group = session_id

            for hand_landmarks, hand_categories in detected:
                handedness = resolve_handedness(
                    hand_categories[0].category_name,
                    input_mirrored=False,
                    convention="tasks",
                )
                code = handedness_code(handedness)
                if code < 0:
                    stats["unknown_handedness"] += 1
                    continue

                raw = calc_raw_landmarks(width, height, hand_landmarks)
                session_ids.add(group)

                writer.writerow(
                    [
                        label_to_id[target],
                        *[f"{value:.6f}" for point in raw for value in point],
                        code,
                        group,
                    ]
                )
                stats["written"] += 1
                per_class[target] += 1

        if hasattr(hands, "close"):
            hands.close()

    print()
    print(f"Written       : {stats['written']}")
    print(f"No hand       : {stats['no_hand']}")
    print(f"No box match  : {stats['no_box_match']}")
    print(f"Two-hand imgs : {stats['multi_hand_images']}")
    print(f"Bad handedness: {stats['unknown_handedness']}")
    print(f"Decode errors : {stats['decode_error']}")
    print(f"Sessions      : {len(session_ids)}")
    print(f"Output        : {output_path}")
    print()
    for index, label in enumerate(labels):
        count = per_class.get(label, 0)
        marker = "  <-- MISSING" if count == 0 else ""
        print(f"  {index:3d}  {label:20s} {count:6d}{marker}")

    if skipped_map:
        print()
        print("Source classes not approved (skipped):")
        for name, status in sorted(skipped_map.items()):
            print(f"  {name:20s} {status}")


if __name__ == "__main__":
    main()
