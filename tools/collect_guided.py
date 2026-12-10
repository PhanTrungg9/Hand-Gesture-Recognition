#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Guided webcam collection for the Vietnamese keypoint classifier.

Unlike the main app's manual logging mode, this script walks through the label
file by itself: it shows the letter to perform, waits a moment, records a few
samples, and moves on.  One pass over 25 classes takes a couple of minutes.

    python tools/collect_guided.py --person ban --hand right

Data is written in the same raw format as the app:

    data/raw/own/<person>/<session>/keypoint.csv

Then adapt the model to your hand:

    python tools/finetune_keypoint_classifier.py ^
        --model-dir model/keypoint_classifier_vi ^
        --personal "data/raw/own/ban/*/keypoint.csv" ^
        --output-dir model/keypoint_classifier_vi_personal
"""

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import HAND_MODEL_PATH, append_sample, ensure_model
from core import (
    calc_raw_landmarks,
    configure_console,
    hud_text,
    load_labels,
    load_metadata,
    pre_process_landmark,
    resolve_handedness,
)

configure_console()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", required=True, help="folder name, e.g. ban")
    parser.add_argument(
        "--session", default=time.strftime("%Y%m%d_%H%M%S"), help="session id"
    )
    parser.add_argument(
        "--classes",
        default="all",
        help="'all' or a comma-separated list of labels (e.g. a,đ,h,i,m,r,x)",
    )
    parser.add_argument("--samples-per-class", type=int, default=15)
    parser.add_argument(
        "--passes",
        type=int,
        default=2,
        help="repeat the class list; each pass gets its own session id "
        "(needed for an honest session-based validation split)",
    )
    parser.add_argument("--prepare-seconds", type=float, default=2.0)
    parser.add_argument("--record-seconds", type=float, default=6.0)
    parser.add_argument("--log-every", type=int, default=4)
    parser.add_argument("--hand", choices=["right", "left", "auto"], default="right")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--hand-model", default=HAND_MODEL_PATH)
    parser.add_argument(
        "--model-dir",
        default="model/keypoint_classifier_vi",
        help="used for labels + preprocessing metadata",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    return parser.parse_args()


def parse_classes(text, labels):
    if text.strip().lower() == "all":
        return list(range(len(labels)))
    wanted = [part.strip() for part in text.split(",") if part.strip()]
    index_by_label = {label: index for index, label in enumerate(labels)}
    index_by_label.update(
        {label.lower(): index for index, label in enumerate(labels)}
    )
    aliases = {
        "dd": "đ",
        "dau mu": "DẤU MŨ",
        "dau moc": "DẤU MÓC",
    }
    indices = []
    for label in wanted:
        key = aliases.get(label.lower(), label)
        if key in index_by_label:
            indices.append(index_by_label[key])
        elif key.lower() in index_by_label:
            indices.append(index_by_label[key.lower()])
        else:
            raise SystemExit(f"Unknown label {label!r}; choose from {labels}")
    return indices


def draw_panel(image, lines, color=(255, 255, 255), start_y=40, scale=0.8):
    y = start_y
    for line in lines:
        cv.putText(
            image,
            line,
            (24, y),
            cv.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            4,
            cv.LINE_AA,
        )
        cv.putText(
            image,
            line,
            (24, y),
            cv.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            2,
            cv.LINE_AA,
        )
        y += int(34 * scale / 0.8)


def main():
    args = get_args()
    model_dir = Path(args.model_dir)
    labels = load_labels(model_dir / "keypoint_classifier_label.csv")
    metadata = load_metadata(model_dir)
    scale_mode = metadata.get("scale_mode", "palm")
    aspect_mode = str(metadata.get("aspect_mode", "square")).lower()
    aspect_ratio = 1.0 if aspect_mode == "square" else None
    canonical_hand = str(metadata.get("canonical_hand", "right")).lower()
    mirror_left = canonical_hand == "right"
    legacy_geometry = canonical_hand == "none"

    class_indices = parse_classes(args.classes, labels)
    session_id = f"own_{args.person}_{args.session}"
    output_path = Path(
        args.output
        or Path("data") / "raw" / "own" / args.person / args.session / "keypoint.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Labels     : {len(labels)}")
    print(f"Classes    : {[labels[index] for index in class_indices]}")
    print(f"Samples    : {args.samples_per_class} per class")
    print(f"Aspect     : {aspect_mode}")
    print(f"Hand       : {args.hand}")
    print(f"Session    : {session_id}")
    print(f"Output     : {output_path}")
    print("Keys: q/ESC = quit, space = skip current class")

    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    ensure_model(args.hand_model)
    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.device}")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=args.hand_model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=args.min_detection_confidence,
        min_hand_presence_confidence=args.min_detection_confidence,
        min_tracking_confidence=0.5,
    )
    total_saved = Counter()
    total_needed = Counter()
    start = time.monotonic()
    quit_requested = False
    passes = max(1, args.passes)

    with vision.HandLandmarker.create_from_options(options) as hands:
        for pass_index in range(1, passes + 1):
            if quit_requested:
                break
            pass_session = (
                f"{session_id}_p{pass_index}" if passes > 1 else session_id
            )
            saved = Counter()
            print(f"\nPass {pass_index}/{passes} ({pass_session})")
            for class_index in class_indices:
                if quit_requested:
                    break
                label = labels[class_index]
                needed = max(1, args.samples_per_class)
                total_needed[label] += needed

                # Get-ready phase.
                prepare_until = time.monotonic() + args.prepare_seconds
                key = -1
                skipped = False
                while time.monotonic() < prepare_until:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    display = cv.flip(frame, 1)
                    remaining = max(0.0, prepare_until - time.monotonic())
                    draw_panel(
                        display,
                        [
                            f"Pass {pass_index}/{passes}  Next: {hud_text(label)}",
                            f"Get ready  {remaining:.1f}s",
                            f"{args.hand} hand, palm to camera",
                        ],
                        color=(0, 255, 255),
                    )
                    cv.imshow("Guided collection", display)
                    key = cv.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        quit_requested = True
                        break
                    if key == 32:  # skip
                        skipped = True
                        break

                if quit_requested or skipped:
                    continue

                # Record phase.
                record_until = time.monotonic() + args.record_seconds
                frame_index = 0
                while (
                    time.monotonic() < record_until
                    and saved[label] < needed
                    and not quit_requested
                ):
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    frame_index += 1
                    height, width = frame.shape[:2]
                    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                    result = hands.detect_for_video(
                        mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb),
                        ),
                        int((time.monotonic() - start) * 1000),
                    )

                    best = None
                    for hand_landmarks, handedness in zip(
                        result.hand_landmarks, result.handedness
                    ):
                        actual = resolve_handedness(
                            handedness[0].category_name,
                            input_mirrored=False,
                            convention="tasks",
                        )
                        if args.hand != "auto" and actual.lower() != args.hand:
                            continue
                        score = float(handedness[0].score)
                        if best is None or score > best[0]:
                            best = (score, hand_landmarks, actual)

                    captured = False
                    if (
                        best is not None
                        and frame_index % max(1, args.log_every) == 0
                    ):
                        _, hand_landmarks, actual = best
                        raw = calc_raw_landmarks(
                            width,
                            height,
                            hand_landmarks,
                            aspect_ratio=aspect_ratio,
                        )
                        features = pre_process_landmark(
                            raw,
                            is_left=(actual == "Left" and mirror_left),
                            scale_mode=scale_mode,
                            mirror_x=legacy_geometry,
                        )
                        append_sample(
                            str(output_path),
                            "raw",
                            class_index,
                            raw,
                            features,
                            actual,
                            pass_session,
                        )
                        saved[label] += 1
                        total_saved[label] += 1
                        captured = True

                    display = cv.flip(frame, 1)
                    progress = saved[label] / needed
                    bar_width = int(
                        (display.shape[1] - 48) * min(1.0, progress)
                    )
                    cv.rectangle(
                        display,
                        (24, display.shape[0] - 42),
                        (display.shape[1] - 24, display.shape[0] - 24),
                        (80, 80, 80),
                        -1,
                    )
                    cv.rectangle(
                        display,
                        (24, display.shape[0] - 42),
                        (24 + bar_width, display.shape[0] - 24),
                        (0, 220, 0),
                        -1,
                    )
                    draw_panel(
                        display,
                        [
                            f"Pass {pass_index}/{passes}  RECORD: "
                            f"{hud_text(label)}  {saved[label]}/{needed}",
                            "hold the sign, tiny movements are fine",
                            "" if best else "NO HAND - move your hand into view",
                        ],
                        color=(0, 255, 0) if captured else (0, 200, 255),
                    )
                    cv.imshow("Guided collection", display)
                    key = cv.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        quit_requested = True

                print(
                    f"  {label:10s} {saved[label]:3d}/{needed}"
                    + ("  (timeout)" if saved[label] < needed else "")
                )

    cap.release()
    cv.destroyAllWindows()

    print()
    print(f"Saved {sum(total_saved.values())} samples to {output_path}")
    for class_index in class_indices:
        label = labels[class_index]
        if total_saved[label] < total_needed[label]:
            print(
                f"  WARNING: {label} only {total_saved[label]}/"
                f"{total_needed[label]} samples"
            )
    print()
    print("Next:")
    print(
        "  python tools/finetune_keypoint_classifier.py "
        f"--model-dir {model_dir} "
        f'--personal "data/raw/own/{args.person}/*/keypoint.csv" '
        f"--output-dir {model_dir}_personal"
    )


if __name__ == "__main__":
    main()
