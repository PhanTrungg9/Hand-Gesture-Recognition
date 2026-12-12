#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Webcam check for MediaPipe Left/Right handedness.

Run from the repository root:

    python tools/check_handedness.py

Then raise your RIGHT hand with the palm facing the camera.  The overlay should
show ``actual=Right``.  Raise your LEFT hand and it should show
``actual=Left``.

If the labels are reversed, try one of:

    python tools/check_handedness.py --handedness-convention legacy
    python tools/check_handedness.py --detect-mirrored

This tool is intentionally a diagnostic; the main app uses the unmirrored
detection path by default.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Allow `python tools/check_handedness.py` from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import HAND_MODEL_PATH, ensure_model
from core import (
    calc_bounding_rect,
    calc_landmark_pixels,
    calc_raw_landmarks,
    configure_console,
    geometric_handedness_hint,
    resolve_handedness,
)

configure_console()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--hand_model", type=str, default=HAND_MODEL_PATH)
    parser.add_argument(
        "--min_detection_confidence", type=float, default=0.7
    )
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)
    parser.add_argument(
        "--handedness-convention",
        choices=["tasks", "legacy"],
        default="tasks",
    )
    parser.add_argument("--detect-mirrored", action="store_true")
    parser.add_argument("--use_static_image_mode", action="store_true")
    return parser.parse_args()


def main():
    args = get_args()

    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    ensure_model(args.hand_model)
    running_mode = (
        vision.RunningMode.IMAGE
        if args.use_static_image_mode
        else vision.RunningMode.VIDEO
    )
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=args.hand_model),
            running_mode=running_mode,
            num_hands=2,
            min_hand_detection_confidence=args.min_detection_confidence,
            min_hand_presence_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )
    )
    start_time = time.monotonic()

    print("Raise your RIGHT hand, palm to camera, fingers up.")
    print("Expected: actual=Right. Press q or ESC to quit.")
    print("If actual is wrong, try --handedness-convention legacy or --detect-mirrored.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if args.detect_mirrored:
            detect_image = cv.flip(frame, 1)
            display_image = detect_image
        else:
            detect_image = frame
            display_image = cv.flip(frame, 1)

        height, width = frame.shape[:2]
        rgb_image = cv.cvtColor(detect_image, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_image),
        )

        if args.use_static_image_mode:
            results = hands.detect(mp_image)
        else:
            results = hands.detect_for_video(
                mp_image, int((time.monotonic() - start_time) * 1000)
            )

        for hand_landmarks, handedness in zip(
            results.hand_landmarks, results.handedness
        ):
            raw_label = handedness[0].category_name
            score = float(handedness[0].score)
            actual = resolve_handedness(
                raw_label,
                input_mirrored=args.detect_mirrored,
                convention=args.handedness_convention,
            )
            raw_landmarks = calc_raw_landmarks(
                width,
                height,
                hand_landmarks,
                mirror_x=args.detect_mirrored,
            )
            geometric = geometric_handedness_hint(
                raw_landmarks,
                input_mirrored=args.detect_mirrored,
            )

            pixel_landmarks = calc_landmark_pixels(
                width,
                height,
                hand_landmarks,
                mirror_x=not args.detect_mirrored,
            )
            brect = calc_bounding_rect(
                width,
                height,
                hand_landmarks,
                mirror_x=not args.detect_mirrored,
            )

            cv.rectangle(
                display_image,
                (brect[0], brect[1]),
                (brect[2], brect[3]),
                (0, 255, 0),
                1,
            )
            for point in pixel_landmarks:
                cv.circle(
                    display_image,
                    (point[0], point[1]),
                    3,
                    (0, 255, 255),
                    -1,
                )

            line_1 = f"raw={raw_label} actual={actual} h={score:.2f}"
            line_2 = f"geometric hint={geometric}"
            cv.putText(
                display_image,
                line_1,
                (brect[0] + 5, max(20, brect[1] - 24)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv.LINE_AA,
            )
            cv.putText(
                display_image,
                line_2,
                (brect[0] + 5, max(40, brect[1] - 6)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv.LINE_AA,
            )

            print(
                f"raw={raw_label:5s} actual={actual:5s} "
                f"geometric={geometric:5s} score={score:.3f}"
            )

        cv.putText(
            display_image,
            "Raise RIGHT hand, palm to camera. q/ESC to quit.",
            (10, 30),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
        cv.imshow("Handedness check", display_image)

        key = cv.waitKey(10)
        if key == 27 or key == ord("q"):
            break

    hands.close()
    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
