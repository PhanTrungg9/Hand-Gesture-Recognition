import argparse
import csv
import os
import time
import urllib.request
from collections import deque

import cv2 as cv
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from core import (
    PREPROCESS_VERSION,
    calc_bounding_rect,
    calc_landmark_pixels,
    calc_raw_landmarks,
    configure_console,
    flatten_landmarks,
    geometric_handedness_hint,
    handedness_code,
    hud_text,
    load_labels,
    load_metadata,
    pre_process_landmark,
    resolve_handedness,
    smooth_prediction,
    validate_label_count,
    validate_preprocess_version,
)
from model import KeyPointClassifier
from utils import CvFpsCalc

configure_console()

HAND_MODEL_PATH = "model/hand_landmarker/hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/"
    "hand_landmarker.task"
)
MODEL_DIR = "model/keypoint_classifier_vi"


def ensure_model(path):
    """Tải model MediaPipe ở lần chạy đầu."""
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"Downloading hand_landmarker.task -> {path}")
    urllib.request.urlretrieve(HAND_MODEL_URL, path)


def default_model_dir():
    """Return the single active VSL model directory."""
    return MODEL_DIR


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help="cap width", type=int, default=960)
    parser.add_argument("--height", help="cap height", type=int, default=540)

    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument(
        "--min_detection_confidence",
        help="min_detection_confidence",
        type=float,
        default=0.7,
    )
    parser.add_argument(
        "--min_tracking_confidence",
        help="min_tracking_confidence",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--hand_model",
        help="path to MediaPipe hand_landmarker.task",
        type=str,
        default=HAND_MODEL_PATH,
    )

    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help=(
            "directory containing keypoint_classifier.tflite + labels; "
            "default: the single active VSL model"
        ),
    )
    parser.add_argument("--labels", type=str, default=None)
    parser.add_argument(
        "--person",
        type=str,
        default="ban",
        help="name used in the session id when logging samples",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            "CSV used when logging samples; defaults to data/keypoint.csv"
        ),
    )
    parser.add_argument(
        "--scale-mode",
        choices=["palm", "max"],
        default=None,
        help="override metadata.json",
    )
    parser.add_argument("--session-id", type=str, default=None)
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="run without a TFLite model; useful for collecting the first dataset",
    )
    parser.add_argument("--debug-handedness", action="store_true")
    parser.add_argument(
        "--handedness-convention",
        choices=["tasks", "legacy"],
        default="tasks",
    )
    parser.add_argument(
        "--detect-mirrored",
        action="store_true",
        help="debug only: run MediaPipe on the mirrored frame",
    )
    parser.add_argument(
        "--active-hand",
        choices=["both", "left", "right", "auto"],
        default="both",
        help="which hand(s) to display/classify",
    )
    parser.add_argument(
        "--log-hand",
        choices=["both", "left", "right", "auto"],
        default="auto",
        help="which hand to write into the dataset (auto = highest handedness score)",
    )
    parser.add_argument("--conf-threshold", type=float, default=0.5)
    parser.add_argument(
        "--min-log-confidence",
        type=float,
        default=0.5,
        help="(deprecated, ignored) samples are no longer filtered by model confidence",
    )
    parser.add_argument("--min-handedness-score", type=float, default=0.5)
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=7,
        help="majority-vote window in frames for the displayed label (0/1 = off)",
    )
    parser.add_argument(
        "--debug-top3",
        action="store_true",
        help="show the three most likely labels and their confidence",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=3,
        help="when auto-record is on, write one sample every N frames",
    )
    parser.add_argument(
        "--record-delay",
        type=float,
        default=1.0,
        help="seconds to wait after pressing R before auto-record starts saving",
    )
    parser.add_argument(
        "--steady-only",
        action="store_true",
        help=(
            "auto-record only saves frames where the wrist is nearly still; "
            "use for static signs only"
        ),
    )
    parser.add_argument(
        "--steady-threshold",
        type=float,
        default=0.05,
        help="max wrist movement per frame, relative to palm size, for --steady-only",
    )

    return parser.parse_args()


def count_samples(dataset_path, num_labels):
    counts = [0] * num_labels
    if not os.path.exists(dataset_path):
        return counts

    with open(dataset_path, "r", encoding="utf-8-sig", newline="") as file:
        for row in csv.reader(file):
            if not row:
                continue
            try:
                class_id = int(float(row[0]))
            except (TypeError, ValueError):
                continue
            if 0 <= class_id < num_labels:
                counts[class_id] += 1
    return counts


def append_sample(
    dataset_path,
    class_id,
    raw_landmarks,
    handedness_label,
    session_id,
):
    """Append one raw 21x2 landmark sample with handedness and session id."""
    os.makedirs(os.path.dirname(dataset_path) or ".", exist_ok=True)
    with open(dataset_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                int(class_id),
                *flatten_landmarks(raw_landmarks),
                handedness_code(handedness_label),
                session_id,
            ]
        )


def wrist_motion(raw_landmarks, prev_wrist):
    """Wrist displacement since the previous frame, relative to palm size."""
    wrist = np.array(raw_landmarks[0], dtype=np.float32)
    middle_mcp = np.array(raw_landmarks[9], dtype=np.float32)
    palm = float(np.linalg.norm(middle_mcp - wrist)) + 1e-6
    if prev_wrist is None:
        return wrist, None
    return wrist, float(np.linalg.norm(wrist - prev_wrist)) / palm


def update_state(key, state, num_labels):
    if key == -1:
        return state

    now = time.monotonic()
    toggle_keys = {110, 107, 114, 32}  # n, k, r, space
    if key in toggle_keys:
        toggle_times = state.setdefault("toggle_times", {})
        if now - toggle_times.get(key, 0.0) < 0.20:
            return state
        toggle_times[key] = now

    if key == 110:  # n
        state["mode"] = 0
        state["auto_record"] = False
    elif key == 107:  # k
        state["mode"] = 1
    elif key == 91:  # [
        state["label_id"] = (state["label_id"] - 1) % num_labels
        state["auto_record"] = False  # avoid recording into the wrong label
    elif key == 93:  # ]
        state["label_id"] = (state["label_id"] + 1) % num_labels
        state["auto_record"] = False
    elif 48 <= key <= 57:  # 0-9
        index = key - 48
        if index < num_labels:
            state["label_id"] = index
            state["auto_record"] = False
    elif key == 32:  # space
        if state["mode"] == 1:
            state["capture_one"] = True
    elif key == 114:  # r
        if state["mode"] == 1:
            state["auto_record"] = not state["auto_record"]
            state["auto_start"] = now
    elif key == 112:  # p
        print("Sample counts:", state["counts"])

    return state


def main():
    args = get_args()

    model_dir = os.path.normpath(args.model_dir or default_model_dir())
    label_path = args.labels or os.path.join(
        model_dir, "keypoint_classifier_label.csv"
    )
    metadata = load_metadata(model_dir)
    validate_preprocess_version(metadata, PREPROCESS_VERSION)
    scale_mode = args.scale_mode or metadata.get("scale_mode", "palm")
    canonical_hand = metadata.get("canonical_hand", "right")
    mirror_left = str(canonical_hand).lower() == "right"
    aspect_mode = str(metadata.get("aspect_mode", "square")).lower()
    aspect_ratio = 1.0 if aspect_mode == "square" else None
    session_id = args.session_id or time.strftime("%Y%m%d_%H%M%S")
    dataset_path = args.dataset or os.path.join("data", "keypoint.csv")

    labels = load_labels(label_path)
    model_path = os.path.join(model_dir, "keypoint_classifier.tflite")
    collect_only = args.collect_only or not os.path.exists(model_path)
    if collect_only:
        classifier = None
        print(
            "WARNING: no TFLite model found (or --collect-only). "
            "Running in collection-only mode."
        )
    else:
        classifier = KeyPointClassifier(
            model_path=model_path,
            score_th=0.0,
            invalid_value=-1,
        )
        validate_label_count(labels, classifier.num_classes)

    print(f"Model dir : {model_dir}")
    print(f"Labels    : {len(labels)} classes")
    print(f"Scale mode: {scale_mode}")
    print(f"Aspect mode: {aspect_mode}")
    print(f"Mirror L->R: {mirror_left}")
    print(f"Dataset   : {dataset_path}")
    print(f"Person    : {args.person}")
    print(f"Session   : {session_id}")
    print(f"Smoothing : {args.smooth_window} frame(s)")
    print(f"Rec delay : {args.record_delay:.1f}s")
    print(f"Steady    : {'on' if args.steady_only else 'off'}")
    print(f"Mode      : {'collection-only' if collect_only else 'recognition'}")
    print("Keys: n=normal, k=log keypoint, [ ]=label, space=capture, r=auto, p=print counts")

    state = {
        "mode": 1 if collect_only else 0,
        "label_id": 0,
        "auto_record": False,
        "auto_start": 0.0,
        "capture_one": False,
        "counts": count_samples(dataset_path, len(labels)),
        "last_save_time": 0.0,
        "toggle_times": {},
        "prev_wrist": {},
    }

    # Camera preparation ###################################################
    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    # Model load ###########################################################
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

    # FPS Measurement ######################################################
    cvFpsCalc = CvFpsCalc(buffer_len=10)

    smooth_length = max(1, args.smooth_window)
    prediction_histories = {
        "Left": deque(maxlen=smooth_length),
        "Right": deque(maxlen=smooth_length),
    }
    frame_count = 0

    while True:
        fps = cvFpsCalc.get()

        key = cv.waitKey(10)
        if key == 27:  # ESC
            break
        state = update_state(key, state, len(labels))

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        height, width = frame.shape[:2]

        # Detect on the original frame.  Only the display is mirrored.
        if args.detect_mirrored:
            detect_image = cv.flip(frame, 1)
            display_image = detect_image
        else:
            detect_image = frame
            display_image = cv.flip(frame, 1)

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

        hand_items = list(zip(results.hand_landmarks, results.handedness))
        if args.active_hand == "auto" and hand_items:
            hand_items = [max(hand_items, key=lambda item: item[1][0].score)]

        auto_log_hand_name = None
        if args.log_hand == "auto" and hand_items:
            best_log_hand = max(
                hand_items, key=lambda item: item[1][0].score
            )
            auto_log_hand_name = resolve_handedness(
                best_log_hand[1][0].category_name,
                input_mirrored=args.detect_mirrored,
                convention=args.handedness_convention,
            )

        capture_requested = bool(state["capture_one"])
        capture_target_present = False
        seen_hands = set()
        now = time.monotonic()
        record_ready = now - state.get("auto_start", 0.0) >= args.record_delay

        if hand_items:
            for hand_index, (hand_landmarks, handedness) in enumerate(hand_items):
                raw_label = handedness[0].category_name
                handedness_score = float(handedness[0].score)
                actual_hand = resolve_handedness(
                    raw_label,
                    input_mirrored=args.detect_mirrored,
                    convention=args.handedness_convention,
                )
                if actual_hand == "Unknown":
                    continue
                if args.active_hand == "right" and actual_hand != "Right":
                    continue
                if args.active_hand == "left" and actual_hand != "Left":
                    continue
                seen_hands.add(actual_hand)

                # Raw landmarks are always stored in the unmirrored convention.
                raw_landmarks = calc_raw_landmarks(
                    width,
                    height,
                    hand_landmarks,
                    mirror_x=args.detect_mirrored,
                    aspect_ratio=aspect_ratio,
                )
                features = pre_process_landmark(
                    raw_landmarks,
                    is_left=(actual_hand == "Left" and mirror_left),
                    scale_mode=scale_mode,
                )

                # Wrist motion for the steady-only filter.
                wrist, motion = wrist_motion(
                    raw_landmarks, state["prev_wrist"].get(actual_hand)
                )
                state["prev_wrist"][actual_hand] = wrist
                is_steady = motion is not None and motion < args.steady_threshold

                if classifier is None:
                    class_id = -1
                    confidence = 1.0
                    label = "collect"
                else:
                    class_id, confidence = classifier(
                        features, return_confidence=True
                    )
                    label = (
                        labels[class_id]
                        if 0 <= class_id < len(labels)
                        else "?"
                    )

                if args.log_hand == "both":
                    is_log_target = True
                elif args.log_hand == "left":
                    is_log_target = actual_hand == "Left"
                elif args.log_hand == "right":
                    is_log_target = actual_hand == "Right"
                else:
                    is_log_target = actual_hand == auto_log_hand_name
                if is_log_target:
                    capture_target_present = True

                should_log = False
                if state["mode"] == 1 and is_log_target:
                    if (
                        state["auto_record"]
                        and record_ready
                        and (is_steady or not args.steady_only)
                        and frame_count % max(1, args.log_every) == 0
                    ):
                        should_log = True
                    if capture_requested:
                        should_log = True

                # No filtering by model confidence: it belongs to the predicted
                # class, not to the label being recorded.
                if should_log and handedness_score >= args.min_handedness_score:
                    append_sample(
                        dataset_path,
                        state["label_id"],
                        raw_landmarks,
                        actual_hand,
                        session_id,
                    )
                    state["counts"][state["label_id"]] += 1
                    state["last_save_time"] = time.monotonic()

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

                debug_text = ""
                if args.debug_handedness:
                    geometric_hint = geometric_handedness_hint(
                        raw_landmarks,
                        input_mirrored=args.detect_mirrored,
                    )
                    debug_text = (
                        f"raw={raw_label} actual={actual_hand} "
                        f"geo={geometric_hint} h={handedness_score:.2f}"
                    )
                if args.debug_top3 and classifier is not None:
                    top_three = classifier.predict(features, top_k=3)
                    top_text = " ".join(
                        f"{hud_text(labels[class_index]) if 0 <= class_index < len(labels) else '?'}"
                        f":{score:.2f}"
                        for class_index, score in top_three
                    )
                    debug_text = (
                        f"{debug_text} | {top_text}" if debug_text else top_text
                    )

                if classifier is None:
                    display_label = "collecting"
                    display_confidence = None
                else:
                    display_label = hud_text(label)
                    display_confidence = confidence
                    if smooth_length > 1:
                        prediction_histories[actual_hand].append(
                            (class_id, confidence)
                        )
                        smooth_label, smooth_confidence = smooth_prediction(
                            prediction_histories[actual_hand], labels
                        )
                        if smooth_label != "?":
                            display_label = hud_text(smooth_label)
                            display_confidence = smooth_confidence
                    if display_confidence < args.conf_threshold:
                        display_label = f"{display_label}?"

                display_image = draw_bounding_rect(
                    True, display_image, brect
                )
                display_image = draw_landmarks(
                    display_image, pixel_landmarks
                )
                display_image = draw_info_text(
                    display_image,
                    brect,
                    actual_hand,
                    display_label,
                    display_confidence,
                    debug_text,
                )

        # Drop stale votes and wrist history as soon as a hand leaves the frame.
        for hand_name, history in prediction_histories.items():
            if hand_name not in seen_hands:
                history.clear()
                state["prev_wrist"].pop(hand_name, None)

        # A pending Space capture is consumed only when the selected log hand
        # was actually present in this frame.
        if capture_requested and capture_target_present:
            state["capture_one"] = False

        display_image = draw_info(
            display_image,
            fps,
            state,
            labels,
            session_id,
            collect_only,
            record_delay=args.record_delay,
        )

        cv.imshow("Hand Gesture Recognition", display_image)

    hands.close()
    cap.release()
    cv.destroyAllWindows()


HAND_CONNECTIONS = [
    (2, 3), (3, 4),                    # thumb
    (5, 6), (6, 7), (7, 8),            # index
    (9, 10), (10, 11), (11, 12),       # middle
    (13, 14), (14, 15), (15, 16),      # ring
    (17, 18), (18, 19), (19, 20),      # little
    (0, 1), (1, 2), (2, 5), (5, 9),    # palm
    (9, 13), (13, 17), (17, 0),
]
FINGERTIPS = {4, 8, 12, 16, 20}


def draw_landmarks(image, landmark_point):
    if len(landmark_point) > 0:
        for start, end in HAND_CONNECTIONS:
            cv.line(
                image, tuple(landmark_point[start]), tuple(landmark_point[end]),
                (0, 0, 0), 6,
            )
            cv.line(
                image, tuple(landmark_point[start]), tuple(landmark_point[end]),
                (255, 255, 255), 2,
            )

    # Key Points
    for index, landmark in enumerate(landmark_point):
        radius = 8 if index in FINGERTIPS else 5
        cv.circle(image, (landmark[0], landmark[1]), radius, (255, 255, 255), -1)
        cv.circle(image, (landmark[0], landmark[1]), radius, (0, 0, 0), 1)

    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        cv.rectangle(
            image,
            (brect[0], brect[1]),
            (brect[2], brect[3]),
            (0, 0, 0),
            1,
        )
    return image


def draw_info_text(
    image,
    brect,
    handedness,
    hand_sign_text,
    confidence,
    debug_text="",
):
    cv.rectangle(
        image,
        (brect[0], brect[1]),
        (brect[2], brect[1] - 22),
        (0, 0, 0),
        -1,
    )

    if confidence is None:
        info_text = f"{handedness}:{hand_sign_text}"
    else:
        info_text = f"{handedness}:{hand_sign_text} ({confidence:.2f})"
    cv.putText(
        image,
        info_text,
        (brect[0] + 5, brect[1] - 4),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv.LINE_AA,
    )

    if debug_text:
        cv.putText(
            image,
            debug_text,
            (brect[0] + 5, brect[3] + 18),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv.LINE_AA,
        )

    return image


def draw_info(
    image,
    fps,
    state,
    labels,
    session_id,
    collect_only=False,
    record_delay=0.0,
):
    cv.putText(
        image,
        "FPS:" + str(fps),
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        4,
        cv.LINE_AA,
    )
    cv.putText(
        image,
        "FPS:" + str(fps),
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )

    if collect_only:
        mode_text = (
            "COLLECTION ONLY - NO MODEL"
            if state["mode"] == 1
            else "COLLECTION ONLY - NORMAL"
        )
    else:
        mode_text = "NORMAL" if state["mode"] == 0 else "LOGGING KEYPOINT"
    cv.putText(
        image,
        "MODE:" + mode_text,
        (10, 90),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255) if collect_only else (255, 255, 255),
        1,
        cv.LINE_AA,
    )

    if state["mode"] == 1:
        label_id = state["label_id"]
        label = (
            hud_text(labels[label_id])
            if 0 <= label_id < len(labels)
            else "?"
        )
        count = (
            state["counts"][label_id]
            if 0 <= label_id < len(state["counts"])
            else 0
        )
        cv.putText(
            image,
            f"LABEL {label_id + 1}/{len(labels)}: {label}",
            (10, 115),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
        cv.putText(
            image,
            f"COUNT:{count}  SESSION:{session_id}",
            (10, 140),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
        cv.putText(
            image,
            "SPACE:capture  R:auto  [ ]:label",
            (10, 165),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
        if state["auto_record"]:
            remaining = record_delay - (
                time.monotonic() - state.get("auto_start", 0.0)
            )
            if remaining > 0:
                rec_text = f"GET READY {remaining:.1f}s"
                rec_color = (0, 200, 255)
            else:
                rec_text = "AUTO REC"
                rec_color = (0, 0, 255)
            cv.putText(
                image,
                rec_text,
                (10, 190),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                rec_color,
                2,
                cv.LINE_AA,
            )
        if time.monotonic() - state.get("last_save_time", 0.0) < 0.5:
            cv.putText(
                image,
                "SAVED",
                (10, 215),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv.LINE_AA,
            )

    return image


if __name__ == "__main__":
    main()