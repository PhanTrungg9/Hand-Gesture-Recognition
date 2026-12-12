#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HTTP API for the VSL 25-class web frontend.

Run from the project root:

    .venv313\\Scripts\\python.exe server.py

The browser sends one JPEG frame per request (``Content-Type: image/jpeg``).
The endpoint returns normalized landmarks and the model's top predictions so
the React app can draw the overlay and smooth labels without duplicating any
recognition logic.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
import urllib.request
from contextlib import asynccontextmanager

import cv2 as cv
import numpy as np
import mediapipe as mp
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from core import (
    PREPROCESS_VERSION,
    calc_raw_landmarks,
    hud_text,
    load_labels,
    load_metadata,
    pre_process_landmark,
    resolve_handedness,
    validate_label_count,
    validate_preprocess_version,
)
from model import KeyPointClassifier

HAND_MODEL_PATH = "model/hand_landmarker/hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/"
    "hand_landmarker.task"
)
MODEL_DIR = "model/keypoint_classifier_vi"
MAX_IMAGE_BYTES = 12 * 1024 * 1024

CONFIG = {
    "model_dir": MODEL_DIR,
    "hand_model": HAND_MODEL_PATH,
    "min_detection_confidence": 0.7,
    "min_tracking_confidence": 0.5,
}


def ensure_hand_model(path: str) -> None:
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"Downloading hand_landmarker.task -> {path}")
    urllib.request.urlretrieve(HAND_MODEL_URL, path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = os.path.normpath(CONFIG["model_dir"])
    label_path = os.path.join(model_dir, "keypoint_classifier_label.csv")
    model_path = os.path.join(model_dir, "keypoint_classifier.tflite")

    metadata = load_metadata(model_dir)
    validate_preprocess_version(metadata, PREPROCESS_VERSION)
    labels = load_labels(label_path)
    classifier = KeyPointClassifier(
        model_path=model_path,
        score_th=0.0,
        invalid_value=-1,
    )
    validate_label_count(labels, classifier.num_classes)

    ensure_hand_model(CONFIG["hand_model"])
    hand_landmarker = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=CONFIG["hand_model"]
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=CONFIG[
                "min_detection_confidence"
            ],
            min_hand_presence_confidence=CONFIG[
                "min_detection_confidence"
            ],
            min_tracking_confidence=CONFIG["min_tracking_confidence"],
        )
    )

    app.state.labels = labels
    app.state.metadata = metadata
    app.state.classifier = classifier
    app.state.hand_landmarker = hand_landmarker
    app.state.inference_lock = threading.Lock()
    app.state.started_at = time.time()

    print(f"Model     : {model_path}")
    print(f"Labels    : {len(labels)} classes")
    print(
        "Preprocess: "
        f"{metadata.get('preprocess_version', PREPROCESS_VERSION)}"
    )
    print("API ready : http://127.0.0.1:8000/api/health")

    try:
        yield
    finally:
        hand_landmarker.close()


app = FastAPI(
    title="VSL 25-class API",
    description="Vietnamese sign-language recognition from webcam frames.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _normalized_landmarks(landmarks) -> list[dict[str, float]]:
    return [
        {"x": float(point.x), "y": float(point.y)}
        for point in landmarks
    ]


def _normalized_bbox(landmarks, padding: float = 0.02) -> dict[str, float]:
    xs = [float(point.x) for point in landmarks]
    ys = [float(point.y) for point in landmarks]
    return {
        "x1": max(0.0, min(xs) - padding),
        "y1": max(0.0, min(ys) - padding),
        "x2": min(1.0, max(xs) + padding),
        "y2": min(1.0, max(ys) + padding),
    }


def _recognize_bytes(data: bytes, state) -> dict:
    started = time.perf_counter()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image body")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large")

    encoded = np.frombuffer(data, dtype=np.uint8)
    frame = cv.imdecode(encoded, cv.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode JPEG/PNG image",
        )

    height, width = frame.shape[:2]
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(rgb),
    )

    metadata = state.metadata
    scale_mode = metadata.get("scale_mode", "palm")
    canonical_hand = metadata.get("canonical_hand", "right")
    mirror_left = str(canonical_hand).lower() == "right"
    aspect_mode = str(metadata.get("aspect_mode", "square")).lower()
    aspect_ratio = 1.0 if aspect_mode == "square" else None

    with state.inference_lock:
        results = state.hand_landmarker.detect(mp_image)

    hands: list[dict] = []
    for hand_landmarks, handedness in zip(
        results.hand_landmarks, results.handedness
    ):
        if not hand_landmarks or not handedness:
            continue

        raw_handedness = handedness[0].category_name
        handedness_score = float(handedness[0].score)
        actual_hand = resolve_handedness(
            raw_handedness,
            input_mirrored=False,
            convention="tasks",
        )
        if actual_hand == "Unknown":
            continue

        raw_landmarks = calc_raw_landmarks(
            width,
            height,
            hand_landmarks,
            mirror_x=False,
            aspect_ratio=aspect_ratio,
        )
        features = pre_process_landmark(
            raw_landmarks,
            is_left=(actual_hand == "Left" and mirror_left),
            scale_mode=scale_mode,
        )
        top = state.classifier.predict(features, top_k=5)
        top_items = [
            {
                "class_id": int(class_id),
                "label": state.labels[class_id],
                "display_label": hud_text(state.labels[class_id]),
                "confidence": float(confidence),
            }
            for class_id, confidence in top
        ]
        best = top_items[0]
        hands.append(
            {
                "handedness": actual_hand,
                "raw_handedness": raw_handedness,
                "handedness_score": handedness_score,
                "label": best["label"],
                "display_label": best["display_label"],
                "confidence": best["confidence"],
                "top": top_items,
                "landmarks": _normalized_landmarks(hand_landmarks),
                "bbox": _normalized_bbox(hand_landmarks),
            }
        )

    hands.sort(key=lambda item: item["confidence"], reverse=True)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        "hands": hands,
        "image": {"width": width, "height": height},
        "latency_ms": round(latency_ms, 2),
        "model": {
            "name": metadata.get("model_name", MODEL_DIR),
            "num_classes": len(state.labels),
            "test_accuracy": metadata.get("test_accuracy"),
        },
    }


@app.get("/")
def root():
    return {
        "name": "VSL 25-class API",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health")
def health(request: Request):
    state = request.app.state
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - state.started_at, 2),
        "num_classes": len(state.labels),
        "labels": state.labels,
        "model": state.metadata.get("model_name", MODEL_DIR),
        "test_accuracy": state.metadata.get("test_accuracy"),
        "preprocess_version": state.metadata.get(
            "preprocess_version", PREPROCESS_VERSION
        ),
    }


@app.post("/api/recognize")
async def recognize(request: Request):
    body = await request.body()
    return await run_in_threadpool(
        _recognize_bytes, body, request.app.state
    )


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    parser.add_argument("--hand-model", default=HAND_MODEL_PATH)
    parser.add_argument(
        "--min-detection-confidence", type=float, default=0.7
    )
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = get_args()
    CONFIG.update(
        {
            "model_dir": args.model_dir,
            "hand_model": args.hand_model,
            "min_detection_confidence": args.min_detection_confidence,
            "min_tracking_confidence": args.min_tracking_confidence,
        }
    )
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
