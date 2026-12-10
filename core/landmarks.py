#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Landmark helpers shared by the desktop app and the future web backend.

The functions in this module intentionally do not import OpenCV so that they
can be reused by a FastAPI/WebSocket backend later.

Coordinate convention
---------------------
MediaPipe returns ``x`` normalised by image width and ``y`` normalised by image
height.  Multiplying ``x`` by ``width / height`` keeps the hand shape square
regardless of the camera aspect ratio.  The absolute scale is removed later by
``pre_process_landmark``.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 2
PREPROCESS_VERSION = 2

WRIST = 0
MIDDLE_MCP = 9


def calc_raw_landmarks(
    image_width: int,
    image_height: int,
    landmarks: Iterable,
    mirror_x: bool = False,
    aspect_ratio: float | None = None,
) -> list[list[float]]:
    """Return raw landmarks as ``[[x, y], ...]``.

    Parameters
    ----------
    image_width, image_height:
        Size of the image that was passed to MediaPipe.
    landmarks:
        MediaPipe landmarks (objects with ``.x`` and ``.y``).
    mirror_x:
        Reflect the coordinates horizontally.  Use this when MediaPipe was run
        on an already mirrored frame and you want to convert the landmarks back
        to the unmirrored convention used by the model.
    aspect_ratio:
        Multiply ``x`` by this value.  ``None`` uses ``width / height`` (true
        hand geometry).  Pass ``1.0`` to match models trained on square
        (aspect-corrected) source frames, such as the public VSL dataset.
    """
    if image_height <= 0:
        raise ValueError("image_height must be positive")
    aspect = image_width / image_height if aspect_ratio is None else float(aspect_ratio)
    result: list[list[float]] = []
    for landmark in landmarks:
        x = float(landmark.x)
        if mirror_x:
            x = 1.0 - x
        result.append([x * aspect, float(landmark.y)])
    return result


def calc_landmark_pixels(
    image_width: int,
    image_height: int,
    landmarks: Iterable,
    mirror_x: bool = False,
) -> list[list[int]]:
    """Return integer pixel coordinates for drawing."""
    pixels: list[list[int]] = []
    for landmark in landmarks:
        x = 1.0 - float(landmark.x) if mirror_x else float(landmark.x)
        px = int(x * image_width)
        py = int(float(landmark.y) * image_height)
        px = min(max(px, 0), image_width - 1)
        py = min(max(py, 0), image_height - 1)
        pixels.append([px, py])
    return pixels


def bounding_rect(pixel_landmarks: Sequence[Sequence[int]], padding: int = 0) -> list[int]:
    """Bounding box ``[x1, y1, x2, y2]`` from pixel landmarks."""
    if not pixel_landmarks:
        return [0, 0, 0, 0]
    xs = [int(point[0]) for point in pixel_landmarks]
    ys = [int(point[1]) for point in pixel_landmarks]
    return [
        min(xs) - padding,
        min(ys) - padding,
        max(xs) + padding,
        max(ys) + padding,
    ]


def calc_bounding_rect(
    image_width: int,
    image_height: int,
    landmarks: Iterable,
    mirror_x: bool = False,
    padding: int = 0,
) -> list[int]:
    """Bounding box from MediaPipe landmarks."""
    return bounding_rect(
        calc_landmark_pixels(image_width, image_height, landmarks, mirror_x=mirror_x),
        padding=padding,
    )


def flatten_landmarks(landmark_list: Sequence[Sequence[float]]) -> list[float]:
    """Flatten ``[[x0, y0], ...]`` to ``[x0, y0, ...]``."""
    return [float(value) for point in landmark_list for value in point]


def pre_process_landmark(
    landmark_list: Sequence[Sequence[float]],
    is_left: bool = False,
    scale_mode: str = "palm",
    mirror_x: bool = False,
) -> list[float]:
    """Convert 21 landmarks into the 42-value model input.

    Steps
    -----
    1. Translate so the wrist is at ``(0, 0)``.
    2. Optionally mirror ``x`` for the whole hand (``mirror_x``).  The legacy
       6-class model was trained on the already-flipped webcam frame, so it
       needs this even for right-hand samples.
    3. If the hand is the left hand, mirror ``x`` so that one model can be used
       for both hands.  This is a horizontal mirror (``x -> -x`` relative to
       the wrist), not a vertical flip.
    4. Flatten to 42 values.
    5. Normalise by either the wrist -> middle-MCP distance (``palm``) or the
       maximum absolute coordinate (``max``).
    """
    if len(landmark_list) != NUM_LANDMARKS:
        raise ValueError(
            f"Expected {NUM_LANDMARKS} landmarks, got {len(landmark_list)}"
        )

    temp = [[float(point[0]), float(point[1])] for point in landmark_list]
    base_x, base_y = temp[WRIST]
    for point in temp:
        point[0] -= base_x
        point[1] -= base_y

    if mirror_x:
        for point in temp:
            point[0] = -point[0]

    if is_left:
        for point in temp:
            point[0] = -point[0]

    flat = flatten_landmarks(temp)

    if scale_mode == "palm":
        middle_x, middle_y = temp[MIDDLE_MCP]
        scale = math.hypot(middle_x, middle_y)
    elif scale_mode == "max":
        scale = max((abs(value) for value in flat), default=0.0)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

    if not math.isfinite(scale) or scale <= 1e-9:
        # Degenerate detection (all points at the wrist).  Fall back to the
        # maximum coordinate so the model still receives finite values.
        scale = max((abs(value) for value in flat), default=0.0)

    if scale <= 1e-9:
        return [0.0] * FEATURE_DIM

    return [value / scale for value in flat]
