#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Left/right handedness helpers.

MediaPipe Tasks changed the handedness convention compared with the legacy
``mp.solutions.hands`` API:

* Tasks (current): ``Left``/``Right`` refer to the subject's hands for an
  unmirrored input.  Mirroring the image swaps the labels.
* Legacy: handedness assumes that the input image is already mirrored.

The desktop app detects on the original (unmirrored) frame, so the Tasks
convention is correct by default.  ``resolve_handedness`` also supports the
legacy convention for older MediaPipe installations.
"""

from __future__ import annotations

from typing import Sequence

WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
PINKY_MCP = 17


def normalize_handedness_label(label) -> str | None:
    """Return ``"Left"``, ``"Right"`` or ``None`` for an unknown label."""
    if label is None:
        return None
    text = str(label).strip().lower()
    if text in {"left", "l", "0"}:
        return "Left"
    if text in {"right", "r", "1"}:
        return "Right"
    return None


def swap_handedness(label) -> str:
    normalised = normalize_handedness_label(label)
    if normalised == "Left":
        return "Right"
    if normalised == "Right":
        return "Left"
    return "Unknown"


def resolve_handedness(
    raw_label,
    input_mirrored: bool = False,
    convention: str = "tasks",
) -> str:
    """Resolve MediaPipe's raw label to the user's actual hand.

    Parameters
    ----------
    raw_label:
        ``handedness[0].category_name`` from MediaPipe.
    input_mirrored:
        ``True`` if the frame passed to MediaPipe had already been flipped
        horizontally.
    convention:
        ``"tasks"`` for the current MediaPipe Tasks API or ``"legacy"`` for
        ``mp.solutions.hands``.
    """
    label = normalize_handedness_label(raw_label)
    if label is None:
        return "Unknown"

    if convention == "tasks":
        return swap_handedness(label) if input_mirrored else label
    if convention == "legacy":
        return label if input_mirrored else swap_handedness(label)
    raise ValueError(f"Unknown handedness convention: {convention!r}")


def handedness_code(label) -> int:
    """Return ``1`` for right, ``0`` for left and ``-1`` for unknown."""
    normalised = normalize_handedness_label(label)
    if normalised == "Right":
        return 1
    if normalised == "Left":
        return 0
    return -1


def parse_handedness_code(value) -> str:
    """Parse a dataset handedness column (``0``/``1``/``L``/``R``)."""
    normalised = normalize_handedness_label(value)
    return normalised or "Unknown"


def geometric_handedness_hint(
    landmarks: Sequence[Sequence[float]],
    input_mirrored: bool = False,
) -> str:
    """Heuristic sanity check, not a replacement for MediaPipe handedness.

    The heuristic assumes the palm is facing the camera and the fingers point
    upwards.  It is only used by the debug tool to cross-check MediaPipe.
    """
    if len(landmarks) < 18:
        return "Unknown"

    wrist_x, wrist_y = landmarks[WRIST]
    index_x, index_y = landmarks[INDEX_MCP]
    pinky_x, pinky_y = landmarks[PINKY_MCP]

    index_x -= wrist_x
    index_y -= wrist_y
    pinky_x -= wrist_x
    pinky_y -= wrist_y

    cross = index_x * pinky_y - index_y * pinky_x
    if abs(cross) < 1e-9:
        return "Unknown"

    # Unmirrored right hand -> cross < 0.  Mirrored right hand -> cross > 0.
    right_sign = 1.0 if input_mirrored else -1.0
    return "Right" if cross * right_sign > 0 else "Left"
