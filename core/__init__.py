"""Shared recognition core used by the desktop app and future web backend."""

from .console import configure_console
from .handedness import (
    geometric_handedness_hint,
    handedness_code,
    normalize_handedness_label,
    parse_handedness_code,
    resolve_handedness,
    swap_handedness,
)
from .labels import (
    hud_text,
    load_labels,
    load_metadata,
    validate_label_count,
    validate_preprocess_version,
)
from .landmarks import (
    FEATURE_DIM,
    NUM_LANDMARKS,
    PREPROCESS_VERSION,
    bounding_rect,
    calc_bounding_rect,
    calc_landmark_pixels,
    calc_raw_landmarks,
    flatten_landmarks,
    pre_process_landmark,
)
from .smoothing import smooth_prediction

__all__ = [
    "FEATURE_DIM",
    "NUM_LANDMARKS",
    "PREPROCESS_VERSION",
    "smooth_prediction",
    "bounding_rect",
    "calc_bounding_rect",
    "calc_landmark_pixels",
    "calc_raw_landmarks",
    "configure_console",
    "flatten_landmarks",
    "geometric_handedness_hint",
    "handedness_code",
    "hud_text",
    "load_labels",
    "load_metadata",
    "normalize_handedness_label",
    "parse_handedness_code",
    "pre_process_landmark",
    "resolve_handedness",
    "swap_handedness",
    "validate_label_count",
    "validate_preprocess_version",
]
