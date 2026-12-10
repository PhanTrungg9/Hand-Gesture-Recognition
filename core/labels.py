#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Label and model-metadata helpers."""

from __future__ import annotations

import json
from pathlib import Path

# OpenCV's Hershey fonts are ASCII-only.  Keep Vietnamese labels in the model
# and dataset, but use readable ASCII aliases on the video overlay.
HUD_ALIASES = {
    "đ": "dd",
    "DẤU MŨ": "DAU MU",
    "DẤU MÓC": "DAU MOC",
}


def hud_text(label: str) -> str:
    """Return an ASCII-safe label for ``cv2.putText``."""
    return HUD_ALIASES.get(label, label)


def load_labels(path) -> list[str]:
    """Load one label per line.

    The line number is the class id.  ``utf-8-sig`` is used so that CSV files
    saved by Excel/Notepad with a BOM still work.
    """
    label_path = Path(path)
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")

    with label_path.open("r", encoding="utf-8-sig") as file:
        labels = [line.strip() for line in file if line.strip()]

    if not labels:
        raise ValueError(f"Label file is empty: {label_path}")
    return labels


def load_metadata(model_dir) -> dict:
    """Load ``metadata.json`` from a model directory, or return ``{}``."""
    path = Path(model_dir) / "metadata.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_label_count(labels: list[str], num_classes: int | None) -> None:
    """Raise a clear error when the label file and model do not match."""
    if num_classes is None:
        return
    if len(labels) != int(num_classes):
        raise ValueError(
            "Label/model mismatch: "
            f"{len(labels)} labels but the model outputs {int(num_classes)} classes. "
            "Make sure keypoint_classifier_label.csv matches the trained model."
        )


def validate_preprocess_version(metadata: dict, current_version: int) -> None:
    """Warn by raising if a model was trained with different preprocessing."""
    version = metadata.get("preprocess_version")
    if version is None:
        return

    # Legacy models were trained on the old max-abs preprocessed CSV.  The new
    # app still supports them with ``--scale-mode max`` when they are loaded
    # from the legacy directory, so do not reject version 1 outright.
    if (
        int(version) == 1
        and str(metadata.get("dataset_format", "")).lower() == "legacy"
    ):
        print(
            "WARNING: legacy preprocess_version=1 model. "
            "Use --scale-mode max for this model."
        )
        return

    if int(version) != int(current_version):
        raise ValueError(
            "Preprocess version mismatch: "
            f"model={version}, code={current_version}. "
            "Retrain the model or use the matching code version."
        )
