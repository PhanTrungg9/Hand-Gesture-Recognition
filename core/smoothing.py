#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Temporal smoothing for real-time keypoint predictions."""

from __future__ import annotations


def smooth_prediction(history, labels):
    """Return ``(label, confidence)`` from recent ``(class_id, confidence)``.

    A strict majority of the window must agree before the smoothed label is
    returned; otherwise the latest prediction is used so the display still
    reacts immediately when the user changes sign.
    """
    if not history:
        return "?", 0.0

    totals = {}
    counts = {}
    for class_id, confidence in history:
        totals[class_id] = totals.get(class_id, 0.0) + confidence
        counts[class_id] = counts.get(class_id, 0) + 1

    winner = max(totals, key=totals.get)
    needed = max(2, len(history) // 2 + 1)
    if counts[winner] < needed:
        class_id, confidence = history[-1]
    else:
        class_id = winner
        confidence = totals[winner] / counts[winner]

    label = labels[class_id] if 0 <= class_id < len(labels) else "?"
    return label, float(confidence)
