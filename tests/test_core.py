#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit tests that do not require a camera.

Run with:

    python -m unittest discover -s tests -v
"""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core import (
    FEATURE_DIM,
    calc_raw_landmarks,
    geometric_handedness_hint,
    handedness_code,
    hud_text,
    load_labels,
    pre_process_landmark,
    resolve_handedness,
    swap_handedness,
)


ROOT = Path(__file__).resolve().parents[1]


def make_right_hand():
    """A simple synthetic right hand (all values are arbitrary but asymmetric)."""
    points = [[0.0, 0.0] for _ in range(21)]
    points[0] = [0.0, 0.0]      # wrist
    points[1] = [0.2, -0.3]
    points[2] = [0.35, -0.5]
    points[3] = [0.5, -0.65]
    points[4] = [0.65, -0.8]    # thumb tip
    points[5] = [0.1, -1.0]     # index MCP
    points[6] = [0.05, -1.25]
    points[7] = [0.0, -1.45]
    points[8] = [-0.05, -1.6]   # index tip
    points[9] = [-0.1, -1.05]   # middle MCP
    points[10] = [-0.15, -1.3]
    points[11] = [-0.2, -1.5]
    points[12] = [-0.25, -1.65]
    points[13] = [-0.3, -1.0]
    points[14] = [-0.35, -1.2]
    points[15] = [-0.4, -1.4]
    points[16] = [-0.45, -1.5]
    points[17] = [-0.5, -0.9]   # pinky MCP
    points[18] = [-0.55, -1.05]
    points[19] = [-0.6, -1.2]
    points[20] = [-0.65, -1.3]
    return points


class LandmarkTests(unittest.TestCase):
    def test_feature_dimension(self):
        features = pre_process_landmark(make_right_hand())
        self.assertEqual(len(features), FEATURE_DIM)
        self.assertEqual(FEATURE_DIM, 42)

    def test_wrist_is_zero(self):
        features = pre_process_landmark(make_right_hand())
        self.assertAlmostEqual(features[0], 0.0, places=6)
        self.assertAlmostEqual(features[1], 0.0, places=6)

    def test_left_mirror_matches_right(self):
        right = make_right_hand()
        left = [[-x, y] for x, y in right]

        right_features = pre_process_landmark(right, is_left=False)
        left_features = pre_process_landmark(left, is_left=True)

        np.testing.assert_allclose(
            right_features,
            left_features,
            atol=1e-6,
            err_msg="Left hand mirroring must produce the same features as right hand.",
        )

    def test_scale_modes_are_finite(self):
        for scale_mode in ("palm", "max"):
            features = pre_process_landmark(
                make_right_hand(), scale_mode=scale_mode
            )
            self.assertEqual(len(features), FEATURE_DIM)
            self.assertTrue(np.all(np.isfinite(features)))

    def test_global_mirror_matches_premirrored_input(self):
        right = make_right_hand()
        mirrored = [[-x, y] for x, y in right]
        np.testing.assert_allclose(
            pre_process_landmark(right, mirror_x=True),
            pre_process_landmark(mirrored, mirror_x=False),
            atol=1e-6,
        )

    def test_legacy_mirrored_geometry_matches_old_pixel_features(self):
        rng = np.random.default_rng(123)
        points = rng.random((21, 2))
        width, height = 960, 540

        # Old app: detect on cv.flip(frame, 1), then use pixel coordinates.
        old_pixels = [
            [(1.0 - x) * width, y * height] for x, y in points
        ]
        old_features = pre_process_landmark(
            old_pixels, scale_mode="max"
        )

        # New app: detect unmirrored, aspect-correct x, then mirror globally.
        new_raw = [[x * (width / height), y] for x, y in points]
        new_features = pre_process_landmark(
            new_raw, scale_mode="max", mirror_x=True
        )

        np.testing.assert_allclose(new_features, old_features, atol=1e-6)

    def test_aspect_ratio_override(self):
        landmarks = [
            SimpleNamespace(x=0.25, y=0.5) for _ in range(21)
        ]
        width, height = 960, 540

        auto = calc_raw_landmarks(width, height, landmarks)
        self.assertAlmostEqual(auto[0][0], 0.25 * (width / height))

        square = calc_raw_landmarks(
            width, height, landmarks, aspect_ratio=1.0
        )
        self.assertAlmostEqual(square[0][0], 0.25)
        self.assertAlmostEqual(square[0][1], 0.5)

        compressed = calc_raw_landmarks(
            width, height, landmarks, aspect_ratio=0.75
        )
        self.assertAlmostEqual(compressed[0][0], 0.25 * 0.75)


class HandednessTests(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(swap_handedness("Left"), "Right")
        self.assertEqual(swap_handedness("Right"), "Left")
        self.assertEqual(swap_handedness("Unknown"), "Unknown")

    def test_tasks_convention(self):
        self.assertEqual(
            resolve_handedness("Left", input_mirrored=False, convention="tasks"),
            "Left",
        )
        self.assertEqual(
            resolve_handedness("Left", input_mirrored=True, convention="tasks"),
            "Right",
        )

    def test_legacy_convention(self):
        self.assertEqual(
            resolve_handedness("Left", input_mirrored=False, convention="legacy"),
            "Right",
        )
        self.assertEqual(
            resolve_handedness("Left", input_mirrored=True, convention="legacy"),
            "Left",
        )

    def test_handedness_code(self):
        self.assertEqual(handedness_code("Right"), 1)
        self.assertEqual(handedness_code("Left"), 0)
        self.assertEqual(handedness_code("Unknown"), -1)

    def test_geometric_hint_unmirrored(self):
        points = [[0.0, 0.0] for _ in range(21)]
        points[0] = [0.0, 0.0]
        points[5] = [1.0, -1.0]   # index MCP
        points[17] = [-1.0, -1.0]  # pinky MCP
        self.assertEqual(
            geometric_handedness_hint(points, input_mirrored=False),
            "Right",
        )

    def test_geometric_hint_mirrored(self):
        points = [[0.0, 0.0] for _ in range(21)]
        points[0] = [0.0, 0.0]
        points[5] = [-1.0, -1.0]
        points[17] = [1.0, -1.0]
        self.assertEqual(
            geometric_handedness_hint(points, input_mirrored=True),
            "Right",
        )


class LabelTests(unittest.TestCase):
    def test_vietnamese_labels(self):
        labels = load_labels(
            ROOT / "model" / "keypoint_classifier_vi"
            / "keypoint_classifier_label.csv"
        )
        self.assertEqual(len(labels), 25)
        self.assertEqual(labels[4], "đ")
        self.assertEqual(labels[-2], "DẤU MŨ")
        self.assertEqual(labels[-1], "DẤU MÓC")

    def test_hud_aliases_are_ascii(self):
        self.assertEqual(hud_text("đ"), "dd")
        self.assertEqual(hud_text("DẤU MŨ"), "DAU MU")
        self.assertEqual(hud_text("DẤU MÓC"), "DAU MOC")
        self.assertEqual(hud_text("a"), "a")


if __name__ == "__main__":
    unittest.main()
