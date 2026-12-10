#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""End-to-end checks for the raw dataset format shared by app and training."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import app
from core import pre_process_landmark
from tools.train_keypoint_classifier import augment_raw_landmarks, load_dataset


def make_landmarks():
    points = [[0.0, 0.0] for _ in range(21)]
    for index in range(21):
        points[index] = [0.01 * index, -0.02 * index]
    return points


class RawDatasetTests(unittest.TestCase):
    def test_app_training_roundtrip(self):
        landmarks = make_landmarks()
        features = pre_process_landmark(
            landmarks, is_left=False, scale_mode="palm"
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = str(Path(temp_dir) / "keypoint.csv")
            app.append_sample(
                dataset_path,
                "raw",
                0,
                landmarks,
                features,
                "Right",
                "session-1",
            )

            with open(dataset_path, "r", encoding="utf-8", newline="") as file:
                rows = list(csv.reader(file))

            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]), 45)
            self.assertEqual(rows[0][0], "0")
            self.assertEqual(rows[0][-2], "1")  # Right
            self.assertEqual(rows[0][-1], "session-1")

            X, y, groups, skipped, hand_counter = load_dataset(
                dataset_path,
                labels=["a"],
                dataset_format="raw",
                scale_mode="palm",
            )

            self.assertEqual(skipped, [])
            self.assertEqual(len(y), 1)
            self.assertEqual(int(y[0]), 0)
            self.assertEqual(groups[0], "session-1")
            self.assertEqual(hand_counter["Right"], 1)
            np.testing.assert_allclose(X[0], features, atol=1e-6)

    def test_left_hand_is_mirrored_in_training(self):
        right = make_landmarks()
        left = [[-x, y] for x, y in right]

        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = str(Path(temp_dir) / "keypoint.csv")
            right_features = pre_process_landmark(
                right, is_left=False, scale_mode="palm"
            )
            left_features = pre_process_landmark(
                left, is_left=True, scale_mode="palm"
            )
            app.append_sample(
                dataset_path,
                "raw",
                0,
                left,
                left_features,
                "Left",
                "session-left",
            )

            X, _, _, skipped, _ = load_dataset(
                dataset_path,
                labels=["a"],
                dataset_format="raw",
                scale_mode="palm",
            )
            self.assertEqual(skipped, [])
            np.testing.assert_allclose(X[0], right_features, atol=1e-6)

    def test_raw_landmarks_are_returned(self):
        landmarks = make_landmarks()
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = str(Path(temp_dir) / "keypoint.csv")
            app.append_sample(
                dataset_path,
                "raw",
                0,
                landmarks,
                pre_process_landmark(landmarks, is_left=False, scale_mode="palm"),
                "Left",
                "session-1",
            )
            X, y, groups, skipped, _, raw, is_left = load_dataset(
                dataset_path,
                labels=["a"],
                dataset_format="raw",
                scale_mode="palm",
                return_raw=True,
            )
            self.assertEqual(skipped, [])
            self.assertEqual(len(y), 1)
            self.assertEqual(raw.shape, (1, 21, 2))
            self.assertTrue(bool(is_left[0]))
            np.testing.assert_allclose(raw[0], np.asarray(landmarks), atol=1e-6)

    def test_geometry_augmentation(self):
        raw = np.asarray([make_landmarks()], dtype=np.float32)
        y = np.asarray([0], dtype=np.int32)
        is_left = np.asarray([False])

        features, labels = augment_raw_landmarks(
            raw,
            y,
            is_left,
            scale_mode="palm",
            copies=4,
            max_rotation=20.0,
            aspect=0.2,
            seed=1,
        )
        self.assertEqual(features.shape, (4, 42))
        self.assertEqual(labels.tolist(), [0, 0, 0, 0])
        baseline = pre_process_landmark(
            raw[0].tolist(), is_left=False, scale_mode="palm"
        )
        # Each augmented copy runs through the same preprocessing, so shape
        # stays valid while geometry varies with the random transform.
        for row in features:
            self.assertTrue(np.all(np.isfinite(row)))
        self.assertFalse(np.allclose(features[0], baseline))

    def test_geometry_augmentation_off_by_default(self):
        raw = np.asarray([make_landmarks()], dtype=np.float32)
        features, labels = augment_raw_landmarks(
            raw,
            np.asarray([0], dtype=np.int32),
            np.asarray([False]),
            scale_mode="palm",
            copies=0,
            max_rotation=0.0,
            aspect=0.0,
            seed=1,
        )
        self.assertIsNone(features)
        self.assertIsNone(labels)


class SmoothingTests(unittest.TestCase):
    def test_empty_history(self):
        self.assertEqual(app.smooth_prediction([], ["a"]), ("?", 0.0))

    def test_majority_wins(self):
        history = [(0, 0.9), (1, 0.8), (0, 0.7)]
        label, confidence = app.smooth_prediction(history, ["a", "b"])
        self.assertEqual(label, "a")
        self.assertAlmostEqual(confidence, 0.8, places=6)

    def test_no_majority_uses_latest(self):
        history = [(0, 0.9), (1, 0.8)]
        label, _ = app.smooth_prediction(history, ["a", "b"])
        self.assertEqual(label, "b")

    def test_out_of_range_label(self):
        label, _ = app.smooth_prediction([(5, 0.9)], ["a"])
        self.assertEqual(label, "?")


class StateTests(unittest.TestCase):
    def make_state(self):
        return {
            "mode": 0,
            "label_id": 0,
            "auto_record": False,
            "capture_one": False,
            "counts": [0, 0, 0],
            "toggle_times": {},
        }

    def test_keyboard_state(self):
        state = self.make_state()

        state = app.update_state(107, state, 3)  # k
        self.assertEqual(state["mode"], 1)

        state = app.update_state(32, state, 3)  # space, different key
        self.assertTrue(state["capture_one"])

        state = app.update_state(93, state, 3)  # ]
        self.assertEqual(state["label_id"], 1)
        state = app.update_state(91, state, 3)  # [
        self.assertEqual(state["label_id"], 0)

        state = app.update_state(114, state, 3)  # r
        self.assertTrue(state["auto_record"])
        state = app.update_state(110, state, 3)  # n
        self.assertEqual(state["mode"], 0)
        self.assertFalse(state["auto_record"])

    def test_space_is_ignored_outside_logging_mode(self):
        state = self.make_state()
        state = app.update_state(32, state, 3)
        self.assertFalse(state["capture_one"])


if __name__ == "__main__":
    unittest.main()
