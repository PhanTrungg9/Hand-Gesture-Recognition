#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Checks for the public-dataset ingestion helpers."""

import json
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

from tools.build_dataset import resolve_inputs, validate_row
from tools.ingest_images import (
    base_session_name,
    box_matches,
    iter_yolo_zip,
    load_label_map,
    parquet_class_names,
)


class FakeParquet:
    def __init__(self, metadata):
        self.schema_arrow = types.SimpleNamespace(metadata=metadata)


def hf_metadata(info):
    return {b"huggingface": json.dumps({"info": info}).encode("utf-8")}


class LabelMapTests(unittest.TestCase):
    def test_only_approved_rows_are_used(self):
        content = (
            "source_class,target_class,status,reviewer,note\n"
            "A,a,approved,me,\n"
            "B,b,pending,,\n"
            "F,,skip,,\n"
            "1,đ,approved,me,\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "map.csv"
            path.write_text(content, encoding="utf-8")
            mapping, skipped = load_label_map(path)

        self.assertEqual(mapping, {"A": "a", "1": "đ"})
        self.assertEqual(skipped, {"B": "pending", "F": "skip"})

    def test_missing_column_exits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "map.csv"
            path.write_text("source_class,target_class\nA,a\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                load_label_map(path)


class SessionNameTests(unittest.TestCase):
    def test_augmentation_is_collapsed(self):
        self.assertEqual(base_session_name("J9_aug_282.jpg"), "J9")
        self.assertEqual(base_session_name("A1.jpg"), "A1")
        self.assertEqual(base_session_name("dir/T9_aug_141.png"), "T9")

    def test_roboflow_export_names(self):
        self.assertEqual(base_session_name("89_jpg.rf.0b73296e.jpg"), "89")
        self.assertEqual(base_session_name("youtube-11_jpg.rf.abc.jpg"), "youtube-11")


class YoloZipTests(unittest.TestCase):
    def make_zip(self, root):
        path = root / "vsl.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("train/_darknet.labels", "A\nB\n")
            archive.writestr("train/1_jpg.rf.aa.jpg", b"img")
            archive.writestr("train/1_jpg.rf.aa.txt", "0 0.5 0.5 0.2 0.2\n")
            archive.writestr("train/2_jpg.rf.bb.jpg", b"img")
            archive.writestr(
                "train/2_jpg.rf.bb.txt",
                "0 0.3 0.5 0.2 0.2\n0 0.7 0.5 0.2 0.2\n",
            )
            archive.writestr("valid/3_jpg.rf.cc.jpg", b"img")
            archive.writestr("valid/3_jpg.rf.cc.txt", "1 0.2 0.2 0.1 0.1\n")
            # Transition frame annotated with two different classes.
            archive.writestr("valid/4_jpg.rf.dd.jpg", b"img")
            archive.writestr("valid/4_jpg.rf.dd.txt", "0 0.2 0.2 0.1 0.1\n1 0.7 0.7 0.1 0.1\n")
        return path

    def test_reads_classes_and_boxes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self.make_zip(Path(temp_dir))
            items = list(iter_yolo_zip(path))

        by_name = {name: (cls, boxes) for _, name, cls, boxes in items}
        self.assertEqual(by_name["1_jpg.rf.aa.jpg"][0], "A")
        self.assertEqual(len(by_name["1_jpg.rf.aa.jpg"][1]), 1)
        self.assertEqual(by_name["3_jpg.rf.cc.jpg"][0], "B")
        # Multi-class frames are surfaced with an empty class so callers skip them.
        self.assertEqual(by_name["4_jpg.rf.dd.jpg"][0], "")

    def test_box_matching(self):
        self.assertTrue(box_matches((0.1, 0.1, 0.3, 0.3), (0.2, 0.2, 0.2, 0.2)))
        # A large detected box around the annotation still matches.
        self.assertTrue(box_matches((0.0, 0.0, 1.0, 1.0), (0.5, 0.5, 0.2, 0.2)))
        self.assertFalse(box_matches((0.0, 0.0, 0.1, 0.1), (0.5, 0.5, 0.2, 0.2)))


class ParquetMetadataTests(unittest.TestCase):
    def test_names_as_list(self):
        parquet = FakeParquet(
            hf_metadata({"features": {"label": {"names": ["A", "B"]}}})
        )
        self.assertEqual(parquet_class_names(parquet), {0: "A", 1: "B"})

    def test_names_as_dict(self):
        parquet = FakeParquet(
            hf_metadata(
                {"features": {"label": {"dtype": {"class_label": {"names": {"0": "A"}}}}}}
            )
        )
        self.assertEqual(parquet_class_names(parquet), {0: "A"})

    def test_missing_metadata(self):
        self.assertEqual(parquet_class_names(FakeParquet({})), {})


class RawRowTests(unittest.TestCase):
    def test_valid_row(self):
        row = ["0"] + ["0.5"] * 42 + ["1", "ext:session"]
        parsed, error = validate_row(row, 1, 25)
        self.assertIsNone(error)
        class_id, values, handedness, session_id = parsed
        self.assertEqual(class_id, 0)
        self.assertEqual(len(values), 42)
        self.assertEqual(handedness, "Right")
        self.assertEqual(session_id, "ext:session")

    def test_legacy_43_columns_rejected(self):
        row = ["0"] + ["0.5"] * 42
        _, error = validate_row(row, 1, 25)
        self.assertIn("45", error)

    def test_class_out_of_range_rejected(self):
        row = ["99"] + ["0.5"] * 42 + ["0", "s"]
        _, error = validate_row(row, 1, 25)
        self.assertIn("outside range", error)

    def test_bad_handedness_rejected(self):
        row = ["0"] + ["0.5"] * 42 + ["7", "s"]
        _, error = validate_row(row, 1, 25)
        self.assertIn("handedness", error)


class GlobTests(unittest.TestCase):
    def test_resolve_inputs_globs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "a").mkdir()
            (root / "a" / "keypoint.csv").write_text("0\n", encoding="utf-8")
            (root / "b").mkdir()
            (root / "b" / "keypoint.csv").write_text("0\n", encoding="utf-8")

            found = resolve_inputs([str(root / "*" / "keypoint.csv")])
            self.assertEqual(len(found), 2)


if __name__ == "__main__":
    unittest.main()
