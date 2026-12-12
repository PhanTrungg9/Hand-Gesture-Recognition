#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Smoke tests for the FastAPI bridge used by the React frontend."""

import unittest

import cv2
import numpy as np

try:
    from fastapi.testclient import TestClient

    import server
except ImportError:  # The server is optional for desktop-only installs.
    TestClient = None
    server = None


@unittest.skipUnless(TestClient and server, "server dependencies are not installed")
class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(server.app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def test_health_reports_model_and_classes(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["num_classes"], 25)
        self.assertEqual(len(payload["labels"]), 25)

    def test_blank_frame_returns_no_hands(self):
        image = np.full((480, 640, 3), 24, dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)

        response = self.client.post(
            "/api/recognize",
            content=encoded.tobytes(),
            headers={"Content-Type": "image/jpeg"},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["hands"], [])
        self.assertEqual(payload["image"], {"width": 640, "height": 480})
        self.assertIn("latency_ms", payload)

    def test_invalid_image_is_rejected(self):
        response = self.client.post(
            "/api/recognize",
            content=b"not-a-jpeg",
            headers={"Content-Type": "image/jpeg"},
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
