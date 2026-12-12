#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Thin wrapper around the current Vietnamese keypoint TFLite model."""

import numpy as np

try:  # LiteRT: bản kế nhiệm của tf.lite
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # dự phòng nếu chưa cài
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter


class KeyPointClassifier:
    """Run one 42-feature landmark vector through a float32 TFLite model.

    ``__call__`` keeps the old convenience behaviour (returns only the class
    id) and can additionally return the confidence::

        class_id = classifier(features)
        class_id, confidence = classifier(features, return_confidence=True)
    """

    def __init__(
        self,
        model_path="model/keypoint_classifier_vi/keypoint_classifier.tflite",
        num_threads=1,
        score_th=0.5,
        invalid_value=0,
        apply_softmax=False,
    ):
        self.interpreter = Interpreter(
            model_path=model_path,
            num_threads=num_threads,
        )
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        self.score_th = float(score_th)
        self.invalid_value = int(invalid_value)
        self.apply_softmax = bool(apply_softmax)

        input_detail = self.input_details[0]
        output_detail = self.output_details[0]
        self.input_dtype = input_detail["dtype"]
        self.output_dtype = output_detail["dtype"]
        self.num_classes = int(output_detail["shape"][-1])
        self.input_dim = int(np.prod(input_detail["shape"][1:]))

        if self.input_dtype != np.float32 or self.output_dtype != np.float32:
            raise ValueError(
                "Only float32 TFLite models are supported by this app. "
                f"Got input={self.input_dtype}, output={self.output_dtype}. "
                "Export the model without full int8 quantization."
            )

    @staticmethod
    def _softmax(values):
        values = np.asarray(values, dtype=np.float32)
        values = values - np.max(values)
        exp_values = np.exp(values)
        return exp_values / np.sum(exp_values)

    def predict_proba(self, landmark_list):
        """Return the raw probability vector (shape ``(num_classes,)``)."""
        if len(landmark_list) != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features, got {len(landmark_list)}"
            )

        input_tensor_index = self.input_details[0]["index"]
        self.interpreter.set_tensor(
            input_tensor_index,
            np.asarray([landmark_list], dtype=np.float32),
        )
        self.interpreter.invoke()

        output_tensor_index = self.output_details[0]["index"]
        probabilities = np.squeeze(
            self.interpreter.get_tensor(output_tensor_index)
        ).astype(np.float32)

        if probabilities.ndim == 0:
            probabilities = probabilities.reshape(1)
        else:
            probabilities = probabilities.reshape(-1)

        if probabilities.size != self.num_classes:
            raise ValueError(
                f"Model returned {probabilities.size} values, "
                f"expected {self.num_classes}"
            )

        if self.apply_softmax:
            probabilities = self._softmax(probabilities)
        return probabilities

    def predict(self, landmark_list, top_k=1):
        """Return ``(class_id, confidence)`` or a list for ``top_k > 1``."""
        probabilities = self.predict_proba(landmark_list)
        order = np.argsort(probabilities)[::-1][: max(1, int(top_k))]
        results = [
            (int(index), float(probabilities[index])) for index in order
        ]
        if int(top_k) == 1:
            return results[0]
        return results

    def __call__(self, landmark_list, return_confidence=False):
        class_id, confidence = self.predict(landmark_list)

        if self.score_th > 0.0 and confidence < self.score_th:
            class_id = self.invalid_value

        if return_confidence:
            return class_id, confidence
        return class_id
