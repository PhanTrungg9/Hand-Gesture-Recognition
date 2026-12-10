#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train the keypoint classifier for an arbitrary number of classes.

The number of classes is taken from the label file, so there is no hard-coded
``NUM_CLASSES`` anymore.

Raw dataset format (new):
    class_id, x0, y0, ..., x20, y20, handedness, session_id

Legacy dataset format:
    class_id, 42 preprocessed features

Examples
--------
python tools/train_keypoint_classifier.py --model-dir model/keypoint_classifier_vi \
    --dataset data/derived/dataset_vi/keypoint.csv --dry-run

python tools/train_keypoint_classifier.py --model-dir model/keypoint_classifier_vi \
    --dataset data/derived/dataset_vi/keypoint.csv \
    --hidden-units 128,64 --dropout 0.1,0.2 \
    --augment-copies 6 --augment-rotation 25 --augment-aspect 0.35

python tools/train_keypoint_classifier.py --model-dir model/keypoint_classifier_vi \
    --dataset model/keypoint_classifier/keypoint.csv --format legacy \
    --scale-mode max --augment-noise 0.01

Outputs are written into ``--model-dir`` (Keras, TFLite, metadata, reports).
The label CSV is only read, never overwritten.
"""

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

# Allow `python tools/train_keypoint_classifier.py` from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import (
    FEATURE_DIM,
    PREPROCESS_VERSION,
    configure_console,
    load_labels,
    parse_handedness_code,
    pre_process_landmark,
)

configure_console()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default="model/keypoint_classifier_vi",
        help="directory containing keypoint.csv + labels",
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--labels", default=None)
    parser.add_argument("--format", choices=["raw", "legacy"], default="raw")
    parser.add_argument("--scale-mode", choices=["palm", "max"], default="palm")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--augment-noise", type=float, default=0.0)
    parser.add_argument("--augment-mirror", action="store_true")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--keras-output", default=None)
    parser.add_argument("--tflite-output", default=None)
    parser.add_argument("--report-dir", default=None)
    parser.add_argument(
        "--hidden-units",
        default="64,32",
        help="comma-separated hidden layer sizes",
    )
    parser.add_argument(
        "--dropout",
        default="0.2,0.4",
        help="comma-separated dropout before each hidden layer",
    )
    parser.add_argument(
        "--augment-copies",
        type=int,
        default=0,
        help="extra augmented copies per training sample (0 = none)",
    )
    parser.add_argument(
        "--augment-rotation",
        type=float,
        default=0.0,
        help="random in-plane rotation range in degrees (e.g. 25)",
    )
    parser.add_argument(
        "--augment-aspect",
        type=float,
        default=0.0,
        help="random x-scale jitter (0.3 = x0.7..x1.3) to survive camera aspect ratios",
    )
    parser.add_argument(
        "--aspect-mode",
        choices=["auto", "square"],
        default="square",
        help=(
            "inference landmark convention: square = do not scale x by the "
            "camera aspect (matches datasets built from square source frames); "
            "auto = true-geometry scaling"
        ),
    )
    return parser.parse_args()


def parse_float_list(values, line_number):
    try:
        parsed = [float(value) for value in values]
    except ValueError as exc:
        raise ValueError(f"line {line_number}: non-numeric value") from exc
    if not all(math.isfinite(value) for value in parsed):
        raise ValueError(f"line {line_number}: NaN/inf value")
    return parsed


def load_dataset(dataset_path, labels, dataset_format, scale_mode, return_raw=False):
    """Load a dataset CSV into feature vectors.

    With ``return_raw=True`` the raw 21x2 landmarks and left-hand flags are
    returned as well, so the trainer can augment geometry before
    preprocessing instead of only jittering final features.
    """
    X = []
    y = []
    groups = []
    skipped = []
    hand_counter = Counter()
    raw_landmarks = []
    is_left_flags = []

    with Path(dataset_path).open("r", encoding="utf-8-sig", newline="") as file:
        for line_number, row in enumerate(csv.reader(file), start=1):
            if not row or all(not cell.strip() for cell in row):
                continue

            try:
                class_id = int(float(row[0]))
            except (TypeError, ValueError):
                skipped.append(f"line {line_number}: invalid class id")
                continue

            if not 0 <= class_id < len(labels):
                skipped.append(
                    f"line {line_number}: class id {class_id} outside 0..{len(labels) - 1}"
                )
                continue

            if len(row) < 1 + FEATURE_DIM:
                skipped.append(
                    f"line {line_number}: {len(row)} columns, need at least {1 + FEATURE_DIM}"
                )
                continue

            values = parse_float_list(row[1:1 + FEATURE_DIM], line_number)
            group = "unknown"

            if dataset_format == "raw":
                hand_label = "Right"
                if len(row) >= 1 + FEATURE_DIM + 1:
                    hand_label = parse_handedness_code(row[1 + FEATURE_DIM])
                    if hand_label == "Unknown":
                        skipped.append(
                            f"line {line_number}: invalid handedness "
                            f"{row[1 + FEATURE_DIM]!r}"
                        )
                        continue
                hand_counter[hand_label] += 1
                landmarks = [
                    [values[index], values[index + 1]]
                    for index in range(0, FEATURE_DIM, 2)
                ]
                features = pre_process_landmark(
                    landmarks,
                    is_left=(hand_label == "Left"),
                    scale_mode=scale_mode,
                )
                if len(row) >= 1 + FEATURE_DIM + 2:
                    group = row[1 + FEATURE_DIM + 1] or "unknown"
            else:
                features = values
                group = "legacy"
                hand_counter["<legacy>"] += 1

            if len(features) != FEATURE_DIM:
                skipped.append(
                    f"line {line_number}: {len(features)} features, expected {FEATURE_DIM}"
                )
                continue

            X.append(features)
            y.append(class_id)
            groups.append(str(group))
            if dataset_format == "raw":
                raw_landmarks.append(landmarks)
                is_left_flags.append(hand_label == "Left")

    if return_raw:
        raw_array = (
            np.asarray(raw_landmarks, dtype=np.float32)
            if raw_landmarks
            else None
        )
        return (
            np.asarray(X, dtype=np.float32),
            np.asarray(y, dtype=np.int32),
            np.asarray(groups, dtype=object),
            skipped,
            hand_counter,
            raw_array,
            np.asarray(is_left_flags, dtype=bool),
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int32),
        np.asarray(groups, dtype=object),
        skipped,
        hand_counter,
    )


def augment_raw_landmarks(
    raw,
    y,
    is_left,
    scale_mode,
    copies,
    max_rotation,
    aspect,
    seed,
):
    """Create extra training features by perturbing raw hand geometry.

    Rotation and aspect jitter are the two biggest real-world differences
    between a dataset recorded by one signer in square video frames and a
    live webcam feed.  Applying them before ``pre_process_landmark`` keeps
    the palm-normalisation consistent with inference.
    """
    copies = max(0, int(copies))
    if copies == 0 or raw is None or len(raw) == 0:
        return None, None
    if max_rotation <= 0 and aspect <= 0:
        return None, None

    rng = np.random.default_rng(seed)
    features = []
    labels = []
    count = len(raw)

    for _ in range(copies):
        angles = (
            rng.uniform(-max_rotation, max_rotation, count)
            if max_rotation > 0
            else np.zeros(count)
        )
        x_scales = (
            1.0 + rng.uniform(-aspect, aspect, count)
            if aspect > 0
            else np.ones(count)
        )
        for index in range(count):
            points = np.asarray(raw[index], dtype=np.float64).copy()
            points -= points[0]  # rotate around the wrist
            angle = math.radians(float(angles[index]))
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            x = points[:, 0] * cos_a - points[:, 1] * sin_a
            y_value = points[:, 0] * sin_a + points[:, 1] * cos_a
            points[:, 0] = x * x_scales[index]
            points[:, 1] = y_value
            features.append(
                pre_process_landmark(
                    points.tolist(),
                    is_left=bool(is_left[index]),
                    scale_mode=scale_mode,
                )
            )
            labels.append(int(y[index]))

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
    )


def print_dataset_summary(X, y, groups, labels, skipped, hand_counter):
    print(f"Rows loaded : {len(y)}")
    print(f"Feature dim : {X.shape[1] if len(X) else 0}")
    print(f"Classes     : {len(labels)}")
    print(f"Skipped     : {len(skipped)}")
    print(f"Handedness  : {dict(hand_counter)}")
    print(f"Sessions    : {len(set(groups))}")
    print()

    counts = Counter(int(value) for value in y)
    for index, label in enumerate(labels):
        count = counts.get(index, 0)
        marker = "  <-- MISSING" if count == 0 else ""
        print(f"  {index:3d}  {label:20s} {count:6d}{marker}")

    if skipped:
        print()
        print("Skipped rows:")
        for message in skipped[:20]:
            print("  " + message)
        if len(skipped) > 20:
            print(f"  ... and {len(skipped) - 20} more")


def _random_stratified_split(X, y, test_size, val_size, seed):
    from sklearn.model_selection import train_test_split

    try:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
        relative_val = val_size / max(1e-9, 1.0 - test_size)
        relative_val = min(max(relative_val, 0.05), 0.5)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val,
            y_train_val,
            test_size=relative_val,
            random_state=seed,
            stratify=y_train_val,
        )
    except ValueError as exc:
        raise ValueError(
            "Not enough samples per class for a stratified split. "
            "Collect more samples or use --test-size/--val-size."
        ) from exc

    print(
        "WARNING: falling back to random stratified split. "
        "Collect multiple sessions to avoid data leakage."
    )
    print(
        f"Split random: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def split_dataset(X, y, groups, test_size, val_size, seed):
    """Split by session, keeping an image's augmented copies together.

    Public datasets often contain hundreds of augmented copies of a single
    source image.  A plain group split can dump that whole group into
    validation, leaving the class almost absent from training and producing
    huge class weights.  Oversized groups are therefore always kept in train,
    and normal groups are sampled per class so each split covers each class.
    """
    if len(X) < 6:
        raise ValueError("Not enough samples to split into train/val/test")

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError("Need at least 2 classes to train")

    groups = np.asarray(groups, dtype=object)
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        return _random_stratified_split(X, y, test_size, val_size, seed)

    index_by_group = {}
    for index, group in enumerate(groups):
        index_by_group.setdefault(group, []).append(index)

    group_size = {group: len(rows) for group, rows in index_by_group.items()}
    group_class = {}
    mixed = set()
    for group, rows in index_by_group.items():
        classes = {int(value) for value in y[rows]}
        if len(classes) == 1:
            group_class[group] = classes.pop()
        else:
            mixed.add(group)

    median = float(np.median(list(group_size.values())))
    oversized = {
        group
        for group, size in group_size.items()
        if size > max(3.0 * median, 30.0) and group not in mixed
    }

    rng = random.Random(seed)
    test_groups = set()
    val_groups = set()

    for class_id in unique_classes:
        class_groups = [
            group for group in unique_groups if group_class.get(group) == int(class_id)
        ]
        if not class_groups:
            continue
        class_groups.sort()
        candidates = [
            group
            for group in class_groups
            if group not in oversized and group not in mixed
        ]
        fallback_pool = [
            group
            for group in class_groups
            if group in oversized or group in mixed
        ]
        rng.shuffle(candidates)
        rng.shuffle(fallback_pool)

        total = len(class_groups)
        n_test = max(1, int(round(test_size * total)))
        n_val = max(1, int(round(val_size * total)))
        while n_test + n_val >= total:
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break

        selected = (candidates + fallback_pool)[: n_test + n_val]
        test_groups.update(selected[:n_test])
        val_groups.update(selected[n_test : n_test + n_val])

    if not test_groups or not val_groups:
        return _random_stratified_split(X, y, test_size, val_size, seed)

    test_idx = np.concatenate([index_by_group[group] for group in test_groups])
    val_idx = np.concatenate([index_by_group[group] for group in val_groups])
    holdout = set(int(index) for index in test_idx) | set(int(index) for index in val_idx)
    train_idx = np.asarray(
        [index for index in range(len(y)) if index not in holdout], dtype=np.int64
    )

    if len(train_idx) == 0:
        return _random_stratified_split(X, y, test_size, val_size, seed)
    if len(np.unique(y[train_idx])) != len(unique_classes):
        print("WARNING: a class is missing from train; using a random split.")
        return _random_stratified_split(X, y, test_size, val_size, seed)

    print(
        "Split by session: "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )
    if oversized:
        kept = sum(group_size[group] for group in oversized)
        print(
            f"Oversized groups kept in train: {len(oversized)} groups "
            f"({kept} rows of augmented copies)"
        )
    return (
        X[train_idx],
        X[val_idx],
        X[test_idx],
        y[train_idx],
        y[val_idx],
        y[test_idx],
    )


def parse_int_list(text):
    values = [int(part) for part in text.replace(" ", "").split(",") if part]
    if not values:
        raise ValueError("empty integer list")
    return values


def parse_float_list_arg(text):
    values = [float(part) for part in text.replace(" ", "").split(",") if part]
    if not values:
        raise ValueError("empty float list")
    return values


def build_model(num_classes, hidden=(64, 32), dropout=(0.2, 0.4)):
    import tensorflow as tf

    if len(hidden) != len(dropout):
        raise ValueError("hidden and dropout lists must have the same length")

    layers = [tf.keras.layers.Input((FEATURE_DIM,))]
    for units, drop in zip(hidden, dropout):
        layers.append(tf.keras.layers.Dropout(drop))
        layers.append(tf.keras.layers.Dense(units, activation="relu"))
    layers.append(tf.keras.layers.Dense(num_classes, activation="softmax"))

    model = tf.keras.models.Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def export_tflite(model):
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    try:
        return converter.convert()
    except Exception:
        # Keras 3 fallback: trace a concrete function first.
        run_model = tf.function(lambda x: model(x))
        concrete_function = run_model.get_concrete_function(
            tf.TensorSpec([1, FEATURE_DIM], tf.float32)
        )
        converter = tf.lite.TFLiteConverter.from_concrete_functions(
            [concrete_function]
        )
        return converter.convert()


def save_confusion_matrix(y_test, y_pred, labels, report_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
    except ImportError:
        print("matplotlib/sklearn unavailable; skipping confusion matrix image.")
        return

    matrix = confusion_matrix(
        y_test, y_pred, labels=list(range(len(labels)))
    )
    figure, axis = plt.subplots(
        figsize=(max(8, len(labels) * 0.45), max(8, len(labels) * 0.45))
    )
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=90, fontsize=8)
    plt.setp(axis.get_yticklabels(), fontsize=8)
    figure.tight_layout()
    output_path = Path(report_dir) / "confusion_matrix.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"Confusion matrix: {output_path}")


def main():
    args = get_args()

    model_dir = Path(args.model_dir)
    dataset_path = Path(args.dataset) if args.dataset else model_dir / "keypoint.csv"
    label_path = (
        Path(args.labels)
        if args.labels
        else model_dir / "keypoint_classifier_label.csv"
    )
    keras_path = (
        Path(args.keras_output)
        if args.keras_output
        else model_dir / "keypoint_classifier.keras"
    )
    tflite_path = (
        Path(args.tflite_output)
        if args.tflite_output
        else model_dir / "keypoint_classifier.tflite"
    )
    report_dir = Path(args.report_dir) if args.report_dir else model_dir / "reports"

    labels = load_labels(label_path)
    if not dataset_path.exists():
        raise SystemExit(f"Dataset not found: {dataset_path}")

    print(f"Dataset : {dataset_path}")
    print(f"Labels  : {label_path} ({len(labels)} classes)")
    print(f"Format  : {args.format}")
    print(f"Scale   : {args.scale_mode}")
    print(f"Aspect  : {args.aspect_mode}")
    print()

    X, y, groups, skipped, hand_counter, raw, is_left = load_dataset(
        dataset_path,
        labels,
        dataset_format=args.format,
        scale_mode=args.scale_mode,
        return_raw=True,
    )
    print_dataset_summary(X, y, groups, labels, skipped, hand_counter)

    if len(X) == 0:
        raise SystemExit("No valid samples found.")

    missing_classes = [
        label
        for index, label in enumerate(labels)
        if int(np.sum(y == index)) == 0
    ]
    if missing_classes:
        print()
        print(f"WARNING: no samples for classes: {missing_classes}")

    if args.dry_run:
        print()
        print("Dry run complete. No model was trained.")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)

    indices = np.arange(len(y))
    (
        train_idx,
        val_idx,
        test_idx,
        _,
        _,
        _,
    ) = split_dataset(
        indices,
        y,
        groups,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
    )
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    augmented_features, augmented_labels = augment_raw_landmarks(
        raw[train_idx] if raw is not None else None,
        y_train,
        is_left[train_idx] if len(is_left) else None,
        scale_mode=args.scale_mode,
        copies=args.augment_copies,
        max_rotation=args.augment_rotation,
        aspect=args.augment_aspect,
        seed=args.seed,
    )
    if augmented_features is not None:
        X_train = np.vstack([X_train, augmented_features])
        y_train = np.concatenate([y_train, augmented_labels])
        print(
            "Augment geometry: "
            f"+{len(augmented_labels)} rows "
            f"(rotation=±{args.augment_rotation}°, "
            f"aspect=±{args.augment_aspect})"
        )

    if args.augment_mirror:
        mirror_mask = np.ones(FEATURE_DIM, dtype=np.float32)
        mirror_mask[0::2] = -1.0
        X_train = np.vstack([X_train, X_train * mirror_mask])
        y_train = np.concatenate([y_train, y_train])
        print(f"Augment mirror: train={len(y_train)}")

    if args.augment_noise > 0:
        noise = np.random.normal(
            0.0,
            args.augment_noise,
            size=X_train.shape,
        ).astype(np.float32)
        X_train = X_train + noise
        print(f"Augment noise: std={args.augment_noise}")

    import tensorflow as tf
    from sklearn.metrics import classification_report
    from sklearn.utils.class_weight import compute_class_weight

    tf.random.set_seed(args.seed)
    hidden = parse_int_list(args.hidden_units)
    dropout = parse_float_list_arg(args.dropout)
    model = build_model(len(labels), hidden=hidden, dropout=dropout)
    model.summary()

    class_weight = None
    if not args.no_class_weight:
        present_classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=present_classes,
            y=y_train,
        )
        class_weight = {
            int(class_id): float(weight)
            for class_id, weight in zip(present_classes, weights)
        }
        print(f"Class weights: {class_weight}")

    model_dir.mkdir(parents=True, exist_ok=True)
    keras_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    if keras_path.exists():
        keras_path.unlink()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(keras_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=40,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=10,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(report_dir / "training_log.csv")),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    probabilities = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0,
    )
    print()
    print(f"Test loss    : {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print()
    print("Classification report:")
    print(report)

    (report_dir / "classification_report.txt").write_text(
        f"Test loss: {test_loss:.6f}\n"
        f"Test accuracy: {test_accuracy:.6f}\n\n"
        f"{report}\n",
        encoding="utf-8",
    )
    save_confusion_matrix(y_test, y_pred, labels, report_dir)

    # Make sure the exported model is the best checkpoint when available.
    if keras_path.exists():
        model = tf.keras.models.load_model(keras_path)

    tflite_model = export_tflite(model)
    tflite_path.write_bytes(tflite_model)
    print(f"Keras  : {keras_path}")
    print(f"TFLite : {tflite_path} ({len(tflite_model)} bytes)")

    if args.format == "raw":
        preprocess_version = PREPROCESS_VERSION
        metadata_scale_mode = args.scale_mode
    else:
        # Legacy CSV already contains preprocessed features from the old app,
        # which used max(abs) scaling.
        preprocess_version = 1
        metadata_scale_mode = "max"

    metadata = {
        "model_name": model_dir.name,
        "preprocess_version": preprocess_version,
        "scale_mode": metadata_scale_mode,
        "aspect_mode": args.aspect_mode if args.format == "raw" else "auto",
        "feature_dim": FEATURE_DIM,
        "num_classes": len(labels),
        "labels": labels,
        "canonical_hand": "right" if args.format == "raw" else "none",
        "input_mirrored": False,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "dataset": str(dataset_path),
        "dataset_format": args.format,
        "seed": args.seed,
        "sessions": int(len(set(groups))),
        "handedness_counts": dict(hand_counter),
        "hidden_units": hidden,
        "dropout": dropout,
        "augmentation": {
            "copies": args.augment_copies,
            "rotation_deg": args.augment_rotation,
            "aspect": args.augment_aspect,
            "noise": args.augment_noise,
            "mirror": bool(args.augment_mirror),
        },
        "missing_classes": missing_classes,
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Metadata: {model_dir / 'metadata.json'}")

    try:
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        input_shape = interpreter.get_input_details()[0]["shape"].tolist()
        output_shape = interpreter.get_output_details()[0]["shape"].tolist()
        print(f"TFLite input shape : {input_shape}")
        print(f"TFLite output shape: {output_shape}")
    except Exception as exc:
        print(f"WARNING: could not verify TFLite model: {exc}")

    print()
    print("Next step:")
    print(
        f"  python app.py --model-dir {model_dir} --debug-handedness"
    )


if __name__ == "__main__":
    main()
