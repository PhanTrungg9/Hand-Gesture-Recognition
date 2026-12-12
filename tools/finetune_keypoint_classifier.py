#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adapt an existing keypoint model to a specific person's hand.

The public VSL bootstrap model was trained on a single signer.  Letter shapes
with subtle thumb/finger placement (a, đ, h, i, m, r, x, ...) often do not
transfer to another person even when the sign looks correct.  Collect a small
amount of data with the app, then fine-tune instead of training from scratch:

    python tools/finetune_keypoint_classifier.py ^
        --model-dir model/keypoint_classifier_vi ^
        --personal data/keypoint.csv ^
        --output-dir model/keypoint_classifier_vi_next

The public dataset is mixed back in with a lower sample weight so the model
does not forget the other classes.  Test/validation splits are made by
``session_id`` so frames from one recording do not leak into both sides.

The bootstrap labels are not always correct.  Use ``--exclude-public-classes``
to drop bad classes and ``--public-class-map`` to remap them before training,
for example ``--public-class-map "0=b,5=a"``.
"""

import argparse
import glob
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import configure_console, load_labels, load_metadata, validate_label_count
from tools.train_keypoint_classifier import (
    export_tflite,
    load_dataset,
    save_confusion_matrix,
    split_dataset,
)


def portable_path(path: Path) -> str:
    """Return a repo-relative path when possible, for portable metadata."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


configure_console()


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default="model/keypoint_classifier_vi",
        help="base model directory (keypoint_classifier.keras + labels + metadata)",
    )
    parser.add_argument(
        "--personal",
        nargs="+",
        required=True,
        help="CSV files, session folders, or glob patterns collected with the app",
    )
    parser.add_argument(
        "--public",
        default="none",
        help="optional extra CSV used as a regularizer; pass 'none' to disable",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--labels", default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--personal-weight", type=float, default=1.0)
    parser.add_argument("--public-weight", type=float, default=0.25)
    parser.add_argument(
        "--exclude-public-classes",
        default="",
        help=(
            "comma-separated labels or ids removed from the public CSV before "
            "training, e.g. 'a,e' or '0,5' (useful for mislabelled bootstrap data)"
        ),
    )
    parser.add_argument(
        "--public-class-map",
        default="",
        help=(
            "comma-separated old=new remaps applied to the public CSV, e.g. "
            "'0=b,5=a' (old/new may be label names or ids)"
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def expand_personal_paths(patterns):
    paths = []
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        if not matches and Path(pattern).exists():
            matches = [pattern]
        for match in matches:
            path = Path(match)
            if path.is_dir():
                path = path / "keypoint.csv"
            if path.is_file() and path.suffix.lower() == ".csv":
                paths.append(path.resolve())
    return sorted(set(paths))


def load_many(paths, labels, scale_mode):
    features = []
    targets = []
    groups = []
    for path in paths:
        X, y, file_groups, skipped, _, _, _ = load_dataset(
            path,
            labels,
            scale_mode=scale_mode,
            return_raw=True,
        )
        if skipped:
            print(f"WARNING: {path}: skipped {len(skipped)} row(s); first={skipped[0]}")
        if len(y) == 0:
            continue
        features.append(X)
        targets.append(y)
        groups.extend(str(group) for group in file_groups)

    if not features:
        return None, None, None
    return (
        np.vstack(features),
        np.concatenate(targets),
        np.asarray(groups, dtype=object),
    )


def class_names_present(y, labels):
    present = sorted({int(value) for value in np.unique(y)})
    return [labels[index] for index in present if 0 <= index < len(labels)]


def resolve_class_token(token, labels):
    """Resolve a class label or numeric id to its index."""
    token = token.strip()
    if not token:
        return None
    if token.lstrip("+-").isdigit():
        index = int(token)
        if 0 <= index < len(labels):
            return index
        raise ValueError(f"class id {index} is outside 0..{len(labels) - 1}")
    folded = token.casefold()
    for index, label in enumerate(labels):
        if label.casefold() == folded:
            return index
    raise ValueError(f"unknown class {token!r}; valid labels: {', '.join(labels)}")


def parse_class_list(text, labels):
    classes = set()
    for token in str(text or "").split(","):
        index = resolve_class_token(token, labels)
        if index is not None:
            classes.add(index)
    return classes


def parse_class_map(text, labels):
    remap = {}
    for item in str(text or "").split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(
                f"invalid --public-class-map entry {item!r}; use old=new, e.g. 0=b"
            )
        old_text, new_text = item.split("=", 1)
        old_index = resolve_class_token(old_text, labels)
        new_index = resolve_class_token(new_text, labels)
        if old_index is None or new_index is None:
            raise ValueError(f"invalid --public-class-map entry {item!r}")
        if old_index in remap and remap[old_index] != new_index:
            raise ValueError(f"duplicate old class in --public-class-map: {old_text}")
        remap[old_index] = new_index
    return remap


def simple_split_indices(count, test_size, val_size, seed):
    """Random row split used only when personal data has <2 classes/sessions."""
    if count < 3:
        raise ValueError("Need at least 3 personal rows to split")
    rng = np.random.default_rng(seed)
    indices = np.arange(count)
    rng.shuffle(indices)
    n_test = max(1, int(round(count * test_size)))
    n_val = max(1, int(round(count * val_size)))
    if n_test + n_val >= count:
        n_test = 1
        n_val = 1
    n_train = count - n_test - n_val
    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]
    return (
        np.sort(train_idx),
        np.sort(val_idx),
        np.sort(test_idx),
    )


def main():
    args = get_args()
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir or f"{model_dir}_next")
    label_path = Path(args.labels or model_dir / "keypoint_classifier_label.csv")
    keras_source = model_dir / "keypoint_classifier.keras"

    if not keras_source.exists():
        raise SystemExit(f"Base Keras model not found: {keras_source}")
    labels = load_labels(label_path)
    metadata = load_metadata(model_dir)
    scale_mode = metadata.get("scale_mode", "palm")

    personal_paths = expand_personal_paths(args.personal)
    if not personal_paths:
        raise SystemExit(f"No personal CSV matched: {args.personal}")

    print(f"Base model : {keras_source}")
    print(f"Labels     : {label_path} ({len(labels)} classes)")
    print(f"Scale      : {scale_mode}")
    print("Personal   :")
    for path in personal_paths:
        print(f"  {path}")

    X_personal, y_personal, groups_personal = load_many(
        personal_paths, labels, scale_mode
    )
    if X_personal is None:
        raise SystemExit("Personal data is empty or unreadable.")

    print(
        f"\nPersonal rows: {len(y_personal)} | sessions: "
        f"{len(np.unique(groups_personal))} | classes: "
        f"{len(np.unique(y_personal))}"
    )
    print(f"Personal classes: {class_names_present(y_personal, labels)}")

    X_public = y_public = groups_public = None
    if args.public and str(args.public).lower() != "none":
        public_path = Path(args.public)
        if not public_path.exists():
            raise SystemExit(f"Public CSV not found: {public_path}")
        X_public, y_public, groups_public = load_many(
            [public_path], labels, scale_mode
        )
        if X_public is None:
            raise SystemExit("Public data is empty or unreadable.")
        print(f"Public rows  : {len(y_public)}")

        try:
            excluded_ids = parse_class_list(args.exclude_public_classes, labels)
            remap_ids = parse_class_map(args.public_class_map, labels)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

        if excluded_ids:
            keep = ~np.isin(y_public, list(excluded_ids))
            removed = int(np.sum(~keep))
            X_public = X_public[keep]
            y_public = y_public[keep]
            groups_public = groups_public[keep]
            names = ", ".join(labels[index] for index in sorted(excluded_ids))
            print(f"Excluded public classes: {names} ({removed} rows removed)")

        if remap_ids and len(y_public):
            before = y_public.copy()
            for old_index, new_index in remap_ids.items():
                y_public[before == old_index] = new_index
            changed = int(np.sum(before != y_public))
            pairs = ", ".join(
                f"{labels[old]}->{labels[new]}"
                for old, new in sorted(remap_ids.items())
            )
            print(f"Remapped public classes: {pairs} ({changed} rows changed)")

        if len(y_public) == 0:
            print(
                "WARNING: public CSV is empty after filtering; "
                "training on personal data only."
            )
            X_public = y_public = groups_public = None
        else:
            print(f"Public rows after filtering: {len(y_public)}")

    if args.dry_run:
        print("\nDry run complete. No model was trained.")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)

    indices = np.arange(len(y_personal))
    try:
        train_idx, val_idx, test_idx, _, _, _ = split_dataset(
            indices,
            y_personal,
            groups_personal,
            test_size=args.test_size,
            val_size=args.val_size,
            seed=args.seed,
        )
    except ValueError as exc:
        # A single-class or single-session personal set is valid when it is only
        # used to add a new person's variant on top of the public dataset.
        if len(np.unique(y_personal)) < 2 or len(np.unique(groups_personal)) < 3:
            print(
                "WARNING: personal data has fewer than 2 classes or 3 sessions; "
                "falling back to a random row split for train/val/test."
            )
            train_idx, val_idx, test_idx = simple_split_indices(
                len(y_personal),
                test_size=args.test_size,
                val_size=args.val_size,
                seed=args.seed,
            )
        else:
            raise SystemExit(str(exc)) from exc
    if len(np.unique(groups_personal)) < 3:
        print(
            "WARNING: fewer than 3 personal sessions; the split is inside one "
            "session, so the personal test score is optimistic."
        )

    X_train_parts = [X_personal[train_idx]]
    y_train_parts = [y_personal[train_idx]]
    weight_parts = [np.full(len(train_idx), args.personal_weight, dtype=np.float32)]

    if X_public is not None:
        X_train_parts.append(X_public)
        y_train_parts.append(y_public)
        weight_parts.append(
            np.full(len(y_public), args.public_weight, dtype=np.float32)
        )

    X_train = np.vstack(X_train_parts)
    y_train = np.concatenate(y_train_parts)
    sample_weight = np.concatenate(weight_parts)

    if len(val_idx):
        X_val, y_val = X_personal[val_idx], y_personal[val_idx]
    elif X_public is not None:
        # Fall back to a small public validation slice so early stopping works.
        public_indices = np.arange(len(y_public))
        _, public_val_idx, _, _, _, _ = split_dataset(
            public_indices, y_public, groups_public, 0.15, 0.15, args.seed
        )
        X_val, y_val = X_public[public_val_idx], y_public[public_val_idx]
    else:
        X_val, y_val = X_train, y_train

    X_test_personal = X_personal[test_idx]
    y_test_personal = y_personal[test_idx]

    X_test_public = y_test_public = None
    if X_public is not None:
        public_indices = np.arange(len(y_public))
        _, _, public_test_idx, _, _, _ = split_dataset(
            public_indices, y_public, groups_public, 0.15, 0.15, args.seed
        )
        X_test_public = X_public[public_test_idx]
        y_test_public = y_public[public_test_idx]

    import tensorflow as tf
    from sklearn.metrics import classification_report
    from sklearn.utils.class_weight import compute_class_weight

    tf.random.set_seed(args.seed)
    model = tf.keras.models.load_model(keras_source)
    if model.input_shape[-1] != X_train.shape[1]:
        raise SystemExit(
            f"Feature mismatch: model expects {model.input_shape[-1]}, "
            f"data has {X_train.shape[1]}."
        )
    validate_label_count(labels, int(model.output_shape[-1]))

    present_classes = np.unique(y_train)
    weights = compute_class_weight(
        class_weight="balanced", classes=present_classes, y=y_train
    )
    class_weight = {
        int(class_id): float(weight)
        for class_id, weight in zip(present_classes, weights)
    }
    # Keras 3 rejects class_weight together with sample_weight, so fold the
    # per-class balance into the per-sample weights.
    sample_weight = sample_weight * np.asarray(
        [class_weight.get(int(value), 1.0) for value in y_train],
        dtype=np.float32,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    def evaluate_split(X, y, name):
        if X is None or len(y) == 0:
            return None, None, None
        loss, accuracy = model.evaluate(X, y, verbose=0)
        probabilities = model.predict(X, verbose=0)
        report = classification_report(
            y,
            np.argmax(probabilities, axis=1),
            labels=list(range(len(labels))),
            target_names=labels,
            zero_division=0,
        )
        print(f"\n{name}: loss={loss:.4f} accuracy={accuracy:.4f}")
        return float(loss), float(accuracy), report

    personal_before_loss, personal_before, _ = evaluate_split(
        X_test_personal, y_test_personal, "Personal test (before fine-tune)"
    )
    public_before_loss, public_before, _ = evaluate_split(
        X_test_public, y_test_public, "Public test (before fine-tune)"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = output_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    keras_path = output_dir / "keypoint_classifier.keras"
    tflite_path = output_dir / "keypoint_classifier.tflite"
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
            patience=20,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=8,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(report_dir / "finetune_log.csv")),
    ]

    print("\nFine-tuning ################################################")
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    if keras_path.exists():
        model = tf.keras.models.load_model(keras_path)

    personal_after_loss, personal_after, personal_report = evaluate_split(
        X_test_personal, y_test_personal, "Personal test (after fine-tune)"
    )
    public_after_loss, public_after, public_report = evaluate_split(
        X_test_public, y_test_public, "Public test (after fine-tune)"
    )

    print("\nPersonal classification report:")
    print(personal_report or "(no personal test rows)")
    (report_dir / "personal_classification_report.txt").write_text(
        (personal_report or "") + "\n", encoding="utf-8"
    )
    if public_report:
        (report_dir / "public_classification_report.txt").write_text(
            public_report + "\n", encoding="utf-8"
        )
        save_confusion_matrix(
            y_test_public,
            np.argmax(model.predict(X_test_public, verbose=0), axis=1),
            labels,
            report_dir,
        )
    else:
        save_confusion_matrix(
            y_test_personal,
            np.argmax(model.predict(X_test_personal, verbose=0), axis=1),
            labels,
            report_dir,
        )

    tflite_model = export_tflite(model)
    tflite_path.write_bytes(tflite_model)
    print(f"TFLite: {tflite_path} ({len(tflite_model)} bytes)")

    label_copy = output_dir / "keypoint_classifier_label.csv"
    label_copy.write_text(
        "\n".join(labels) + "\n", encoding="utf-8"
    )

    missing_classes = [
        label
        for index, label in enumerate(labels)
        if int(np.sum(y_train == index)) == 0
    ]

    base_metadata = dict(metadata)
    base_metadata.update(
        {
            "preprocess_version": metadata.get("preprocess_version", 2),
            "scale_mode": scale_mode,
            "aspect_mode": metadata.get("aspect_mode", "auto"),
            "feature_dim": int(X_train.shape[1]),
            "num_classes": len(labels),
            "labels": labels,
            "canonical_hand": metadata.get("canonical_hand", "right"),
            "input_mirrored": False,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "test_accuracy": personal_after,
            "test_loss": personal_after_loss,
            "dataset": "personal + public fine-tune",
            "dataset_format": "raw",
            "seed": args.seed,
            "missing_classes": missing_classes,
            "finetune": {
                "base_model_dir": portable_path(model_dir),
                "personal_files": [portable_path(path) for path in personal_paths],
                "personal_rows": int(len(y_personal)),
                "personal_sessions": int(len(np.unique(groups_personal))),
                "personal_weight": args.personal_weight,
                "public_weight": args.public_weight,
                "public_rows": int(len(y_public)) if y_public is not None else 0,
                "excluded_public_classes": args.exclude_public_classes,
                "public_class_map": args.public_class_map,
                "learning_rate": args.learning_rate,
                "epochs": args.epochs,
                "personal_test_loss_before": personal_before_loss,
                "personal_test_before": personal_before,
                "personal_test_loss_after": personal_after_loss,
                "personal_test_after": personal_after,
                "public_test_loss_before": public_before_loss,
                "public_test_before": public_before,
                "public_test_loss_after": public_after_loss,
                "public_test_after": public_after,
            },
        }
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(base_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nDone.")
    print(f"  model : {output_dir}")
    print(
        "  run   : python app.py --model-dir "
        f"{output_dir} --active-hand right"
    )
    if personal_after is not None:
        print(f"  personal test accuracy: {personal_after:.4f}")


if __name__ == "__main__":
    main()
