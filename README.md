# Hand Gesture Recognition — Vietnamese Sign Language

Real-time hand gesture recognition using MediaPipe Hand Landmarker and a small
TensorFlow Lite classifier.  The current phase focuses on the Vietnamese
alphabet input engine and on a training pipeline that supports any number of
classes.

## Vietnamese label set (phase 1)

**23 base letters + 2 static marks = 25 classes**

```text
a b c d đ e g h i k l m n o p q r s t u v x y
DẤU MŨ
DẤU MÓC
```

Diacritic composition used by the input engine:

```text
a + DẤU MŨ  = â
e + DẤU MŨ  = ê
o + DẤU MŨ  = ô
a + DẤU MÓC = ă
o + DẤU MÓC = ơ
u + DẤU MÓC = ư
```

The label file is the source of truth:

```text
model/keypoint_classifier_vi/keypoint_classifier_label.csv
```

The training script reads the number of classes from this file, so adding a new
letter only requires a new line + new samples.

## Quick start

```bash
python -m pip install -r requirements.txt   # runtime only
python app.py
```

`run.bat` creates `.venv313` and installs the runtime requirements on Windows.
For training, notebooks and dataset tools:

```bash
python -m pip install -r requirements-train.txt
```

The app automatically uses `model/keypoint_classifier_vi/` when its TFLite model
exists; otherwise it falls back to the legacy 6-class model.

Run with the Vietnamese model explicitly:

```bash
python app.py --model-dir model/keypoint_classifier_vi --debug-handedness
```

### Keys

| Key | Action |
|---|---|
| `n` | normal mode |
| `k` | logging keypoint mode |
| `[` / `]` | previous / next label |
| `0–9` | jump to class 0–9 |
| `Space` | capture one sample |
| `r` | toggle auto-record |
| `p` | print sample counts |
| `Esc` | quit |

## Handedness check

The app detects on the **original** (unmirrored) frame and only flips the image
for display.  This keeps MediaPipe Tasks `Left`/`Right` correct.

Verify your webcam and MediaPipe version:

```bash
python tools/check_handedness.py
```

Raise your right hand, palm to the camera.  The overlay should show
`actual=Right`.

If the labels are reversed, try:

```bash
python tools/check_handedness.py --handedness-convention legacy
python tools/check_handedness.py --detect-mirrored
```

The same flags are available in `app.py`.

## Dataset collection

New datasets store raw landmarks:

```text
class_id, x0, y0, ..., x20, y20, handedness, session_id
```

- `handedness`: `0` = left, `1` = right.
- `session_id`: generated when the app starts (or pass `--session-id`).
- Landmarks are stored in the unmirrored convention.  Left-hand samples are
  mirrored during preprocessing so one model works for both hands.

Collect the first samples before any Vietnamese model exists:

```bash
python app.py --model-dir model/keypoint_classifier_vi --collect-only
```

After a model exists, normal collection is:

```bash
python app.py --model-dir model/keypoint_classifier_vi --dataset-format raw
```

Use several sessions per class; do not collect hundreds of nearly identical
frames in one session. If both hands are visible, the default `--log-hand auto`
picks the hand with the highest MediaPipe handedness score. For stable
collection, choose one hand explicitly:

```bash
python app.py --model-dir model/keypoint_classifier_vi --collect-only --log-hand right
```

`--dataset-format legacy` is only for the old preprocessed CSV. New data should
always use the default raw format.

When adding a new class to an existing model, the model may be confidently wrong
about that sign. Logging uses the label you selected, not the prediction, so you
can still collect it; lower the logging threshold if needed:

```bash
python app.py --model-dir model/keypoint_classifier_vi --min-log-confidence 0.0 --log-hand right
```

Audit:

```bash
python tools/audit_dataset.py ^
  --dataset model/keypoint_classifier_vi/keypoint.csv ^
  --labels model/keypoint_classifier_vi/keypoint_classifier_label.csv ^
  --format raw
```

## Training

Install the training extras first:

```bash
python -m pip install -r requirements-train.txt
```

On Windows, if you use the `.venv313` created by `run.bat`, replace `python`
with `.venv313\Scripts\python.exe` for the tool commands.

```bash
python tools/train_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi ^
  --dataset data/derived/dataset_vi/keypoint.csv ^
  --format raw ^
  --scale-mode palm ^
  --hidden-units 128,64 ^
  --dropout 0.1,0.2 ^
  --augment-copies 6 ^
  --augment-rotation 25 ^
  --augment-aspect 0.35
```

The script:

- reads `NUM_CLASSES` from the label CSV;
- applies the shared preprocessing (wrist translation, left-hand mirroring,
  palm-size scaling);
- splits by `session_id` to avoid data leakage;
- uses class weights, early stopping and a small MLP (`64 → 32` by default;
  the current VSL model uses `128 → 64`);
- exports float32 TFLite + Keras + `metadata.json` + reports.

`--dataset` must point to the merged CSV. The default is
`<model-dir>/keypoint.csv`, which does not exist for the VSL model. Training
writes **into `--model-dir`**, so back up the current model or use a new
`--model-dir` if you want to keep it. See `docs/TRAINING.md`.

Dry run:

```bash
python tools/train_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi ^
  --dataset data/derived/dataset_vi/keypoint.csv ^
  --dry-run
```

## Confidence

```python
class_id = classifier(landmarks)
class_id, confidence = classifier(landmarks, return_confidence=True)
probabilities = classifier.predict_proba(landmarks)
class_id, confidence = classifier.predict(landmarks)
```

## Legacy point history

The old finger-gesture / point-history overlay is hidden by default.  It can be
shown for reference with:

```bash
python app.py --enable-point-history
```

It is view-only in this phase and is not used for training the Vietnamese
classifier.

## Project layout

```text
app.py                        webcam app entry point
core/                         shared recognition logic (landmarks, handedness,
                              labels, smoothing, console)
utils/cvfpscalc.py            FPS counter
model/
  keypoint_classifier_vi/     active VSL model (TFLite + Keras + labels + metadata)
  keypoint_classifier/        legacy 6-class model (frozen)
  point_history_classifier/   legacy finger-gesture model (frozen)
tools/                        data, train, fine-tune, collect, diagnostics
data/
  manifests/                  sources + label maps (tracked)
  raw/                        self-collected data (ignored)
  derived/                    generated CSV (ignored)
tests/                        unit tests
notebooks/legacy/             old notebooks for reference only
docs/                         project layout, training guide, cleanup notes
```

Chi tiết đầy đủ: `docs/PROJECT_LAYOUT.md`. Tự train: `docs/TRAINING.md`.
Script CLI: `tools/README.md`.

Run tests:

```bash
python -m unittest discover -s tests -v
```
