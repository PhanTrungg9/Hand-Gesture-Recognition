# Tools

Các script CLI. Chạy từ thư mục gốc project.

## Dữ liệu

| Lệnh | Việc |
|---|---|
| `python tools/ingest_images.py ...` | Ảnh / parquet / YOLO zip → `data/derived/<source>/keypoint.csv` |
| `python tools/build_dataset.py ...` | Gộp nhiều nguồn, validate, ghi manifest SHA256 |
| `python tools/audit_dataset.py ...` | Kiểm tra CSV raw hoặc legacy |
| `python tools/check_handedness.py` | Kiểm tra MediaPipe trả Left/Right đúng trên webcam |

## Thu dữ liệu

```bash
python tools/collect_guided.py --person ban --hand right
```

Đi qua từng label, 2 lượt, ghi vào
`data/raw/own/<person>/<session>/keypoint.csv`.

## Train / fine-tune

```bash
python tools/train_keypoint_classifier.py --help
python tools/finetune_keypoint_classifier.py \
  --model-dir model/keypoint_classifier_vi \
  --personal "data/raw/own/ban/*/keypoint.csv" \
  --output-dir model/keypoint_classifier_vi_personal
```

Xem thêm `model/keypoint_classifier_vi/README.md`.
