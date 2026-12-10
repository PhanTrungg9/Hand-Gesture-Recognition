# Cấu trúc project

Tài liệu này là bản đồ để biết file nào làm gì, file nào còn dùng, file nào
legacy. Cập nhật lần cuối: 2026-12-10.

## 1. Nhóm chạy app (runtime)

| Đường dẫn | Vai trò |
|---|---|
| `app.py` | Entry point: CLI, camera, overlay, collection |
| `core/landmarks.py` | Raw landmark, chuẩn hóa, bounding box |
| `core/handedness.py` | Xác định Left/Right, heuristic debug |
| `core/labels.py` | Đọc label/metadata, validate |
| `core/smoothing.py` | Bỏ phiếu đa số cho nhãn hiển thị |
| `core/console.py` | Console UTF-8 |
| `utils/cvfpscalc.py` | Đo FPS |
| `model/hand_landmarker/` | File `.task` tải tự động, **không track** |
| `model/keypoint_classifier_vi/` | Model VSL đang dùng (TFLite + label + metadata + Keras) |
| `model/keypoint_classifier/` | Model 6 lớp legacy, **freeze** |
| `model/point_history_classifier/` | Model finger-gesture legacy, **freeze** |

## 2. Nhóm dữ liệu và huấn luyện

| Đường dẫn | Vai trò |
|---|---|
| `tools/ingest_images.py` | Ảnh/parquet/YOLO zip → landmark CSV |
| `tools/build_dataset.py` | Gộp nhiều nguồn + validate + SHA256 |
| `tools/audit_dataset.py` | Kiểm tra CSV raw/legacy |
| `tools/train_keypoint_classifier.py` | Train + augmentation + export TFLite |
| `tools/finetune_keypoint_classifier.py` | Fine-tune theo tay người dùng |
| `tools/collect_guided.py` | Thu dữ liệu webcam có hướng dẫn |
| `tools/check_handedness.py` | Kiểm tra Left/Right trên webcam |
| `data/manifests/` | Nguồn, license, label map — **được track** |
| `data/raw/` | Dữ liệu tự thu — **không track** |
| `data/derived/` | CSV sinh ra — **không track**, xóa được |
| `tests/` | Unit test |
| `notebooks/legacy/` | Notebook cũ để tham khảo, không phải pipeline chính |
| `docs/` | Tài liệu dự án: `TRAINING.md` để tự train, `LABEL_AUDIT.md` để xem lỗi nhãn A/E |

## 3. Quy ước khi thêm file

1. Code dùng chung → `core/`.
2. Script CLI/dữ liệu → `tools/`, thêm một dòng vào `tools/README.md`.
3. Model mới → thư mục riêng `model/<tên>/`, tối thiểu có:
   `keypoint_classifier.tflite`, `keypoint_classifier_label.csv`,
   `metadata.json`, và `keypoint_classifier.keras` nếu còn fine-tune.
4. Không sửa `data/raw/`; mọi biến đổi ghi ra `data/derived/`.
5. Không sửa model legacy trừ khi có yêu cầu rõ ràng.
6. Tài liệu dài → `docs/`; README trong thư mục model chỉ để mô tả model đó.
7. Thêm test cho logic mới nếu có thể; chạy:
   `python -m unittest discover -s tests`.

## 4. Git

- `main` đang track `origin/main`.
- Trước khi di chuyển/xóa file đã track, commit một mốc.
- `data/raw/`, `data/derived/`, `.venv*/`, `*.keras` (trừ model VSL),
  `model/hand_landmarker/`, `__pycache__/` không vào git.
- `run.bat`, `run_notebook.bat` được track để tái lập môi trường Windows.
