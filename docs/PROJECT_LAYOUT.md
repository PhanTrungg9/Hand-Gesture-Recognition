# Cấu trúc project

Tài liệu này là bản đồ nhanh: file nào làm gì, file nào cần giữ, file nào có
thể xoá/tạo lại. Cập nhật lần cuối: 2026-12-12.

## 1. Nhóm chạy app (runtime)

| Đường dẫn | Vai trò |
|---|---|
| `app.py` | Entry point: CLI, camera, overlay, collection |
| `core/landmarks.py` | Raw landmark, chuẩn hoá, bounding box |
| `core/handedness.py` | Xác định Left/Right, heuristic debug |
| `core/labels.py` | Đọc label/metadata, validate |
| `core/smoothing.py` | Bỏ phiếu đa số cho nhãn hiển thị |
| `core/console.py` | Console UTF-8 |
| `utils/cvfpscalc.py` | Đo FPS |
| `model/classifier.py` | Wrapper TFLite dùng chung |
| `model/hand_landmarker/` | File `.task` tải tự động, **không track** |
| `model/keypoint_classifier_vi/` | Model VSL duy nhất (TFLite + label + metadata + Keras) |
| `server.py` | FastAPI bridge cho web app |
| `server.bat` | Chạy API bằng `.venv313` |
| `requirements-server.txt` | Runtime desktop + FastAPI/uvicorn |

App desktop luôn dùng `keypoint_classifier_vi/`. Không còn model personal riêng,
model 6 lớp legacy hay model point-history.

## 2. Nhóm dữ liệu và huấn luyện

| Đường dẫn | Vai trò |
|---|---|
| `tools/audit_dataset.py` | Kiểm tra CSV raw (handedness, session, class) |
| `tools/train_keypoint_classifier.py` | Train + augmentation + export TFLite |
| `tools/finetune_keypoint_classifier.py` | Fine-tune theo tay người dùng |
| `tools/train_add.py` | Cập nhật model duy nhất, swap khi thành công |
| `tools/collect_guided.py` | Thu dữ liệu webcam có hướng dẫn |
| `tools/check_handedness.py` | Kiểm tra Left/Right trên webcam |
| `data/keypoint.csv` | Public đã lọc + mẫu tự thu — **không track** |
| `tests/` | Unit test, gồm smoke test cho API |
| `docs/` | Tài liệu dự án |

## 3. Nhóm web app

| Đường dẫn | Vai trò |
|---|---|
| `web/` | React + TypeScript + Tailwind CSS v4 |
| `web/src/hooks/useRecognition.ts` | Vòng lặp camera, gọi API, làm mượt |
| `web/src/components/` | Camera, kết quả, transcript, bảng chữ, cài đặt |
| `web/src/lib/` | API client, hằng số, helper, landmark mẫu |
| `web/public/samples/` | Ảnh mẫu cắt từ bảng ký hiệu |
| `web/.env.example` | Mẫu cấu hình `VITE_API_URL` |

Web app gửi từng frame JPEG tới `POST /api/recognize`; backend trả landmark,
handedness, top dự đoán và độ trễ. Frontend chỉ lo hiển thị, làm mượt và ghép
câu.

## 4. Quy ước khi thêm file

1. Code dùng chung → `core/`.
2. Script CLI/dữ liệu → `tools/`, giữ tên file ngắn và tự mô tả.
3. Model mới → thư mục riêng `model/<tên>/`, tối thiểu có:
   `keypoint_classifier.tflite`, `keypoint_classifier_label.csv`,
   `metadata.json`, và `keypoint_classifier.keras` nếu cần fine-tune.
4. Chỉ dùng một file dữ liệu `data/keypoint.csv`; app ghi tiếp vào file này.
5. Chỉ giữ **một model đang dùng** cho bài toán hiện tại. Không thêm model từ
   nguồn khác nếu chưa có kế hoạch thay thế rõ ràng.
6. Tài liệu dài → `docs/`; README trong thư mục model chỉ mô tả model đó.
7. Thêm test cho logic mới nếu có thể; chạy:
   `python -m unittest discover -s tests`.

## 5. Git

- `main` theo dõi `origin/main`.
- Trước khi di chuyển/xoá file đã track, commit một mốc.
- `data/keypoint.csv`, `.venv*/`, `*.keras` (trừ model VSL),
  `model/hand_landmarker/`, `model/*_personal/`, `__pycache__/` không vào git.
- `web/node_modules/`, `web/dist/`, `web/.env`, `web/.env.local` không vào git.
- `run.bat`, `collect.bat`, `train.bat`, `server.bat` được track để tái lập môi
  trường Windows.
