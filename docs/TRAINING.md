# Tự train model

Tài liệu trả lời 3 câu: có cần sửa code không, model lưu ở đâu, và dữ liệu
train lấy từ đâu.

## 1. Có cần sửa code không?

**Không**, nếu vẫn dùng 25 lớp hiện tại. Chỉ cần:

1. Cài bộ training:
   ```bash
   .venv313\Scripts\python.exe -m pip install -r requirements-train.txt
   ```
2. Có file dữ liệu train (mặc định là
   `data/derived/dataset_vi/keypoint.csv`).
3. Truyền đúng `--dataset` và các tham số kiến trúc/augmentation.

Chỉ phải sửa khi:

- **Thêm lớp mới**: thêm một dòng vào
  `model/keypoint_classifier_vi/keypoint_classifier_label.csv` (thêm ở cuối,
  không đổi thứ tự cũ), cập nhật label map/manifest, và đảm bảo dữ liệu dùng
  đúng class id mới.
- **Đổi cách tiền xử lý**: phải đổi đồng thời `core/landmarks.py`, lúc train
  và metadata `aspect_mode`; nếu không train/inference sẽ lệch.
- **Đổi kiến trúc**: chỉ cần đổi tham số CLI, không sửa code.

## 2. Dữ liệu train hiện lấy từ đâu?

### Nguồn internet đang dùng

| Mục | Giá trị |
|---|---|
| ID | `ext_vsl_rf` |
| Nguồn | Kaggle `nguyenbao16/vietnam-sign-language-v3i-darknet-aug` (mirror Roboflow `nguyns-workspace-nekhn/vietnam-sign-language-iunwc`) |
| Nội dung | 2.224 ảnh VSL alphabet, 23 lớp A–Z + Đ (không có F, J, W, Z) |
| Giấy phép | CC BY 4.0 |
| File đã xử lý | `data/derived/ext_vsl_rf/keypoint.csv` — 2.370 dòng, 1.160 session |
| Label map | `data/manifests/labels/label_map.ext_vsl_rf.csv` |
| Ghi chú | Một người ký, nhãn chưa đối chiếu bảng chuẩn (`labels_verified: false`) |

> **Cảnh báo nhãn:** đã kiểm tra bằng mắt ngày 2026-12-10. Lớp `A` phần lớn là
> bàn tay mở (giống `B`), còn lớp `E` là nắm tay ngón cái chìa ra (giống khẩu
> hình người dùng làm cho `A`). Đừng dùng nhãn `A/E/S` như chuẩn. Chi tiết và
> cách lọc/đổi nhãn: `docs/LABEL_AUDIT.md`.

Ảnh/zip gốc **không còn** trong repo; chỉ giữ landmark đã trích xuất. Muốn
ingest lại phải tải lại archive theo URL trong
`data/manifests/sources.json`.

### Nguồn internet KHÔNG dùng cho VSL

| Mục | Giá trị |
|---|---|
| ID | `ext_asl_v03` |
| Nguồn | Hugging Face `Marxulia/asl_sign_languages_alphabets_v03` |
| Nội dung | 10.873 ảnh ASL A–Z |
| Trạng thái | Bị `ext_vsl_rf` thay thế; derived đã xóa, chỉ giữ manifest/label map để tham chiếu |

### Dữ liệu tự thu

| Mục | Giá trị |
|---|---|
| ID | `own` |
| Nguồn | `tools/collect_guided.py` hoặc app |
| Vị trí | `data/raw/own/<person>/<session>/keypoint.csv` |
| Hiện tại | Có 1 session `a` (243 dòng) ở `data/raw/own/ban/20261210_202736/keypoint.csv` |
| Vai trò | Nguồn chính để model nhận đúng tay người dùng |

### File train thực tế

`data/derived/dataset_vi/keypoint.csv` là bản gộp. Hiện tại nó chỉ gồm
`ext_vsl_rf` (2.370 dòng). Manifest đi kèm:
`data/derived/dataset_vi/keypoint.csv.manifest.json`.

## 3. Gộp dữ liệu (nếu có dữ liệu tự thu)

```bash
python tools/build_dataset.py ^
  --inputs data/derived/ext_vsl_rf/keypoint.csv "data/raw/own/ban/*/keypoint.csv" ^
  --output data/derived/dataset_vi/keypoint.csv ^
  --labels model/keypoint_classifier_vi/keypoint_classifier_label.csv
```

Lệnh này validate từng dòng, gộp, và ghi manifest SHA256. Nếu muốn giữ bản
cũ, đổi `--output` sang file khác (ví dụ `data/derived/dataset_vi_own.csv`).

## 4. Train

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

Lưu ý:

- `--dataset` **bắt buộc** trong thực tế: mặc định là
  `<model-dir>/keypoint.csv`, file này không tồn tại cho model VSL.
- Nếu bỏ các tham số `--hidden-units/--dropout/--augment-*`, script dùng mặc
  định `64,32`, dropout `0.2,0.4`, không augmentation — model sẽ khác và
  thường yếu hơn bản hiện tại.
- `--aspect-mode square` là mặc định; giữ nguyên nếu dùng ảnh nguồn vuông.
- `--format raw` là mặc định cho dữ liệu VSL.

## 5. Train xong lưu ở đâu?

Mặc định `--model-dir model/keypoint_classifier_vi`, nên **ghi đè model đang
chạy**:

| File | Đường dẫn |
|---|---|
| Keras | `model/keypoint_classifier_vi/keypoint_classifier.keras` |
| TFLite | `model/keypoint_classifier_vi/keypoint_classifier.tflite` |
| Metadata | `model/keypoint_classifier_vi/metadata.json` |
| Report | `model/keypoint_classifier_vi/reports/classification_report.txt` |
| Confusion matrix | `model/keypoint_classifier_vi/reports/confusion_matrix.png` |
| Training log | `model/keypoint_classifier_vi/reports/training_log.csv` |
| Label CSV | **Không ghi**; chỉ đọc từ `model/keypoint_classifier_vi/keypoint_classifier_label.csv` |

Có thể đổi riêng bằng `--keras-output`, `--tflite-output`, `--report-dir`,
nhưng `metadata.json` luôn ghi vào `--model-dir`.

### Muốn giữ model cũ

Train ra thư mục mới:

```bash
python tools/train_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi_new ^
  --labels model/keypoint_classifier_vi/keypoint_classifier_label.csv ^
  --dataset data/derived/dataset_vi/keypoint.csv ^
  --hidden-units 128,64 --dropout 0.1,0.2 ^
  --augment-copies 6 --augment-rotation 25 --augment-aspect 0.35

copy model\keypoint_classifier_vi\keypoint_classifier_label.csv model\keypoint_classifier_vi_new\
```

Sau đó chạy:

```bash
python app.py --model-dir model/keypoint_classifier_vi_new --debug-top3
```

Lưu ý: nếu train vào thư mục mới, phải copy label CSV sang đó vì app đọc label
từ chính `--model-dir`.

## 6. Cách nhanh hơn: fine-tune

Nếu chỉ muốn model hợp tay mình mà không train lại từ đầu:

```bash
python tools/finetune_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi ^
  --personal "data/raw/own/ban/*/keypoint.csv" ^
  --output-dir model/keypoint_classifier_vi_personal
```

Fine-tune ghi ra thư mục riêng, có metadata điểm trước/sau, không đụng model
gốc. Nếu dữ liệu cá nhân chỉ có 1 lớp hoặc 1 session, công cụ vẫn chạy nhưng
cảnh báo điểm test là lạc quan.

Có thể lọc/đổi nhãn công khai nếu phát hiện lớp sai:

```bash
# bỏ lớp A, E công khai
python tools/finetune_keypoint_classifier.py ... --exclude-public-classes "a,e"

# đổi nhãn: 0 (bàn tay mở) -> b, 5 (nắm tay ngón cái chìa) -> a
python tools/finetune_keypoint_classifier.py ... --public-class-map "0=b,5=a"
```

Xem `docs/LABEL_AUDIT.md` trước khi dùng các cờ này. Xem thêm
`model/keypoint_classifier_vi/README.md`.
