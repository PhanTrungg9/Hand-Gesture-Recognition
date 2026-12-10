# Báo cáo dữ liệu train — model VSL 25 lớp

Cập nhật: 2026-12-10. Số liệu lấy trực tiếp từ
`data/derived/dataset_vi/keypoint.csv`, manifest của bộ dữ liệu và
`model/keypoint_classifier_vi/reports/classification_report.txt`.

## 1. Tổng quan

| Hạng mục | Giá trị |
|---|---|
| Nguồn đang dùng để train | `ext_vsl_rf` (VSL alphabet, Roboflow/Kaggle) |
| Ảnh nguồn | 2.224 ảnh, xử lý 2.220, bỏ 4 ảnh mơ hồ |
| Dòng landmark | **2.370** |
| Khung gốc (session) | **1.160** |
| Số lớp có dữ liệu | **23 / 25** |
| Lớp chưa có mẫu | `DẤU MŨ`, `DẤU MÓC` |
| Tay phải / trái | 1.453 (61,3%) / 917 (38,7%) |
| Train / Val / Test | **1.653 / 351 / 366** dòng |
| Session train / val / test | 802 / 179 / 179 |
| Dòng train sau augmentation | **11.571** (1.653 × 7) |
| Giấy phép nguồn | CC BY 4.0 (cần ghi công nếu phát hành lại) |

Nguồn `ext_asl_v03` (ASL) vẫn còn trong manifest để tham chiếu nhưng **không
được trộn** vào model VSL.

## 2. Phân bố theo lớp

`Khung gốc` là số session gốc sau khi gộp các bản Roboflow augmentation của
cùng một ảnh. Đây là thước đo đa dạng thực tế, nhỏ hơn số dòng.

| Lớp | Dòng | Khung gốc | Train | Val | Test | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| a | 67 | 46 | 50 | 9 | 8 | 0,78 | 0,88 |
| b | 117 | 53 | 85 | 13 | 19 | 1,00 | 0,89 |
| c | 148 | 57 | 107 | 19 | 22 | 1,00 | 0,95 |
| d | 88 | 51 | 63 | 12 | 13 | 0,92 | 0,92 |
| đ | 96 | 51 | 66 | 13 | 17 | 0,94 | 0,94 |
| e | 160 | 57 | 111 | 27 | 22 | 0,96 | 1,00 |
| g | 105 | 52 | 72 | 15 | 18 | 1,00 | 0,72 |
| h | 63 | 37 | 45 | 10 | 8 | 1,00 | 1,00 |
| i | 95 | 46 | 66 | 17 | 12 | 0,90 | 0,75 |
| k | 89 | 51 | 61 | 13 | 15 | 0,93 | 0,93 |
| l | 119 | 57 | 83 | 18 | 18 | 0,90 | 1,00 |
| m | 62 | 50 | 43 | 10 | 9 | 1,00 | 0,89 |
| n | 79 | 46 | 56 | 10 | 13 | 0,93 | 1,00 |
| o | 143 | 53 | 96 | 24 | 23 | 0,96 | 1,00 |
| p | 146 | 53 | 96 | 22 | 28 | 1,00 | 1,00 |
| q | 52 | 37 | 35 | 8 | 9 | 1,00 | 1,00 |
| r | 83 | 49 | 58 | 11 | 14 | 1,00 | 0,64 |
| s | 97 | 51 | 65 | 14 | 18 | 0,95 | 1,00 |
| t | 77 | 46 | 57 | 12 | 8 | 0,78 | 0,88 |
| u | 85 | 45 | 59 | 13 | 13 | 0,81 | 1,00 |
| v | 107 | 53 | 79 | 15 | 13 | 0,81 | 1,00 |
| x | 167 | 66 | 113 | 26 | 28 | 0,97 | 1,00 |
| y | 125 | 53 | 87 | 20 | 18 | 0,95 | 1,00 |
| DẤU MŨ | 0 | 0 | 0 | 0 | 0 | — | — |
| DẤU MÓC | 0 | 0 | 0 | 0 | 0 | — | — |

**Mất cân bằng:** lớp nhiều nhất `x` gấp 3,2 lần lớp ít nhất `q` (167 so với
52 dòng), nhưng nếu tính khung gốc chỉ còn 1,8 lần (66 so với 37).

## 3. Cách chia dữ liệu

- Chia theo `session_id` = `(lớp, tên ảnh gốc)` sau khi bỏ hậu tố `.rf.<hash>`.
- Nhờ vậy các bản augmentation của cùng một ảnh không nằm ở cả train và test.
- Tỷ lệ 15% validation, 15% test, seed 42.
- Test có 366 dòng nhưng chỉ **179 khung gốc**; mỗi lớp chỉ 6–10 khung gốc.
  Vì thế một lỗi đơn lẻ làm recall của lớp đó giảm khoảng 10–15 điểm.

## 4. Tiền xử lý và augmentation

- Feature: 42 chiều (21 điểm × x, y), đưa về cổ tay, scale theo kích thước lòng
  bàn tay, tay trái mirror x để quy về tay phải.
- Lưu dữ liệu thô: 45 cột = class + 42 landmark + handedness + session_id.
- Augmentation trên landmark thô trước khi chuẩn hóa lòng bàn tay:
  - 6 bản sao / mẫu (tổng 7 bản kể cả gốc)
  - xoay ±25°
  - méo aspect ±0,35
  - không thêm noise, không mirror
- Quy ước `aspect_mode: square` (không nhân x theo tỷ lệ camera) vì ảnh nguồn
  vuông 640×640.

## 5. Model và kết quả

| Hạng mục | Giá trị |
|---|---|
| Input / Output | 42 → 25 |
| Kiến trúc | 128 (dropout 0,1) → 64 (dropout 0,2) → softmax 25 |
| Tham số | ~15.385 |
| Kích thước TFLite | 63.664 byte |
| Test accuracy | **0,9399** |
| Test loss | 0,2769 |
| Macro F1 | 0,85 |
| Weighted F1 | 0,94 |

**Độ bền khi thay đổi camera/góc tay** (trên test cùng người ký):

| Điều kiện | Accuracy |
|---|---:|
| Sạch | 0,940 |
| Camera 4:3 | 0,929 |
| Camera 16:9 | 0,904 |
| Xoay ±15° | 0,929 |
| Xoay +30° | 0,877 |
| 16:9 + xoay 20° | 0,910 |

**Lớp yếu nhất:** `r` (recall 0,64), `g` (0,72), `i` (0,75), `a` và `t`
(0,88), `b` và `m` (0,89). Đây đúng là các chữ chỉ khác nhau ở ngón cái, độ
cong ngón hoặc hướng cổ tay.

## 6. Hạn chế cần biết

1. **Chỉ một người ký.** 94% không đo được khả năng nhận người khác; đây là
   khoảng cách lớn nhất khi dùng webcam thật.
2. **Test rất nhỏ.** 179 khung gốc, 6–10 khung/lớp; kết quả từng lớp dao động
   mạnh.
3. **Nhãn chưa đối chiếu bảng chữ chuẩn** (`labels_verified: false`). Kiểm tra
   ngày 2026-12-10 phát hiện lớp `A` phần lớn là bàn tay mở (giống `B`), còn
   lớp `E` là nắm tay ngón cái chìa ra (giống khẩu hình người dùng làm cho
   `A`). Vì vậy chữ `a` thật dễ bị nhận thành `e`. Xem `docs/LABEL_AUDIT.md`.
4. **Thiếu 2 lớp** `DẤU MŨ`, `DẤU MÓC`; model không thể dự đoán 2 lớp này.
5. **Ảnh nguồn đã được augmentation sẵn** (Roboflow v3i). 2.224 ảnh nhưng chỉ
   khoảng 1.160 khung gốc độc lập.
6. Dữ liệu tự thu hiện có 1 session `a` (243 dòng) ở
   `data/raw/own/ban/20261210_202736/keypoint.csv`, chưa có session khác để
   đánh giá thật.
7. Nguồn CC BY 4.0 cần ghi công nếu phát hành lại model/dữ liệu.

## 7. Ưu tiên tiếp theo

1. Thu dữ liệu tay người dùng: 2 lượt, đủ 25 lớp, 15–20 mẫu/lớp
   (`tools/collect_guided.py`).
2. Fine-tune từ model hiện tại (`tools/finetune_keypoint_classifier.py`) và
   đánh giá trên session cá nhân chưa dùng để train.
3. Thu thêm session thứ hai (khác ngày/ánh sáng) để có test theo session.
4. Đối chiếu và chốt biến thể cho các chữ yếu (`a`, `r`, `i`, `g`, `h`, `m`).
5. Nếu có thêm người ký, thêm nguồn vào manifest và đánh giá cross-person.
6. Chỉ đưa `DẤU MŨ`, `DẤU MÓC` vào model sau khi có mẫu thật.
