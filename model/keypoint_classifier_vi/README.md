# Vietnamese keypoint classifier

Bộ nhãn giai đoạn đầu: **23 chữ cơ bản + 2 dấu tĩnh = 25 class**.

| Id | Label | Ghi chú |
|---:|---|---|
| 0–22 | a, b, c, d, đ, e, g, h, i, k, l, m, n, o, p, q, r, s, t, u, v, x, y | 23 chữ cơ bản |
| 23 | DẤU MŨ | áp dụng cho a/e/o → â/ê/ô |
| 24 | DẤU MÓC | áp dụng cho a/o/u → ă/ơ/ư |

Quy ước ghép dấu của sản phẩm:

```text
a + DẤU MŨ  = â
e + DẤU MŨ  = ê
o + DẤU MŨ  = ô
a + DẤU MÓC = ă
o + DẤU MÓC = ơ
u + DẤU MÓC = ư
```

> Trong Unicode, `ă` dùng dấu trăng (breve) còn `ơ/ư` dùng dấu móc (horn).
> Ở quy ước sản phẩm, cả hai được gom vào class `DẤU MÓC` và input engine
> sẽ ghép theo nguyên âm đứng trước. Nếu sau này muốn tách riêng, chỉ cần
> thêm một dòng mới vào `keypoint_classifier_label.csv` và thu thêm mẫu.

## Dataset format

App mặc định ghi landmark thô:

```text
class_id, x0, y0, ..., x20, y20, handedness, session_id
```

- `handedness`: `0` = Left, `1` = Right (sau khi đã sửa theo MediaPipe Tasks).
- `session_id`: tự sinh khi mở app, hoặc truyền `--session-id`.
- Landmark được lưu ở hệ toạ độ **chưa mirror**; tay trái được mirror lúc
  preprocessing để dùng chung một model với tay phải.

## Thu thập dữ liệu

Lần đầu chưa có model, chạy collection-only. Mỗi người/buổi ghi một file riêng
để chia train/test theo session:

```bash
python app.py --model-dir model/keypoint_classifier_vi --collect-only ^
  --log-hand right ^
  --dataset data/raw/own/<person>/<session>/keypoint.csv ^
  --session-id own_<person>_<session>
```

Sau khi đã có model:

```bash
python app.py --model-dir model/keypoint_classifier_vi --dataset-format raw
```

Phím:

- `n`: mode bình thường
- `k`: mode log keypoint
- `[` / `]`: chọn label trước/sau
- `0–9`: nhảy nhanh tới class 0–9
- `Space`: chụp 1 mẫu
- `r`: bật/tắt auto-record
- `p`: in số mẫu ra console

Nên thu nhiều `session_id` khác nhau, mỗi session vài chục mẫu, tránh thu
liên tục hàng trăm frame gần giống nhau.

### Thu nhanh có hướng dẫn

Script này tự đi qua từng label: hiện chữ cần làm, đếm ngược, ghi mẫu rồi
sang chữ kế tiếp. Mặc định chạy 2 lượt, mỗi lượt một `session_id` riêng để
chia train/test theo session:

```bash
python tools/collect_guided.py --person ban --hand right
```

Muốn thu nhanh vài chữ đang yếu:

```bash
python tools/collect_guided.py --person ban --hand right ^
  --classes a,đ,h,i,m,r,x --passes 2 --samples-per-class 20
```

Phím: `q`/`ESC` thoát, `Space` bỏ qua chữ hiện tại. Dữ liệu ghi vào
`data/raw/own/<person>/<session>/keypoint.csv`.

### Fine-tune theo tay người dùng

Bản bootstrap chỉ có một người ký nên các chữ phụ thuộc ngón cái/độ cong ngón
(`a`, `đ`, `h`, `i`, `m`, `r`, `x`, ...) dễ lệch khi đổi người. Sau khi thu
dữ liệu, fine-tune từ model hiện tại thay vì train lại từ đầu:

```bash
python tools/finetune_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi ^
  --personal "data/raw/own/ban/*/keypoint.csv" ^
  --output-dir model/keypoint_classifier_vi_personal
```

- Dữ liệu công khai được trộn lại với trọng số thấp (`--public-weight 0.25`)
  để model không quên các chữ còn lại.
- Chia train/val/test theo `session_id`; cần ít nhất 3 session cá nhân để điểm
  test không bị lạc quan. Dữ liệu 1 lớp/1 session vẫn chạy được (công cụ tự
  chuyển sang chia ngẫu nhiên và cảnh báo).
- Nếu nhãn công khai sai, lọc hoặc đổi nhãn trước khi trộn:
  `--exclude-public-classes "a,e"` hoặc `--public-class-map "0=b,5=a"`.
  Xem `docs/LABEL_AUDIT.md`.
- Metadata mới ghi lại điểm trước/sau fine-tune trong `finetune`.
- Chạy thử: `python app.py --model-dir model/keypoint_classifier_vi_personal`.
- Ví dụ đã chạy với 243 mẫu `a` hiện có: trước fine-tune 233/243 mẫu bị đoán
  thành `e`; sau fine-tune 239/243 đoán đúng `a`.

## Nhận dữ liệu công khai (bootstrap)

Bản bootstrap hiện tại dùng bộ **VSL alphabet thật** (23 chữ A–Z + Đ) xuất từ
Roboflow, giấy phép CC BY 4.0, thay cho bản ASL trước đó. Bộ này không có hai
class dấu tĩnh. Bản tải dùng ở đây:
`https://www.kaggle.com/datasets/nguyenbao16/vietnam-sign-language-v3i-darknet-aug`
(mirror của `universe.roboflow.com/nguyns-workspace-nekhn/vietnam-sign-language-iunwc`).

```bash
python tools/ingest_images.py ^
  --yolo-zip <vsl.zip> --max-hands 2 ^
  --label-map data/manifests/labels/label_map.ext_vsl_rf.csv ^
  --output data/derived/ext_vsl_rf/keypoint.csv ^
  --session-id ext_vsl_rf
```

Tool chạy MediaPipe trên ảnh gốc, lưu landmark thô 45 cột. Ảnh có hai tay được
tách thành hai mẫu (trái + phải); bbox YOLO chỉ dùng để bỏ tay không tham gia
ký hiệu. Session gom theo `(class, tên frame gốc)` để bản augmentation không
rơi sang test.

### Kết quả bootstrap hiện tại

| Hạng mục | Giá trị |
|---|---|
| Nguồn | Roboflow "VIETNAM SIGN LANGUAGE" v3, qua Kaggle (2.224 ảnh, 23 lớp) |
| Ảnh đưa vào | 2.220 (4 ảnh chuyển động bị bỏ vì nhiều nhãn) |
| Ảnh MediaPipe thấy tay | 1.775 / 2.220 (80%) |
| Mẫu ghi được | 2.370 dòng (595 ảnh hai tay tách thành 2 mẫu) |
| Session | 1.160 |
| Class có dữ liệu | 23 / 25 |
| Class thiếu | `DẤU MŨ`, `DẤU MÓC` |
| Kiến trúc | `128 → 64`, dropout `0.1 / 0.2` |
| Augmentation | xoay ±25°, aspect ±0,35, 6 bản/sample |
| Test accuracy | **94,0%** (366 dòng giữ riêng) |
| Macro F1 | 0,85 |

Sau khi tăng cường dữ liệu, model chịu được lệch tư thế tốt hơn nhiều. Đo trên
cùng tập test (366 dòng), accuracy khi làm méo landmark:

| Điều kiện | Model cũ | Model hiện tại |
|---|---:|---:|
| Gốc (không méo) | 91,3% | **94,0%** |
| Camera 4:3 (x × 1,333) | 85,0% | **92,9%** |
| Xoay +15° / −15° | 61,7% / 71,3% | **92,9% / 92,9%** |
| Xoay +30° | 29,0% | **87,7%** |
| Camera 16:9 | 78,4% | **90,4%** |
| Camera 16:9 + xoay 20° | 36,9% | **91,0%** |

Lệnh train đã dùng:

```bash
python tools/train_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi ^
  --dataset data/derived/dataset_vi/keypoint.csv ^
  --format raw --scale-mode palm ^
  --hidden-units 128,64 --dropout 0.1,0.2 ^
  --augment-copies 6 --augment-rotation 25 --augment-aspect 0.35
```

Augmentation xoay/scale được áp lên landmark thô **trước** bước chuẩn hoá
palm, nên lúc chạy app không cần thêm bước nào. Nếu tư thế tay của bạn khác
nhiều so với người trong ảnh mẫu (hoặc tay bị nghiêng), đây là phần giúp model
ổn định hơn.

Lưu ý quan trọng:

* Toàn bộ ảnh do **một người** ký. Test được chia theo nhóm frame nhưng vẫn
  cùng người, nên 94% chỉ đo mức khớp tư thế tay, **không** đo khả năng tổng
  quát sang người khác. Cần dữ liệu tự thu để đánh giá thật.
* Ảnh nguồn là ảnh vuông 640×640, nên landmark được lưu với `aspect_mode:
  square` (không nhân x theo aspect camera). App đọc field này để tính feature
  giống hệt lúc train; đừng xoá nó.
* Nhãn lấy nguyên từ bộ công khai, chưa đối chiếu bảng chữ cái VSL chính thức
  → `labels_verified: false` trong `data/manifests/sources.json`. Audit
  2026-12-10 phát hiện lớp `A` phần lớn là bàn tay mở (giống `B`), còn lớp `E`
  là nắm tay ngón cái chìa ra (giống khẩu hình người dùng làm cho `A`) — đây
  là lý do chữ `a` dễ bị nhận thành `e`. Xem `docs/LABEL_AUDIT.md`.
* Hai class `DẤU MŨ`, `DẤU MÓC` chưa có mẫu nên model **không thể** dự đoán.
* Bộ ASL cũ (`ext_asl_v03`) vẫn còn trong manifest để tham khảo nhưng không
  còn dùng cho model VSL.
* Bộ VSL là CC BY 4.0: nếu phân phối lại dữ liệu/ảnh phải ghi công nguồn.

## Hợp nhất nhiều nguồn

```bash
python tools/build_dataset.py ^
  --inputs data/derived/ext_vsl_rf/keypoint.csv "data/raw/own/*/*/keypoint.csv" ^
  --output data/derived/train_all.csv
```

Tool chỉ nối và kiểm tra định dạng, không đổi nhãn; manifest đi kèm ghi hash
của từng file nguồn.

## Kiểm tra dataset

```bash
python tools/audit_dataset.py ^
  --dataset data/derived/train_all.csv ^
  --labels model/keypoint_classifier_vi/keypoint_classifier_label.csv ^
  --format raw
```

## Train

```bash
python tools/train_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi ^
  --dataset data/derived/train_all.csv ^
  --format raw ^
  --scale-mode palm
```

`--dataset` mặc định là `<model-dir>/keypoint.csv`. Bản bootstrap dùng
`--hidden-units 128,64 --dropout 0.1,0.2`; nếu thu thêm dữ liệu, giữ nguyên
các cờ này để so sánh công bằng.

Script tự lấy `NUM_CLASSES` từ file label. Model xuất ra:

```text
model/keypoint_classifier_vi/
  keypoint_classifier.keras
  keypoint_classifier.tflite
  metadata.json
  reports/
```

Các field quan trọng trong `metadata.json`:

```json
{
  "preprocess_version": 2,
  "scale_mode": "palm",
  "aspect_mode": "square",
  "canonical_hand": "right",
  "dataset_format": "raw",
  "input_mirrored": false,
  "num_classes": 25,
  "labels": ["a", "...", "DẤU MÓC"],
  "augmentation": {
    "copies": 6,
    "rotation_deg": 25.0,
    "aspect": 0.35
  }
}
```

App đọc các field này để chắc chắn preprocessing lúc train và lúc chạy khớp
nhau. Nếu đổi cách normalize, tăng `PREPROCESS_VERSION` trong
`core/landmarks.py` và train lại.

## Chạy app với model mới

```bash
python app.py --model-dir model/keypoint_classifier_vi --debug-handedness
```

`--debug-handedness` hiển thị `raw`, `actual` và gợi ý hình học để kiểm tra
MediaPipe có trả đúng Left/Right không.

Các tùy chọn hữu ích khi kiểm tra:

```bash
python app.py --model-dir model/keypoint_classifier_vi --debug-top3
python app.py --model-dir model/keypoint_classifier_vi --smooth-window 9
```

- `--debug-top3`: in 3 class khả dĩ nhất kèm confidence. Nếu chữ đúng nằm
  trong top-3 thì lỗi chủ yếu do ngưỡng/nhiễu; nếu không có thì model chưa
  từng thấy kiểu bàn tay đó.
- `--smooth-window N`: bỏ phiếu đa số trên N frame để nhãn hiển thị không
  nhảy giữa các chữ gần giống nhau (mặc định 7, đặt 0/1 để tắt).
