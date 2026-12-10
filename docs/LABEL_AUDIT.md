# Kiểm tra nhãn dữ liệu VSL công khai (`ext_vsl_rf`)

Cập nhật: 2026-12-10.

Tài liệu này ghi lại một lỗi nhãn đã kiểm tra bằng mắt trên bộ bootstrap
Roboflow/Kaggle `ext_vsl_rf`. Đây là lý do trực tiếp khiến chữ **a** bị nhận
thành **e** dù người dùng làm đúng khẩu hình.

## 1. Kết luận ngắn

- Lớp **A** (`id = 0`) trong bộ công khai phần lớn là **bàn tay mở, các ngón
  duỗi thẳng** — khẩu hình này giống **B** trong bảng VSL hơn là A.
- Lớp **E** (`id = 5`) phần lớn là **nắm tay, ngón cái chìa lên** — đây lại là
  khẩu hình người dùng đang làm cho chữ **A**.
- Bảng VSL chính thức (Tran et al., JST 35(1), 2025, Hình 3) vẽ:
  - **A**: nắm tay, ngón cái nằm ngang trước các ngón;
  - **B**: bàn tay mở, các ngón khép;
  - **E**: nắm tay, ngón cái thu vào.
- Vì model cũ học “nắm tay ngón cái chìa = E”, nó dự đoán **E** cho khẩu hình
  **A** của người dùng. Model không hỏng; nhãn huấn luyện mới là vấn đề.

## 2. Bằng chứng

Ảnh gốc lấy từ zip Roboflow (CC BY 4.0), thư mục `train/`:

| Lớp | Số ảnh xem | Khẩu hình thấy được |
|---|---:|---|
| `A` (`id 0`) | 4/4 | bàn tay mở, ngón duỗi |
| `B` (`id 1`) | 4/4 | bàn tay mở, ngón duỗi (gần giống A) |
| `E` (`id 5`) | 4/4 | nắm tay, ngón cái chìa lên |

Tỉ lệ khoảng cách đầu ngón / khớp bàn tay, tính trên
`data/derived/dataset_vi/keypoint.csv` (số càng nhỏ càng nắm chặt):

| Nguồn | ngón cái | trỏ | giữa | áp út | út |
|---|---:|---:|---:|---:|---:|
| public `A` (id 0) | 3.57 | 1.56 | 1.07 | 0.96 | 1.31 |
| public `E` (id 5) | 2.40 | 1.41 | 1.40 | 1.37 | 1.33 |
| **dữ liệu tự thu `a`** | **4.13** | **0.82** | **0.77** | **0.75** | **0.79** |

Dữ liệu tự thu là **nắm tay chặt, ngón cái chìa lên**. Model cũ dự đoán
`e` cho 233/243 mẫu này (xem lại bằng `tools/` hoặc script chẩn đoán). Sau khi
fine-tune với chính 243 mẫu đó, model mới dự đoán `a` cho **239/243** mẫu.

## 3. Vì sao trước đó “train lại” vẫn không được

Ba nguyên nhân tách biệt:

1. **Model chữ không được cập nhật.** File
   `model/keypoint_classifier_vi/keypoint_classifier.tflite` có thời điểm
   17:48, còn dữ liệu tự thu có session `20261210_202736` (20:27). Chạy
   `point_history_classification.ipynb` chỉ huấn luyện model **chuyển động 4
   lớp**, không đụng tới model chữ 25 lớp.
2. **Dữ liệu tự thu chưa được đưa vào train.** 243 dòng đã được chuyển về
   `data/raw/own/ban/20261210_202736/keypoint.csv` (chỉ lớp `a`), không nằm
   trong `data/derived/dataset_vi/keypoint.csv` (vẫn 2.370 dòng cũ).
3. **Fine-tune cũ chặn dữ liệu 1 lớp.** Hàm chia train/val/test yêu cầu tối
   thiểu 2 lớp nên lần chạy trước dừng với lỗi `Need at least 2 classes to
   train`. Công cụ đã được sửa để chấp nhận dữ liệu cá nhân 1 lớp/1 session
   (có cảnh báo điểm test là lạc quan).

## 4. Cách khắc phục

### Cấp tốc (đã chạy được với dữ liệu hiện có)

```powershell
python tools/finetune_keypoint_classifier.py ^
  --model-dir model/keypoint_classifier_vi ^
  --personal "data/raw/own/ban/*/keypoint.csv" ^
  --output-dir model/keypoint_classifier_vi_personal ^
  --epochs 60 --public-weight 0.25

python app.py --model-dir model/keypoint_classifier_vi_personal ^
  --debug-top3 --smooth-window 9
```

Kết quả trên chính 243 khung đã thu: **239/243 → a** (trước fine-tune:
233/243 → e). Các lớp công khai khác vẫn giữ gần như cũ (ví dụ `E` 155/160,
`B` 113/117, `Đ` 94/96). Điểm test cá nhân 0.98 là **lạc quan** vì chỉ có một
session; cần quay thêm session khác để đánh giá thật.

### Bền vững

1. Thu thêm **A và E** (và B, S, các chữ yếu `đ, h, i, m, r, x`) bằng
   `tools/collect_guided.py`, mỗi lớp ít nhất 2–3 session, đổi khoảng cách,
   góc tay và ánh sáng.
2. Với E, làm đúng khẩu hình VSL: **nắm tay, ngón cái thu vào**, khác với A.
3. Fine-tune với dữ liệu cá nhân. Nếu vẫn muốn dùng nhãn công khai, có thể lọc
   hoặc đổi nhãn các lớp đã biết là sai:

   ```powershell
   # bỏ hẳn A và E công khai
   python tools/finetune_keypoint_classifier.py ... ^
     --exclude-public-classes "a,e"

   # hoặc đổi nhãn: ảnh bàn tay mở (0) -> b, nắm tay ngón cái chìa (5) -> a
   python tools/finetune_keypoint_classifier.py ... ^
     --public-class-map "0=b,5=a"
   ```

   `--public-class-map` chỉ là biện pháp tạm; phải kiểm tra lại toàn bộ 23 lớp
   trước khi dùng cho sản phẩm.
4. Không dùng con số 94% của bộ công khai như độ chính xác thật: bộ này chỉ có
   một người ký, nhãn chưa được xác minh, và test chia theo session của cùng
   người.

## 5. Việc cần làm tiếp

- [ ] Thu E đúng khẩu hình VSL (ngón cái thu) và ít nhất 2 session.
- [ ] Thu thêm B, S và các chữ đang yếu.
- [ ] Kiểm tra trực tiếp bằng `--debug-top3` trên webcam.
- [ ] Audit toàn bộ 23 lớp công khai nếu vẫn muốn dùng làm dữ liệu nền.
