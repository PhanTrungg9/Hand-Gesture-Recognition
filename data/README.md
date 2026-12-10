# data/ — kho dữ liệu thô

Thư mục này tách **dữ liệu** khỏi **code**. Chỉ `manifests/` được đưa vào git;
`raw/` và `derived/` nằm ngoài git vì dung lượng lớn.

```
data/
├─ raw/                       # BẤT BIẾN
│  └─ own/<person>/<session>/keypoint.csv
├─ derived/                   # sinh ra từ raw, có thể xoá và tạo lại
│  └─ <source_id>/
│     ├─ keypoint.csv
│     └─ source.json          # thống kê + sha256 của lần ingest
└─ manifests/
   ├─ sources.json            # nguồn gốc + license + trạng thái duyệt
   └─ labels/label_map.<source_id>.csv
```

## Định dạng raw (45 cột)

```
class_id, x0,y0, ..., x20,y20, handedness, session_id
```

* `class_id` — chỉ số dòng trong `model/keypoint_classifier_vi/keypoint_classifier_label.csv`
* `x,y` — toạ độ MediaPipe, **không** chuẩn hoá wrist/palm; bước đó do
  `core.pre_process_landmark` làm lúc train. Quy ước trục x do `aspect_mode`
  trong `metadata.json` quyết định: `square` = giữ nguyên x chuẩn hoá (dùng cho
  ảnh nguồn vuông như bộ VSL Roboflow); `auto` = nhân x với `width / height`
  (hình học thật, dùng cho model 6 class cũ)
* `handedness` — `0 = Left`, `1 = Right`
* `session_id` — nhóm để chia train/val/test (người, buổi, hoặc ảnh gốc)

## Các thư mục hiện tại

- `ext_vsl_rf/`: dữ liệu VSL đã ingest từ nguồn Roboflow (23 chữ).
- `dataset_vi/`: bản gộp dùng để train model 25 lớp.
- `ext_asl_v03/`: đã xóa phần derived vì không dùng cho VSL; chỉ còn manifest
  và label map để tham chiếu. Tải lại archive nếu cần.

## Quy tắc

1. Không sửa file trong `raw/`. Mọi biến đổi ghi ra `derived/`.
2. Không tự động map nhãn. `label_map.*.csv` do người điền, chỉ dòng
   `status=approved` mới được dùng.
3. Mỗi nguồn công khai phải có một mục trong `manifests/sources.json` ghi rõ
   nguồn, license, ngày lấy và đã xác minh nhãn hay chưa.
4. Dữ liệu công khai chỉ nên là **bootstrap**; dữ liệu tự thu là nguồn chính.
