# Tự train model

Project chỉ dùng **một model VSL 25 class**:

```text
model/keypoint_classifier_vi/
```

và **một file dữ liệu duy nhất**:

```text
data/keypoint.csv
```

File này đã chứa dữ liệu public đã lọc + toàn bộ mẫu bạn tự thu.

## 1. Label

```text
a b c d đ e g h i k l m n o p q r s t u v x y
DẤU MŨ
DẤU MÓC
```

Quy ước ghép dấu:

```text
a + DẤU MŨ  = â
e + DẤU MŨ  = ê
o + DẤU MŨ  = ô
a + DẤU MÓC = ă
o + DẤU MÓC = ơ
u + DẤU MÓC = ư
```

Public `a/e` đã bị loại khỏi file train vì nhãn không đáng tin. `a` dùng mẫu tự
thu; `e` và 2 dấu cũng nằm trong file nếu bạn đã thu.

## 2. Quy trình ngắn nhất

```bat
collect.bat
train.bat
run.bat --debug-top3 --smooth-window 9
```

- `collect.bat`: thu 25 class, 2 lượt, 30 mẫu/class.
- `train.bat`: cập nhật model duy nhất.
- `run.bat`: chạy app.

### Thu tay bằng app

```bat
run.bat --log-hand right
```

Trong app:

- `k`: bật chế độ ghi
- `[` / `]`: chọn label
- `r`: bật/tắt auto-record
- `Space`: chụp một mẫu

Mọi mẫu ghi vào:

```text
data/keypoint.csv
```

Mỗi lần mở app tạo một `session_id` mới trong file. Nên thu 2–3 session/class.

## 3. Train model duy nhất

### Cách 1: một lệnh

```bat
train.bat
```

### Cách 2: Jupyter notebook

```text
notebooks/train_vsl_25class.ipynb
```

```bat
.venv313\Scripts\jupyter-lab.exe notebooks\train_vsl_25class.ipynb
```

Notebook có `MODE = "finetune"` để cập nhật model đang dùng, hoặc
`MODE = "scratch"` để train mới ra `model/keypoint_classifier_vi_notebook/`.

Hoặc:

```bash
python tools/train_add.py --epochs 100
```

Cơ chế:

- Bắt đầu từ model đang dùng `model/keypoint_classifier_vi/`.
- Đọc duy nhất `data/keypoint.csv`.
- Train ra `model/keypoint_classifier_vi_next/`.
- Chỉ thay model khi train thành công; lỗi thì model cũ vẫn nguyên.
- Không tạo backup rác.

## 4. Thu riêng 2 dấu

```bat
collect.bat --classes "dau mu,dau moc" --passes 3 --samples-per-class 30
train.bat
```

- `dau mu` = `DẤU MŨ`
- `dau moc` = `DẤU MÓC`

## 5. Sửa chữ khó

Với `đ, b, h, q, t, u, v`, thu thêm cả cặp dễ nhầm:

```bat
collect.bat --classes dd,d,b,m,h,i,q,p,t,r,u,v --passes 2 --samples-per-class 30
train.bat --epochs 100
```

`dd` là alias của `đ`. Nếu `--debug-top3` cho thấy nhầm sang chữ khác, thêm chữ
đó vào danh sách.

## 6. Kiểm tra

```bash
python tools/audit_dataset.py ^
  --dataset data/keypoint.csv ^
  --labels model/keypoint_classifier_vi/keypoint_classifier_label.csv

python -m unittest discover -s tests -v
```

Dùng `--debug-top3` để xem 3 dự đoán cao nhất. Test bằng session mới, không dùng
session đã train.
