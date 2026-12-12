# Vietnamese Sign Language Recognition

Nhận diện ngôn ngữ ký hiệu Việt Nam theo thời gian thực bằng webcam, sử dụng
MediaPipe Hand Landmarker và model TensorFlow Lite **25 lớp**. Repo gồm app
desktop (OpenCV) và web app React.

## Tính năng

- Nhận diện 23 chữ cái và 2 ký hiệu dấu thanh: `DẤU MŨ`, `DẤU MÓC`.
- Vẽ landmark 21 điểm, chuẩn hoá theo lòng bàn tay và làm mượt bằng majority
  vote.
- Ghép dấu vào nguyên âm trước đó để tạo câu tiếng Việt.
- Web app: camera trực tiếp, upload ảnh, top-3 dự đoán, transcript, cài đặt
  ngưỡng/cửa sổ/API và modal xem mẫu ký hiệu.
- Backend FastAPI dùng chung pipeline với app desktop.
## Bảng kí tự 
<img width="1351" height="1164" alt="bang_chu_cai_ky_hieu_da_sua (1)" src="https://github.com/user-attachments/assets/f33bebef-feab-4aad-9021-da44fd400e09" />

## 25 lớp của model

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

## Cấu trúc project

| Đường dẫn | Vai trò |
|---|---|
| `app.py` | App desktop: camera, overlay, thu dữ liệu |
| `core/` | Landmark, handedness, label, smoothing dùng chung |
| `model/keypoint_classifier_vi/` | Model VSL đang dùng (TFLite + label + metadata + Keras) |
| `model/classifier.py` | Wrapper LiteRT/TFLite |
| `server.py` | FastAPI bridge cho web app |
| `web/` | React + TypeScript + Tailwind CSS v4 |
| `tools/` | Train, fine-tune, thu dữ liệu, audit dataset |
| `tests/` | Unit test Python |
| `docs/` | Hướng dẫn train và bản đồ project |

`data/keypoint.csv` là dữ liệu huấn luyện local, **không track**. File
`model/hand_landmarker/hand_landmarker.task` được tự động tải khi chạy lần đầu
và cũng **không track**.

## Yêu cầu

- Python 3.13 (các file `.bat` dùng `.venv313`).
- Node.js `^20.19.0` hoặc `>=22.12.0` cho web app.
- Webcam.
- Windows để chạy các file `.bat`; trên hệ điều hành khác có thể chạy lệnh
  Python/Node tương ứng.

## Chạy app desktop

```bat
run.bat
```

Lần đầu chạy, script sẽ tạo virtual environment và cài `requirements.txt`.
Một số tuỳ chọn hữu ích:

```bat
run.bat --debug-top3 --smooth-window 9
run.bat --log-hand right
```

Thu dữ liệu và train lại model:

```bat
collect.bat
train.bat
```

Xem chi tiết quy trình train tại [`docs/TRAINING.md`](docs/TRAINING.md).

## Chạy web app

### 1. Backend

Từ thư mục gốc:

```bat
.venv313\Scripts\python.exe -m pip install -r requirements-server.txt
server.bat
```

API chạy tại `http://localhost:8000`:

- `GET /api/health`
- `POST /api/recognize` — body là JPEG raw, `Content-Type: image/jpeg`
- Swagger UI: `http://localhost:8000/docs`

### 2. Frontend

```bat
cd web
npm install
npm run dev
```

Mở `http://localhost:5173`.

Nếu backend chạy ở máy khác, tạo `web/.env.local`:

```text
VITE_API_URL=http://192.168.1.10:8000
```

Hoặc đổi địa chỉ API trực tiếp trong màn hình **Cài đặt** của web app. Xem thêm
[`web/README.md`](web/README.md).

> Camera trình duyệt chỉ hoạt động trên `localhost` hoặc HTTPS. Khi mở bằng IP
> LAN trên điện thoại, cần dùng HTTPS hoặc cấu hình trình duyệt phù hợp.

## Model hiện tại

- 25 lớp, feature dimension `42`.
- Preprocess version `2`, `scale_mode=palm`, `aspect_mode=square`.
- Test accuracy: **94.9%**.
- Metadata đầy đủ: `model/keypoint_classifier_vi/metadata.json`.

## Kiểm tra

```bat
.venv313\Scripts\python.exe -m unittest discover -s tests -v
```

```bat
cd web
npm run lint
npm run build
```

## Tài liệu

- [`docs/PROJECT_LAYOUT.md`](docs/PROJECT_LAYOUT.md) — file nào làm gì.
- [`docs/TRAINING.md`](docs/TRAINING.md) — thu dữ liệu, train và fine-tune.
- [`web/README.md`](web/README.md) — chạy frontend/backend và dùng trên điện thoại.

## Giấy phép

Mã nguồn theo giấy phép Apache 2.0, xem [`LICENSE`](LICENSE).
