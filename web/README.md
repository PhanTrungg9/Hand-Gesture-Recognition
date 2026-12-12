# VSL Studio web

React + TypeScript + Tailwind CSS frontend for the 25-class Vietnamese sign
language model. Yêu cầu Node.js `^20.19.0` hoặc `>=22.12.0`.

## Chạy backend

Từ thư mục gốc của project:

```bat
.venv313\Scripts\python.exe -m pip install -r requirements-server.txt
server.bat
```

API chạy tại `http://localhost:8000`. Kiểm tra nhanh:

```text
http://localhost:8000/api/health
```

## Chạy frontend

```bat
cd web
npm install
npm run dev
```

Mở `http://localhost:5173`.

Nếu backend chạy ở địa chỉ khác, tạo `web/.env.local`:

```text
VITE_API_URL=http://192.168.1.10:8000
```

Hoặc đổi trực tiếp địa chỉ API trong màn hình **Cài đặt** của web app.

## Dùng trên điện thoại

- Điện thoại và máy tính phải cùng Wi-Fi.
- Chạy backend với host `0.0.0.0` (mặc định của `server.bat`).
- Mở web bằng IP LAN của máy tính, ví dụ `http://192.168.1.10:5173`.
- Camera trình duyệt yêu cầu `localhost` hoặc HTTPS. Với IP LAN, dùng Chrome
  trên Android hoặc cấu hình HTTPS nếu trình duyệt chặn camera.

## Cấu trúc

```text
src/
  components/     giao diện camera, kết quả, bảng chữ, cài đặt
  hooks/          vòng lặp camera + gọi API + làm mượt kết quả
  lib/            API client, hằng số, helper
  types.ts        kiểu dữ liệu API
```

Mỗi frame JPEG được gửi tới `POST /api/recognize`. Backend trả landmark chuẩn
hoá, handedness và top 5 dự đoán; frontend vẽ overlay, làm mượt bằng majority
vote và ghép ký hiệu thành câu.

## Kiểm tra

```bat
npm run lint
npm run build
```

Bảng ký hiệu cho phép bấm vào từng ô để xem mẫu bàn tay. Ảnh tham khảo nằm
trong `public/samples/`; landmark mẫu nằm trong `src/lib/samples.ts`, được chọn
từ bộ dữ liệu huấn luyện local (`data/keypoint.csv`).
