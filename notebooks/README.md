# Notebooks (legacy)

Các notebook ở đây chỉ để tham khảo cách làm cũ. Nội dung đã được dịch sang
tiếng Việt và tự chuyển về thư mục gốc project khi chạy.

- `legacy/keypoint_classification.ipynb`: train trên CSV đã chuẩn hóa sẵn
  (6 lớp cử chỉ tay cũ).
- `legacy/point_history_classification.ipynb`: model nhận dạng chuyển động tay
  (4 lớp: Stop / Clockwise / Counter Clockwise / Move).

> **Lưu ý:** notebook nằm trong `notebooks/legacy/`, nên nếu dùng đường dẫn
> tương đối `model/...` sẽ bị `FileNotFoundError`. Cell đầu tiên của mỗi
> notebook đã tự `os.chdir()` về thư mục gốc project để sửa lỗi này. Khi mở
> notebook, bấm **Restart Kernel & Run All** để chạy đúng thứ tự.

Pipeline chính hiện tại:

- Train VSL 25 lớp: `tools/train_keypoint_classifier.py`
- Fine-tune: `tools/finetune_keypoint_classifier.py`
- Thu dữ liệu: `tools/collect_guided.py`

Notebook **không** được dùng để tạo model VSL hiện tại. Hướng dẫn train đầy đủ:
`docs/TRAINING.md`.
