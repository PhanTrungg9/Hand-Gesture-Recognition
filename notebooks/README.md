# Notebooks (legacy)

Các notebook ở đây chỉ để tham khảo cách làm cũ.

- `legacy/keypoint_classification.ipynb`: train trên CSV đã chuẩn hóa sẵn.
- `legacy/point_history_classification.ipynb`: model finger-gesture cũ.

Pipeline chính hiện tại:

- Train: `tools/train_keypoint_classifier.py`
- Fine-tune: `tools/finetune_keypoint_classifier.py`
- Thu dữ liệu: `tools/collect_guided.py`

Notebook **không** được dùng để tạo model VSL hiện tại.
