# Lịch sử dọn dẹp

## 2026-12-10

Mốc an toàn trước khi dọn: commit `3281e28`
(`feat: add Vietnamese keypoint pipeline and personalization tools`).

### Đã xóa

| Thứ bị xóa | Lý do | Khôi phục |
|---|---|---|
| `.venv/` | Venv hỏng, chỉ còn `Scripts/python.exe`; `run.bat` dùng `.venv313` | Tạo lại venv nếu cần |
| `.ipynb_checkpoints/` | Bản sao notebook tự sinh | Không cần |
| `__pycache__/` | Bytecode | Tự sinh lại |
| `data/derived/ext_asl_v03/` | Dữ liệu ASL cũ, không dùng cho VSL | Tải lại archive trong `sources.json` rồi ingest |
| `keypoint_classification_EN.ipynb` | Bản dịch trùng với notebook VI | `git show 3281e28:keypoint_classification_EN.ipynb` |
| 9 dòng thêm trong `model/keypoint_classifier/keypoint.csv` | Sample test lẫn vào legacy, làm bẩn model freeze | Backup tại `C:\Users\Admin\AppData\Local\Temp\legacy_keypoint_extra_rows.csv` |
| `LabelSmoother` trong `core/smoothing.py` | Dead code; đã gộp về `smooth_prediction` | Xem lịch sử git |

### Đã di chuyển

| Cũ | Mới |
|---|---|
| `keypoint_classification.ipynb` | `notebooks/legacy/keypoint_classification.ipynb` |
| `point_history_classification.ipynb` | `notebooks/legacy/point_history_classification.ipynb` |

Notebook chỉ để tham khảo; pipeline chính nằm trong `tools/`.

### Đã tách / thêm

- `requirements.txt` chỉ còn runtime.
- `requirements-train.txt` thêm TensorFlow, sklearn, pandas, notebook.
- Track `run.bat`, `run_notebook.bat`.
- Track `model/keypoint_classifier_vi/keypoint_classifier.keras` để fine-tune
  được sau khi clone.
- Thêm `docs/PROJECT_LAYOUT.md`, `docs/CLEANUP_LOG.md`, `tools/README.md`,
  `notebooks/README.md`.

### Git

Các thay đổi nằm trên `main` ở local, chưa push. Kiểm tra:

```bash
git log --oneline -3
git status
```

Push khi đã hài lòng:

```bash
git push origin main
```

Nếu muốn bỏ toàn bộ commit dọn dẹp và quay lại mốc:

```bash
git reset --hard 3281e28
```

Lưu ý: `git reset --hard` xóa thay đổi chưa commit; chỉ dùng khi chắc chắn.
