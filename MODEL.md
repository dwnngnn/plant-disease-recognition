# MODEL.md — Kế hoạch Pipeline, Quy ước Huấn luyện & Nhật ký Kết quả Mô hình

> **Dự án:** Plant Disease Recognition (PlantVillage — 15 lớp, 20.624 ảnh sạch: Train 14.436 / Val 3.094 / Test 3.094).  
> **Phạm vi phụ trách:** `src/models.py`, `src/train.py`, `src/evaluate.py`, notebooks `04`–`07`, `models/`, `results/`, và `MODEL.md`.  
> **Ranh giới tuyệt đối:** Không chỉnh sửa `data/splits/*`, `src/split_dataset.py`, `src/preprocessing.py`, `src/augmentation.py`, `src/dataset.py`; không can thiệp EDA (`01`, `02`), Classical ML (`03`), Grad-CAM (`08`), Robustness (`09`), hay `app/app.py`.

---

## 1. Thứ tự Pipeline Thực hiện (Execution Order)

Thực hiện tuần tự theo các bước dưới đây để đảm bảo dependency rõ ràng, không rò rỉ tập `test`, và mọi notebook/script dùng chung một chuẩn duy nhất:

| Bước | File / Thành phần | Phụ thuộc đầu vào | Mục tiêu & Đầu ra chính | Trạng thái |
|---:|---|---|---|---|
| **0** | Kiểm tra môi trường & `src/dataset.py` *(chỉ đọc)* | `data/splits/*`, `results/metrics/train_rgb_stats.csv` | Xác nhận `create_dataloaders(..., seed=42)` ra batch `(32, 3, 224, 224) float32`, nhãn `0..14 int64`, và kiểm tra PyTorch + GPU (`cuda`). | Đã kiểm tra môi trường |
| **1** | `src/models.py` | Quy chuẩn 15 lớp (`results/metrics/class_mapping.json`) | Cài đặt PyTorch thuần cho `SimpleCNN`, `build_resnet18`, `SEBlock`, `ImprovedResNet18SE`. | **Đã xong (YC1 & YC2)** |
| **2** | `src/train.py` | `src/dataset.py`, `src/models.py` | Vòng lặp `train_model(...)` lưu best checkpoint theo `val_macro_f1`, xuất CSV (`results/metrics/`) và biểu đồ Loss & Accuracy (`results/figures/`). | **Đã xong** |
| **3** | `src/evaluate.py` | `src/models.py`, `src/dataset.py` | Tính đủ Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1, metric theo lớp (đặc biệt `Potato___healthy`, `Tomato__Tomato_mosaic_virus`), Confusion Matrix 15×15, Params, Latency (ms/ảnh) và FPS (`(1, 3, 224, 224)`, warm-up ~20 lượt, `torch.cuda.synchronize()`). | **Đã xong (YC3)** |
| **4** | `notebooks/04_cnn.ipynb` | `src/models.py`, `src/train.py` | Huấn luyện `SimpleCNN` (`norm_mode="train"`, `Adam(lr=1e-3, weight_decay=1e-4)` + `ReduceLROnPlateau`, 20 epochs, `batch_size=32`), lưu `models/best_cnn.pth` & learning curves. | **Đã viết code (chờ chạy GPU)** |
| **5** | `notebooks/05_resnet.ipynb` | `src/models.py`, `src/train.py` | Huấn luyện `build_resnet18` (`norm_mode="imagenet"`, `AdamW(lr=3e-4, weight_decay=1e-4)` + `CosineAnnealingLR`, 15 epochs), lưu `models/best_resnet.pth` & learning curves. | **Đã viết code (chờ chạy GPU)** |
| **6** | `notebooks/06_improved.ipynb` | `src/models.py`, `src/train.py` | Huấn luyện `ImprovedResNet18SE` (`CLAHE` + `Class Weights` + `SEBlock(512)`), lưu `models/best_improved.pth`, `results/figures/improved_loss_acc.png` & đối chứng `ResNet18` gốc trên `val`. | **Đã viết code (chờ chạy GPU)** |
| **7** | `notebooks/07_danh_gia_confusion_matrix.ipynb` | `models/*` (3 checkpoint đã chốt), `src/evaluate.py` | Chạy đánh giá **duy nhất 1 lần** trên tập `test` cho cả 3 mô hình đã chốt; xuất bảng so sánh tổng hợp, Confusion Matrix 15×15 và Latency/FPS vào `results/`. | **Đã viết code (chờ chạy GPU sau bước 4–6)** |

```text
[Bước 0: Check Batch & GPU]
        │
        ▼
[Bước 1: src/models.py] ──► [Bước 2: src/train.py] ──► [Bước 3: src/evaluate.py]
                                                                │
        ┌───────────────────────────────────────────────────────┤
        ▼                                                       ▼
[Bước 4: 04_cnn.ipynb]                            [Bước 5: 05_resnet.ipynb]
        │                                                       │
        └───────────────────────► [Bước 6: 06_improved.ipynb (Đối chứng trên Val)]
                                                │
                                                ▼  (Chỉ chạy sau khi đã chốt 3 checkpoint trên Val)
                                  [Bước 7: 07_danh_gia_confusion_matrix.ipynb (Test 1 lần)]
```

---

## 2. Quy chuẩn Kỹ thuật Bắt buộc

1. **Dữ liệu & Reproducibility:**
   - Luôn gọi `create_dataloaders(..., seed=42)` từ `src/dataset.py`.
   - `norm_mode="train"` cho `SimpleCNN` (train từ đầu); `norm_mode="imagenet"` cho `ResNet18` và `ImprovedResNet18SE` (pretrained).
   - Không dùng tập `test` để tune tham số hay chọn checkpoint; mọi quyết định chọn mô hình và đối chứng chỉ dựa trên `val` (`val_macro_f1`).
2. **Tham số huấn luyện chuẩn:**
   - `SimpleCNN`: `Adam(lr=1e-3, weight_decay=1e-4)` + `ReduceLROnPlateau`, ~20 epochs, `batch_size=32`.
   - `ResNet18` & `ImprovedResNet18SE` (`freeze_backbone=False`): `AdamW(lr=1e-4, weight_decay=1e-4)` + `CosineAnnealingLR`, ~12–15 epochs, `batch_size=32`.
   - Luôn lưu checkpoint tốt nhất theo **`val_macro_f1`** (không lưu theo `train_acc`).
3. **Đo lường bắt buộc cho từng mô hình:**
   - Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1.
   - F1 (kèm Precision/Recall) riêng của 2 lớp ít mẫu: `Potato___healthy` (106 ảnh train, lệch 21.11×) và `Tomato__Tomato_mosaic_virus` (261 ảnh train).
   - Confusion Matrix 15×15 (đếm số ca nhầm lẫn và cặp nhầm lẫn nổi bật).
   - Số tham số (Params), Latency (ms/ảnh) và FPS (`input_size=(1, 3, 224, 224)`, warm-up ~20 lượt, `torch.cuda.synchronize()` nếu chạy GPU).

---

## 3. Nhật ký Thực hiện & Kết quả theo Từng Bước

### Bước 0 — Kiểm tra Môi trường & DataLoader
- **Kiểm tra DataLoader (`create_dataloaders(root=".", batch_size=32, seed=42)`):**
  - Batch ảnh: shape `(32, 3, 224, 224)`, dtype `float32`.
  - Batch nhãn: shape `(32,)`, dtype `int64`, giá trị trong `[0, 14]`.
  - `get_class_weights()`: `min = 0.4287`, `max = 9.0792` (tỷ lệ lệch ~21.18× khớp với 2.245 / 106).
- **Trạng thái PyTorch & GPU trên máy hiện tại:**
  - `.venv` (`c:\TaiLieu\XLAS\Project\plant-disease-recognition\.venv\Scripts\python.exe`), Python 3.12 và Python 3.13 trên máy hiện **chưa cài đặt `torch` / `torchvision`** (`ModuleNotFoundError: No module named 'torch'`), và `nvidia-smi` không khả dụng trong PATH (theo `report/DATA_PIPELINE_HANDOFF.md`, môi trường Windows cục bộ từng bị Windows Application Control chặn `torch_python.dll` `WinError 4551`).
  - **Yêu cầu trước khi chạy train thật:** cần cài/chạy trên môi trường có PyTorch + GPU CUDA hoạt động (máy GPU cục bộ được cấp quyền hoặc Colab/Kaggle) và xác nhận `torch.cuda.is_available() == True` trước khi huấn luyện.

---

### Bước 1 — `src/models.py`
- **Đã triển khai:** `ConvBlock`, `SimpleCNN(num_classes=15, dropout=0.3)` (`392.751` params), `build_resnet18(num_classes=15, pretrained=True, freeze_backbone=False, dropout=0.3)` (`IMAGENET1K_V1`), `SEBlock(channels=512, reduction=16)`, `ImprovedResNet18SE(num_classes=15, pretrained=True)`, và `count_parameters`.
- Chi tiết nguyên lý & sơ đồ kiến trúc xem tại `report/MODEL.md`.

---

### Bước 2 — `src/train.py`
- **Đã triển khai:** `set_seed`, `get_device`, `train_model(...)` (lưu best checkpoint theo `val_macro_f1` kèm `class_names`/`class_to_idx`/`norm_mode`/`config`), xuất CSV vào `results/metrics/` và vẽ biểu đồ Loss & Accuracy + Val Macro-F1 qua `plot_training_curves(...)` vào `results/figures/`.

---

### Bước 3 — `src/evaluate.py`
- **Đã triển khai:** `evaluate_model(model, test_loader, class_names, device, model_name)` (tính Accuracy, Macro-Precision/Recall/F1, Weighted-F1, `classification_report`, Confusion Matrix 15×15 lưu `results/confusion_matrix/{model_name}_cm.png`, JSON/CSV lưu `results/metrics/`) và `measure_fps(model, input_size=(1, 3, 224, 224), device="cuda", runs=200)` (warm-up 20 lượt + `torch.cuda.synchronize()`).

---

### Bước 4 — `SimpleCNN` (`notebooks/04_cnn.ipynb`)
- **Đã viết code notebook:** dùng `create_dataloaders(root=ROOT, batch_size=32, norm_mode="train", seed=42)`, `Adam(lr=1e-3, weight_decay=1e-4)` + `ReduceLROnPlateau`, 20 epochs → lưu `models/best_cnn.pth`, `results/metrics/cnn_history.csv`, `results/figures/cnn_training_curves.png`.
- **Trạng thái chạy:** Chờ chạy trên môi trường có PyTorch + GPU CUDA.

---

### Bước 5 — `ResNet18` Transfer Learning (`notebooks/05_resnet.ipynb`)
- **Đã viết code notebook:** dùng `create_dataloaders(root=ROOT, batch_size=32, norm_mode="imagenet", seed=42)`, `build_resnet18(..., pretrained=True, freeze_backbone=False)`, `AdamW(lr=3e-4, weight_decay=1e-4)` + `CosineAnnealingLR`, 15 epochs → lưu `models/best_resnet.pth`, `results/metrics/resnet18_history.csv`, `results/figures/resnet18_training_curves.png`.
- **Trạng thái chạy:** Chờ chạy trên môi trường có PyTorch + GPU CUDA.

---

### Bước 6 — `ImprovedResNet18SE` & Đối chứng trên `val` (`notebooks/06_improved.ipynb`)
- **Đã viết code notebook:** kết hợp 3 cải tiến (`enhance="clahe"`, `class_weights = get_class_weights()` cho `CrossEntropyLoss(weight=...)`, và `ImprovedResNet18SE` gắn `SEBlock(512)` sau `layer4`), lưu `models/best_improved.pth`, `results/figures/improved_loss_acc.png`, kèm đối chứng với `ResNet18` gốc trên `val` (`results/metrics/val_baseline_vs_improved.csv`). Chi tiết nguyên lý & bảng đối chứng xem tại `report/MODEL.md`.
- **Trạng thái chạy:** Chờ chạy trên môi trường có PyTorch + GPU CUDA.

---

### Bước 7 — Đánh giá Chính thức trên `test` (1 lần duy nhất — `notebooks/07_danh_gia_confusion_matrix.ipynb`)
- **Đã viết code notebook:** nạp `models/best_cnn.pth` (`norm_mode="train"`), `models/best_resnet.pth` (`norm_mode="imagenet"`), và `models/best_improved.pth` (`norm_mode="imagenet"` + `enhance="clahe"`), chạy `evaluate_model` + `measure_fps` trên `test` (`3.094` ảnh), xuất `results/figures/model_comparison.png`, `results/metrics/test_model_comparison.csv`, `results/metrics/test_minority_classes_f1.csv`, `results/metrics/test_top_confusions.csv`.
- **Bảng tổng hợp trên tập Test (`Model | Params | Test Accuracy | Precision | Recall | Macro-F1 | Weighted-F1 | Latency (ms) | FPS`) & nhận xét Confusion Matrix:** Xem chi tiết mục 4 trong `report/MODEL.md` (chờ chạy trên môi trường PyTorch + GPU CUDA).
