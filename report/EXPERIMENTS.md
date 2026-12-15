# 3. THIẾT KẾ THỰC NGHIỆM & KẾT QUẢ HUẤN LUYỆN

Tài liệu này ghi nhận môi trường thực nghiệm, cấu trúc dữ liệu, cấu hình huấn luyện và kết quả thực đo của hai mô hình **`SimpleCNN`** và **`ResNet-18 Improved`** theo đúng hệ thống **7 file kết quả chuẩn hóa** dưới `results/metrics/`.

> **Trạng thái kết quả thực nghiệm:** Toàn bộ checkpoint và kết quả cũ đã được xóa để chuẩn bị huấn luyện lại trên phiên bản mã nguồn đã tinh giản (chỉ giữ 5 kỹ thuật cải tiến chính và xuất đúng 7 file chuẩn hóa). Theo nguyên tắc **không tự tạo số liệu giả lập**, các bảng định lượng bên dưới đang ở trạng thái **chờ cập nhật sau khi chạy lại `03_cnn.ipynb` và `04_resnet.ipynb`**.

---

## 3.1. Môi trường thực nghiệm

- **Hệ điều hành:** Windows (PowerShell).
- **Thư viện chính:** PyTorch, Torchvision, NumPy, OpenCV, Pillow, scikit-learn.
- **Thiết bị tính toán:** Tự động chọn CUDA GPU (RTX 2050 4GB VRAM, tự bật AMP FP16 và `pin_memory=True`) hoặc CPU fallback (`src/config.py:get_device`).
- **Tính tái lập:** Cố định `seed = 42` cho `random`, `numpy`, `torch`, `torch.cuda` (`cudnn.deterministic = True`, `cudnn.benchmark = False`).

---

## 3.2. Dataset và phân chia dữ liệu (`70 / 15 / 15`)

- **Nguồn dữ liệu:** PlantVillage (15 lớp bệnh & lá khỏe của 3 loài cây: Ớt chuông, Khoai tây, Cà chua).
- **Làm sạch (`src/split_dataset.py`):** Quét `20.638` ảnh gốc, loại `0` ảnh hỏng (`PIL verify`), loại `14` ảnh trùng mã MD5 → **`20.624` ảnh sạch**.
- **Phân chia Stratified (`random_state=42`):**
  - **Train (70%):** `14.436` ảnh.
  - **Validation (15%):** `3.094` ảnh.
  - **Test (15%):** `3.094` ảnh (độc lập hoàn toàn, không dùng khi huấn luyện hay chọn siêu tham số).
- **Lý do tỷ lệ `70 / 15 / 15` hợp lý:** Tập Train `14.436` ảnh đủ lớn cho cả CNN nhẹ và ResNet-18 fine-tuning; đồng thời tỷ lệ `15%` giữ được ít nhất `23` ảnh/tập cho lớp hiếm nhất (`Potato___healthy`: tổng `152` ảnh) và `56` ảnh/tập cho lớp hiếm thứ hai (`Tomato__Tomato_mosaic_virus`: tổng `373` ảnh), tránh nhiễu `Macro-F1` như khi chia `80/10/10`.
- **Chống Data Leakage:** Giao mã MD5 giữa `train ∩ val`, `train ∩ test`, `val ∩ test` đều bằng `0`; `mean/std` và `TrainAugmenter` chỉ dùng trên tập Train.

---

## 3.3. Cấu hình huấn luyện hai mô hình

- **`SimpleCNN` (`best_simple_cnn_cw0_seed42.pth`):** `batch_size=32`, `max_epochs=50`, `early_stopping_patience=7`, `norm_mode="train"`, `Adam(lr=1e-3, weight_decay=1e-4)`, `CrossEntropyLoss()`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)`, `Dropout(0.4)`.
- **`ResNet-18 Improved` (`best_resnet18_improved_cw1_seed42.pth`):** `batch_size=32`, `max_epochs=15`, `early_stopping_patience=5`, `norm_mode="imagenet"`, `AdamW(backbone=1e-4, head=1e-3, weight_decay=1e-4)`, `CrossEntropyLoss(label_smoothing=0.05)`, `CosineAnnealingLR(T_max=15, eta_min=1e-6)`, `Dropout(0.25)`.

---

## 3.4. Danh sách kịch bản thực nghiệm & tinh chỉnh Hyperparameters (`EXP-01` → `EXP-05`)

Để kiểm chứng ảnh hưởng của **Dropout** và **Learning Rate** trên cả hai mô hình (giữ cố định cùng tập dữ liệu `70/15/15`, `batch_size = 32`, `seed = 42` và cùng tiêu chí chọn cấu hình tốt nhất theo **`Validation Macro-F1`**, tuyệt đối không dùng tập Test để chọn siêu tham số):

| Experiment | Model | Dropout | Learning Rate | Mục đích | Best Epoch | Best Val Acc | Best Val Macro-F1 | Trạng thái |
|---|---|---:|---|---|---:|---:|---:|---|
| **EXP-01** | `SimpleCNN` | `0.4` | `0.001` | Baseline hiện tại | *Chờ chạy* | *Chờ chạy* | *Chờ chạy* | Cấu hình mặc định |
| **EXP-02** | `SimpleCNN` | `0.3` | `0.001` | Kiểm tra ảnh hưởng của Dropout | *Chờ chạy* | *Chờ chạy* | *Chờ chạy* | Thực nghiệm tuning |
| **EXP-03** | `SimpleCNN` | `0.4` | `0.0005` | Kiểm tra ảnh hưởng của Learning Rate | *Chờ chạy* | *Chờ chạy* | *Chờ chạy* | Thực nghiệm tuning |
| **EXP-04** | `ResNet-18` | `0.25` | `0.001` FC (`0.0001` backbone) | Mô hình chính hiện tại | *Chờ chạy* | *Chờ chạy* | *Chờ chạy* | Cấu hình mặc định |
| **EXP-05** | `ResNet-18` | `0.25` | `0.0005` FC (`0.0001` backbone) | Kiểm tra ảnh hưởng của Learning Rate | *Chờ chạy* | *Chờ chạy* | *Chờ chạy* | Thực nghiệm tuning |

> **Nguyên tắc thực nghiệm:** Mỗi thí nghiệm chỉ thay đổi **1 siêu tham số duy nhất** so với cấu hình gốc (`EXP-01` cho `SimpleCNN`, `EXP-04` cho `ResNet-18`) để đánh giá tác động độc lập. Sau khi chọn cấu hình tối ưu trên tập Validation, mới dùng Best Checkpoint tương ứng đánh giá 1 lần trên tập Test.

---

## 3.5. Hệ thống 7 file kết quả đầu ra chuẩn hóa (`results/metrics/`)

```text
results/metrics/
├── checkpoints/
│   ├── best_simple_cnn_cw0_seed42.pth
│   └── best_resnet18_improved_cw1_seed42.pth
├── training/
│   ├── training_history.csv          # model_name, epoch, train_loss, val_loss, train_accuracy, val_accuracy
│   └── training_summary.json         # best_epoch, best_validation_loss/accuracy/macro_f1, training_time_seconds
├── evaluation/
│   ├── evaluation_metrics.json       # accuracy, macro_precision, macro_recall, macro_f1, weighted_f1
│   └── classification_report.txt     # Precision, Recall, F1-score, Support theo 15 lớp + Macro/Weighted Avg
└── performance/
    └── performance_metrics.json      # training_time_seconds, inference_time_ms_per_image, fps, model_size_mb, number_of_parameters
```

---

## 3.6. Kết quả huấn luyện & đánh giá SimpleCNN

**Lệnh chạy:** Chạy toàn bộ `notebooks/03_cnn.ipynb` hoặc `python -m src.pipeline --model simple_cnn`.

| Hạng mục | Giá trị (Chờ chạy lại) | File nguồn |
|---|---|---|
| Best Epoch (theo `val_macro_f1`) | *Chờ chạy lại* | `results/metrics/training/training_summary.json` |
| Best Validation Loss / Accuracy / Macro-F1 | *Chờ chạy lại* | `results/metrics/training/training_summary.json` |
| Training Time (seconds) | *Chờ chạy lại* | `results/metrics/training/training_summary.json` |
| Test Accuracy / Macro-P / Macro-R / Macro-F1 / Weighted-F1 | *Chờ chạy lại* | `results/metrics/evaluation/evaluation_metrics.json` |
| Best Checkpoint | *Chờ chạy lại* | `results/metrics/checkpoints/best_simple_cnn_cw0_seed42.pth` |

---

## 3.7. Kết quả huấn luyện & đánh giá ResNet-18 Improved

**Lệnh chạy:** Chạy toàn bộ `notebooks/04_resnet.ipynb` hoặc `python -m src.pipeline --model resnet18_improved`.

| Hạng mục | Giá trị (Chờ chạy lại) | File nguồn |
|---|---|---|
| Best Epoch (theo `val_macro_f1`) | *Chờ chạy lại* | `results/metrics/training/training_summary.json` |
| Best Validation Loss / Accuracy / Macro-F1 | *Chờ chạy lại* | `results/metrics/training/training_summary.json` |
| Training Time (seconds) | *Chờ chạy lại* | `results/metrics/training/training_summary.json` |
| Test Accuracy / Macro-P / Macro-R / Macro-F1 / Weighted-F1 | *Chờ chạy lại* | `results/metrics/evaluation/evaluation_metrics.json` |
| Best Checkpoint | *Chờ chạy lại* | `results/metrics/checkpoints/best_resnet18_improved_cw1_seed42.pth` |

---

## 3.8. Bảng tổng hợp hiệu năng tính toán & tài nguyên (`performance_metrics.json`)

*Điều kiện benchmark đồng nhất cho cả 2 mô hình: `batch_size = 1`, `input_size = [3, 224, 224]`, `warmup_runs = 20`, `benchmark_runs = 100`, đo trên cùng thiết bị (ghi tự động trong `benchmark_conditions`).*

| Tiêu chí | `SimpleCNN` | `ResNet-18 Improved` |
|---|---:|---:|
| Number of Parameters | **392.751** | **11.184.207** |
| Model Size (MB, từ file `.pth` thật) | *Chờ chạy lại* | *Chờ chạy lại* |
| Training Time (seconds) | *Chờ chạy lại* | *Chờ chạy lại* |
| Inference Time (`ms/image`) | *Chờ chạy lại* | *Chờ chạy lại* |
| Throughput (`FPS`) | *Chờ chạy lại* | *Chờ chạy lại* |
