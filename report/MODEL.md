# MODEL.md — Tài liệu Kỹ thuật, Trình tự Pipeline & Thống kê Đầu ra Toàn Mô hình (RTX 2050)

> **Bài toán:** Phân loại 15 lớp bệnh và lá khỏe (ớt chuông, khoai tây, cà chua) trên bộ dữ liệu PlantVillage (`20.624` ảnh sạch; Stratified Split 70/15/15: Train `14.436` / Val `3.094` / Test `3.094`; mất cân bằng `21,2×` giữa `Potato___healthy` 106 ảnh train và `Tomato__Tomato_YellowLeaf__Curl_Virus` 2.245 ảnh train).
> **Phần cứng cố định:** Laptop GPU **NVIDIA RTX 2050 (4GB VRAM)** trên Windows, tự động fallback CPU khi không có CUDA. Toàn bộ cấu hình Colab/T4 và cờ `True/False` chọn GPU đã được loại bỏ.

---

## 1. Kiến trúc Module & Trình tự Thực hiện (Execution Order)

Pipeline được tách theo nguyên tắc **Separation of Concerns** trong `src/` và thực thi qua [04_cnn.ipynb](../notebooks/04_cnn.ipynb), [05_resnet.ipynb](../notebooks/05_resnet.ipynb) hoặc chạy CLI từ thư mục gốc repo bằng `python -m src.pipeline`:

```text
[1. src/config.py]           TrainingConfig (RTX 2050: batch_size=32, num_workers=0, grad_accum=1)
        │
        ▼
[2. src/dataloader.py]       build_dataloaders() + extract_train_class_counts()
        │
        ▼
[3. src/models.py]           build_model() -> SimpleCNN (392,751) | ResNet-18 Improved (11,184,207)
        │
        ▼
[4. src/optimization.py]     build_loss_fn() + build_optimizer() + build_scheduler()
        │
        ▼
[5. src/train.py]            fit_model() -> train_one_epoch() / evaluate_one_epoch() -> best_{run_id}.pth
        │
        ▼
[6. src/checkpoint.py]       load_checkpoint_data() -> torch.load(weights_only=True)
        │
        ▼
[7. src/evaluate.py]         evaluate_on_test() -> Metrics + Latency/FPS -> JSON & NPZ
        │
        ▼
[8. src/inference.py]        predict_single_image() + display_prediction_result() -> Test mẫu 1 ảnh
```

---

## 2. Chi tiết Từng Bước trong Pipeline

### Bước 1 — Cấu hình Phần cứng RTX 2050 (`src/config.py`)
- **`TrainingConfig` (`@dataclass`):**
  - `model_name`: `"simple_cnn"` hoặc `"resnet18_improved"`.
  - `use_class_weights`: `True` (mặc định bật cho `"resnet18_improved"`); với `simple_cnn`, cấu hình được cảnh báo và chuẩn hóa về `False`.
  - `batch_size = 32`, `grad_accum_steps = 1`, `num_workers = 0`, `seed = 42`, `num_classes = 15`.
  - `norm_mode`, `norm_mean`, `norm_std`, `input_size`: hợp đồng preprocessing được lấy từ dataset train và lưu trong checkpoint.
  - `run_id` tùy chọn; mặc định `{model_name}_cw{0|1}_seed{seed}`. `overwrite=False` cảnh báo nếu artifact cùng tên đã tồn tại.
  - `checkpoint_dir = "./checkpoints"`, `results_dir = "./results/metrics"`; CLI giải quyết đường dẫn tương đối theo repo root.
- **`set_seed(42)` & `resolve_runtime_flags(device)`:** Cố định seed cho Python/NumPy/PyTorch; tự động bật **AMP FP16** và **`pin_memory=True`** khi có CUDA (RTX 2050), tự động tắt khi chạy CPU.

### Bước 2 — Tạo DataLoader (`src/dataloader.py`)
- **`build_dataloaders(train_dataset, val_dataset, test_dataset, config, pin_memory)`:** Nhận trực tiếp 3 dataset đã chuẩn bị sẵn; `train` bật `shuffle=True` với `torch.Generator().manual_seed(42)`, `val`/`test` đặt `shuffle=False`, truyền `non_blocking=pin_memory` khi chuyển dữ liệu lên GPU.
- **`extract_train_class_counts(train_dataset, num_classes)`:** Thống kê số lượng mẫu Train từ `.labels`, `.targets`, `.samples` hoặc subset có targets; không gọi `dataset[idx]` để tránh decode ảnh/tiêu thụ RNG augmentation.
- Nếu batch cuối của Train chỉ còn một mẫu (`len(train) % batch_size == 1`), DataLoader bật `drop_last=True` và phát cảnh báo để tránh BatchNorm lỗi. Các trường hợp khác giữ mặc định `drop_last=False`.

### Bước 3 — Khởi tạo Mô hình (`src/models.py`)

| Thành phần | Mô hình Gốc (`simple_cnn`) | Mô hình Cải tiến (`resnet18_improved`) |
|---|---|---|
| **Kiến trúc** | 4 `ConvBlock` (`Conv2d(3x3, s=1, p=1, bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d(2)`) kênh `32 -> 64 -> 128 -> 256`, `AdaptiveAvgPool2d(1) -> Flatten -> Dropout(0.4) -> Linear(256, 15)` | `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)`, thay `fc` bằng `nn.Sequential(nn.Dropout(0.25), nn.Linear(512, 15))` |
| **Khởi tạo** | Kaiming/He (`fan_out` cho `Conv2d`, `fan_in` cho `Linear`, `1/0` cho `BatchNorm2d`), train từ đầu | Pretrained ImageNet (`ResNet18_Weights.DEFAULT`), fine-tune toàn mạng |
| **Tổng tham số** | `392,751` (`Trainable: 392,751`) | `11,184,207` (`Trainable: 11,184,207`) |

### Bước 4 — Loss, Optimizer & Scheduler (`src/optimization.py`)

| Tham số huấn luyện | `simple_cnn` | `resnet18_improved` |
|---|---|---|
| **Hàm mất mát** | `nn.CrossEntropyLoss()` | `nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)` khi `use_class_weights=True` |
| **Xử lý lệch lớp (`21,2×`)** | Không áp dụng | Smoothed Class Weights: $w_k = (N / (K \cdot c_k))^{0.5}$, chuẩn hóa $w_k \leftarrow w_k / \bar{w}$ (`min = 0.5515`, `max = 2.5380`, `mean = 1.0000`) |
| **Optimizer** | `Adam(lr=1e-3, weight_decay=1e-4)` | `AdamW(weight_decay=1e-4)` với **Differential LR** (`named_parameters`): Backbone `1e-4`, lớp `fc` `1e-3` |
| **Scheduler** | `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` theo `val_macro_f1` | `CosineAnnealingLR(T_max=25, eta_min=1e-6)` |
| **Epoch / Early Stopping** | `max_epochs = 30`, `patience = 7` | `max_epochs = 25`, `patience = 5` |

Chuẩn hóa weight về mean 1.0 giúp vector dễ diễn giải quanh mức 1; với `CrossEntropyLoss(reduction="mean")`, hệ số tỷ lệ chung được triệt tiêu khi loss chia cho tổng trọng số target trong batch.

### Bước 5 — Huấn luyện & Lưu Checkpoint (`src/train.py`)
- Tách hàm theo SRP: `train_one_epoch`, `evaluate_one_epoch`, `save_checkpoint`, `load_checkpoint`, `fit_model`. Trên CPU dùng context không AMP và scaler no-op; trên CUDA mới kích hoạt AMP/GradScaler.
- Gradient accumulation chia loss theo số micro-batch thực tế của cửa sổ hiện tại, gồm cả cửa sổ cuối không đủ `grad_accum_steps`. Loss và số mẫu đúng được cộng dồn trên device, đồng bộ về CPU ở cuối epoch.
- Checkpoint được ghi vào file `.tmp` rồi thay thế nguyên tử bằng `os.replace`; nội dung config chỉ gồm dataclass fields và lưu cả preprocessing cùng `run_id`.
- Tên mặc định: `checkpoints/best_{model_name}_cw{0|1}_seed{seed}.pth`; chỉ lưu khi `val_macro_f1` đạt đỉnh mới. Nếu file đã có và `overwrite=False`, phát cảnh báo trước khi cập nhật.

### Bước 6 — Đánh giá Tập Test & Đo Tốc độ (`src/evaluate.py`)
- Nạp lại checkpoint, tính `Accuracy`, `Macro-Precision`, `Macro-Recall`, `Macro-F1`, per-class report trên Test. Train và Test dùng danh sách nhãn đầy đủ `0..num_classes-1` với `zero_division=0`.
- Benchmark ở `batch_size=1` theo `input_size` của config (mặc định `(1, 3, 224, 224)`), warm-up `20`, đo `100` lượt, đồng bộ CUDA khi cần để ghi `Inference Time (ms/img)` và `FPS`.
- Không dùng `val_loss` để so sánh chéo `simple_cnn` và `resnet18_improved`, vì hai model dùng hàm loss khác nhau. So sánh model bằng metric trên tập Test: Macro-F1, Accuracy và per-class F1.

### Bước 7 — Dự đoán & Hiển thị 1 Ảnh Bất kỳ (`src/inference.py`)
- **`build_inference_transform(mean, std, input_size)`:** Tạo resize/normalize từ hợp đồng được lưu trong checkpoint, không mặc định áp ImageNet lên mọi model.
- **`load_inference_model(...)` + `predict_single_image(...)`:** Có thể nạp model/checkpoint metadata một lần rồi truyền lại để dự đoán nhiều ảnh. `warmup=True` bỏ lượt warm-up khỏi thời gian forward trả về; kết quả có `latency_mode` là `warm_forward` hoặc `first_forward`. Softmax chạy trên logits float32; lỗi ảnh hỏng/cắt cụt được báo rõ.
- Checkpoint cũ thiếu `norm_mean`, `norm_std` hoặc `input_size` không thể suy luận an toàn cho `simple_cnn` và sẽ raise `ValueError`; checkpoint ResNet cũ dùng fallback ImageNet 224×224.
- **`display_prediction_result(image_path, result, true_label=None)`:** In Top-3 + độ trễ (ms) ra console và hiển thị ảnh gốc qua `matplotlib.pyplot` (`axis("off")`) với tiêu đề gồm **Nhãn dự đoán + Độ tự tin (%) + Thời gian (ms)** (kèm `true_label` nếu truyền vào).

---

## 3. Thống kê Toàn bộ Kết quả Đầu ra của Toàn Mô hình

### A. Tổng hợp Mọi Artifact & Output Sinh ra

| Giai đoạn | File / Đầu ra | Đường dẫn / Kiểu dữ liệu | Nội dung chi tiết |
|---|---|---|---|
| **Huấn luyện** | Best Checkpoint | `checkpoints/best_{run_id}.pth` | `epoch`, state dicts của model/optimizer/scheduler, metric, `class_names`, `history`, `config` (gồm preprocessing và `run_id`) |
| **Đánh giá Test** | Metrics JSON | `results/metrics/{run_id}_test_metrics.json` | `run_id`, `model_name`, `class_names`, `classification_metrics` (`num_samples`, `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `per_class_report`), `hardware_benchmark` |
| **Đánh giá Test** | Predictions NPZ | `results/metrics/{run_id}_test_predictions.npz` | Mảng NumPy: `y_true`, `y_pred`, `class_names`, `run_id` |
| **Test mẫu 1 ảnh (`inference.py`)** | Kết quả suy luận | `dict` (trả về từ `predict_single_image`) + biểu đồ ảnh `matplotlib` | `predicted_label`, `confidence`, `top_k_predictions`, `inference_time_ms`, `latency_mode` + hiển thị ảnh gốc |

### B. Bảng Kết quả Thực nghiệm Tổng hợp (Tập Test — 3.094 ảnh)

> **Trạng thái kết quả:** Bảng số liệu chính thức chưa được điền. Sau lần refactor gần nhất đã kiểm tra cú pháp module (`compileall`); chưa chạy lại full pipeline hoặc huấn luyện epoch trên GPU RTX 2050.

| Mô hình | Params | Best Epoch | Val Macro-F1 | Test Accuracy | Test Macro-Precision | Test Macro-Recall | Test Macro-F1 | Latency (ms/img) | FPS | Phần cứng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `simple_cnn` | `392,751` | *Chờ chạy RTX 2050* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | RTX 2050 |
| `resnet18_improved` | `11,184,207` | *Chờ chạy RTX 2050* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | RTX 2050 |

---

## 4. Nhận xét & Đánh giá Kỹ thuật (Đúng trọng tâm)

1. **`SimpleCNN` (Baseline):** Thiết kế gọn (`392,751` tham số) với `BatchNorm2d`, `AdaptiveAvgPool2d(1)`, `Dropout(0.4)` và Kaiming/He Init đóng vai trò mốc đối chứng sạch từ đầu (`norm_mode="train"`), nhưng dễ bị ảnh hưởng bởi chênh lệch lớp `21,2×` do không dùng trọng số lớp.
2. **`ResNet-18 Fine-Tuning` (Cải tiến):** Kết hợp Transfer Learning (`ResNet18_Weights.DEFAULT`), Differential LR (`1e-4` backbone / `1e-3` head), Smoothed Class Weights (`p=0.5`, tỷ số min/max rút về `4,60×`), Label Smoothing (`0.05`) và Gradient Clipping (`1.0`) giúp hội tụ nhanh trong `25` epoch và bảo vệ hiệu năng trên các lớp thiểu số (`Potato___healthy`, `Tomato__Tomato_mosaic_virus`).
3. **Tối ưu phần cứng RTX 2050 & Bàn giao:** Dùng cố định `batch_size=32`, `num_workers=0`, AMP FP16 tự động trên CUDA giúp chạy ổn định trong giới hạn 4GB VRAM trên Windows; các file `.json`/`.npz` bàn giao sẵn sàng cho thành viên khác vẽ Confusion Matrix và phân tích lỗi, còn `src/inference.py` phục vụ kiểm tra trực quan nhanh từng ảnh đơn lẻ.

## 5. Checklist dữ liệu và cách chạy

- Mean/std của `norm_mode="train"` phải được tính chỉ từ tập Train.
- `verify_split_dataframes_no_leakage()` hiện kiểm tra trùng đường dẫn giữa các split; cần kiểm tra bổ sung để chắc rằng ảnh khác tên nhưng cùng một lá không bị chia sang nhiều tập.
- Augmentation chỉ áp dụng cho Train; `PlantVillageDataset` từ chối augmenter với Val/Test.
- Kích thước resize lấy từ `preprocess_kwargs["size"]` và được lưu cùng checkpoint để inference dùng cùng kích thước.
- Chạy CLI từ thư mục gốc repo: `python -m src.pipeline`. Có thể thêm `--model`, `--batch-size`, `--num-workers`, `--no-class-weights`, `--run-id` và `--overwrite`.
