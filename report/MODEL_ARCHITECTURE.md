# 1. KIẾN TRÚC MÔ HÌNH & QUY TRÌNH HUẤN LUYỆN — PLANT DISEASE RECOGNITION

Tài liệu này mô tả đầy đủ kiến trúc, sơ đồ luồng xử lý, kích thước Tensor, số lượng tham số, siêu tham số và quy trình huấn luyện/suy luận của hai mô hình: **SimpleCNN** (Baseline) và **ResNet-18 Improved** (Transfer Learning). Mọi thông số được đối chiếu trực tiếp từ `src/models.py`, `src/optimization.py`, `src/config.py`, `src/train.py`, `src/checkpoint.py`, `src/evaluate.py` và `app/app.py`.

---

## 1.1. Tổng quan kiến trúc mô hình

Bài toán nhận dạng bệnh lá cây được mô hình hóa thành bài toán **phân loại ảnh đa lớp (15 lớp)** với đầu vào là ảnh RGB kích thước `(3, 224, 224)`:

- **`SimpleCNN` (Baseline):** Mạng tích chập 4 khối tự xây dựng, huấn luyện từ đầu (*train from scratch*, khởi tạo Kaiming/He), nhẹ và suy luận nhanh.
- **`ResNet-18 Improved` (Mô hình cải tiến):** Backbone ResNet-18 pretrained trên ImageNet-1K (`ResNet18_Weights.DEFAULT`), thay thế đầu phân loại cho 15 lớp và thực hiện **fine-tuning toàn mạng** (không đóng băng tầng nào).

> **Lưu ý về Softmax & Logits:** Cả hai mô hình đều trả về **raw logits** có kích thước `(B, 15)` (không đặt tầng `Softmax` bên trong `forward()`). Trong lúc huấn luyện, `nn.CrossEntropyLoss` tự động tính `LogSoftmax + NLLLoss` để ổn định số học; trong lúc suy luận trên [app.py](../app/app.py), `torch.softmax(logits, dim=1)` mới được gọi để chuyển logits thành xác suất Top-3.

---

## 1.2. Nguyên lý hoạt động của CNN và Residual Block

### Các thành phần cốt lõi trong CNN
1. **Convolution (`nn.Conv2d`):** Trượt bộ lọc (kernel) $k \times k$ trên ảnh/bản đồ đặc trưng để học đặc trưng cục bộ theo phân cấp (tầng đầu học cạnh/màu, tầng sâu học đốm bệnh, vết hoại tử và hình thái lá). Đặt `bias=False` khi đi liền trước `BatchNorm2d` để tránh dư thừa tham số.
2. **Batch Normalization (`nn.BatchNorm2d`):** Chuẩn hóa phân bố activation theo từng kênh trong mini-batch, giúp ổn định gradient và hội tụ nhanh hơn.
3. **Activation (`nn.ReLU`):** Hàm phi tuyến $f(x) = \max(0, x)$ giúp mạng biểu diễn quan hệ phức tạp và hạn chế suy giảm gradient.
4. **Pooling (`nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`):**
   - `MaxPool2d(2, 2)` giảm một nửa chiều cao và chiều rộng $(H, W)$, mở rộng trường tiếp nhận và giảm chi phí tính toán.
   - `AdaptiveAvgPool2d(1)` nén toàn bộ bản đồ đặc trưng cuối thành vector `(C, 1, 1)`, giảm mạnh số tham số trước tầng `Linear` để chống overfitting.
5. **Fully Connected (`nn.Linear`) & Dropout (`nn.Dropout`):** Ánh xạ vector đặc trưng sang 15 lớp bệnh; `Dropout` tắt ngẫu nhiên neuron trong lúc train để tăng tính tổng quát hóa.

### Residual Connection & Residual Block trong ResNet-18
- Khi tăng độ sâu mạng CNN, hiện tượng suy giảm gradient và thoái hóa (*degradation*) làm mạng khó tối ưu.
- Mỗi **Residual Block (`BasicBlock`)** trong ResNet-18 bổ sung kết nối tắt (*skip connection*) cộng trực tiếp đầu vào $x$ vào đầu ra nhánh tích chập $F(x)$:
  $$y = \text{ReLU}(F(x) + x)$$
  *(Ở block đầu của `layer2`, `layer3`, `layer4`, nhánh tắt dùng `Conv2d 1×1, stride=2` để khớp số kênh và kích thước không gian).*
- Đường tắt giúp gradient truyền trực tiếp qua nhiều tầng sâu mà không bị triệt tiêu, giúp ResNet-18 fine-tune ổn định.

---

## 1.3. Kiến trúc SimpleCNN (`src/models.py`)

```mermaid
flowchart LR
    I["Input\n(B, 3, 224, 224)"] --> B1["ConvBlock 1\n3→32, 3x3, Pool2\n(B, 32, 112, 112)"]
    B1 --> B2["ConvBlock 2\n32→64, 3x3, Pool2\n(B, 64, 56, 56)"]
    B2 --> B3["ConvBlock 3\n64→128, 3x3, Pool2\n(B, 128, 28, 28)"]
    B3 --> B4["ConvBlock 4\n128→256, 3x3, Pool2\n(B, 256, 14, 14)"]
    B4 --> P["AdaptiveAvgPool2d(1)\n(B, 256, 1, 1)"]
    P --> C["Flatten → Dropout(0.4)\n→ Linear(256, 15)\nLogits (B, 15)"]
```

| Khối / Layer | Thành phần chi tiết | Kernel / Stride / Padding | Out Channels |
|---|---|---|---:|
| Input | Ảnh RGB (`norm_mode="train"`) | — | 3 |
| `ConvBlock 1` | `Conv2d(bias=False)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2, 2)` | `3×3` / `s=1` / `p=1` | 32 |
| `ConvBlock 2` | `Conv2d(bias=False)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2, 2)` | `3×3` / `s=1` / `p=1` | 64 |
| `ConvBlock 3` | `Conv2d(bias=False)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2, 2)` | `3×3` / `s=1` / `p=1` | 128 |
| `ConvBlock 4` | `Conv2d(bias=False)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2, 2)` | `3×3` / `s=1` / `p=1` | 256 |
| `pool` | `AdaptiveAvgPool2d((1, 1))` | — | 256 |
| `classifier` | `Flatten` → `Dropout(0.4)` → `Linear(256, 15)` | — | 15 |

---

## 1.4. Kiến trúc ResNet-18 Improved (`src/models.py`)

```mermaid
flowchart LR
    I["Input\n(B, 3, 224, 224)"] --> S["Stem: Conv 7x7 s=2\n+ BN + ReLU + MaxPool\n(B, 64, 56, 56)"]
    S --> L1["layer1 (2 BasicBlocks)\n(B, 64, 56, 56)"]
    L1 --> L2["layer2 (2 BasicBlocks)\n(B, 128, 28, 28)"]
    L2 --> L3["layer3 (2 BasicBlocks)\n(B, 256, 14, 14)"]
    L3 --> L4["layer4 (2 BasicBlocks)\n(B, 512, 7, 7)"]
    L4 --> P["avgpool\n(B, 512, 1, 1)"]
    P --> FC["Dropout(0.25)\n→ Linear(512, 15)\nLogits (B, 15)"]
```

| Khối / Stage | Thành phần chi tiết | Kernel / Stride / Padding | Out Channels |
|---|---|---|---:|
| Input | Ảnh RGB (`norm_mode="imagenet"`) | — | 3 |
| Stem (`conv1 + bn1 + relu`) | `Conv2d` → `BatchNorm2d` → `ReLU` | `7×7` / `s=2` / `p=3` | 64 |
| `maxpool` | `MaxPool2d` | `3×3` / `s=2` / `p=1` | 64 |
| `layer1` | 2 × `BasicBlock` | `3×3` / `s=1` / `p=1` | 64 |
| `layer2` | 2 × `BasicBlock` (downsample `s=2` + shortcut `1×1`) | `3×3` / `s=2, 1` / `p=1` | 128 |
| `layer3` | 2 × `BasicBlock` (downsample `s=2` + shortcut `1×1`) | `3×3` / `s=2, 1` / `p=1` | 256 |
| `layer4` | 2 × `BasicBlock` (downsample `s=2` + shortcut `1×1`) | `3×3` / `s=2, 1` / `p=1` | 512 |
| `avgpool` | `AdaptiveAvgPool2d((1, 1))` | — | 512 |
| `fc` (thay thế) | `Dropout(0.25)` → `Linear(512, 15)` | — | 15 |

---

## 1.5. Kích thước Tensor và số lượng tham số (đã đo trực tiếp bằng PyTorch)

### SimpleCNN
| Khối | Input Shape | Output Shape | Số tham số |
|---|---|---|---:|
| `ConvBlock 1` | `(B, 3, 224, 224)` | `(B, 32, 112, 112)` | 928 |
| `ConvBlock 2` | `(B, 32, 112, 112)` | `(B, 64, 56, 56)` | 18.560 |
| `ConvBlock 3` | `(B, 64, 56, 56)` | `(B, 128, 28, 28)` | 73.984 |
| `ConvBlock 4` | `(B, 128, 28, 28)` | `(B, 256, 14, 14)` | 295.424 |
| `AdaptiveAvgPool2d` | `(B, 256, 14, 14)` | `(B, 256, 1, 1)` | 0 |
| `Classifier (Flatten + Dropout + Linear)` | `(B, 256, 1, 1)` | `(B, 15)` | 3.855 |

### ResNet-18 Improved
| Khối | Input Shape | Output Shape | Số tham số |
|---|---|---|---:|
| `conv1 + bn1 + relu` | `(B, 3, 224, 224)` | `(B, 64, 112, 112)` | 9.536 |
| `maxpool` | `(B, 64, 112, 112)` | `(B, 64, 56, 56)` | 0 |
| `layer1` | `(B, 64, 56, 56)` | `(B, 64, 56, 56)` | 147.968 |
| `layer2` | `(B, 64, 56, 56)` | `(B, 128, 28, 28)` | 525.568 |
| `layer3` | `(B, 128, 28, 28)` | `(B, 256, 14, 14)` | 2.099.712 |
| `layer4` | `(B, 256, 14, 14)` | `(B, 512, 7, 7)` | 8.393.728 |
| `avgpool` | `(B, 512, 7, 7)` | `(B, 512, 1, 1)` | 0 |
| `fc (Dropout + Linear)` | `(B, 512)` | `(B, 15)` | 7.695 |

### Tổng hợp số lượng tham số (`count_parameters` trong `src/models.py`)
| Mô hình | Total Parameters | Trainable Parameters | Non-trainable Parameters | Tỷ lệ quy mô |
|---|---:|---:|---:|---:|
| `SimpleCNN` | **392.751** | **392.751** | **0** | 1,0× |
| `ResNet-18 Improved` | **11.184.207** | **11.184.207** | **0** | ~28,5× |

---

## 1.6. Bảng Hyperparameters (`src/config.py`, `src/optimization.py`)

| Tham số | `SimpleCNN` | `ResNet-18 Improved` | Vai trò & Lý do lựa chọn |
|---|---|---|---|
| **Input Size** | `(224, 224)` | `(224, 224)` | Kích thước chuẩn tương thích backbone ResNet-18 |
| **Normalize Mode** | `train` (`mean/std` tập Train) | `imagenet` (`mean/std` ImageNet) | Khớp phân bố đầu vào khi train từ đầu vs trọng số pretrained |
| **Batch Size** | `32` | `32` | Phù hợp GPU 4GB VRAM (RTX 2050) và ổn định BatchNorm |
| **Max Epochs** | `50` | `15` | CNN từ đầu cần nhiều epoch hơn; Transfer Learning hội tụ nhanh |
| **Early Stopping** | `patience = 7` (`val_macro_f1`) | `patience = 5` (`val_macro_f1`) | Chống overfit; với CNN cần `7 > 2 × scheduler_patience (3)` để kịp học sau khi giảm LR |
| **Optimizer** | `Adam` | `AdamW` (Differential LR) | `AdamW` tách rời weight decay khỏi cập nhật gradient |
| **Learning Rate** | `1e-3` (toàn mạng) | Backbone `1e-4` / Head `1e-3` | Giữ ổn định đặc trưng pretrained ở backbone, học nhanh ở tầng `fc` mới |
| **Weight Decay** | `1e-4` | `1e-4` (`0.0` cho bias & BN) | Kiểm soát độ lớn trọng số, giảm overfitting |
| **Loss Function** | `CrossEntropyLoss()` | `CrossEntropyLoss(label_smoothing=0.05)` | Giảm dự đoán quá tự tin (*overconfident*) ở ResNet-18 |
| **LR Scheduler** | `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` | `CosineAnnealingLR(T_max=15, eta_min=1e-6)` | Hạ tốc độ học dần theo tiến trình hội tụ |
| **Dropout** | `0.4` | `0.25` | Regularization trước tầng `Linear` cuối |
| **AMP FP16** | Tự bật trên CUDA | Tự bật trên CUDA | Tăng tốc tính toán và giảm VRAM bằng `torch.amp.autocast` + `GradScaler` |
| **Random Seed** | `42` | `42` | Cố định seed Python/NumPy/PyTorch/CUDA để tái lập thực nghiệm |

---

## 1.7. Quy trình huấn luyện, xuất kết quả và suy luận

### Quy trình huấn luyện & đánh giá (`src/train.py`, `src/evaluate.py`, `src/pipeline.py`)
1. Khởi tạo `TrainingConfig`, cố định seed (`set_seed(42)`), xác định thiết bị (`get_device()`).
2. Nạp `PlantVillageDataset` (`TrainAugmenter` chỉ bật trên tập `train`), đồng bộ metadata tiền xử lý vào `config` (`sync_preprocessing_config`).
3. Vòng lặp `fit_model()`:
   - **Train (`train_one_epoch`):** Forward với `torch.amp.autocast` → tính loss → `scaler.scale(loss).backward()` → `scaler.step(optimizer)` → ghi nhận `train_loss`, `train_acc`.
   - **Validation (`evaluate_one_epoch`):** `model.eval()` + `torch.inference_mode()` → tính `val_loss`, `val_acc`, `val_macro_f1`.
   - Cập nhật Scheduler; lưu nguyên tử **Best Checkpoint** (`best_{experiment_id}.pth`) mỗi khi `val_macro_f1` đạt đỉnh mới; dừng sớm khi đạt `early_stopping_patience`.
4. Sau khi huấn luyện xong, `evaluate_on_test()` nạp lại Best Checkpoint, đánh giá trên tập Test (`3.094` ảnh), đo tốc độ forward (`batch_size=1`, 20 warm-up, 100 lượt) và cập nhật đúng **5 file kết quả chung** (cùng 2 file `.pth` thành **7 file chuẩn hóa**):
   - `results/metrics/checkpoints/best_simple_cnn_cw0_seed42.pth`
   - `results/metrics/checkpoints/best_resnet18_improved_cw1_seed42.pth`
   - `results/metrics/training/training_history.csv`
   - `results/metrics/training/training_summary.json`
   - `results/metrics/evaluation/evaluation_metrics.json`
   - `results/metrics/evaluation/classification_report.txt`
   - `results/metrics/performance/performance_metrics.json`

### Quy trình dự đoán / Inference (`app/app.py`, `src/checkpoint.py`)
1. Ứng dụng Streamlit kiểm tra định dạng (`JPG/JPEG/PNG/WEBP`), dung lượng (`≤ 10 MB`) và bắt lỗi ảnh hỏng (`UnidentifiedImageError`).
2. Nạp mô hình ở chế độ `eval()`, danh sách `class_names` và metadata tiền xử lý từ checkpoint bằng `load_model_from_checkpoint()` (`weights_only=True`).
3. Tiền xử lý ảnh bằng đúng `input_size`, `norm_mean`, `norm_std` đã lưu trong checkpoint (`_preprocessing_from_checkpoint()` → `preprocess_image()`).
4. Suy luận trong `torch.inference_mode()` (`_run_prediction()`), áp dụng `torch.softmax`, trả về **Top-3 lớp dự đoán + xác suất (%)** và **thời gian suy luận (`inference_time_ms`)**.
