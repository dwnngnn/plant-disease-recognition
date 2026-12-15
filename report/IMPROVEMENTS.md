# 2. ĐỀ XUẤT VÀ TRIỂN KHAI CẢI TIẾN SO VỚI PHƯƠNG PHÁP GỐC

Tài liệu này phân tích hạn chế của mô hình cơ sở **SimpleCNN** (`simple_cnn`) và trình bày **5 kỹ thuật cải tiến trọng tâm** khi xây dựng mô hình **ResNet-18 Improved** (`resnet18_improved`):
1. Transfer Learning với trọng số pretrained ImageNet.
2. Fine-tuning toàn mạng ResNet-18.
3. Data Augmentation.
4. Differential Learning Rate.
5. Label Smoothing.

Các cơ chế hỗ trợ huấn luyện tiêu chuẩn (`CosineAnnealingLR`, `Early Stopping`, `AMP FP16`, `Dropout`) vẫn được giữ trong mã nguồn để đảm bảo ổn định hội tụ và tối ưu tốc độ trên GPU, nhưng không mở rộng thành nội dung cải tiến chính.

---

## 2.1. Mô hình cơ sở SimpleCNN (`simple_cnn`)

`SimpleCNN` (`src/models.py`) là mạng CNN 4 khối tích chập (`32 → 64 → 128 → 256`, `392.751` tham số) khởi tạo Kaiming/He và huấn luyện từ đầu với `CrossEntropyLoss()` chuẩn, `Adam(lr=1e-3, weight_decay=1e-4)` và `ReduceLROnPlateau`.

---

## 2.2. Hạn chế của phương pháp gốc

1. **Sức biểu diễn đặc trưng hình thái còn nông:** Chỉ có 4 tầng tích chập học từ đầu trên `14.436` ảnh train, dễ gặp khó khăn khi phân biệt các bệnh có đốm lá/vết cháy gần giống nhau trên cùng một loại cây (đặc biệt nhóm bệnh cà chua).
2. **Hội tụ chậm khi huấn luyện từ đầu:** Toàn bộ bộ lọc tầng thấp (cạnh, màu sắc, kết cấu bề mặt lá) phải học từ trạng thái ngẫu nhiên, nên cần nhiều epoch hơn (`max_epochs=50`).
3. **Dễ quá tự tin (*overconfident*) với nhãn cứng:** `CrossEntropyLoss()` tiêu chuẩn ép xác suất lớp mục tiêu tiến sát `1.0`, có thể làm giảm khả năng tổng quát hóa khi gặp các mẫu ranh giới khó phân biệt.

---

## 2.3. Đề xuất ResNet-18 Transfer Learning (`resnet18_improved`)

Sử dụng backbone **ResNet-18** pretrained trên ImageNet-1K (`11.184.207` tham số) với kết nối tắt (*Residual Connection*) và chiến lược fine-tuning toàn mạng nhằm:
- Kế thừa bộ trích xuất đặc trưng thị giác đã được học trên hơn 1,2 triệu ảnh tự nhiên.
- Thích nghi sâu với miền ảnh bệnh lá cây bằng cách mở toàn bộ trọng số kết hợp Differential Learning Rate.
- Hạn chế overconfidence và tăng khả năng tổng quát hóa nhờ Label Smoothing kết hợp Data Augmentation.

---

## 2.4. Tổng hợp 5 kỹ thuật cải tiến đã kiểm tra trong mã nguồn

| STT | Kỹ thuật | Nguyên lý & Tham số thực tế | Vị trí trong Source Code | Trạng thái |
|---:|---|---|---|---|
| 1 | **Transfer Learning (Pretrained ImageNet)** | Nạp `ResNet18_Weights.DEFAULT` (`pretrained=True`), chuẩn hóa ảnh theo `norm_mode="imagenet"` (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`). | `src/models.py`, `src/config.py`, `notebooks/04_resnet.ipynb` | **Đã triển khai đúng** |
| 2 | **Fine-tuning toàn mạng ResNet-18** | Thay tầng `fc` gốc (`1.000` lớp) bằng `Dropout(0.25) → Linear(512, 15)` và mở toàn bộ `11.184.207 / 11.184.207` tham số (`requires_grad=True`). | `src/models.py` (`build_resnet18_improved`) | **Đã triển khai đúng** |
| 3 | **Data Augmentation** | `TrainAugmenter(seed=42, target_size=(224, 224))` **chỉ áp dụng trên tập Train**: Horizontal Flip (`p=0.5`), Rotation (`±15°`, `p=0.5`), Zoom/Crop (`0.80–1.0`, `p=0.5`), Brightness (`0.85–1.15`, `p=0.5`). Chặn tuyệt đối trên Val/Test. | `src/augmentation.py`, `src/dataset.py`, `03_cnn.ipynb` & `04_resnet.ipynb` | **Đã triển khai đúng** *(áp dụng chung cho cả 2 mô hình)* |
| 4 | **Differential Learning Rate (`AdamW`)** | `get_differential_param_groups()` tách **Backbone `lr = 1e-4`** và **Head `fc` `lr = 1e-3`**; `weight_decay = 1e-4` (`0.0` cho bias và BatchNorm). | `src/optimization.py` (`get_differential_param_groups`, `build_optimizer`) | **Đã triển khai đúng** |
| 5 | **Label Smoothing** | `nn.CrossEntropyLoss(label_smoothing=0.05)` phân bổ `0.05` xác suất đều sang các lớp thay vì nhãn one-hot cứng `{0, 1}`. | `src/optimization.py` (`build_loss_fn`) | **Đã triển khai đúng** |

---

## 2.5. Giải thích chi tiết từng kỹ thuật & lưu ý phương pháp luận

### 1. Transfer Learning với pretrained ImageNet
- **Lý do lựa chọn:** Tập Train có `14.436` ảnh/15 lớp; tái sử dụng trọng số ImageNet giúp rút ngắn mạnh thời gian hội tụ và cung cấp đặc trưng tầng thấp ổn định hơn khởi tạo ngẫu nhiên.
- **Tham số:** `ResNet18_Weights.DEFAULT`, `pretrained=True`, `norm_mode="imagenet"`.

### 2. Fine-tuning toàn mạng ResNet-18
- **Lý do lựa chọn:** Không đóng băng backbone để các tầng sâu (`layer3`, `layer4`) thích nghi trực tiếp với hình thái đốm bệnh, vết hoại tử và sắc độ đặc thù của lá cây thay vì chỉ giữ đặc trưng của vật thể ImageNet.
- **Tham số:** `Dropout(0.25) → Linear(512, 15)`, toàn bộ `11.184.207` tham số đều trainable.

### 3. Data Augmentation
- **Lý do lựa chọn:** Ảnh PlantVillage chụp trong phòng thí nghiệm khá đồng nhất; các phép biến đổi hình học và ánh sáng nhẹ giúp tăng đa dạng dữ liệu huấn luyện mà không làm biến dạng triệu chứng bệnh.
- **Lưu ý công bằng:** `TrainAugmenter` được áp dụng **đồng thời cho cả `SimpleCNN` và `ResNet-18`**, do đó đây là thiết lập chống overfitting chung của quy trình huấn luyện chứ không phải yếu tố khác biệt riêng của `ResNet-18`.

### 4. Differential Learning Rate
- **Lý do lựa chọn:** Nếu dùng chung một LR lớn (`1e-3`) cho toàn mạng sẽ dễ làm xáo trộn trọng số pretrained ở backbone; nếu dùng LR nhỏ (`1e-4`) cho toàn mạng thì đầu phân loại `fc` mới khởi tạo sẽ học chậm.
- **Tham số:** `AdamW` với `backbone_lr = 1e-4`, `head_lr = 1e-3`, `weight_decay = 1e-4` (không decay cho `ndim <= 1`).

### 5. Label Smoothing
- **Nguyên lý:** Chuyển nhãn mục tiêu cứng $y_i \in \{0, 1\}$ sang $y_i' = (1 - \varepsilon) y_i + \varepsilon / K$ với $\varepsilon = 0.05, K = 15$.
- **Lý do lựa chọn:** Hạn chế đẩy logit quá lớn (overconfident), giúp cải thiện độ hiệu chuẩn xác suất và khả năng tổng quát hóa.

> **Lưu ý về phân biệt So sánh tổng thể và Ablation Study:**
> - Toàn bộ 5 kỹ thuật trên đã được kiểm tra triển khai thực tế và vượt qua kiểm thử smoke test.
> - Vì đồ án **không thực hiện Ablation Study** cho từng kỹ thuật đơn lẻ, phép đối chiếu giữa `SimpleCNN` và `ResNet-18 Improved` chỉ đánh giá hiệu quả **tổng thể của gói cải tiến**, không khẳng định mức đóng góp định lượng riêng của từng kỹ thuật.

---

## 2.6. Sơ đồ quy trình phương pháp cải tiến

```mermaid
flowchart TD
    A["Tập dữ liệu PlantVillage (15 lớp)\nTrain 70% / Val 15% / Test 15%"] --> B["Data Augmentation (chỉ Train)\nFlip, Rotate ±15°, Zoom/Crop, Brightness\n+ Normalize ImageNet"]
    B --> C["Transfer Learning\nResNet-18 Pretrained ImageNet"]
    C --> D["Fine-tuning toàn mạng\nThay fc -> Dropout(0.25) + Linear(512, 15)\n11.184.207 tham số trainable"]
    D --> E["Differential Learning Rate (AdamW)\nBackbone: 1e-4 | Head fc: 1e-3"]
    E --> F["Loss: CrossEntropyLoss(label_smoothing=0.05)\n+ CosineAnnealingLR + Early Stopping + AMP FP16"]
    F --> G["Lưu Best Checkpoint (theo val_macro_f1)\nresults/metrics/checkpoints/best_resnet18_improved_cw1_seed42.pth"]
    G --> H["Đánh giá trên tập Test & Xuất 5 file kết quả chuẩn hóa\n(training/, evaluation/, performance/)"]
```
