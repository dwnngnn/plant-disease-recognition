# So sánh Chi tiết Toàn bộ Quá trình Cải tiến: `PV Raw` → `Mixed v2` → `Bal + Focal` → `VGG-CNN-SE` → `VGG16-BN TL (v2)` → `VGG16-BN TL (v3 + TTA)`

Tài liệu tổng hợp **đầy đủ mọi thay đổi về dữ liệu, tiền xử lý ảnh, hàm mất mát, kiến trúc mạng, chiến lược huấn luyện, suy luận và kết quả thực nghiệm đối chiếu** trên **6 mô hình** theo đúng tiến trình cải tiến:
1. **`VGG-CNN (PV Raw)`** — [vgg_cnn_raw.ipynb](./vgg_cnn_raw.ipynb) *(Baseline thuần **PlantVillage** gốc, train từ đầu, 26.09M params)*
2. **`VGG-CNN (Mixed v2)`** — [vgg_cnn_mixed_v2.ipynb](./vgg_cnn_mixed_v2.ipynb) *(Trộn 2 miền **PlantVillage + PlantDoc** + pipeline `src/preprocessing.py`, 26.09M params)*
3. **`VGG-CNN (Bal + Focal)`** — [vgg_cnn_mixed_v2_bal_focal.ipynb](./vgg_cnn_mixed_v2_bal_focal.ipynb) *(Trộn **PlantVillage + PlantDoc** + thử nghiệm cân bằng `1/sqrt` & `FocalLoss(2.0)` — Ablation âm tính, 26.09M params)*
4. **`VGG-CNN-SE (Mixed v2)`** — [vgg_cnn_se_mixed_v2_bal_focal.ipynb](./vgg_cnn_se_mixed_v2_bal_focal.ipynb) *(Trộn **PlantVillage + PlantDoc** + cải tiến kiến trúc train từ đầu: 5-block Double Conv + SE-Block + GAP + Label Smoothing + AMP FP16, **4.88M params**)*
5. **`VGG16-BN TL (Mixed v2)`** — [vgg16_tl_mixed_v2.ipynb](./vgg16_tl_mixed_v2.ipynb) *(Trộn **PlantVillage + PlantDoc** + **Transfer Learning** `VGG16-BN` tường minh pretrained ImageNet + GAP head gọn + **Fine-Tuning 2 giai đoạn** + AMP FP16, **14.86M params**)*
6. **`VGG16-BN TL (Mixed v3 + TTA)`** — [vgg16_tl_mixed_v3_tta.ipynb](./vgg16_tl_mixed_v3_tta.ipynb) *(Giữ nguyên 100% kiến trúc `VGG16-BN TL` từ `#5`, nâng cấp dữ liệu lên **`data_splits_mixed_v3.zip`** trộn 3 miền **PlantVillage + PlantDoc + PlantWild** + `outdoor_weight=2.5` + chọn checkpoint theo **`Val Balanced F1`** + **3-view TTA** cho `test_outdoor`, **14.86M params**)*

---

## 1. Bảng So sánh Đầy đủ Mọi Thay đổi giữa 6 Phiên bản

| Nhóm thay đổi | 1. `VGG-CNN (PV Raw)` | 2. `VGG-CNN (Mixed v2)` | 3. `VGG-CNN (Bal + Focal)` | 4. `VGG-CNN-SE (Mixed v2)` | 5. `VGG16-BN TL (Mixed v2)` | 6. `VGG16-BN TL (Mixed v3 + TTA)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **File & Nguồn dữ liệu (`.zip`)** | `data_splits_raw.zip` (**PlantVillage**) | `data_splits_mixed_v2.zip` (**PlantVillage + PlantDoc**) | `data_splits_mixed_v2.zip` (**PlantVillage + PlantDoc**) | `data_splits_mixed_v2.zip` (**PlantVillage + PlantDoc**) | `data_splits_mixed_v2.zip` (**PlantVillage + PlantDoc**) | **`data_splits_mixed_v3.zip`** (**PlantVillage + PlantDoc + PlantWild** sạch) |
| **Thành phần tập Train** | **14.436 ảnh** (100% PlantVillage) | **15.530 ảnh** (`14.436` PlantVillage + `1.094` PlantDoc, tỷ lệ `1:13.2`) | **15.530 ảnh** (`14.436` PlantVillage + `1.094` PlantDoc, tỷ lệ `1:13.2`) | **15.530 ảnh** (`14.436` PlantVillage + `1.094` PlantDoc, tỷ lệ `1:13.2`) | **15.530 ảnh** (`14.436` PlantVillage + `1.094` PlantDoc, tỷ lệ `1:13.2`) | **17.249 ảnh** (`14.436` PlantVillage + `1.094` PlantDoc + **`1.719` PlantWild**, Outdoor:PV ≈ `1:5.1`) |
| **Thành phần tập Val** | **3.094 ảnh** (100% PlantVillage) | **3.287 ảnh** (`3.094` PlantVillage + `193` PlantDoc) | **3.287 ảnh** (`3.094` PlantVillage + `193` PlantDoc) | **3.287 ảnh** (`3.094` PlantVillage + `193` PlantDoc) | **3.287 ảnh** (`3.094` PlantVillage + `193` PlantDoc) | **3.517 ảnh** (`3.094` PlantVillage + `193` PlantDoc + **`230` PlantWild**) |
| **Tập Test đánh giá** | `test_plantvillage` (`3.094`) + `plantdoc.zip` (`1.405`, 13 lớp) | `test_plantvillage` (`3.094`) + `test_plantdoc` (`118`, 12 lớp) | `test_plantvillage` (`3.094`) + `test_plantdoc` (`118`, 12 lớp) | `test_plantvillage` (`3.094`) + `test_plantdoc` (`118`, 12 lớp) | `test_plantvillage` (`3.094`) + `test_plantdoc` (`118`, 12 lớp) | **`test_plantvillage` (`3.094`, 15 lớp) + `test_outdoor` (`462` = PlantDoc + PlantWild, 13 lớp)** |
| **Tiền xử lý ảnh số (Offline)** | Chưa qua lọc (`Resize 224×224`) | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` + lọc 3 lớp PlantWild (`min_side>=140`, `white_bg<35%`, `MD5+pHash<=8`) |
| **Chuẩn hóa (`Normalize`)** | ImageNet thủ công (`mean=[0.485, 0.456, 0.406]`) | `norm_mode="mixed_v2"` | `norm_mode="mixed_v2"` | `norm_mode="mixed_v2"` | **`norm_mode="imagenet"`** *(khớp trọng số pretrained)* | **`norm_mode="imagenet"`** *(khớp trọng số pretrained)* |
| **Data Augmentation** | `TrivialAugmentWide(31)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` |
| **Lấy mẫu (`Sampler`)** | `shuffle=True` | `build_mixed_domain_sampler(plantdoc_weight=4.0)` (~23.3% PlantDoc/batch) | `(5.0 nếu PlantDoc) / sqrt(class_count)` | `build_mixed_domain_sampler(plantdoc_weight=4.0)` (~23.3% PlantDoc/batch) | `build_mixed_domain_sampler(plantdoc_weight=4.0)` (~23.3% PlantDoc/batch) | **`build_mixed_domain_sampler(outdoor_weight=2.5)`** cho cả `plantdoc__` + `plantwild__` (~**32.8% Outdoor**/batch) |
| **Hàm mất mát (Loss)** | `CrossEntropyLoss()` | `CrossEntropyLoss()` | `FocalLoss(gamma=2.0)` | `CrossEntropyLoss(label_smoothing=0.05)` | `CrossEntropyLoss(label_smoothing=0.05)` | `CrossEntropyLoss(label_smoothing=0.05)` |
| **Kiến trúc & Trọng số** | `VGG_CNN` 4-block (từ đầu, **26.09M**) | `VGG_CNN` 4-block (từ đầu, **26.09M**) | `VGG_CNN` 4-block (từ đầu, **26.09M**) | **`VGG_CNN_SE`** 5-block Double Conv + SE + GAP (từ đầu, **4.88M**) | **`VGG16_BN` tường minh pretrained ImageNet** + GAP head gọn (**14.86M**) | **`VGG16_BN` tường minh pretrained ImageNet** + GAP head gọn (**14.86M**) |
| **Chiến lược Train & Best Ckpt** | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.1, p=3)`, 30 ep (`patience=5`), `Val Loss` | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.1, p=3)`, 30 ep (`patience=5`), `Val Loss` | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.1, p=3)`, 30 ep (`patience=5`), `Val Loss` | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.5, p=3)`, 40 ep (`patience=7`), AMP FP16, `Val Loss` | **2-Stage Fine-Tuning** (`AdamW(wd=1e-4)` + AMP): GĐ 1 đóng băng 5 ep (`1e-3`, `Plateau(0.5, p=2)`); GĐ 2 mở băng 25 ep (`1e-4 / 5e-4`, `Plateau(0.5, p=3)`, `patience=6`), `Val Loss` | **2-Stage Fine-Tuning** (`AdamW(wd=1e-4)` + AMP): GĐ 1 đóng băng 5 ep (`1e-3`, `Plateau(0.5, p=2)`); GĐ 2 mở băng 25 ep (`1e-4 / 5e-4`, `Plateau(0.5, p=3)`, `patience=6`), `Plateau(max)` & Best Ckpt theo **`Val Balanced F1`** |
| **Suy luận (Inference)** | Single-view | Single-view | Single-view | Single-view | Single-view | **3-view TTA** (gốc + lật ngang + lật dọc) cho `test_outdoor` |
| **Thư mục đầu ra (Drive)** | `outputs/vgg-cnn-raw/` | `outputs/vgg-cnn-mixed-v2/` | `outputs/vgg-cnn-mixed-v2-bal-focal/` | `outputs/vgg-cnn-se-mixed-v2/` | `outputs/vgg16-tl-mixed-v2/` | **`outputs/vgg16-tl-mixed-v3-tta/`** |

---

## 2. Lý giải Tiến trình Cải tiến qua Từng Giai đoạn

1. **GĐ 1 (`PV Raw` → `Mixed v2`) — Khắc phục Domain Shift từ dữ liệu**: Trộn thêm `1.094` ảnh thực địa PlantDoc vào Train, áp dụng `preprocess_image_v2` và `WeightedRandomSampler(plantdoc_weight=4.0)` → Macro-F1 trên PlantDoc tăng **2.49×** (`12.11% → 30.17%`).
2. **GĐ 2 (`Mixed v2` → `Bal + Focal`) — Ablation âm tính**: Tăng `PLANTDOC_WEIGHT=5.0` + `1/sqrt(class_count)` + `FocalLoss(2.0)` khiến cả PlantVillage (`-3.75%`) và PlantDoc Macro-F1 (`-1.48%`) đều giảm do gradient bị kéo lệch vào nền nhiễu nặng → **loại bỏ**.
3. **GĐ 3 (`Mixed v2` → `VGG-CNN-SE`) — Cải tiến kiến trúc train từ đầu**: Nâng lên 5 block Double Conv + `SEBlock` (tập trung kênh vết bệnh, ức chế kênh nền) + `GAP` + `Label Smoothing 0.05` → giảm tham số **5.34×** (`4.88M`), vượt cả `PV Raw` trên PlantVillage (`97.67%`) và đẩy PlantDoc lên `38.98% Acc / 36.57% Macro-F1` (xóa sạch lớp F1 = 0%).
4. **GĐ 4 (`VGG-CNN-SE` → `VGG16-BN TL v2`) — Transfer Learning + Fine-Tuning 2 giai đoạn**:
   - Kế thừa backbone **`VGG16-BN` pretrained ImageNet** (1,2 triệu ảnh tự nhiên), thay cụm FC gốc 119M tham số bằng GAP head gọn (`14.86M`), chuẩn hóa `norm_mode="imagenet"`, và train 2 giai đoạn (GĐ 1 ổn định head 5 epoch → Val Acc `85.58%`; GĐ 2 mở băng Differential LR → đạt đỉnh Val Acc **`97.81%`** ở epoch 29, PlantVillage **`99.55%`** và PlantDoc **`55.93%` Acc / `54.27%` Macro-F1**).
5. **GĐ 5 (`VGG16-BN TL v2` → `VGG16-BN TL v3 + TTA`) — Mở rộng dữ liệu thực địa `mixed_v3` + `Val Balanced F1` + `3-view TTA`**:
   - **Đa dạng hóa nguồn ảnh đồng ruộng**: Bổ sung **2.293 ảnh PlantWild sạch** (đủ 13 lớp, bù thêm lớp `Potato___healthy` mà PlantDoc thiếu), nâng tổng ảnh train thực địa tăng **2.57×** (`1.094 → 2.813`) và gộp tập đánh giá thực địa thành **`test_outdoor` (`462` ảnh, 13 lớp)**.
   - **Cân bằng batch & tiêu chí chọn checkpoint**: Chuyển sampler sang `outdoor_weight=2.5` (~32.8% ảnh đồng ruộng/batch) và thay tiêu chí lưu model từ `Val Loss` (bị ~88% ảnh phòng lab PV chi phối) sang **`Val Balanced F1`** (`0.5 * PV_F1 + 0.5 * Outdoor_F1`), bắt trúng đỉnh ở **Epoch 29** (`Val Acc = 95.42%`, `Val Balanced F1 = 82.01%`).
   - **3-view TTA cho `test_outdoor`**: Trung bình xác suất từ 3 góc nhìn (gốc + lật ngang + lật dọc) giúp ổn định dự đoán ngoài trời, đạt **`99.29%` Acc / `99.32%` Macro-F1** trên `test_plantvillage` và **`61.90%` Acc / `62.18%` Macro-F1** trên `test_outdoor` (462 ảnh, 13 lớp).

### 2.1. Ý nghĩa của sự biến thiên số tham số (`26.09M` → `4.88M` → `14.86M`)

Số tham số phản ánh trực tiếp **cách phân bổ dung lượng học giữa tầng trích xuất đặc trưng (Conv) và tầng phân loại (FC)**:
- **`#1–#3` (`VGG_CNN` từ đầu — `26.09M` params / `99.53 MB`)**: Dùng `Flatten` trải phẳng bản đồ đặc trưng lớn nối thẳng vào lớp `Linear` khiến **riêng tầng FC chiếm ~98% tổng tham số** → nặng bộ nhớ nhưng dễ overfit vào nền cố định (PlantVillage) và kém khái quát hóa ngoài ruộng.
- **`#4` (`VGG-CNN-SE` từ đầu — `4.88M` params / `18.67 MB`, giảm `5.34×`)**: Thay `Flatten` bằng **`Global Average Pooling (GAP)`** để cắt bỏ tham số dư thừa ở FC, đồng thời tăng độ sâu lên 5 block Double Conv + `SEBlock` → nhẹ hơn `5.34×` nhưng giảm overfit rõ rệt và tăng cả PlantVillage lẫn PlantDoc.
- **`#5–#6` (`VGG16-BN TL` — `14.86M` params / `56.75 MB`)**: `VGG16-BN` gốc có ~**138M** params (do 3 lớp FC cuối chiếm ~123M). Khi thay bằng **`GAP + head gọn (512 → 256 → 15)`**, **~99% tham số (`14.73M`) tập trung vào 13 tầng Conv+BN pretrained ImageNet**, còn head phân loại chỉ ~`0.13M` → nhẹ hơn `VGG_CNN` baseline `1.76×` và nhẹ hơn `VGG16` gốc `9.3×` nhưng có sức biểu diễn ảnh tự nhiên vượt trội.

### 2.2. Lý do lựa chọn `norm_mode` khác nhau (`mixed_v2` vs `imagenet`)

Chuẩn hóa `(x - mean) / std` đưa phân bố pixel đầu vào về trung bình `≈ 0`, độ lệch chuẩn `≈ 1` để gradient ổn định:
- **Mô hình train từ đầu (`#2, #3, #4`) dùng `norm_mode="mixed_v2"`**: Trọng số khởi tạo ngẫu nhiên nên không ràng buộc hệ quy chiếu ngoài; sử dụng `mean/std` tính trực tiếp trên tập lá cây (`PlantVillage + PlantDoc`, vốn giàu sắc xanh lá ở kênh G) giúp phân bố đầu vào khớp sát miền dữ liệu thực tế nhất *(riêng `#1 PV Raw` là baseline ban đầu dùng tạm `mean/std` ImageNet thủ công trước khi chuẩn hóa pipeline)*.
- **Mô hình Transfer Learning (`#5, #6`) bắt buộc dùng `norm_mode="imagenet"`**: Trọng số pretrained `VGG16-BN` (tầng Conv đầu và thống kê `running_mean / running_var` của `BatchNorm2d`) đã được huấn luyện trên 1,2 triệu ảnh ImageNet với đúng `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`. Dùng thống kê khác sẽ gây **lệch phân bố đầu vào (distribution mismatch)**, làm suy giảm đặc trưng trích xuất đặc biệt ở Giai đoạn 1 khi đang đóng băng backbone.

---

## 3. Kết quả Thực nghiệm Đối chiếu

### 3.1. Bảng Tổng hợp Các Độ đo Chính (6 Mô hình)

| Chỉ số đánh giá | 1. `VGG-CNN (PV Raw)` | 2. `VGG-CNN (Mixed v2)` | 3. `VGG-CNN (Bal + Focal)` | 4. `VGG-CNN-SE (Mixed v2)` | 5. `VGG16-BN TL (Mixed v2)` | 6. `VGG16-BN TL (Mixed v3 + TTA)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Số Epoch chạy** | 30 / 30 | 30 / 30 | 30 / 30 | 36 / 40 *(Early Stop)* | 30 / 30 *(5 + 25)* | **30 / 30** *(Best ep 29)* |
| **Best Val Accuracy (%)** | 97.26% *(Val PV)* | 93.07% *(Val v2)* | 89.68% *(Val v2)* | 95.50% *(Val v2)* | **97.81%** *(Val v2)* | 95.42% *(Val v3, Bal F1 **82.01%**)* |
| **Test PlantVillage (`3.094`) — Accuracy (%)** | 97.16% | 95.44% | 91.69% | 97.67% | **99.55%** *(sai 14 ảnh)* | **99.29%** *(sai 22 ảnh, 6 lớp 100%)* |
| **Test PlantVillage — Macro P / R / F1 (%)** | 96.60 / 96.94 / 96.70% | 95.33 / 94.75 / 94.95% | 91.67 / 91.76 / 91.55% | 97.70 / 97.21 / 97.42% | **99.64 / 99.52 / 99.58%** | **99.43 / 99.23 / 99.32%** |
| **Test PlantVillage — Weighted F1 (%)** | 97.12% | 95.41% | 91.73% | 97.66% | **99.55%** | **99.28%** |
| **Test PlantDoc (`118` ảnh, 12 lớp) — Acc (%)** | 18.65% *(1.405 ảnh)* | 32.20% | 33.05% | 38.98% | **55.93%** | — *(gộp vào `test_outdoor`)* |
| **Test PlantDoc — Macro P / R / F1 (%)** | 15.45 / 16.24 / 12.11% | 33.86 / 28.96 / 30.17% | 30.25 / 29.79 / 28.69% | 49.85 / 36.07 / 36.57% | **59.00 / 54.67 / 54.27%** | — *(gộp vào `test_outdoor`)* |
| **Test PlantDoc — Weighted F1 (%)** | 16.38% | 33.23% | 31.76% | 39.40% | **55.80%** | — *(gộp vào `test_outdoor`)* |
| **Test Outdoor (`462` ảnh, 13 lớp) — Acc (%)** | — | — | — | — | — | **61.90%** |
| **Test Outdoor — Macro P / R / F1 (%)** | — | — | — | — | — | **63.14 / 62.41 / 62.18%** |
| **Test Outdoor — Weighted F1 (%)** | — | — | — | — | — | **61.86%** |
| **Số lớp F1 = 0% trên thực địa** | 3 / 13 lớp | 2 / 12 lớp | 3 / 12 lớp | **0 / 12 lớp** | **0 / 12 lớp** *(min 32.0%)* | **0 / 13 lớp** *(min 37.29%)* |
| **Tốc độ suy luận (GPU T4, `bs=1`)** | 650.73 FPS (`1.54 ms`) | **825.75 FPS** (`1.21 ms`) | 812.30 FPS (`1.23 ms`) | 505.94 FPS (`1.98 ms`) | 125.59 FPS (`7.96 ms`) | 123.14 FPS (`8.12 ms`, TTA ~41 FPS) |
| **Tổng tham số / Kích thước `.pth`** | 26.09M / 99.53 MB | 26.09M / 99.53 MB | 26.09M / 99.53 MB | **4.88M / 18.67 MB** | 14.86M / 56.75 MB | 14.86M / 56.75 MB |

---

### 3.2. Chi tiết F1-score theo Từng Lớp trên `test_plantdoc` (`118` ảnh, 12 lớp — 5 mô hình `#1`–`#5`)

| Lớp bệnh | `PV Raw`* | Support | `Mixed v2` | `Bal + Focal` | `VGG-CNN-SE` | `VGG16-BN TL (v2)` | Chênh lệch (`#5` vs `#4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pepper__bell___Bacterial_spot` | 15.38% | 9 | 0.00% | 25.00% | 40.00% | **80.00%** | **+40.00%** |
| `Pepper__bell___healthy` | 14.39% | 8 | 66.67% | 55.56% | 57.14% | **82.35%** | **+25.21%** |
| `Potato___Early_blight` | 16.00% | 14 | 22.22% | 23.08% | 26.09% | **33.33%** | **+7.24%** |
| `Potato___Late_blight` | 1.78% | 8 | 8.33% | 8.33% | 21.05% | **32.00%** | **+10.95%** |
| `Tomato_Bacterial_spot` | 5.71% | 9 | 22.22% | 0.00% | 20.69% | **34.78%** | **+14.09%** |
| `Tomato_Early_blight` | 19.87% | 9 | 26.67% | 41.67% | 26.67% | **42.86%** | **+16.19%** |
| `Tomato_Late_blight` | 20.87% | 10 | 22.22% | 20.00% | 38.71% | **55.56%** | **+16.85%** |
| `Tomato_Leaf_Mold` | 8.33% | 6 | 0.00% | 0.00% | 14.29% | **46.15%** | **+31.86%** |
| `Tomato_Septoria_leaf_spot` | 6.38% | 12 | 60.87% | **63.64%** | **63.64%** | **63.64%** | 0.00% |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 48.69% | 15 | 70.97% | 70.59% | 75.00% | **90.91%** | **+15.91%** |
| `Tomato__Tomato_mosaic_virus` | 0.00% | 10 | 28.57% | 0.00% | 33.33% | **53.33%** | **+20.00%** |
| `Tomato_healthy` | 0.00% | 8 | 33.33% | **36.36%** | 22.22% | **36.36%** | **+14.14%** |
| **Macro Avg F1** | **12.11%** *(13 lớp)* | **118** | **30.17%** | **28.69%** | **36.57%** | **54.27%** | **+17.70%** |

*\*Ghi chú: `PV Raw` đánh giá trên toàn bộ `plantdoc.zip` (1.405 ảnh, 13 lớp); 4 mô hình `Mixed v2` đánh giá trên cùng tập `test_plantdoc` (118 ảnh, 12 lớp).*

---

### 3.3. Chi tiết Đánh giá `test_outdoor` (`462` ảnh, 13 lớp) của `#6 VGG16-BN TL (Mixed v3 + TTA)`

| Lớp bệnh | Support | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| `Pepper__bell___Bacterial_spot` | 24 | 64.00% | 66.67% | **65.31%** |
| `Pepper__bell___healthy` | 36 | 72.73% | 66.67% | **69.57%** |
| `Potato___Early_blight` | 35 | 37.84% | 40.00% | 38.89% |
| `Potato___Late_blight` | 34 | 41.67% | 44.12% | 42.86% |
| `Potato___healthy` *(lớp mới bù từ PlantWild)* | 28 | 58.14% | **89.29%** | **70.42%** |
| `Tomato_Bacterial_spot` | 43 | 52.27% | 53.49% | 52.87% |
| `Tomato_Early_blight` | 47 | 52.27% | 48.94% | 50.55% |
| `Tomato_Late_blight` | 47 | 69.09% | 80.85% | **74.51%** |
| `Tomato_Leaf_Mold` | 34 | 85.71% | 70.59% | **77.42%** |
| `Tomato_Septoria_leaf_spot` | 33 | 42.31% | 33.33% | 37.29% |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 37 | 82.35% | 75.68% | **78.87%** |
| `Tomato__Tomato_mosaic_virus` | 34 | **87.50%** | 61.76% | **72.41%** |
| `Tomato_healthy` | 30 | 75.00% | 80.00% | **77.42%** |
| **Micro Avg** | **462** | 62.04% | 61.90% | **61.97%** |
| **Macro Avg (13 lớp)** | **462** | **63.14%** | **62.41%** | **62.18%** |
| **Weighted Avg** | **462** | **62.89%** | **61.90%** | **61.86%** |

---

## 4. Kết luận & Khuyến nghị Lựa chọn Mô hình

1. **`VGG16-BN TL (Mixed v3 + TTA)` là mô hình tốt nhất toàn diện để triển khai thực tế**:
   - **Phòng lab (`test_plantvillage`, 3.094 ảnh)**: **99.29% Accuracy / 99.32% Macro-F1** (chỉ sai 22/3.094 ảnh; **6/15 lớp đạt 100.00% F1**, gần như tương đương `v2`).
   - **Thực địa (`test_outdoor`, 462 ảnh, 13 lớp)**: **61.90% Accuracy / 62.18% Macro-F1 / 61.86% Weighted F1** — toàn bộ **13/13 lớp** đều đạt F1 từ `37.29%` đến `78.87%` (trong đó lớp mới `Potato___healthy` đạt **70.42% F1**, `Tomato_YellowLeaf_Curl_Virus` **78.87%**, `Tomato_Leaf_Mold` và `Tomato_healthy` cùng đạt **77.42%**).
   - Giữ nguyên kích thước gọn (**14.86M params / 56.75 MB**) và tốc độ suy luận thời gian thực (**123.14 FPS** single-view; **~41 FPS** với 3-view TTA trên GPU T4).
2. **Vai trò bổ trợ của `VGG-CNN-SE (Mixed v2)`**:
   - Nếu mục tiêu là **thiết bị biên / di động hạn chế tài nguyên** và không dùng trọng số pretrained ngoài, `VGG-CNN-SE` là lựa chọn tối ưu trong nhóm train từ đầu: chỉ **4.88M params (18.67 MB)**, đạt **505.94 FPS**, PlantVillage **97.67%** và PlantDoc **38.98%**.
3. **Tổng kết chuỗi Ablation Study (6 thí nghiệm trên cùng họ VGG)**:
   - **Trộn dữ liệu `Mixed v2` + Tiền xử lý** (`+18.06%` Macro-F1 PlantDoc) → **Loại bỏ `FocalLoss(2.0)` gây nhiễu** (`-1.48%`) → **Cải tiến kiến trúc `SE + GAP`** (`+6.40%`, nhẹ hơn 5.34×) → **Transfer Learning `VGG16-BN` + 2-Stage Fine-Tuning** (`+17.70%`, lên `54.27%` PlantDoc / `99.55%` PlantVillage) → **Mở rộng dữ liệu `Mixed v3` + `Val Balanced F1` + `3-view TTA`** (đạt **`99.29%`** trên `test_plantvillage` và **`61.90%` Acc / `62.18%` Macro-F1** trên toàn bộ `test_outdoor` 462 ảnh, 13 lớp).
