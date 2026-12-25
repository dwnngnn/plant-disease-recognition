# So sánh Chi tiết Toàn bộ Quá trình Cải tiến: `PV Raw` → `Mixed v2` → `Bal + Focal` → `VGG-CNN-SE` → `VGG16-BN TL`

Tài liệu tổng hợp **đầy đủ mọi thay đổi về dữ liệu, tiền xử lý ảnh, hàm mất mát, kiến trúc mạng, chiến lược huấn luyện và kết quả thực nghiệm đối chiếu** trên 5 mô hình theo tiến trình cải tiến:
1. **`VGG-CNN (PV Raw)`** — [vgg_cnn_raw.ipynb](./vgg_cnn_raw.ipynb) *(Baseline thuần PlantVillage gốc, train từ đầu, 26.09M params)*
2. **`VGG-CNN (Mixed v2)`** — [vgg_cnn_mixed_v2.ipynb](./vgg_cnn_mixed_v2.ipynb) *(Trộn đa miền `PV + PD` + pipeline `src/preprocessing.py`, 26.09M params)*
3. **`VGG-CNN (Bal + Focal)`** — [vgg_cnn_mixed_v2_bal_focal.ipynb](./vgg_cnn_mixed_v2_bal_focal.ipynb) *(Thử nghiệm cân bằng `1/sqrt` & `FocalLoss(2.0)` — Ablation âm tính, 26.09M params)*
4. **`VGG-CNN-SE (Mixed v2)`** — [vgg_cnn_se_mixed_v2_bal_focal.ipynb](./vgg_cnn_se_mixed_v2_bal_focal.ipynb) *(Cải tiến kiến trúc train từ đầu: 5-block Double Conv + SE-Block + GAP + Label Smoothing + AMP FP16, **4.88M params**)*
5. **`VGG16-BN TL (Mixed v2)`** — [vgg16_tl_mixed_v2.ipynb](./vgg16_tl_mixed_v2.ipynb) *(**Transfer Learning** `VGG16-BN` pretrained ImageNet + GAP head gọn + **Fine-Tuning 2 giai đoạn** + AMP FP16, **14.86M params**)*

---

## 1. Bảng So sánh Đầy đủ Mọi Thay đổi giữa 5 Phiên bản

| Nhóm thay đổi | 1. `VGG-CNN (PV Raw)` | 2. `VGG-CNN (Mixed v2)` | 3. `VGG-CNN (Bal + Focal)` | 4. `VGG-CNN-SE (Mixed v2)` | 5. `VGG16-BN TL (Mixed v2)` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **File dữ liệu (`.zip`)** | `data_splits_raw.zip` | `data_splits_mixed_v2.zip` | `data_splits_mixed_v2.zip` | `data_splits_mixed_v2.zip` | `data_splits_mixed_v2.zip` |
| **Thành phần tập Train** | **14.436 ảnh** (100% PV) | **15.530 ảnh** (`14.436` PV + `1.094` PD, `PD:PV ≈ 1:13.2`) | Giống `#2` | Giống `#2` | Giống `#2` |
| **Tiền xử lý ảnh số (Offline)** | Chưa qua lọc | `preprocess_image_v2`: **`Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224)`** | Giống `#2` | Giống `#2` | Giống `#2` |
| **Chuẩn hóa (`Normalize`)** | ImageNet | `norm_mode="mixed_v2"` | `norm_mode="mixed_v2"` | `norm_mode="mixed_v2"` | **`norm_mode="imagenet"`** *(khớp trọng số pretrained)* |
| **Data Augmentation** | `TrivialAugmentWide(31)` | `build_torchvision_transforms` (`RRC`, `Flip`, `Rot 20°`, `ColorJitter`, `RandomErasing`) | Giống `#2` | Giống `#2` | Giống `#2` |
| **Lấy mẫu (`Sampler`)** | `shuffle=True` | `build_mixed_domain_sampler(plantdoc_weight=4.0)` (~23.3% PD/batch) | `(5.0 nếu PD) / sqrt(class_count)` | `plantdoc_weight=4.0` *(bỏ `1/sqrt`)* | `plantdoc_weight=4.0` |
| **Hàm mất mát (Loss)** | `CrossEntropyLoss()` | `CrossEntropyLoss()` | `FocalLoss(gamma=2.0)` | `CrossEntropyLoss(label_smoothing=0.05)` | `CrossEntropyLoss(label_smoothing=0.05)` |
| **Kiến trúc & Trọng số** | `VGG_CNN` 4-block (từ đầu, **26.09M**) | Giống `#1` | Giống `#1` | **`VGG_CNN_SE`** 5-block Double Conv + SE + GAP (từ đầu, **4.88M**) | **`VGG16-BN` pretrained ImageNet** + GAP head gọn (**14.86M**) |
| **Chiến lược Train** | `Adam(1e-3, wd=1e-3)`, `Plateau(0.1, p=3)`, 30 ep | Giống `#1` | Giống `#1` | `Adam(1e-3)`, `Plateau(0.5, p=3)`, 40 ep (`p=7`), **AMP FP16** | **2-Stage Fine-Tuning** (`AdamW` + AMP): **GĐ 1** đóng băng backbone 5 ep (`1e-3`); **GĐ 2** mở băng 25 ep (**Differential LR `1e-4 / 5e-4`**) |
| **Thư mục đầu ra (Drive)** | `outputs/vgg-cnn-raw/` | `outputs/vgg-cnn-mixed-v2/` | `outputs/vgg-cnn-mixed-v2-bal-focal/` | `outputs/vgg-cnn-se-mixed-v2/` | `outputs/vgg16-tl-mixed-v2/` |

---

## 2. Lý giải Tiến trình Cải tiến qua Từng Giai đoạn

1. **GĐ 1 (`PV Raw` → `Mixed v2`) — Khắc phục Domain Shift từ dữ liệu**: Trộn thêm `1.094` ảnh thực địa PlantDoc vào Train, áp dụng `preprocess_image_v2` và `WeightedRandomSampler(plantdoc_weight=4.0)` → Macro-F1 trên PlantDoc tăng **2.49×** (`12.11% → 30.17%`).
2. **GĐ 2 (`Mixed v2` → `Bal + Focal`) — Ablation âm tính**: Tăng `PLANTDOC_WEIGHT=5.0` + `1/sqrt(class_count)` + `FocalLoss(2.0)` khiến cả PlantVillage (`-3.75%`) và PlantDoc Macro-F1 (`-1.48%`) đều giảm do gradient bị kéo lệch vào nền nhiễu nặng → **loại bỏ**.
3. **GĐ 3 (`Mixed v2` → `VGG-CNN-SE`) — Cải tiến kiến trúc train từ đầu**: Nâng lên 5 block Double Conv + `SEBlock` (tập trung kênh vết bệnh, ức chế kênh nền) + `GAP` + `Label Smoothing 0.05` → giảm tham số **5.34×** (`4.88M`), vượt cả `PV Raw` trên PlantVillage (`97.67%`) và đẩy PlantDoc lên `38.98% Acc / 36.57% Macro-F1` (xóa sạch lớp F1 = 0%).
4. **GĐ 4 (`VGG-CNN-SE` → `VGG16-BN TL`) — Transfer Learning + Fine-Tuning 2 giai đoạn**:
   - Do PlantDoc chỉ có `1.094` ảnh train thực địa, mạng train từ đầu vẫn bị giới hạn khả năng tổng quát hóa nền tự nhiên.
   - Kế thừa backbone **`VGG16-BN` pretrained ImageNet** (1,2 triệu ảnh tự nhiên), thay cụm FC gốc 119M tham số bằng GAP head gọn (`14.86M`), chuẩn hóa theo `norm_mode="imagenet"`, và train 2 giai đoạn (GĐ 1 ổn định head 5 epoch → Val Acc `85.58%`; GĐ 2 mở băng Differential LR → Val Acc bật ngay lên `95.49%` ở epoch 6 và đạt đỉnh **`97.81%`** ở epoch 29).

---

## 3. Kết quả Thực nghiệm Đối chiếu

### 3.1. Bảng Tổng hợp Các Độ đo Chính

| Chỉ số đánh giá | 1. `VGG-CNN (PV Raw)` | 2. `VGG-CNN (Mixed v2)` | 3. `VGG-CNN (Bal + Focal)` | 4. `VGG-CNN-SE (Mixed v2)` | 5. `VGG16-BN TL (Mixed v2)` | Tăng trưởng (`#5` vs `#1` / `#4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Số Epoch chạy** | 30 / 30 | 30 / 30 | 30 / 30 | 36 / 40 *(Early Stop)* | **30 / 30** *(5 + 25)* | — |
| **Best Val Accuracy (%)** | 97.26% *(Val PV)* | 93.07% *(Val Mixed)* | 89.68% *(Val Mixed)* | 95.50% *(Val Mixed)* | **97.81%** *(Val Mixed)* | **+2.31%** vs `#4` |
| **Test PlantVillage — Accuracy (%)** | 97.16% | 95.44% | 91.69% | 97.67% | **99.55%** *(sai 14/3.094 ảnh)* | **+2.39%** / **+1.88%** |
| **Test PlantVillage — Macro P / R / F1 (%)** | 96.60 / 96.94 / 96.70% | 95.33 / 94.75 / 94.95% | 91.67 / 91.76 / 91.55% | 97.70 / 97.21 / 97.42% | **99.64 / 99.52 / 99.58%** | **+2.88%** / **+2.16%** F1 |
| **Test PlantVillage — Weighted F1 (%)** | 97.12% | 95.41% | 91.73% | 97.66% | **99.55%** | **+2.43%** / **+1.89%** |
| **Test PlantDoc — Accuracy (%)** | 18.65% *(1.405 ảnh)* | 32.20% *(118 ảnh)* | 33.05% *(118 ảnh)* | 38.98% *(118 ảnh)* | **55.93%** *(118 ảnh)* | **3.00×** Raw / **+16.95%** vs `#4` |
| **Test PlantDoc — Macro Precision (%)** | 15.45% | 33.86% | 30.25% | 49.85% | **59.00%** | **3.82×** Raw / **+9.15%** vs `#4` |
| **Test PlantDoc — Macro Recall (%)** | 16.24% | 28.96% | 29.79% | 36.07% | **54.67%** | **3.37×** Raw / **+18.60%** vs `#4` |
| **Test PlantDoc — Macro F1 (%)** | 12.11% | 30.17% | 28.69% | 36.57% | **54.27%** | **4.48×** Raw / **+17.70%** vs `#4` |
| **Test PlantDoc — Weighted F1 (%)** | 16.38% | 33.23% | 31.76% | 39.40% | **55.80%** | **3.41×** Raw / **+16.40%** vs `#4` |
| **Số lớp F1 = 0% trên PlantDoc** | 3 / 13 lớp | 2 / 12 lớp | 3 / 12 lớp | **0 / 12 lớp** | **0 / 12 lớp** *(min F1 = 32.0%)* | Toàn bộ ≥ 32% |
| **Tốc độ suy luận (GPU T4, `bs=1`)** | 650.73 FPS (`1.54 ms`) | **825.75 FPS** (`1.21 ms`) | 812.30 FPS (`1.23 ms`) | 505.94 FPS (`1.98 ms`) | 125.59 FPS (`7.96 ms`) | Vẫn real-time (>125 FPS) |
| **Tổng tham số / Kích thước `.pth`** | 26.09M / 99.53 MB | 26.09M / 99.53 MB | 26.09M / 99.53 MB | **4.88M / 18.67 MB** | 14.86M / 56.75 MB | Nhẹ hơn 1.76× so với `#1` |

### 3.2. Chi tiết F1-score theo Từng Lớp trên PlantDoc (cả 5 mô hình)

| Lớp bệnh | `PV Raw`* | Support (`test_pd`) | `Mixed v2` | `Bal + Focal` | `VGG-CNN-SE` | `VGG16-BN TL` | Chênh lệch (`TL` vs `SE`) |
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

## 4. Kết luận & Khuyến nghị Lựa chọn Mô hình

1. **`VGG16-BN TL (Mixed v2)` là mô hình tốt nhất toàn diện về độ chính xác trên cả 2 miền**:
   - **PlantVillage gần như tuyệt đối**: **99.55% Accuracy / 99.58% Macro-F1** (chỉ sai 14/3.094 ảnh; 5/15 lớp đạt **100.00% F1**).
   - **Bước nhảy vượt trội trên thực địa PlantDoc**: Accuracy đạt **55.93%** (gấp **3.00×** `PV Raw`, vượt `+16.95%` so với `VGG-CNN-SE`), Macro-F1 đạt **54.27%** (gấp **4.48×** `PV Raw`, vượt `+17.70%` so với `VGG-CNN-SE`). **Toàn bộ 12/12 lớp** đều đạt F1 từ `32.00%` đến `90.91%` (đứng nhất hoặc đồng hạng nhất trên 12/12 lớp).
   - Vẫn giữ kích thước hợp lý (**14.86M params / 56.75 MB**, nhẹ hơn `VGG_CNN` baseline 1.76×) và tốc độ thời gian thực (**125.59 FPS**, `7.96 ms/ảnh`).
2. **Vai trò bổ trợ của `VGG-CNN-SE (Mixed v2)`**:
   - Nếu mục tiêu triển khai trên **thiết bị biên / di động hạn chế tài nguyên** hoặc ưu tiên tốc độ cực cao và không phụ thuộc trọng số pretrained ngoài, `VGG-CNN-SE` là lựa chọn tối ưu nhất trong nhóm train từ đầu: chỉ **4.88M params (18.67 MB)**, đạt **505.94 FPS**, PlantVillage **97.67%** và PlantDoc **38.98%**.
3. **Tổng kết giá trị thực nghiệm (Ablation Study)**:
   - Chuỗi 5 thí nghiệm đã định lượng rõ ràng đóng góp của từng yếu tố trên cùng họ kiến trúc VGG: **Trộn dữ liệu + Tiền xử lý** (`+18.06%` Macro-F1 PlantDoc) → **Loại bỏ FocalLoss(2.0) gây nhiễu** (`-1.48%`) → **Cải tiến kiến trúc SE + GAP** (`+6.40%`, nhẹ hơn 5.34×) → **Transfer Learning + 2-Stage Fine-Tuning** (`+17.70%`, chạm mốc **54.27% Macro-F1** thực địa và **99.55%** phòng lab).
