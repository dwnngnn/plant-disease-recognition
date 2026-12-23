# Đánh giá Tiền xử lý `Raw` vs. `Processed_v2` và Kiểm thử ngoài miền trên PlantDoc

Tài liệu tổng hợp và phân tích đầy đủ kết quả thực nghiệm của kiến trúc cơ sở **`VGG-CNN`** (`4` Conv blocks + `Flatten -> Linear(50176, 512)`, **`26.087.695` tham số**, **`99,53 MB`**) trên:
1. **PlantVillage** *(trong miền, 15 lớp bệnh & lá khỏe — `14.436` train / `3.094` val / `3.094` test)*: so sánh `VGG-CNN (Raw)`, `VGG-CNN (Processed 1 - cũ)` và **`VGG-CNN (Processed_v2 - mới)`**.
2. **PlantDoc** *(ngoài miền / External Testing, `1.405` ảnh sạch thuộc `13/15` lớp; riêng tập `plantdoc_test` có `118` ảnh)*: kiểm thử khả năng tổng quát hóa thực tế của mô hình **`VGG-CNN (Processed_v2)`**.

---

## 1. Thiết lập Thực nghiệm & So sánh Cấu hình Tiền xử lý

Cả 3 lần chạy đều giữ nguyên kiến trúc **`VGG-CNN`**, hàm mất mát `CrossEntropyLoss()`, optimizer `Adam(lr=0.001, weight_decay=1e-3)`, `batch_size=64`, `epochs=30` và không dùng TTA:

| Tiêu chí | `VGG-CNN (Raw)` *(cũ)* | `VGG-CNN (Processed 1)` *(cũ)* | **`VGG-CNN (Processed_v2)` *(mới)*** |
| :--- | :--- | :--- | :--- |
| **Nguồn ảnh (`zip`)** | `data_splits_raw.zip` (`256×256`) | `data_splits_processed.zip` (`224×224`) | **`data_splits_processed_v2.zip` (`224×224`)** |
| **Xử lý ảnh tĩnh trên đĩa** | Không xử lý (ảnh sạch gốc) | Chỉ resize `224×224` + nén JPEG lần 2 | **RGB → Bilateral `(d=5, 15, 15)` → Unsharp Mask `(σ=1.0, amt=0.35)` → Resize `INTER_AREA` → JPEG `Q98 (subsampling=0)`** |
| **Module quản lý code** | Inline trong notebook | Inline trong notebook | Tách riêng tại **`src/preprocessing.py`** & **`src/prepare_processed_v2.py`** |
| **Chuẩn hóa (`Normalize`)** | ImageNet Mean/Std (`[0.485, 0.456, 0.406]`) | ImageNet Mean/Std (`[0.485, 0.456, 0.406]`) | **Train `processed_v2` Mean/Std (`[0.4591, 0.4753, 0.4114]`, `[0.1894, 0.1664, 0.2036]`)** |
| **Augmentation (chỉ Train)** | `TrivialAugmentWide(31)` | `TrivialAugmentWide(31)` | **`RandomResizedCrop(0.8–1.0)` + H/V Flip + `Rotation(20°)` + `ColorJitter(0.15, hue=0.02)` + `RandomErasing(p=0.2)`** |
| **Scheduler** | `ReduceLROnPlateau(patience=3)` | `ReduceLROnPlateau(patience=3)` *(kẹt LR)* | **`CosineAnnealingLR(T_max=30, eta_min=1e-6)`** |
| **Cố định seed** | Chỉ đặt trong hàm `train()` | Chỉ đặt trong hàm `train()` | **Khóa toàn cục `SEED = 42`** *(Python, NumPy, Torch, cuDNN, DataLoader, model init)* |

---

## 2. Bảng Tổng hợp Kết quả trên Tập Test PlantVillage (`3.094` ảnh)

| Chỉ số đánh giá | `Processed 1` *(cũ)* | `Raw` *(cũ)* | **`Processed_v2` *(mới)*** | `v2` vs. `Raw` | `v2` vs. `Processed 1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Best Train Accuracy** | 91,37% *(ep 29)* | 94,86% *(ep 28)* | **98,63%** *(ep 29)* | +3,77 điểm % | +7,26 điểm % |
| **Best Train Loss** | 0,2620 *(ep 29)* | 0,1661 *(ep 28)* | **0,0534** *(ep 29)* | -0,1127 | -0,2086 |
| **Best Val Accuracy** | 95,47% *(ep 27)* | 97,26% *(ep 25, 28)* | **97,83%** *(ep 29)* | **+0,57 điểm %** | **+2,36 điểm %** |
| **Best Val Loss** | 0,1323 *(ep 27)* | 0,0831 *(ep 30)* | **0,0701** *(ep 29)* | **-15,6%** | **-47,0%** |
| **Test Accuracy** | 95,44% | 97,16% | **97,71%** | **+0,55 điểm %** | **+2,27 điểm %** |
| **Tỷ lệ lỗi Test (`1 - Acc`)** | 4,56% *(~141 ảnh)* | 2,84% *(~88 ảnh)* | **2,29%** *(~71 ảnh)* | **-19,3% số lỗi** | **-49,6% số lỗi** |
| **Test Macro Precision** | 95,34% | 96,60% | **97,06%** | **+0,46 điểm %** | **+1,72 điểm %** |
| **Test Macro Recall** | 93,14% | 96,94% | **97,58%** | **+0,64 điểm %** | **+4,44 điểm %** |
| **Test Macro F1** | 93,95% | 96,70% | **97,29%** | **+0,59 điểm %** | **+3,34 điểm %** |
| **Test Weighted F1** | 95,38% | 97,12% | **97,70%** | **+0,58 điểm %** | **+2,32 điểm %** |

---

## 3. So sánh Chi tiết F1-Score theo 15 Lớp trên PlantVillage Test

| # | Lớp bệnh (`class_name`) | Support | `Processed 1` F1 | `Raw` F1 | **`Processed_v2` F1** | `v2` P / R | Δ (`v2` vs `Raw`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `Pepper__bell___Bacterial_spot` | 150 | 0,9554 | 0,9833 | **0,9934** | 0,9868 / 1,0000 | +0,0101 |
| 1 | `Pepper__bell___healthy` | 221 | 0,9842 | 0,9933 | **0,9955** | 0,9910 / 1,0000 | +0,0022 |
| 2 | `Potato___Early_blight` | 150 | 0,9737 | 0,9831 | **0,9901** | 0,9804 / 1,0000 | +0,0070 |
| 3 | `Potato___Late_blight` | 150 | 0,9216 | 0,9307 | **0,9508** | 0,9355 / 0,9667 | **+0,0201** |
| 4 | `Potato___healthy` | 23 | 0,8205 | **0,9388** | 0,9362 | 0,9167 / 0,9565 | -0,0026 *(+0,1157 vs P1)* |
| 5 | `Tomato_Bacterial_spot` | 319 | 0,9767 | 0,9843 | **0,9844** | 0,9783 / 0,9906 | +0,0001 |
| 6 | `Tomato_Early_blight` | 150 | 0,8478 | 0,8889 | **0,9658** | 0,9930 / 0,9400 | **+0,0769** *(+0,1180 vs P1)* |
| 7 | `Tomato_Late_blight` | 285 | 0,9326 | 0,9410 | **0,9551** | 0,9779 / 0,9333 | **+0,0141** |
| 8 | `Tomato_Leaf_Mold` | 143 | 0,9395 | 0,9691 | **0,9789** | 0,9858 / 0,9720 | +0,0098 |
| 9 | `Tomato_Septoria_leaf_spot` | 265 | 0,9557 | 0,9737 | **0,9925** | 0,9888 / 0,9962 | **+0,0188** |
| 10 | `Tomato_Spider_mites_Two_spotted_spider_mite` | 252 | 0,9577 | **0,9824** | 0,9742 | 0,9761 / 0,9722 | -0,0082 |
| 11 | `Tomato__Target_Spot` | 211 | 0,9241 | **0,9533** | 0,9443 | 0,9653 / 0,9242 | -0,0090 |
| 12 | `Tomato__Tomato_YellowLeaf__Curl_Virus` | 481 | 0,9866 | 0,9897 | **0,9937** | 0,9979 / 0,9896 | +0,0040 |
| 13 | `Tomato__Tomato_mosaic_virus` | 56 | 0,9444 | **1,0000** | 0,9739 | 0,9492 / 1,0000 | -0,0261 |
| 14 | `Tomato_healthy` | 238 | 0,9713 | **0,9937** | 0,9654 | 0,9368 / 0,9958 | -0,0283 |
| — | **Macro Avg** | **3.094** | 0,9395 | 0,9670 | **0,9729** | **0,9706 / 0,9758** | **+0,0059** |
| — | **Weighted Avg** | **3.094** | 0,9538 | 0,9712 | **0,9770** | **0,9774 / 0,9771** | **+0,0058** |

**Điểm nổi bật:**
- **10/15 lớp vượt trội hơn `Raw`** và **toàn bộ 15/15 lớp đều đạt F1 ≥ 93,62%** (không còn lớp nào bị tụt xuống vùng 82%–88% như 2 bản cũ).
- **`Tomato_Early_blight`** (lớp yếu nhất của `Raw` cũ): nhảy vọt từ `0,8889` lên **`0,9658`** (**+7,69 điểm %** so với `Raw`, **+11,80 điểm %** so với `Processed 1`).
- **`Potato___healthy`** (lớp ít mẫu nhất, 23 ảnh): phục hồi mạnh từ `0,8205` (`Processed 1`) lên **`0,9362`** (**+11,57 điểm %**), chỉ nhầm đúng 1/23 ảnh (`Recall = 95,65%`).

---

## 4. Phân tích Quá trình Huấn luyện & Lý do `Processed_v2` Vượt trội

### 4.1. Diễn tiến hội tụ của `VGG-CNN (Processed_v2)` (`training_history.csv`)

| Mốc Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Learning Rate (`LR`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Epoch 1 *(idx 0)* | 3,1961 | 46,62% | 1,5792 | 50,83% | `0,001000` |
| Epoch 15 *(idx 14)* | 0,1956 | 93,51% | 0,1433 | 94,90% | `0,000553` |
| Epoch 25 *(idx 24)* | 0,0685 | 97,93% | 0,0825 | 97,32% | `0,000096` |
| **Epoch 29 *(idx 28 — Best)*** | **0,0534** | **98,63%** | **0,0701** | **97,83%** | **`0,000012`** |
| Epoch 30 *(idx 29)* | 0,0544 | 98,52% | 0,0775 | 97,54% | `0,000004` |

- `LR` giảm đều và mượt theo hình cosine từ `0,001000` xuống `0,000004`, **khắc phục hoàn toàn lỗi kẹt LR** ở `Processed 1`.
- Khoảng cách `Train Acc – Val Acc` ở epoch tốt nhất chỉ **0,80 điểm %** (`98,63%` vs. `97,83%`) và `Val Loss` chạm đáy **`0,0701`** (thấp hơn `15,6%` so với `Raw` cũ và `47,0%` so với `Processed 1`), cho thấy mô hình hội tụ sâu và không overfitting.

### 4.2. Bốn yếu tố quyết định giúp `Processed_v2` thắng cả `Raw` lẫn `Processed 1`
1. **Xử lý ảnh bảo toàn biên & sắc độ:** `Bilateral Filter` giảm nhiễu nền nhưng giữ cạnh sắc nét; `Unsharp Mask` nhẹ (`0.35`) làm rõ đường viền đốm bệnh; `INTER_AREA` + JPEG `Q98 (subsampling=0)` triệt tiêu tình trạng mờ nhòe do nén JPEG lần 2 của `Processed 1`.
2. **Chuẩn hóa khớp phân bố dữ liệu thật:** `NORM_MEAN/STD` tính riêng trên `14.436` ảnh `train` sau `processed_v2` thay cho `ImageNet Mean/Std`.
3. **Augmentation giữ màu vết bệnh:** Thay `TrivialAugmentWide(31)` (có các phép biến màu mạnh dễ làm sai đặc trưng bệnh lá) bằng bộ biến đổi nhẹ nhàng (`RandomResizedCrop`, H/V Flip, `Rotation(20°)`, `ColorJitter` với `hue=0.02`, `RandomErasing`).
4. **Lịch giảm LR ổn định & tái lập được:** `CosineAnnealingLR` + khóa cố định `SEED = 42` toàn cục.

---

## 5. Kết quả Kiểm thử ngoài miền trên PlantDoc (`VGG-CNN Processed_v2`)

### 5.1. Thiết lập Kiểm thử
- **Tập dữ liệu:** `data/external/` (lọc chuẩn hóa từ PlantDoc Classification), gồm **`1.405` ảnh sạch thuộc `13/15` lớp** trùng khớp PlantVillage (thiếu 2 lớp `4: Potato___healthy` và `11: Tomato__Target_Spot`), đã kiểm tra 0 ảnh trùng MD5 với tập Train PlantVillage.
- **Quy trình suy luận:** Áp đúng `preprocess_image_v2(rgb, size=(224, 224))` + `Normalize(PROCESSED_V2_MEAN, PROCESSED_V2_STD)`, **không Augmentation**, đọc đúng `class_id` gốc `0..14` từ `external_test.csv` (không dùng `ImageFolder` để tránh lệch nhãn), tính `Macro P/R/F1` trên đúng **`13` lớp hiện diện**.

### 5.2. So sánh Trong miền (PlantVillage) vs. Ngoài miền (PlantDoc)

| Tập đánh giá | Số ảnh | Số lớp | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PlantVillage Test** *(trong miền)* | 3.094 | 15 | **97,71%** | **97,06%** | **97,58%** | **97,29%** | **97,70%** |
| **`plantdoc_test`** *(tập test gốc PlantDoc)* | 118 | 13 | **22,88%** | 30,56% | 22,22% | **18,70%** | 19,58% |
| **`plantdoc_all`** *(toàn bộ PlantDoc sạch)* | 1.405 | 13 | **12,46%** | 14,34% | 13,19% | **8,13%** | 8,77% |

*(Để tham chiếu: ngưỡng đoán ngẫu nhiên trên 15 lớp là `6,67%` và trên 13 lớp là `7,69%` → trên `plantdoc_test`, mô hình đạt cao hơn đoán ngẫu nhiên khoảng `3,4×` theo 15 lớp / `3,0×` theo 13 lớp.)*

### 5.3. Bảng Chi tiết 13 Lớp trên `plantdoc_all` (`1.405` ảnh)

| Lớp bệnh (`class_name`) | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Pepper__bell___Bacterial_spot` | 0,0894 | 0,3976 | 0,1460 | 83 |
| `Pepper__bell___healthy` | 0,1091 | 0,1429 | 0,1237 | 42 |
| `Potato___Early_blight` | 0,3125 | 0,0294 | 0,0538 | 170 |
| `Potato___Late_blight` | 0,2222 | 0,0096 | 0,0184 | 208 |
| `Tomato_Bacterial_spot` | 0,1429 | 0,0364 | 0,0580 | 110 |
| `Tomato_Early_blight` | 0,1300 | 0,3295 | 0,1865 | 88 |
| `Tomato_Late_blight` | 0,1169 | **0,5856** | **0,1949** | 111 |
| `Tomato_Leaf_Mold` | 0,0784 | 0,0440 | 0,0563 | 91 |
| `Tomato_Septoria_leaf_spot` | 0,1791 | 0,0769 | 0,1076 | 156 |
| `Tomato_Spider_mites_Two_spotted_spider_mite` | 0,0000 | 0,0000 | 0,0000 | 2 |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | **0,4839** | 0,0630 | 0,1115 | 238 |
| `Tomato__Tomato_mosaic_virus` | 0,0000 | 0,0000 | 0,0000 | 54 |
| `Tomato_healthy` | 0,0000 | 0,0000 | 0,0000 | 52 |
| **Accuracy (`n = 1.405`)** | — | — | **0,1246** | **1.405** |
| **Macro Avg (13 lớp)** | **0,1434** | **0,1319** | **0,0813** | **1.405** |
| **Weighted Avg (13 lớp)** | **0,2148** | **0,1246** | **0,0877** | **1.405** |

### 5.4. Phân tích Nguyên nhân Sụt giảm & Hạn chế
1. **Lệch miền dữ liệu nghiêm trọng (*Domain Shift*):**
   - PlantVillage chỉ chụp **1 lá đơn giữa khung hình trên nền xám đồng nhất** trong phòng thí nghiệm.
   - PlantDoc chụp **ngoài đồng ruộng thực tế** với nhiều lá chồng chéo, nền đất/cỏ, ánh nắng gắt và bóng đổ phức tạp.
2. **Thiên lệch dự đoán về nhóm bệnh có mảng tối/đốm đậm:**
   - Nền đất tối và bóng râm ngoài trời khiến mô hình dự đoán lệch mạnh sang `Tomato_Late_blight` (`Recall = 58,56%`), `Pepper__bell___Bacterial_spot` (`Recall = 39,76%`) và `Tomato_Early_blight` (`Recall = 32,95%`).
   - Ngược lại, lớp lá khỏe hoặc triệu chứng tinh tế như `Tomato_healthy` (`0/52`) và `Tomato__Tomato_mosaic_virus` (`0/54`) bị nhận nhầm hoàn toàn thành lá bệnh (`Recall = 0%`).
3. **Giới hạn của kiến trúc `VGG-CNN` train từ đầu & tiền xử lý cục bộ:**
   - Mạng không dùng trọng số pretrained ImageNet và chứa tầng `Flatten -> Linear(50176, 512)` phụ thuộc mạnh vào vị trí không gian của lá/nền.
   - Tiền xử lý `processed_v2` (Bilateral + Unsharp + Resize) nâng cao đáng kể chất lượng phân loại **trong cùng miền PlantVillage**, nhưng **không thể tách bỏ nền đồng ruộng phức tạp** ở PlantDoc.

---

## 6. Mở rộng Chống Domain Shift: Tách nền phía Test (Phần A) & `Background Randomization` lúc Train (Phần B)

Toàn bộ thực nghiệm đối chứng dưới đây được chạy thống nhất trong notebook **`vgg_cnn_domain_robustness.ipynb`** trên cùng kiến trúc **`VGG-CNN`**, cùng quy trình cache ảnh JPEG `quality=96` để đảm bảo so sánh công bằng 100% giữa tất cả 6 phương án.

### 6.1. Bảng Tổng hợp 6 Phương án trên PlantDoc (`13/15` lớp hiện diện)

| # | Phương án | Tập Train | Tốc độ tiền xử lý | `plantdoc_all` (`1.405`) Acc / Macro-F1 | `plantdoc_test` (`118`) Acc / Macro-F1 | `Tomato_healthy` F1 |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| 0 | `None (v2)` *(không tách nền)* | `Processed_v2` | **48,9 ms/ảnh** | 13,24% / 8,37% | 15,25% / 10,38% | 0,0312 |
| 1 | `GrabCut (no crop)` | `Processed_v2` | 736,9 ms/ảnh | 17,30% / 12,52% | 23,73% / 20,22% | 0,0000 |
| 2 | `GrabCut + Tight Crop` | `Processed_v2` | 772,5 ms/ảnh | 20,43% / 14,35% | 22,88% / 17,65% | 0,0000 |
| 3 | `rembg (u2net) + Tight Crop` | `Processed_v2` | 190,3 ms/ảnh | 18,58% / 12,48% | 20,34% / 15,43% | 0,0000 |
| 4 | **`BG-Rand Train + Test None (v2)`** | **`Processed_v2 + BG-Rand(p=0.7)`** | **48,9 ms/ảnh** | 21,49% / 15,58% | **29,66% / 23,90%** | 0,0000 |
| 5 | **`BG-Rand Train + rembg (u2net) + Crop`** | **`Processed_v2 + BG-Rand(p=0.7)`** | 190,3 ms/ảnh | **23,84% / 19,67%** | 26,27% / 21,43% | **0,1000** |

> **Lưu ý tính nhất quán số liệu:** Ở mục 5.2 (chạy suy luận trực tiếp trong RAM, chưa qua cache JPEG `q=96`), `None (v2)` trên tập nhỏ `118` ảnh `plantdoc_test` đạt `22,88%` (còn trên tập lớn `1.405` ảnh rất ổn định: `12,46%` vs `13,24%`). Do nhiều ảnh ngoài miền nằm sát ranh giới quyết định, chỉ lệch vài ảnh biên trên `n=118` đã tạo chênh ~7%. Vì vậy, khi so sánh chéo giữa các phương án tách nền & `BG-Rand`, **sử dụng bảng thống nhất 6 dòng phía trên**.

**Nhận xét chính:**
- **ROI Tight Crop** đẩy `GrabCut` trên `plantdoc_all` từ **`17,30% → 20,43%`** Acc (`+3,13%`) và Macro-F1 từ **`12,52% → 14,35%`**.
- **`rembg (u2net)`** trên GPU **nhanh gấp 4× `GrabCut`** (`190,3 ms` vs `772,5 ms/ảnh`).
- **`BG-Rand Train`** vượt trội rõ rệt việc chỉ tách nền lúc Test: không tách nền vẫn đạt **`29,66%` Acc / `23,90%` Macro-F1** trên `plantdoc_test` (**+14,41 điểm %** so với mốc `15,25%` cùng bảng); khi kết hợp thêm `rembg + Tight Crop`, `plantdoc_all` đạt đỉnh **`23,84%` Acc / `19,67%` Macro-F1 / `23,94%` Weighted-F1** (Macro-F1 tăng **2,35×** so với `8,37%`).

### 6.2. Kết quả Chi tiết Mô hình `VGG-CNN (BG-Rand)`

- **PlantVillage Test *(trong miền, `3.094` ảnh, 15 lớp)*:** Accuracy **`93,18%`** | Macro P/R/F1 **`92,33% / 91,23% / 91,53%`** | Weighted F1 **`93,10%`**.
- **`plantdoc_test` *(`118` ảnh, 13 lớp, không tách nền)*:** Accuracy **`29,66%`** | Macro P/R/F1 **`33,70% / 26,83% / 23,90%`** | Weighted F1 **`26,99%`**.
- **`plantdoc_test` *(`118` ảnh, 13 lớp, `rembg + Tight Crop`)*:** Accuracy **`26,27%`** | Macro P/R/F1 **`31,79% / 22,54% / 21,43%`** | Weighted F1 **`25,72%`**.
- **`plantdoc_all` *(`1.405` ảnh, 13 lớp, `rembg + Tight Crop`)*:** Accuracy **`23,84%`** | Macro P/R/F1 **`27,98% / 20,88% / 19,67%`** | Weighted F1 **`23,94%`**.

**Bảng chi tiết 13 lớp — `VGG-CNN (BG-Rand)` trên `plantdoc_all` (`1.405` ảnh, không tách nền):**

| Lớp bệnh (`class_name`) | Precision | Recall | F1-score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Pepper__bell___Bacterial_spot` | 0,1805 | 0,4458 | 0,2569 | 83 |
| `Pepper__bell___healthy` | 0,1923 | 0,2381 | 0,2128 | 42 |
| `Potato___Early_blight` | 0,2651 | 0,1294 | 0,1739 | 170 |
| `Potato___Late_blight` | 0,3115 | 0,0913 | 0,1413 | 208 |
| `Tomato_Bacterial_spot` | 0,0417 | 0,0273 | 0,0330 | 110 |
| `Tomato_Early_blight` | 0,1261 | 0,1591 | 0,1407 | 88 |
| `Tomato_Late_blight` | 0,1518 | **0,6306** | 0,2448 | 111 |
| `Tomato_Leaf_Mold` | 0,2308 | 0,0659 | 0,1026 | 91 |
| `Tomato_Septoria_leaf_spot` | 0,3113 | 0,5128 | **0,3874** | 156 |
| `Tomato_Spider_mites_Two_spotted_spider_mite` | 0,0000 | 0,0000 | 0,0000 | 2 |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | **0,7647** | 0,1639 | 0,2699 | 238 |
| `Tomato__Tomato_mosaic_virus` | 0,2000 | 0,0370 | 0,0625 | 54 |
| `Tomato_healthy` | 0,0000 | 0,0000 | 0,0000 | 52 |
| **Micro Avg** | **0,2166** | **0,2149** | **0,2158** | **1.405** |
| **Macro Avg (13 lớp)** | **0,2135** | **0,1924** | **0,1558** | **1.405** |
| **Weighted Avg (13 lớp)** | **0,3045** | **0,2149** | **0,1920** | **1.405** |

### 6.3. Phân tích Lỗi Chuyên sâu (*Error Analysis*)
1. **Lỗi mask `u2netp` cắt nhầm vết bệnh vàng/nâu hoại tử:**
   - Kiểm tra trực quan lưới 16 ảnh `b2_1_mask_bgrand_preview_16.png` phát hiện `u2netp` nhận nhầm vùng lá vàng/nâu cháy cạnh là nền và cắt bỏ mất (rõ nhất ở `Tomato_Early_blight` và `Tomato_Late_blight`).
   - Đối chiếu `pv_classification_report.txt` khớp hoàn toàn: `Tomato_Early_blight` trên PlantVillage tụt mạnh nhất (`0,9658 → 0,7687`, Recall `68,67%`), `Potato___Late_blight` (`0,9508 → 0,8858`) và `Tomato_Late_blight` (`0,9551 → 0,8877`) giảm ~6,5% F1, kéo theo Precision của `Tomato_healthy` giảm (`0,9368 → 0,8650`).
2. **Họa tiết nền DTD tần số cao làm mờ chưa đủ mạnh:**
   - Một số ảnh nền DTD nhân tạo (`ziczac`, `sọc đen-trắng`, `chấm bi`) sau khi làm mờ kernel `3–7` vẫn còn biên sắc gắt, gây nhiễu các tầng Conv đầu tiên của `VGG-CNN`.
3. **Chưa hội tụ hết ở Epoch 30 (*Underfitting* nhẹ):**
   - Trong `training_history.csv`, ở 4 epoch cuối `Val Loss` vẫn đang giảm dốc liên tục (`0,2178 → 0,1963 → 0,1912 → 0,1787`) và `Train Acc (91,98%) < Val Acc (93,81%)`. Do đó `CosineAnnealingLR(T_max=30)` đã hạ LR về gần `0` (`3,7e-6`) khi mô hình vẫn đang học dở với tập Train khó hơn.
4. **Tỷ lệ đoán tràn sang 2 lớp vắng mặt cực thấp:**
   - Từ `micro P = 0,2166` vs `micro R = 0,2149`, tỷ lệ dự đoán rơi ra ngoài 13 lớp hiện diện (`Potato___healthy`, `Tomato__Target_Spot`) chỉ khoảng **`~0,8%`**.

---

## 7. Kết luận Tổng thể & Hướng Phát triển

1. **Trong miền PlantVillage (`3.094` ảnh Test):** **`Processed_v2`** (lọc giữ biên + làm rõ viền bệnh + chuẩn hóa & Augmentation bảo toàn màu lá + `CosineAnnealingLR`) đạt đỉnh **`97,71%` Accuracy / `97,29%` Macro-F1** (`Best Val Loss = 0,0701`), giảm **19,3%** số lỗi so với `Raw` cũ và **49,6%** so với `Processed 1` cũ.
2. **Ngoài miền PlantDoc (`13/15` lớp):**
   - Tách nền phía Test (`GrabCut + Tight Crop` / `rembg + Tight Crop`) cải thiện rõ nhưng còn giới hạn ở ảnh nền phức tạp.
   - Kết hợp **`Background Randomization` lúc Train** đẩy `plantdoc_test` lên **`29,66%` Acc / `23,90%` Macro-F1** (không tách nền lúc test) và `plantdoc_all` lên **`23,84%` Acc / `19,67%` Macro-F1** (**gấp 2,35×** mốc `8,37%`, `Tomato_healthy` thoát `0,0000 → 0,1000`).
3. **Ba nâng cấp gọn cho giai đoạn tiếp theo (Transfer Learning / Pretrained Backbone):**
   - Thay `u2netp` bằng **`u2net` bản đầy đủ** hoặc **`isnet-general-use`** để bảo toàn tuyệt đối vùng lá vàng/nâu hoại tử (không cần union thêm ngưỡng `S` thủ công).
   - **Lọc bỏ thư mục họa tiết nhân tạo của DTD** (`striped`, `zigzags`, `polka-dotted`, `grid`, `chequered`…) và tăng `GaussianBlur` lên kernel **`11×11 – 15×15`** để tạo xóa phông tự nhiên giống đồng ruộng.
   - Chuyển sang **Pretrained Backbone** (`ResNet18 / EfficientNet / ConvNeXt-Tiny`, `norm_mode="imagenet"`) kết hợp **fine-tune `plantdoc_train`** — hoặc tăng `epochs = 50` nếu train `VGG-CNN` từ đầu.
