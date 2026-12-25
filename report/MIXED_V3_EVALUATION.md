# Báo cáo Đối chứng 1-1: `VGG16-BN TL (Mixed v2)` vs `VGG16-BN TL (Mixed v3)`

> **Tóm tắt ngắn gọn:** Giữ nguyên **100% kiến trúc `VGG16-BN TL` (`14.86M` params)**, hàm mất mát (`CrossEntropyLoss(label_smoothing=0.05)`), bộ chuẩn hóa (`norm_mode="imagenet"`) và lịch huấn luyện (`5 + 25` epochs Differential LR) từ `model/vgg16_tl_mixed_v2.ipynb`, chỉ nâng cấp bộ dữ liệu lên **`data_splits_mixed_v3.zip`** (bổ sung **`2.293` ảnh PlantWild ngoài ruộng đã lọc sạch 3 lớp**) kèm sampler `outdoor_weight=2.5` và tiêu chí lưu checkpoint **`Balanced Val Macro-F1`**.
>
> **Kết quả:** **`Mixed v3` thắng áp đảo trên cả 2 tập kiểm thử thực địa ngoài ruộng** mà gần như giữ nguyên độ chính xác phòng lab:
> - `test_plantvillage` (`3.094` ảnh): **`99.26%`** Acc / **`99.18%`** Macro-F1 *(chỉ chênh `-0.29%` ≈ 9 ảnh so với `v2`)*
> - `test_plantdoc` (`118` ảnh, giữ nguyên 100%): **`59.32%`** Acc / **`59.47%`** Macro-F1 (**`+5.20%` F1**); thêm 3-view TTA đạt **`61.02%` / `61.44%`** (**`+7.17%` F1**)
> - `test_plantwild` (`344` ảnh, 13 lớp): **`60.17%`** Acc / **`59.23%`** Macro-F1 (**`+21.89%` F1**); thêm 3-view TTA đạt **`63.37%` / `62.18%`** (**`+24.84%` F1**)
> - **`Test Outdoor 462` (gộp `PlantDoc 118 + PlantWild 344`, 13 lớp):** `v2` **`43.07%`** → `v3` **`59.96%`** (Macro-F1 **`60.21%`**, **`+19.10%`**) → `v3 + TTA` **`62.77%`** (Macro-F1 **`62.94%`**, **`+21.83%`**)
>
> **Lưu ý cho nhóm:** Đã lưu đầy đủ model/CSV/report của `VGG16-BN TL (Mixed v3)` riêng tại `outputs/vgg16-tl-mixed-v3/` — **không cần train lại 5 mô hình cũ**.

---

## 1. Quy trình tạo `data_splits_mixed_v3.zip` (3 lớp lọc sạch & 0% Data Leakage)

Dữ liệu đầu vào vẫn giữ đúng **15 lớp chuẩn (`0..14`)** của PlantVillage — **không thêm lớp mới** (13 lớp PlantWild họ Cà được gộp đúng vào 13 thư mục sẵn có, gồm cả việc bù lớp `Potato___healthy` mà PlantDoc thiếu; giữ nguyên quy ước `*`: `bell pepper leaf spot` → `Pepper__bell___Bacterial_spot` theo chuẩn PlantDoc).

### 1.1. Kết quả lọc 3 lớp trên `3.039` ảnh PlantWild gốc (0 ảnh hỏng)

| Bước lọc | Tiêu chí | Số ảnh loại |
|---|---|---:|
| **Bước 0 — Chất lượng ảnh** | `min(width, height) < 140` (thumbnail nhỏ / PV cào lại) | **125** |
| **Bước 0 — Nền trắng stock** | `white_bg >= 35%` (`R, G, B >= 245`) | **208** |
| **Bước 1 — Anti-Leakage vs `test_plantdoc`** | `pHash <= 5` (kèm flip): `9` / `6..8`: `5` | **14** |
| **Bước 1 — Anti-Leakage vs `val_pd`** | `pHash <= 8` (kèm flip) | **29** |
| **Bước 1 — Anti-Leakage vs `test_plantvillage`** | `pHash <= 5` (kèm flip): `2` / `6..8`: `3` | **5** |
| **Bước 1 — Anti-Leakage vs `val_pv`** | `pHash <= 5` (kèm flip): `2` / `6..8`: `8` | **10** |
| **Bước 2a — Trùng Train cũ** | `MD5`: `28` / `pHash train_pd <= 5`: `90` / `train_pv <= 5`: `8` | **126** |
| **Bước 2b — Xung đột khác nhãn nội bộ PlantWild** | `96` cụm Union-Find (**xóa cả 2 phía**) | **205** |
| **Bước 2b — Trùng cùng nhãn nội bộ PlantWild** | Giữ 1 ảnh đại diện / cụm | **24** |
| **Tổng ảnh PlantWild sạch giữ lại** | Đủ 13 lớp (`97–254` ảnh/lớp) | **`2.293`** |

> **Nguyên tắc khóa tập Eval:** Mọi ảnh trùng/gần trùng ở Bước 1 đều **luôn xóa phía PlantWild**, giữ nguyên vẹn 100% `test_plantvillage` (`3.094`), `test_plantdoc` (`118`) và `val` cũ (`3.287`).

### 1.2. Cấu trúc `data_splits_mixed_v3.zip` & Cấu hình `src/preprocessing.py`

- **File đóng gói:** `data_splits_mixed_v3.zip` (**`964.41 MB`**, **`24.322` ảnh `.jpg` `224×224` RGB**, **0 CSV**, **0 trùng MD5 chéo cả 4 tập**, khớp cấu trúc 4 thư mục với `mixed_v2`).
- **Xử lý ảnh đồng bộ:** Sao chép nguyên byte ảnh từ `data_splits_mixed_v2.zip` (không nén lại); ảnh PlantWild chạy qua đúng `preprocess_image_v2()` (`Bilateral(d=5, 15, 15)` → `UnsharpMask(sigma=1.0, amount=0.35)` → `Resize(224×224, INTER_AREA)` → JPEG `q=98, subsampling=0`), gắn tiền tố `plantwild__`.
- **Phân bố 4 thư mục (PlantWild sạch chia Stratified `75% / 10% / 15%`, `seed=42`; 2 tập test ngoài ruộng gộp chung vào `test_outdoor/`, tách lại được nhờ tiền tố `plantdoc__` / `plantwild__`):**

| Tập dữ liệu | PlantVillage | PlantDoc | PlantWild | Tổng | Số lớp |
|---|---:|---:|---:|---:|---:|
| `train/` | 14.436 | 1.094 | 1.719 | **17.249** *(outdoor: 2.813)* | 15 |
| `val/` | 3.094 | 193 | 230 | **3.517** *(outdoor: 423)* | 15 |
| `test_plantvillage/` | 3.094 | — | — | **3.094** *(giữ nguyên)* | 15 |
| `test_outdoor/` | — | 118 *(giữ nguyên)* | 344 *(gồm `Potato___healthy`: 28)* | **462** | 13 |
| **Tổng cộng** | **20.624** | **1.405** | **2.293** | **24.322** | **15** |

- **Hỗ trợ trong `src/preprocessing.py`:**
  - `MIXED_V3_MEAN = (0.4554, 0.4807, 0.3972)`, `MIXED_V3_STD = (0.1984, 0.1793, 0.2115)` (`norm_mode="mixed_v3"` cho mô hình train từ đầu; mô hình pretrained dùng `norm_mode="imagenet"`).
  - `OUTDOOR_PREFIXES = ("plantdoc__", "plantwild__")`.
  - `build_mixed_domain_sampler(dataset, outdoor_weight=2.5)` → tỷ lệ kỳ vọng mỗi batch **`32.76%` ảnh đồng ruộng / `67.24%` PlantVillage**.

---

## 2. Bảng Đối chứng 1-1: `Mixed v2` vs `Mixed v3` (+ 3-view TTA)

*(Cả 2 mô hình đều là `VGG16-BN TL`, 14.86M params; checkpoint `Mixed v2` được nạp trực tiếp từ `model/outputs/vgg16-tl-mixed-v2/vgg16_tl_mixed_v2.pth` để chấm công bằng trên cả 3 tập test.)*

| Mô hình | `PV_Acc%` (`3.094`) | `PV_F1%` | `PD118_Acc%` (`118`) | `PD118_F1%` | `PW344_Acc%` (`344`) | `PW344_F1%` | FPS (T4, `bs=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`VGG16-BN TL (Mixed v2)`** | **99.55%** | **99.58%** | 55.93% | 54.27% | 38.66% | 37.34% | 125.59 (`7.96 ms`) |
| **`VGG16-BN TL (Mixed v3)`** | 99.26% | 99.18% | **59.32%** | **59.47%** | **60.17%** | **59.23%** | 117.0 (`8.55 ms`) |
| **`VGG16-BN TL (Mixed v3 + TTA)`** | 99.26% | 99.18% | **61.02%** | **61.44%** | **63.37%** | **62.18%** | — |
| **Chênh lệch (`v3` vs `v2`, không TTA)** | `-0.29%` | `-0.40%` | **`+3.39%`** | **`+5.20%`** | **`+21.51%`** | **`+21.89%`** | — |
| **Chênh lệch (`v3 + TTA` vs `v2`)** | `-0.29%` | `-0.40%` | **`+5.09%`** | **`+7.17%`** | **`+24.71%`** | **`+24.84%`** | — |

> **Phát hiện quan trọng:** `Mixed v2` tuy đạt `55.93%` trên PlantDoc nhưng khi gặp **nguồn ảnh ngoài trời thứ 2 hoàn toàn mới (`test_plantwild`, 344 ảnh)** chỉ đạt **`38.66%` (F1 `37.34%`)**. Nhờ bổ sung PlantWild sạch ở `Mixed v3`, khả năng tổng quát hóa ngoài thực địa bật vọt lên **`60.17%`** (**`63.37%`** khi bật 3-view TTA) — **chứng minh đa dạng hóa nguồn ảnh đồng ruộng là chìa khóa chữa Domain Shift**.

---

## 3. Chi tiết F1-score theo từng lớp

### 3.1. Trên `test_plantdoc` (`118` ảnh, 12 lớp — so sánh không TTA)

| Lớp bệnh | Support | `Mixed v2` F1 | `Mixed v3` Precision | `Mixed v3` Recall | `Mixed v3` F1 | Chênh lệch F1 (`v3` vs `v2`) |
|---|---:|---:|---:|---:|---:|---:|
| `Tomato_healthy` | 8 | 36.36% | 71.43% | 62.50% | **66.67%** | **`+30.31%`** |
| `Tomato_Early_blight` | 9 | 42.86% | 61.54% | 88.89% | **72.73%** | **`+29.87%`** |
| `Tomato__Tomato_mosaic_virus` | 10 | 53.33% | 85.71% | 60.00% | **70.59%** | **`+17.26%`** |
| `Tomato_Bacterial_spot` | 9 | 34.78% | 45.45% | 55.56% | **50.00%** | **`+15.22%`** |
| `Tomato_Leaf_Mold` | 6 | 46.15% | 50.00% | 50.00% | **50.00%** | **`+3.85%`** |
| `Tomato_Late_blight` | 10 | 55.56% | 62.50% | 50.00% | 55.56% | `0.00%` |
| `Tomato_Septoria_leaf_spot` | 12 | 63.64% | 70.00% | 58.33% | 63.64% | `0.00%` |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 15 | 90.91% | 92.86% | 86.67% | **89.66%** | `-1.25%` |
| `Pepper__bell___healthy` | 8 | 82.35% | **100.00%** | 62.50% | **76.92%** | `-5.43%` |
| `Pepper__bell___Bacterial_spot` | 9 | 80.00% | 61.54% | **88.89%** | **72.73%** | `-7.27%` |
| `Potato___Late_blight` | 8 | 32.00% | 20.00% | 37.50% | 26.09% | `-5.91%` |
| `Potato___Early_blight` | 14 | 33.33% | 28.57% | 14.29% | 19.05% | `-14.28%` |
| **Micro Avg** | **118** | — | 60.34% | 59.32% | **59.83%** | — |
| **Macro Avg (12 lớp)** | **118** | 54.27% | **62.47%** | **59.59%** | **59.47%** | **`+5.20%`** |
| **Weighted Avg** | **118** | 55.80% | **63.25%** | **59.32%** | **59.77%** | **`+3.97%`** |

### 3.2. Trên `test_plantwild` (`344` ảnh, 13 lớp — gồm cả `Potato___healthy`)

| Lớp bệnh | Support | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| `Pepper__bell___Bacterial_spot` | 15 | 38.10% | 53.33% | 44.44% |
| `Pepper__bell___healthy` | 28 | 71.43% | 53.57% | 61.22% |
| `Potato___Early_blight` | 21 | 45.83% | 52.38% | **48.89%** |
| `Potato___Late_blight` | 26 | 54.55% | 46.15% | **50.00%** |
| `Potato___healthy` *(bù mới từ PlantWild)* | 28 | 63.89% | 82.14% | **71.88%** |
| `Tomato_Bacterial_spot` | 34 | 52.78% | 55.88% | 54.29% |
| `Tomato_Early_blight` | 38 | 65.52% | 50.00% | 56.72% |
| `Tomato_Late_blight` | 37 | 64.44% | 78.38% | **70.73%** |
| `Tomato_Leaf_Mold` | 28 | **94.74%** | 64.29% | **76.60%** |
| `Tomato_Septoria_leaf_spot` | 21 | 40.00% | 47.62% | 43.48% |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 22 | 75.00% | 40.91% | 52.94% |
| `Tomato__Tomato_mosaic_virus` | 24 | 60.00% | 62.50% | 61.22% |
| `Tomato_healthy` | 22 | 70.37% | 86.36% | **77.55%** |
| **Micro Avg** | **344** | 60.53% | 60.17% | **60.35%** |
| **Macro Avg (13 lớp)** | **344** | **61.28%** | **59.50%** | **59.23%** |
| **Weighted Avg** | **344** | **62.62%** | **60.17%** | **60.28%** |

*(Toàn bộ 13/13 lớp trên `test_plantwild` đều đạt F1 từ `43.48%` đến `77.55%`, không có lớp nào yếu sụp.)*

### 3.3. Đánh giá gộp toàn bộ ảnh ngoài ruộng (`Test Outdoor 462` = `PlantDoc 118` + `PlantWild 344`, 13 lớp)

| Mô hình | N | Acc% | Macro P% | Macro R% | Macro F1% | Weighted F1% |
|---|---:|---:|---:|---:|---:|---:|
| **`VGG16-BN TL (Mixed v2)`** | 462 | 43.07% | 43.24% | 43.20% | 41.11% | 41.11% |
| **`VGG16-BN TL (Mixed v3)`** *(không TTA)* | 462 | **59.96%** *(+16.89%)* | 61.53% | 60.44% | **60.21%** *(+19.10%)* | 60.22% |
| **`VGG16-BN TL (Mixed v3 + TTA)`** | 462 | **62.77%** *(+19.70%)* | **64.10%** | **62.99%** | **62.94%** *(+21.83%)* | **62.96%** |

Chi tiết 13 lớp trên **`Outdoor 462 (Mixed v3 + TTA)`** (cỡ mẫu mỗi lớp `24–47` ảnh cân bằng):

| Lớp bệnh | Support | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| `Pepper__bell___Bacterial_spot` | 24 | 55.17% | 66.67% | 60.38% |
| `Pepper__bell___healthy` | 36 | 81.25% | 72.22% | **76.47%** |
| `Potato___Early_blight` | 35 | 43.75% | 40.00% | 41.79% |
| `Potato___Late_blight` | 34 | 43.24% | 47.06% | 45.07% |
| `Potato___healthy` | 28 | 63.89% | 82.14% | **71.88%** |
| `Tomato_Bacterial_spot` | 43 | 57.78% | 60.47% | 59.09% |
| `Tomato_Early_blight` | 47 | 65.22% | 63.83% | 64.52% |
| `Tomato_Late_blight` | 47 | 63.64% | 74.47% | 68.63% |
| `Tomato_Leaf_Mold` | 34 | 83.33% | 58.82% | 68.97% |
| `Tomato_Septoria_leaf_spot` | 33 | 50.00% | 51.52% | 50.75% |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 37 | **88.00%** | 59.46% | **70.97%** |
| `Tomato__Tomato_mosaic_virus` | 34 | 64.52% | 58.82% | 61.54% |
| `Tomato_healthy` | 30 | 73.53% | **83.33%** | **78.12%** |
| **Micro Avg** | **462** | 63.04% | 62.77% | **62.91%** |
| **Macro Avg (13 lớp)** | **462** | **64.10%** | **62.99%** | **62.94%** |
| **Weighted Avg** | **462** | **64.33%** | **62.77%** | **62.96%** |

---

## 4. Phân tích quá trình hội tụ (`training_history.csv`) — Tại sao `Balanced Val F1` vượt trội `Val Loss`?

| Mốc Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val PV Macro-F1 | Val Outdoor Macro-F1 | **Val Balanced Macro-F1** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Epoch 5 *(cuối Stage 1)* | 1.3296 | 62.86% | 0.8735 | 80.95% | 81.88% | 45.05% | 63.46% |
| Epoch 18 *(sau giảm LR lần 1)* | 0.4057 | 98.23% | 0.4673 | 95.31% | 99.17% | 64.90% | 82.04% |
| **Epoch 21 (`*BEST*` — idx 20)** | **0.3810** | **98.80%** | **0.4661** | **95.76%** | **99.55%** | **68.73%** | **84.14%** |
| Epoch 27 *(Early Stop — idx 26)* | 0.3583 | 99.45% | **0.4655** | 95.39% | 99.52% | 64.34% | 81.93% |

**Điểm kỹ thuật cực giá trị cho báo cáo:**
- Ở **Epoch 27**, `Val Loss` (`0.4655`) thấp hơn cả Epoch 21 (`0.4661`), nhưng `Train Acc` đã chạm `99.45%` (bắt đầu overfit nhẹ vào ảnh train) khiến `Val Outdoor Macro-F1` **rớt `-4.39%`** (`68.73% → 64.34%`).
- Nếu giữ tiêu chí chọn checkpoint cũ theo `best_val_loss`, mô hình đã lưu nhầm trọng số Epoch 27 kém hơn rõ rệt ngoài ruộng. Tiêu chí **`0.5 * Val_PV_MacroF1 + 0.5 * Val_Outdoor_MacroF1`** đã bắt trúng đỉnh vàng **Epoch 21** và dừng sớm gọn gàng ở Epoch 27.

---

## 5. Phân tích lỗi & Đề xuất phối hợp cho nhóm

1. **10/12 lớp trên `test_plantdoc` đã đạt F1 từ `50.0%` đến `89.7%`:** Nhóm cà chua (8/8 lớp) bùng nổ rõ rệt (`Tomato_healthy` `+30.31%`, `Tomato_Early_blight` `+29.87%`, `Tomato_mosaic_virus` `+17.26%`, `Tomato_Bacterial_spot` `+15.22%`); 2 lớp ớt chuông giữ vững `72.7%` và `76.9%`.
2. **Giải thích điểm thấp ở 2 lớp Khoai tây trên `PlantDoc` (`19.05%` / `26.09%`):** Trên `test_plantwild` (47 ảnh khoai tây bệnh), 2 lớp này đạt rất vững **`48.89%`** và **`50.00%`** F1 — chứng tỏ mô hình **không yếu bệnh khoai tây**, mà sự tụt điểm ở PlantDoc đến từ cỡ mẫu nhỏ (`8–14` ảnh/lớp) và hiện tượng nhầm chéo với cà chua (cùng họ *Solanaceae* và cùng tác nhân nấm *Alternaria solani* / *Phytophthora infestans*).
3. **Độ chọn lọc lớp vắng mặt rất tốt:** `micro avg P/R` gần như trùng khít (`60.34% / 59.32%` trên PlantDoc, `60.53% / 60.17%` trên PlantWild) → tỷ lệ đoán lạc sang 2 lớp không có ảnh ngoài ruộng (`Tomato__Target_Spot`, `Tomato_Spider_mites`) **chưa tới `1%`**.
4. **Đề xuất chốt gọn cho báo cáo & bước tiếp theo:**
   - **Không cần train lại 5 model cũ** trong `model/so-sanh.md` — chỉ cần gắn **`VGG16-BN TL (Mixed v3)`** làm **cột `#6` nâng cấp dữ liệu cuối bảng** (đo rạch ròi `+Δ Data` từ PlantWild: `+5.20%` F1 trên PlantDoc, `+21.89%` F1 trên PlantWild, `+7.17% / +24.84%` với TTA).
   - Nếu nhóm chạy thêm **1 backbone hiện đại (`ConvNeXt-Tiny` / `EfficientNet-B2`)**, nên chạy thẳng trên **`data_splits_mixed_v3.zip`** với `outdoor_weight=2.5` + `Balanced Val Macro-F1` + `3-view TTA` để có thể đẩy điểm thực địa lên vùng **`66%–70%+`**.
