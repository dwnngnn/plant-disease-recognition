# Tài liệu Bàn giao Data Processing Pipeline — Plant Disease Recognition

> **Phạm vi bàn giao (Thành viên 1):** Cung cấp dữ liệu sạch đã chia tập (`data/splits/`), module tiền xử lý (`src/preprocessing.py`), augmentation (`src/augmentation.py`), Dataset/DataLoader (`src/dataset.py`) và thống kê chuẩn hóa (`results/metrics/eda/train_rgb_stats.csv`) để các thành viên khác dùng trực tiếp cho huấn luyện mô hình (Classical ML, CNN, ResNet) và đánh giá.

---

## 1. Cấu trúc Dataset

```text
plant-disease-recognition/
├── data/
│   ├── raw/                          # 15 thư mục lớp gốc (20.638 ảnh hợp lệ + 1 file rác svn-r6Yb5c)
│   └── splits/
│       ├── train/<ten_lop>/*.jpg     # 14.436 ảnh (70%)
│       ├── val/<ten_lop>/*.jpg       #  3.094 ảnh (15%)
│       ├── test/<ten_lop>/*.jpg      #  3.094 ảnh (15%)
│       ├── train.csv                 # Cột: path, label
│       ├── val.csv                   # Cột: path, label
│       └── test.csv                  # Cột: path, label
├── results/
│   ├── figures/
│   │   ├── eda/                      # 8 biểu đồ EDA, RGB/HSV/LAB/YCrCb, Blur & Pipeline
│   │   ├── preprocessing/            # Biểu đồ Before/After tiền xử lý, Augmentation, processed_v2 & plantwild_samples_grid.png
│   │   └── robustness/               # Biểu đồ Robustness (5 nhóm) & External Testing
│   └── metrics/
│       ├── eda/
│       │   ├── blur_laplacian_summary.csv    # Thống kê độ sắc nét/mờ (20.624 ảnh)
│       │   ├── class_mapping.json            # Ánh xạ class_to_idx & idx_to_class (0..14)
│       │   ├── dataset_summary.csv           # Thống kê 15 lớp (kèm cột class_id 0..14)
│       │   ├── external_dataset_summary.csv  # Thống kê 13/15 lớp kiểm thử ngoài miền PlantDoc
│       │   └── train_rgb_stats.csv           # Mean/Std tính riêng trên tập Train
│       ├── preprocessing/
│       │   └── preprocessing_augmentation_summary.csv
│       ├── classical_baseline/               # Kết quả baseline học máy truyền thống
│       ├── confusion_matrix/                 # Ma trận nhầm lẫn & phân tích lỗi
│       ├── model_comparison/                 # Bảng so sánh tổng hợp mô hình
│       └── robustness/                       # Kết quả Robustness (5 nhóm) & External Testing
└── src/
    ├── split_dataset.py              # Script làm sạch & chia stratified (đã khóa chuẩn)
    ├── prepare_external_dataset.py   # Script lọc & chuẩn hóa tập ngoài miền PlantDoc
    ├── prepare_processed_v2.py       # Script xuất data_splits_processed_v2.zip (Bilateral + Unsharp + INTER_AREA)
    ├── prepare_mixed_v2.py           # Script xuất data_splits_mixed_v2.zip (PV + PlantDoc, chuẩn processed_v2)
    ├── prepare_mixed_v3.py           # Script xuất data_splits_mixed_v3.zip (PV + PlantDoc + PlantWild sạch 3 lớp)
    ├── preprocessing.py              # Resize, Normalize, Gaussian/Median, HE/CLAHE, processed_v2, mixed_v2/v3 sampler, GrabCut/rembg, BG-Rand
    ├── augmentation.py               # Flip, Rotation, Brightness, Zoom/Crop (chỉ Train)
    └── dataset.py                    # PlantVillageDataset, PlantDataLoader, seed_worker, create_dataloaders
```

- Tổng số ảnh quét ban đầu: `20.638` ảnh (`.jpg`/`.jpeg`/`.png`, đã loại `1` file không phải ảnh `svn-r6Yb5c`).
- Số ảnh hỏng (`PIL verify`): `0`.
- Số ảnh trùng MD5 đã loại (giữ 1 bản): `14`.
- **Tổng số ảnh sạch sử dụng:** **`20.624`** ảnh.

---

## 2. Danh sách 15 Classes & Class Mapping cố định

Ánh xạ nhãn (`class_to_idx`) được tạo tất định theo thứ tự bảng chữ cái (`sorted`) từ `data/splits/train.csv` trong `build_class_mapping()`, và đã được xuất sẵn tại `results/metrics/eda/class_mapping.json` (cùng cột `class_id` trong `results/metrics/eda/dataset_summary.csv`):

| Index (`int64`) | Tên lớp (`label`) | Train | Val | Test | Tổng | Tỷ lệ (%) |
|---:|---|---:|---:|---:|---:|---:|
| `0` | `Pepper__bell___Bacterial_spot` | 698 | 149 | 150 | 997 | 4.83% |
| `1` | `Pepper__bell___healthy` | 1035 | 222 | 221 | 1478 | 7.17% |
| `2` | `Potato___Early_blight` | 700 | 150 | 150 | 1000 | 4.85% |
| `3` | `Potato___Late_blight` | 700 | 150 | 150 | 1000 | 4.85% |
| `4` | `Potato___healthy` | 106 | 23 | 23 | 152 | 0.74% |
| `5` | `Tomato_Bacterial_spot` | 1489 | 319 | 319 | 2127 | 10.31% |
| `6` | `Tomato_Early_blight` | 700 | 150 | 150 | 1000 | 4.85% |
| `7` | `Tomato_Late_blight` | 1331 | 285 | 285 | 1901 | 9.22% |
| `8` | `Tomato_Leaf_Mold` | 666 | 143 | 143 | 952 | 4.62% |
| `9` | `Tomato_Septoria_leaf_spot` | 1240 | 266 | 265 | 1771 | 8.59% |
| `10` | `Tomato_Spider_mites_Two_spotted_spider_mite` | 1173 | 251 | 252 | 1676 | 8.13% |
| `11` | `Tomato__Target_Spot` | 983 | 210 | 211 | 1404 | 6.81% |
| `12` | `Tomato__Tomato_YellowLeaf__Curl_Virus` | 2245 | 482 | 481 | 3208 | 15.55% |
| `13` | `Tomato__Tomato_mosaic_virus` | 261 | 56 | 56 | 373 | 1.81% |
| `14` | `Tomato_healthy` | 1109 | 238 | 238 | 1585 | 7.69% |
| **Tổng** | **15 lớp** | **14436** | **3094** | **3094** | **20624** | **100.00%** |

> **Lưu ý tên thư mục gốc:** Giữ nguyên đúng tên trên ổ đĩa (có lớp dùng 2 dấu gạch dưới như `Tomato__Target_Spot`, có lớp dùng 1 dấu gạch dưới như `Tomato_Bacterial_spot`).

---

## 3. Cấu hình Train / Validation / Test

- **Phương pháp chia:** Stratified split theo từng lớp (`sklearn.model_selection.train_test_split`, `random_state=42`).
- **Tỷ lệ:** `Train 70% (14.436)` / `Validation 15% (3.094)` / `Test 15% (3.094)`.
- **Kiểm tra Data Leakage:** Giao mã MD5 giữa `train ∩ val`, `train ∩ test`, `val ∩ test` đều bằng `0`. Không có ảnh trùng lặp giữa 3 tập.

---

## 4. Kích thước & Định dạng Ảnh đầu vào

- **Ảnh gốc trên đĩa:** `256 × 256` (`20.623` ảnh `RGB` + `1` ảnh `.png` `RGBA` ở `Pepper__bell___healthy`). `load_rgb_image()` luôn ép `.convert("RGB")`.
- **Chuẩn đầu ra mặc định của `PlantVillageDataset`:**
  - **Image shape (single item):** `(3, 224, 224)` (`channel_first=True`, chuẩn **NCHW**).
  - **Batch shape:** `(B, 3, 224, 224)` với `dtype=float32`.
  - **Color:** `RGB` (3 kênh).
  - **Label:** giá trị nguyên `0..14`, batch labels có `dtype=int64` (tương thích trực tiếp `nn.CrossEntropyLoss`).
- Nếu cần định dạng `NHWC` `(B, 224, 224, 3)` (ví dụ trích xuất đặc trưng Classical ML bằng OpenCV/scikit-image), truyền `channel_first=False`.

---

## 5. Mean / Std dùng để Normalize

Thống kê tính **chỉ trên tập Train** (`14.436` ảnh) trong `results/metrics/eda/train_rgb_stats.csv`:

| Kênh màu | Mean `[0–255]` | Std `[0–255]` | Mean `[0–1]` | Std `[0–1]` |
|---|---:|---:|---:|---:|
| **Red (R)** | `117.07` | `49.25` | `0.4591` | `0.1931` |
| **Green (G)** | `121.21` | `43.50` | `0.4753` | `0.1706` |
| **Blue (B)** | `104.86` | `52.88` | `0.4112` | `0.2074` |

```python
TRAIN_RGB_MEAN    = (0.4591, 0.4753, 0.4112)
TRAIN_RGB_STD     = (0.1931, 0.1706, 0.2074)

PROCESSED_V2_MEAN = (0.4591, 0.4753, 0.4114) # Dùng với data_splits_processed_v2.zip (norm_mode="processed_v2")
PROCESSED_V2_STD  = (0.1894, 0.1664, 0.2036)

MIXED_V2_MEAN     = (0.4569, 0.4779, 0.4055) # Dùng với data_splits_mixed_v2.zip (norm_mode="mixed_v2")
MIXED_V2_STD      = (0.1937, 0.1725, 0.2078)

MIXED_V3_MEAN     = (0.4554, 0.4807, 0.3972) # Dùng với data_splits_mixed_v3.zip (norm_mode="mixed_v3")
MIXED_V3_STD      = (0.1984, 0.1793, 0.2115)

IMAGENET_MEAN     = (0.485, 0.456, 0.406)    # Dùng cho Transfer Learning (VGG16-BN / ResNet / ConvNeXt / EfficientNet)
IMAGENET_STD      = (0.229, 0.224, 0.225)
```

> - Mặc định **`norm_mode="train"`** dùng `TRAIN_RGB_MEAN / TRAIN_RGB_STD` (phù hợp **Custom CNN** train từ đầu).
> - Khi dùng mô hình pretrained ImageNet (**ResNet18**, MobileNet...), chỉ cần truyền **`norm_mode="imagenet"`** vào `create_dataloaders(..., norm_mode="imagenet")` hoặc `PlantVillageDataset(..., norm_mode="imagenet")` — không cần nhập tay 6 con số `mean`/`std`.

---

## 6. Các bước Preprocessing (`src/preprocessing.py`)

Thứ tự cố định trong `preprocess_image()`:

1. **Ép chuẩn RGB uint8:** `load_rgb_image()` dùng `PIL.Image.open(...).convert("RGB")`.
2. **Khử nhiễu (tùy chọn `denoise`):**
   - `None` (mặc định).
   - `"gaussian"`: `apply_gaussian_filter(kernel_size=5, sigma=1.0)`.
   - `"median"`: `apply_median_filter(kernel_size=5)`.
3. **Tăng cường tương phản (tùy chọn `enhance`):**
   - `None` (mặc định).
   - `"he"`: `apply_histogram_equalization(color_space="ycrcb")` (cân bằng kênh sáng `Y` giữ nguyên sắc độ).
   - `"clahe"`: `apply_clahe(clip_limit=2.0, tile_grid_size=(8, 8), color_space="lab")`.
4. **Resize:** `resize_image(size=(224, 224), interpolation="bilinear")` (hỗ trợ `nearest`, `bilinear`, `bicubic`, `area`, `lanczos`; tự bỏ qua nếu ảnh đã đúng kích thước mục tiêu).
5. **Normalize:** `normalize_image(norm_mode="train" | "imagenet" | "processed_v2" | "mixed_v2" | "mixed_v3")` → `(x / 255.0 - mean) / std` dạng `float32`.

### Pipeline tối ưu `processed_v2` (`src/preprocessing.py` & `src/prepare_processed_v2.py`)

- **Xử lý ảnh đầu vào (`preprocess_image_v2`):** `RGB uint8` → `apply_bilateral_filter(d=5, sigma_color=15.0, sigma_space=15.0)` → `apply_unsharp_mask(sigma=1.0, amount=0.35)` → `resize_image(size=(224, 224), interpolation="area")` → JPEG (`quality=98, subsampling=0`).
- **Tạo transform cho notebook dùng `ImageFolder` (`build_torchvision_transforms`):**
  ```python
  from src.preprocessing import build_torchvision_transforms

  train_tf, eval_tf, norm_mean, norm_std = build_torchvision_transforms(
      image_size=(224, 224),
      norm_mode="processed_v2",   # hoặc "train" / "imagenet"
      use_augmentation=True,      # RandomResizedCrop, H/V Flip, Rotation(20), ColorJitter(hue=0.02), RandomErasing(0.2)
  )
  ```

### Bộ dữ liệu trộn đa miền chính thức: `data_splits_mixed_v3.zip` (và `mixed_v2`)

- **File chính thức (`data_splits_mixed_v3.zip` — `964.41 MB`, `24.322` ảnh `.jpg` `224×224` RGB, đúng `15` lớp chuẩn, `0` CSV, `0` trùng MD5 chéo):**
  - `train/` (`17.249` ảnh: `14.436` PV + `1.094` PlantDoc + `1.719` PlantWild)
  - `val/` (`3.517` ảnh: `3.094` PV + `193` PlantDoc + `230` PlantWild)
  - `test_plantvillage/` (`3.094` ảnh, 15 lớp — giữ nguyên 100%)
  - `test_plantdoc/` (`118` ảnh, 12 lớp — giữ nguyên 100%)
  - `test_plantwild/` (`344` ảnh, 13 lớp gồm cả `Potato___healthy`)
- **Cách dùng trong notebook train (gọi trực tiếp từ `src/preprocessing.py`):**
  ```python
  from torch.utils.data import DataLoader
  from torchvision.datasets import ImageFolder
  from src.preprocessing import build_torchvision_transforms, build_mixed_domain_sampler

  # 1) Pretrained (VGG16-BN / ConvNeXt / EfficientNet): norm_mode="imagenet"
  #    Train từ đầu: norm_mode="mixed_v3" (hoặc "mixed_v2" nếu chạy bộ mixed_v2)
  train_tf, eval_tf, norm_mean, norm_std = build_torchvision_transforms(
      image_size=(224, 224),
      norm_mode="imagenet",
      use_augmentation=True,
  )

  train_ds = ImageFolder(train_dir, transform=train_tf)
  # Tự nhận diện cả tiền tố "plantdoc__" và "plantwild__" với mặc định outdoor_weight=2.5 (~32.8% đồng ruộng / batch)
  # (Nếu chạy mixed_v2 thì truyền outdoor_weight=4.0 hoặc plantdoc_weight=4.0)
  train_sampler = build_mixed_domain_sampler(train_ds, outdoor_weight=2.5)
  train_loader = DataLoader(train_ds, batch_size=64, sampler=train_sampler, shuffle=False, num_workers=2)
  ```
- **Lưu ý chọn Best Checkpoint:** Nên tách `val/` theo tiền tố `("plantdoc__", "plantwild__")` và lưu theo `0.5 * Val_PV_MacroF1 + 0.5 * Val_Outdoor_MacroF1` để tránh 88% ảnh PV lấn át ảnh thực địa.
- **Báo cáo đối chứng 1-1 (`Mixed v2` vs `Mixed v3` + `Test Outdoor 462`):** xem `report/MIXED_V3_EVALUATION.md`.

### Mở rộng tùy chọn chống Domain Shift (`src/preprocessing.py`)

Mặc định `preprocess_image_v2(..., remove_bg=False)` giữ nguyên hành vi cũ. Khi cần xử lý ảnh ngoài đồng ruộng (PlantDoc) hoặc huấn luyện chống lệ thuộc nền, bật thêm các hàm tùy chọn (tất cả `rembg` và `torchvision` đều dùng **lazy import**):
- **Tách nền & ROI Tight Crop (phía suy luận):** `crop_to_mask_square(rgb, mask, pad_ratio=0.08)`, `remove_background_grabcut(..., tight_crop=True, work_max_side=256, iters=4)`, `remove_background_rembg(..., model_name="u2net" | "u2netp", tight_crop=True)`.
- **Background Randomization (chỉ tập Train):** `RandomBackgroundTransform(bg_image_paths, p=0.7, feather_kernel=5)` & `build_bg_rand_dataset_and_transforms()` (đọc mask offline từ `train_masks/`, ghép nền texture DTD làm mờ hậu cảnh + nền gradient/bóng tự nhiên; tuyệt đối không dùng PlantDoc làm ảnh nền).
- Báo cáo đối chứng & phân tích lỗi chi tiết: xem `report/PREPROCESSING_V2_AND_PLANTDOC_EVALUATION.md`.

---

## 7. Các phép Augmentation (`src/augmentation.py`)

**Chỉ áp dụng trên tập `Train` (`split == "train"`).** Tập `Val` và `Test` bị chặn bởi kiểm tra `ValueError` nếu truyền `augmenter`.

| Phép biến đổi | Tham số mặc định (`TrainAugmenter`) | Ghi chú |
|---|---|---|
| **Horizontal Flip** | `flip_prob = 0.5` | Lật ngang giữ nguyên triệu chứng lá |
| **Rotation** | `rotate_prob = 0.5`, `max_angle = 15.0` | Xoay `[-15°, +15°]` với `BORDER_REFLECT_101` |
| **Zoom / Crop** | `zoom_crop_prob = 0.5`, `scale_range = (0.80, 1.0)` | Crop rồi resize **1 lần** về `target_size=(224, 224)` (tránh double-resize) |
| **Brightness** | `brightness_prob = 0.5`, `brightness_range = (0.85, 1.15)` | Nhân sáng nhẹ giữ nguyên màu bệnh |

*(Ghi chú: Không bật `Vertical Flip` mặc định để giữ nguyên định hướng cuống lá; có thể bổ sung riêng nếu thí nghiệm yêu cầu).*

---

## 8. Cách tạo Dataset và DataLoader (`src/dataset.py`)

### Cách 1: Dùng hàm `create_dataloaders()` (Khuyên dùng)

Hàm tự động kiểm tra anti-leakage giữa 3 CSV, nạp `train_rgb_stats.csv`, gán `TrainAugmenter(seed=42, target_size=(224, 224))` cho riêng `train`, và tự chọn `torch.utils.data.DataLoader` khi PyTorch khả dụng (hoặc `PlantDataLoader` nếu chạy ở môi trường không có PyTorch):

```python
from pathlib import Path
from src.dataset import create_dataloaders, seed_worker

datasets, loaders = create_dataloaders(
    root=Path("."),              # hoặc Path("..") nếu chạy từ thư mục notebooks/
    batch_size=32,
    preprocess_kwargs={
        "size": (224, 224),
        "interpolation": "bilinear",
        "denoise": None,         # Hoặc "gaussian" / "median"
        "enhance": None,         # Hoặc "clahe" / "he"
        "normalize": True,
    },
    channel_first=True,          # NCHW: (B, 3, 224, 224) cho PyTorch CNN/ResNet
    norm_mode="train",           # "train" cho Custom CNN; "imagenet" cho ResNet18 pretrained
    seed=42,
    num_workers=2,               # Hỗ trợ 0 hoặc >= 1
    pin_memory=True,             # Bật khi train trên GPU CUDA
    worker_init_fn=seed_worker,  # Đảm bảo mỗi worker có random seed độc lập
)

train_loader = loaders["train"]
val_loader   = loaders["val"]
test_loader  = loaders["test"]
```

### Cách 2: Bọc trực tiếp `PlantVillageDataset` bằng `torch.utils.data.DataLoader`

```python
import torch
from torch.utils.data import DataLoader
from src.augmentation import TrainAugmenter
from src.dataset import PlantVillageDataset, seed_worker

train_ds = PlantVillageDataset(
    split="train",
    root=".",
    augmenter=TrainAugmenter(seed=42, target_size=(224, 224)),
    channel_first=True,
    norm_mode="train",           # "train" cho Custom CNN; "imagenet" cho ResNet18 pretrained
)
val_ds = PlantVillageDataset(
    split="val", root=".", class_to_idx=train_ds.class_to_idx, channel_first=True, norm_mode="train"
)
test_ds = PlantVillageDataset(
    split="test", root=".", class_to_idx=train_ds.class_to_idx, channel_first=True, norm_mode="train"
)

gen = torch.Generator().manual_seed(42)
train_loader = DataLoader(
    train_ds,
    batch_size=32,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
    worker_init_fn=seed_worker,
    generator=gen,
)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
```

### Cách 3: Nạp dữ liệu CHƯA xử lý (Raw) trên cùng `data/splits/` để đối chứng với bản đã xử lý

Thư mục `data/splits/` trên ổ đĩa chứa **ảnh gốc sạch nguyên bản (`256×256`, chưa Resize/Normalize/Augment)** nên **không cần chia lại tập mới**. Để train bản đối chứng "chưa xử lý" trên cùng bộ chia `14.436 / 3.094 / 3.094`, dùng trực tiếp `PlantVillageDataset(..., augmenter=None)` *(lưu ý không gọi `create_dataloaders(..., augmenter=None)` vì hàm đó sẽ tự bật `TrainAugmenter` mặc định)*:

```python
from torch.utils.data import DataLoader
from src.dataset import PlantVillageDataset

raw_prep = {
    "size": (256, 256),          # Giữ nguyên kích thước gốc 256x256
    "denoise": None,
    "enhance": None,
    "normalize": True,
    "mean": (0.0, 0.0, 0.0),     # Không trừ Mean / không chia Std (chỉ đổi uint8 -> float32 [0, 1])
    "std": (1.0, 1.0, 1.0),
}

train_raw = PlantVillageDataset("train", root=".", augmenter=None, preprocess_kwargs=raw_prep)
val_raw   = PlantVillageDataset("val",   root=".", class_to_idx=train_raw.class_to_idx, preprocess_kwargs=raw_prep)
test_raw  = PlantVillageDataset("test",  root=".", class_to_idx=train_raw.class_to_idx, preprocess_kwargs=raw_prep)

train_raw_loader = DataLoader(train_raw, batch_size=32, shuffle=True,  num_workers=0)
val_raw_loader   = DataLoader(val_raw,   batch_size=32, shuffle=False, num_workers=0)
test_raw_loader  = DataLoader(test_raw,  batch_size=32, shuffle=False, num_workers=0)
```

---

## 9. Ví dụ lấy `images, labels` và dùng Class Weights

```python
from src.dataset import create_dataloaders

datasets, loaders = create_dataloaders(root=".", batch_size=32, channel_first=True, seed=42)

# Lấy 1 batch từ Train / Val / Test
images, labels = next(iter(loaders["train"]))
print("Batch shape:", images.shape, images.dtype)  # (32, 3, 224, 224), float32
print("Label shape:", labels.shape, labels.dtype)  # (32,), int64 (0..14)

# Lấy danh sách tên lớp đúng thứ tự 0..14
class_names = datasets["train"].idx_to_class

# Lấy class weights (tính từ tập Train) để xử lý mất cân bằng 21.11x
class_weights = datasets["train"].get_class_weights()  # np.ndarray (15,) float32
# Khi dùng PyTorch:
# criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))
```

---

## 10. Dependencies và Cách cài đặt

Danh sách thư viện đã được khai báo trong `requirements.txt`:

```bash
# 1. Cài đặt toàn bộ thư viện xử lý dữ liệu & tiền xử lý
pip install -r requirements.txt

# 2. Trên máy huấn luyện Deep Learning (GPU / Colab / Linux), cài thêm PyTorch:
pip install torch torchvision
```

---

## 11. Những lưu ý quan trọng khi sử dụng Pipeline

1. **Không sửa `data/splits/` hoặc bỏ `seed=42`:** Toàn bộ thí nghiệm (Baseline, CNN, ResNet, Improvement) cần dùng chung `train.csv`, `val.csv`, `test.csv` để so sánh công bằng.
2. **Chọn đúng `norm_mode` theo loại mô hình:**
   - **Custom CNN (train từ đầu):** dùng mặc định `norm_mode="train"` (`TRAIN_RGB_MEAN/STD`).
   - **ResNet18 Transfer Learning (pretrained ImageNet):** truyền `norm_mode="imagenet"` vào `create_dataloaders` hoặc `PlantVillageDataset`.
   - **App / Inference / Grad-CAM (TV3):** nạp ánh xạ nhãn chuẩn từ `results/metrics/eda/class_mapping.json` (hoặc `datasets["train"].idx_to_class`).
3. **Lưu ý xử lý mất cân bằng lớp (`21.11x`):** Lớp `Potato___healthy` chỉ có `106` ảnh train so với `2.245` ảnh của `Tomato__Tomato_YellowLeaf__Curl_Virus`. Nên dùng `datasets["train"].get_class_weights()` cho loss và đánh giá bằng **Macro-F1** bên cạnh Accuracy.
4. **Kiểm tra môi trường PyTorch trên máy huấn luyện:** Trên máy Windows chuẩn bị dữ liệu hiện tại, chính sách *Windows Application Control* chặn nạp DLL `torch_python.dll` (`WinError 4551`), nên `PlantDataLoader` đã được xác minh chạy tốt với cả `num_workers=0` và `num_workers=2` (NumPy multiprocessing), còn luồng tích hợp thực tế với `torch.utils.data.DataLoader` cần được chạy kiểm chứng 1 batch ngay khi đưa sang máy train / Colab có PyTorch hoạt động bình thường.
5. **Không dùng tập `Test` để chọn siêu tham số:** Chỉ dùng `Val` trong quá trình tuning; chỉ chạy `Test` 1 lần sau khi chốt mô hình.
