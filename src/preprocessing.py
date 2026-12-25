"""Các phép tiền xử lý ảnh lá cây cho bài toán Plant Disease Recognition.

Cung cấp các hàm trọng tâm đang dùng trong pipeline huấn luyện và báo cáo:
- Thống kê & chuẩn hóa RGB (train, imagenet, processed_v2, mixed_v2, mixed_v3)
- Resize, Gaussian/Median Filter, Histogram Equalization, CLAHE
- Pipeline tối ưu processed_v2: Bilateral -> Unsharp Mask -> Resize (INTER_AREA)
- Torchvision transforms & WeightedRandomSampler cân bằng miền (lazy-import PyTorch)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image

# Mean/Std thực tế của tập Train (14.436 ảnh) từ results/metrics/eda/train_rgb_stats.csv
TRAIN_RGB_MEAN: tuple[float, float, float] = (0.4591, 0.4753, 0.4112)
TRAIN_RGB_STD: tuple[float, float, float] = (0.1931, 0.1706, 0.2074)

# Mean/Std chuẩn ImageNet (dùng cho Transfer Learning: VGG16-BN, ResNet, ConvNeXt, EfficientNet)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Mean/Std tập Train sau xử lý ảnh số processed_v2 (14.436 ảnh PV)
PROCESSED_V2_MEAN: tuple[float, float, float] = (0.4591, 0.4753, 0.4114)
PROCESSED_V2_STD: tuple[float, float, float] = (0.1894, 0.1664, 0.2036)

# Mean/Std tập Train trộn đa miền mixed_v2 (15.530 ảnh = 14.436 PV + 1.094 PlantDoc)
MIXED_V2_MEAN: tuple[float, float, float] = (0.4569, 0.4779, 0.4055)
MIXED_V2_STD: tuple[float, float, float] = (0.1937, 0.1725, 0.2078)

# Mean/Std tập Train trộn đa miền mixed_v3 (17.249 ảnh = 14.436 PV + 1.094 PlantDoc + 1.719 PlantWild)
MIXED_V3_MEAN: tuple[float, float, float] = (0.4554, 0.4807, 0.3972)
MIXED_V3_STD: tuple[float, float, float] = (0.1984, 0.1793, 0.2115)

# Tiền tố mặc định và trọng số sampler khuyến nghị cho ảnh thực địa ngoài ruộng (PlantDoc & PlantWild)
OUTDOOR_PREFIXES: tuple[str, ...] = ("plantdoc__", "plantwild__")
DEFAULT_MIXED_V3_OUTDOOR_WEIGHT: float = 2.5

VALID_NORM_MODES = ("train", "imagenet", "processed_v2", "mixed_v2", "mixed_v3")
INTERPOLATION_MAP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


def load_rgb_image(image_path: Path | str) -> np.ndarray:
    """Đọc ảnh và ép về mảng RGB uint8 (H, W, 3)."""
    with Image.open(Path(image_path)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)

def load_train_rgb_stats(stats_csv: Path | str | None = None) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Đọc Mean/Std thang [0, 1] từ results/metrics/eda/train_rgb_stats.csv."""
    if stats_csv is None:
        root = Path(__file__).resolve().parent.parent
        stats_csv = root / "results" / "metrics" / "eda" / "train_rgb_stats.csv"
        if not stats_csv.exists():
            stats_csv = root / "results" / "metrics" / "train_rgb_stats.csv"
    csv_path = Path(stats_csv)
    if not csv_path.exists():
        return TRAIN_RGB_MEAN, TRAIN_RGB_STD
    df = pd.read_csv(csv_path)
    mean_v, std_v = tuple(float(x) for x in df["Mean [0-1]"]), tuple(float(x) for x in df["Std [0-1]"])
    if len(mean_v) != 3 or len(std_v) != 3:
        raise ValueError(f"File thống kê RGB không hợp lệ (cần 3 kênh): {csv_path}")
    return mean_v, std_v

def resolve_norm_stats(
    norm_mode: str = "train", mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None, stats_csv: Path | str | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Trả về cặp (mean, std) theo norm_mode hoặc tham số truyền trực tiếp."""
    if mean is not None and std is not None:
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("mean và std phải có đúng 3 phần tử cho R, G, B.")
        return tuple(float(x) for x in mean), tuple(float(x) for x in std)  # type: ignore[return-value]
    if mean is not None or std is not None:
        raise ValueError("Cần truyền đồng thời cả mean và std, hoặc để cả hai là None.")
    mode_key = norm_mode.lower()
    if mode_key == "train":
        return load_train_rgb_stats(stats_csv)
    mode_map = {
        "imagenet": (IMAGENET_MEAN, IMAGENET_STD), "processed_v2": (PROCESSED_V2_MEAN, PROCESSED_V2_STD),
        "mixed_v2": (MIXED_V2_MEAN, MIXED_V2_STD), "mixed_v3": (MIXED_V3_MEAN, MIXED_V3_STD),
    }
    if mode_key in mode_map:
        return mode_map[mode_key]
    raise ValueError(f"norm_mode '{norm_mode}' không hợp lệ. Chọn một trong: {VALID_NORM_MODES}")

def _ensure_uint8_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Kỳ vọng ảnh RGB shape (H, W, 3), nhận được {image.shape}")
    if image.dtype == np.uint8:
        return image
    arr = np.asarray(image, dtype=np.float32)
    return np.clip(arr * 255.0 if (arr.max() <= 1.0 and arr.min() >= 0.0) else arr, 0.0, 255.0).astype(np.uint8)


def resize_image(image: np.ndarray, size: tuple[int, int] = (224, 224), interpolation: str = "bilinear") -> np.ndarray:
    """Thay đổi kích thước ảnh RGB về (height, width) với phương pháp nội suy chỉ định."""
    if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"Kích thước size phải là (height, width) > 0, nhận được {size}")
    interp_key = interpolation.lower()
    if interp_key not in INTERPOLATION_MAP:
        raise ValueError(f"Interpolation '{interpolation}' không hợp lệ. Chọn một trong: {list(INTERPOLATION_MAP)}")
    target_h, target_w = int(size[0]), int(size[1])
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return image
    return cv2.resize(image, (target_w, target_h), interpolation=INTERPOLATION_MAP[interp_key])


def normalize_image(
    image: np.ndarray, mean: Sequence[float] | None = None, std: Sequence[float] | None = None,
    scale_to_unit: bool = True, norm_mode: str = "train",
) -> np.ndarray:
    """Chuẩn hóa pixel (x / 255 - mean) / std, trả về float32."""
    r_mean, r_std = resolve_norm_stats(norm_mode=norm_mode, mean=mean, std=std)
    std_arr = np.asarray(r_std, dtype=np.float32)
    if np.any(std_arr <= 0):
        raise ValueError(f"Giá trị std phải > 0, nhận được {r_std}")
    arr = np.asarray(image, dtype=np.float32)
    if scale_to_unit and (image.dtype == np.uint8 or arr.max() > 1.0):
        arr = arr / 255.0
    return ((arr - np.asarray(r_mean, dtype=np.float32)) / std_arr).astype(np.float32)

def denormalize_image(image: np.ndarray, mean: Sequence[float] = TRAIN_RGB_MEAN, std: Sequence[float] = TRAIN_RGB_STD) -> np.ndarray:
    """Khôi phục ảnh đã Normalize về uint8 [0, 255]."""
    restored = (np.asarray(image, dtype=np.float32) * np.asarray(std, dtype=np.float32) + np.asarray(mean, dtype=np.float32)) * 255.0
    return np.clip(restored, 0.0, 255.0).astype(np.uint8)


def apply_gaussian_filter(image: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Lọc làm mượt và giảm nhiễu Gaussian trên ảnh RGB."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size phải là số nguyên dương lẻ, nhận được {kernel_size}")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma)


def apply_median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Lọc trung vị (Median Filter) giúp giảm nhiễu muối tiêu và giữ biên tốt hơn."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size phải là số nguyên lẻ >= 3, nhận được {kernel_size}")
    return cv2.medianBlur(_ensure_uint8_rgb(image), kernel_size)


def apply_histogram_equalization(image: np.ndarray, color_space: str = "ycrcb") -> np.ndarray:
    """Cân bằng Histogram toàn cục (mặc định trên kênh sáng Y của YCrCb)."""
    img_u8 = _ensure_uint8_rgb(image)
    cs = color_space.lower()
    if cs == "ycrcb":
        ycrcb = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    if cs == "rgb":
        out = np.empty_like(img_u8)
        for c in range(3):
            out[:, :, c] = cv2.equalizeHist(img_u8[:, :, c])
        return out
    raise ValueError(f"color_space '{color_space}' không hợp lệ. Chọn 'ycrcb' hoặc 'rgb'.")


def apply_clahe(
    image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8), color_space: str = "lab",
) -> np.ndarray:
    """Áp dụng CLAHE lên kênh độ sáng (LAB hoặc YCrCb)."""
    if clip_limit <= 0:
        raise ValueError(f"clip_limit phải > 0, nhận được {clip_limit}")
    img_u8 = _ensure_uint8_rgb(image)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    cs = color_space.lower()
    if cs == "lab":
        lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB); lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if cs == "ycrcb":
        ycrcb = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb); ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    raise ValueError(f"color_space '{color_space}' không hợp lệ. Chọn 'lab' hoặc 'ycrcb'.")


def apply_bilateral_filter(image: np.ndarray, d: int = 5, sigma_color: float = 15.0, sigma_space: float = 15.0) -> np.ndarray:
    """Lọc Bilateral giảm nhiễu nền nhưng giữ nguyên đường biên vết bệnh lá."""
    if d <= 0:
        raise ValueError(f"d phải là số nguyên dương, nhận được {d}")
    return cv2.bilateralFilter(_ensure_uint8_rgb(image), d=int(d), sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))


def apply_unsharp_mask(image: np.ndarray, sigma: float = 1.0, amount: float = 0.35) -> np.ndarray:
    """Làm nét nhẹ đường biên tổn thương bằng Unsharp Mask mà không lệch màu lá."""
    if sigma <= 0:
        raise ValueError(f"sigma phải > 0, nhận được {sigma}")
    if amount < 0:
        raise ValueError(f"amount phải >= 0, nhận được {amount}")
    img_u8 = _ensure_uint8_rgb(image)
    blurred = cv2.GaussianBlur(img_u8, (0, 0), sigmaX=float(sigma))
    return cv2.addWeighted(img_u8, 1.0 + float(amount), blurred, -float(amount), 0)


def preprocess_image(
    image: np.ndarray, size: tuple[int, int] = (224, 224), interpolation: str = "bilinear",
    denoise: str | None = None, denoise_kernel: int = 5, enhance: str | None = None,
    clahe_clip_limit: float = 2.0, clahe_tile_grid: tuple[int, int] = (8, 8),
    normalize: bool = True, norm_mode: str = "train",
    mean: Sequence[float] | None = None, std: Sequence[float] | None = None,
) -> np.ndarray:
    """Pipeline tiền xử lý khảo sát: [Denoise] -> [Contrast Enhance] -> Resize -> [Normalize]."""
    out = _ensure_uint8_rgb(image)
    if denoise is not None:
        d_key = denoise.lower()
        if d_key == "gaussian": out = apply_gaussian_filter(out, kernel_size=denoise_kernel)
        elif d_key == "median": out = apply_median_filter(out, kernel_size=denoise_kernel)
        else: raise ValueError(f"denoise '{denoise}' không hợp lệ. Chọn None, 'gaussian' hoặc 'median'.")
    if enhance is not None:
        e_key = enhance.lower()
        if e_key in ("he", "hist_eq"): out = apply_histogram_equalization(out)
        elif e_key == "clahe": out = apply_clahe(out, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid)
        else: raise ValueError(f"enhance '{enhance}' không hợp lệ. Chọn None, 'he' hoặc 'clahe'.")
    out = resize_image(out, size=size, interpolation=interpolation)
    return normalize_image(out, mean=mean, std=std, scale_to_unit=True, norm_mode=norm_mode) if normalize else out


def preprocess_image_v2(
    image: np.ndarray,
    size: tuple[int, int] = (224, 224),
    remove_bg: bool | str = False,
) -> np.ndarray:
    """Pipeline processed_v2 chính thức: RGB uint8 -> Bilateral(5, 15, 15) -> UnsharpMask(1.0, 0.35) -> Resize(INTER_AREA).

    Tách nền đã được loại bỏ khỏi pipeline chính để tránh cắt nhầm vết bệnh vàng/nâu hoại tử
    (tham số remove_bg=False được giữ lại để tương thích ngược với các script tạo dữ liệu).
    """
    if remove_bg:
        raise ValueError("Chế độ tách nền đã được lược bỏ khỏi pipeline chính (xem report/PREPROCESSING_V2_AND_PLANTDOC_EVALUATION.md).")
    out = apply_bilateral_filter(_ensure_uint8_rgb(image), d=5, sigma_color=15.0, sigma_space=15.0)
    out = apply_unsharp_mask(out, sigma=1.0, amount=0.35)
    return resize_image(out, size=size, interpolation="area")


def build_torchvision_transforms(
    image_size: tuple[int, int] = (224, 224), norm_mode: str = "processed_v2", use_augmentation: bool = True,
):
    """Tạo bộ transform torchvision tách biệt cho train/eval (lazy-import PyTorch)."""
    from torchvision import transforms

    mean, std = resolve_norm_stats(norm_mode=norm_mode)
    mean_list, std_list = [float(x) for x in mean], [float(x) for x in std]
    eval_transform = transforms.Compose([transforms.Resize(image_size), transforms.ToTensor(), transforms.Normalize(mean=mean_list, std=std_list)])
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5), transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            transforms.ToTensor(), transforms.Normalize(mean=mean_list, std=std_list),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        train_transform = eval_transform
    return train_transform, eval_transform, mean_list, std_list


def build_mixed_domain_sampler(
    dataset,
    outdoor_weight: float = DEFAULT_MIXED_V3_OUTDOOR_WEIGHT,
    outdoor_prefixes: Sequence[str] | str = OUTDOOR_PREFIXES,
    plantdoc_weight: float | None = None,
    plantdoc_prefix: str | None = None,
):
    """Tạo WeightedRandomSampler cân bằng miền cho dataset trộn PlantVillage + PlantDoc (+ PlantWild).

    Mặc định outdoor_weight=2.5 (khuyến nghị cho mixed_v3: ~32.8% đồng ruộng / ~67.2% PV mỗi batch).
    Tương thích ngược với các notebook cũ truyền plantdoc_weight / plantdoc_prefix.
    """
    weight = float(plantdoc_weight) if plantdoc_weight is not None else float(outdoor_weight)
    if weight <= 0:
        raise ValueError(f"Trọng số sampler phải > 0, nhận được {weight}")
    if plantdoc_prefix is not None:
        prefixes = (plantdoc_prefix,) if isinstance(plantdoc_prefix, str) else tuple(plantdoc_prefix)
    else:
        prefixes = (outdoor_prefixes,) if isinstance(outdoor_prefixes, str) else tuple(outdoor_prefixes)

    import torch
    from torch.utils.data import WeightedRandomSampler

    weights = [weight if Path(path).name.startswith(prefixes) else 1.0 for path, _ in dataset.samples]
    return WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)
