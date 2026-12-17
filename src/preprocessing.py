"""Các phép tiền xử lý ảnh lá cây cho bài toán Plant Disease Recognition.

Triển khai các phép tiền xử lý độc lập trên ảnh RGB:
- Resize & Interpolation
- Normalize theo Mean/Std thống kê trên tập Train
- Gaussian Filter
- Median Filter
- Histogram Equalization
- CLAHE
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image

# Mean/Std thực tế của tập Train (14.436 ảnh) từ results/metrics/train_rgb_stats.csv
TRAIN_RGB_MEAN: tuple[float, float, float] = (0.4591, 0.4753, 0.4112)
TRAIN_RGB_STD: tuple[float, float, float] = (0.1931, 0.1706, 0.2074)

# Mean/Std chuẩn ImageNet (dùng cho Transfer Learning với ResNet/MobileNet pretrained)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

VALID_NORM_MODES = ("train", "imagenet")

INTERPOLATION_MAP: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


def load_rgb_image(image_path: Path | str) -> np.ndarray:
    """Đọc ảnh từ đường dẫn và ép về mảng RGB uint8 có shape (H, W, 3)."""
    path = Path(image_path)
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def load_train_rgb_stats(
    stats_csv: Path | str | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Đọc Mean/Std thang [0, 1] từ results/metrics/train_rgb_stats.csv."""
    if stats_csv is None:
        repo_root = Path(__file__).resolve().parent.parent
        stats_csv = repo_root / "results" / "metrics" / "eda" / "train_rgb_stats.csv"
        if not stats_csv.exists():
            stats_csv = repo_root / "results" / "metrics" / "train_rgb_stats.csv"
    csv_path = Path(stats_csv)
    if not csv_path.exists():
        return TRAIN_RGB_MEAN, TRAIN_RGB_STD

    df = pd.read_csv(csv_path)
    mean_vals = tuple(float(x) for x in df["Mean [0-1]"].tolist())
    std_vals = tuple(float(x) for x in df["Std [0-1]"].tolist())
    if len(mean_vals) != 3 or len(std_vals) != 3:
        raise ValueError(f"File thống kê RGB không hợp lệ (cần 3 kênh): {csv_path}")
    return (mean_vals[0], mean_vals[1], mean_vals[2]), (std_vals[0], std_vals[1], std_vals[2])


def resolve_norm_stats(
    norm_mode: str = "train",
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    stats_csv: Path | str | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Trả về cặp (mean, std) theo norm_mode ('train' hoặc 'imagenet') hoặc tham số truyền trực tiếp."""
    if mean is not None and std is not None:
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("mean và std phải có đúng 3 phần tử cho R, G, B.")
        return (float(mean[0]), float(mean[1]), float(mean[2])), (float(std[0]), float(std[1]), float(std[2]))
    if mean is not None or std is not None:
        raise ValueError("Cần truyền đồng thời cả mean và std, hoặc để cả hai là None để dùng norm_mode.")

    mode_key = norm_mode.lower()
    if mode_key == "train":
        return load_train_rgb_stats(stats_csv)
    if mode_key == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    raise ValueError(f"norm_mode '{norm_mode}' không hợp lệ. Chọn một trong: {VALID_NORM_MODES}")


def _ensure_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Kiểm tra ảnh đầu vào 3 kênh RGB và chuẩn hóa về uint8 [0, 255]."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Kỳ vọng ảnh RGB shape (H, W, 3), nhận được {image.shape}")
    if image.dtype == np.uint8:
        return image
    arr = np.asarray(image, dtype=np.float32)
    if arr.max() <= 1.0 and arr.min() >= 0.0:
        arr = arr * 255.0
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def resize_image(
    image: np.ndarray,
    size: tuple[int, int] = (224, 224),
    interpolation: str = "bilinear",
) -> np.ndarray:
    """Thay đổi kích thước ảnh RGB về (height, width) với phương pháp nội suy chỉ định."""
    if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"Kích thước size phải là (height, width) > 0, nhận được {size}")
    interp_key = interpolation.lower()
    if interp_key not in INTERPOLATION_MAP:
        raise ValueError(
            f"Interpolation '{interpolation}' không hợp lệ. Chọn một trong: {list(INTERPOLATION_MAP)}"
        )
    target_h, target_w = int(size[0]), int(size[1])
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return image
    return cv2.resize(image, (target_w, target_h), interpolation=INTERPOLATION_MAP[interp_key])


def normalize_image(
    image: np.ndarray,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    scale_to_unit: bool = True,
    norm_mode: str = "train",
) -> np.ndarray:
    """Chuẩn hóa pixel theo từng kênh (x / 255 - mean) / std, trả về float32."""
    resolved_mean, resolved_std = resolve_norm_stats(norm_mode=norm_mode, mean=mean, std=std)
    std_arr = np.asarray(resolved_std, dtype=np.float32)
    if np.any(std_arr <= 0):
        raise ValueError(f"Giá trị std phải > 0, nhận được {resolved_std}")

    arr = np.asarray(image, dtype=np.float32)
    if scale_to_unit and (image.dtype == np.uint8 or arr.max() > 1.0):
        arr = arr / 255.0

    mean_arr = np.asarray(resolved_mean, dtype=np.float32)
    return ((arr - mean_arr) / std_arr).astype(np.float32)


def denormalize_image(
    image: np.ndarray,
    mean: Sequence[float] = TRAIN_RGB_MEAN,
    std: Sequence[float] = TRAIN_RGB_STD,
) -> np.ndarray:
    """Khôi phục ảnh đã Normalize về uint8 [0, 255] để trực quan hóa."""
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)
    restored = (np.asarray(image, dtype=np.float32) * std_arr + mean_arr) * 255.0
    return np.clip(restored, 0.0, 255.0).astype(np.uint8)


def apply_gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.0,
) -> np.ndarray:
    """Lọc làm mượt và giảm nhiễu Gaussian trên ảnh RGB."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size phải là số nguyên dương lẻ, nhận được {kernel_size}")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma)


def apply_median_filter(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    """Lọc trung vị (Median Filter) giúp giảm nhiễu muối tiêu và giữ biên tốt hơn."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size phải là số nguyên lẻ >= 3, nhận được {kernel_size}")
    img_u8 = _ensure_uint8_rgb(image)
    return cv2.medianBlur(img_u8, kernel_size)


def apply_histogram_equalization(
    image: np.ndarray,
    color_space: str = "ycrcb",
) -> np.ndarray:
    """Cân bằng Histogram toàn cục.

    Mặc định cân bằng trên kênh độ sáng Y (YCrCb) để tăng tương phản mà không làm lệch sắc độ lá.
    """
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
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    color_space: str = "lab",
) -> np.ndarray:
    """Áp dụng CLAHE (Contrast Limited Adaptive Histogram Equalization) lên kênh độ sáng."""
    if clip_limit <= 0:
        raise ValueError(f"clip_limit phải > 0, nhận được {clip_limit}")
    img_u8 = _ensure_uint8_rgb(image)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)

    cs = color_space.lower()
    if cs == "lab":
        lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if cs == "ycrcb":
        ycrcb = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    raise ValueError(f"color_space '{color_space}' không hợp lệ. Chọn 'lab' hoặc 'ycrcb'.")


def preprocess_image(
    image: np.ndarray,
    size: tuple[int, int] = (224, 224),
    interpolation: str = "bilinear",
    denoise: str | None = None,
    denoise_kernel: int = 5,
    enhance: str | None = None,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: tuple[int, int] = (8, 8),
    normalize: bool = True,
    norm_mode: str = "train",
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> np.ndarray:
    """Pipeline tiền xử lý nhất quán cho train/val/test và inference.

    Thứ tự cố định: [Denoise] -> [Contrast Enhance] -> Resize -> [Normalize].
    """
    out = _ensure_uint8_rgb(image)

    if denoise is not None:
        d_key = denoise.lower()
        if d_key == "gaussian":
            out = apply_gaussian_filter(out, kernel_size=denoise_kernel)
        elif d_key == "median":
            out = apply_median_filter(out, kernel_size=denoise_kernel)
        else:
            raise ValueError(f"denoise '{denoise}' không hợp lệ. Chọn None, 'gaussian' hoặc 'median'.")

    if enhance is not None:
        e_key = enhance.lower()
        if e_key in ("he", "hist_eq"):
            out = apply_histogram_equalization(out)
        elif e_key == "clahe":
            out = apply_clahe(out, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid)
        else:
            raise ValueError(f"enhance '{enhance}' không hợp lệ. Chọn None, 'he' hoặc 'clahe'.")

    out = resize_image(out, size=size, interpolation=interpolation)

    if normalize:
        return normalize_image(out, mean=mean, std=std, scale_to_unit=True, norm_mode=norm_mode)
    return out
