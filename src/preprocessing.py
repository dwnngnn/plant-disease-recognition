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

import random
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

# Mean/Std thực tế của tập Train sau xử lý ảnh số processed_v2 (14.436 ảnh)
PROCESSED_V2_MEAN: tuple[float, float, float] = (0.4591, 0.4753, 0.4114)
PROCESSED_V2_STD: tuple[float, float, float] = (0.1894, 0.1664, 0.2036)

# Mean/Std thực tế của tập Train trộn đa miền mixed_v2 (15.530 ảnh = 14.436 PV + 1.094 PlantDoc)
MIXED_V2_MEAN: tuple[float, float, float] = (0.4569, 0.4779, 0.4055)
MIXED_V2_STD: tuple[float, float, float] = (0.1937, 0.1725, 0.2078)

# Mean/Std thực tế của tập Train trộn đa miền mixed_v3 (17.249 ảnh = 14.436 PV + 1.094 PlantDoc + 1.719 PlantWild)
MIXED_V3_MEAN: tuple[float, float, float] = (0.4554, 0.4807, 0.3972)
MIXED_V3_STD: tuple[float, float, float] = (0.1984, 0.1793, 0.2115)

# Tiền tố mặc định và trọng số sampler khuyến nghị cho ảnh thực địa ngoài đồng ruộng (PlantDoc & PlantWild)
OUTDOOR_PREFIXES: tuple[str, ...] = ("plantdoc__", "plantwild__")
DEFAULT_MIXED_V3_OUTDOOR_WEIGHT: float = 2.5

# Màu nền xám trung tính xấp xỉ nền phòng thí nghiệm PlantVillage (Mean RGB tập Train)
PLANTVILLAGE_BG_RGB: tuple[int, int, int] = (117, 121, 105)

# Cache session rembg theo tên model để không nạp lại nhiều lần
_REMBG_SESSIONS: dict[str, object] = {}

VALID_NORM_MODES = ("train", "imagenet", "processed_v2", "mixed_v2", "mixed_v3")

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
    """Trả về cặp (mean, std) theo norm_mode ('train', 'imagenet', 'processed_v2', 'mixed_v2' hoặc 'mixed_v3') hoặc tham số truyền trực tiếp."""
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
    if mode_key == "processed_v2":
        return PROCESSED_V2_MEAN, PROCESSED_V2_STD
    if mode_key == "mixed_v2":
        return MIXED_V2_MEAN, MIXED_V2_STD
    if mode_key == "mixed_v3":
        return MIXED_V3_MEAN, MIXED_V3_STD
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


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 5,
    sigma_color: float = 15.0,
    sigma_space: float = 15.0,
) -> np.ndarray:
    """Lọc Bilateral giảm nhiễu nền nhưng giữ nguyên đường biên vết bệnh lá."""
    if d <= 0:
        raise ValueError(f"d phải là số nguyên dương, nhận được {d}")
    img_u8 = _ensure_uint8_rgb(image)
    return cv2.bilateralFilter(img_u8, d=int(d), sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))


def apply_unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.0,
    amount: float = 0.35,
) -> np.ndarray:
    """Làm nét nhẹ đường biên tổn thương bằng Unsharp Mask mà không lệch màu lá."""
    if sigma <= 0:
        raise ValueError(f"sigma phải > 0, nhận được {sigma}")
    if amount < 0:
        raise ValueError(f"amount phải >= 0, nhận được {amount}")
    img_u8 = _ensure_uint8_rgb(image)
    blurred = cv2.GaussianBlur(img_u8, (0, 0), sigmaX=float(sigma))
    return cv2.addWeighted(img_u8, 1.0 + float(amount), blurred, -float(amount), 0)


def _keep_largest_component(mask_u8: np.ndarray, fill_holes: bool = True) -> np.ndarray:
    """Giữ lại vùng liên thông lớn nhất trong mặt nạ nhị phân uint8 và tùy chọn lấp lỗ trống bên trong."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.where(labels == largest, 255, 0).astype(np.uint8)
    if fill_holes:
        contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            filled = np.zeros_like(out)
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
            out = filled
    return out


def crop_to_mask_square(
    rgb: np.ndarray,
    mask: np.ndarray,
    pad_ratio: float = 0.08,
    bg_color: tuple[int, int, int] = PLANTVILLAGE_BG_RGB,
) -> np.ndarray:
    """Cắt sát bounding box vùng lá liên thông lớn nhất thành hình vuông (ROI Tight Crop).

    Thêm đệm pad_ratio quanh khung bao và điền phần đệm bằng bg_color để đưa tỷ lệ lá
    về tương đương PlantVillage trước khi resize 224x224.
    """
    if pad_ratio < 0.0:
        raise ValueError(f"pad_ratio phải >= 0.0, nhận được {pad_ratio}")

    img_u8 = _ensure_uint8_rgb(rgb)
    h, w = img_u8.shape[:2]

    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3:
        mask_arr = mask_arr[:, :, 0]
    if mask_arr.shape[:2] != (h, w):
        mask_arr = cv2.resize(mask_arr, (w, h), interpolation=cv2.INTER_NEAREST)

    bin_mask = np.where(mask_arr > 127, 255, 0).astype(np.uint8)
    bin_mask = _keep_largest_component(bin_mask, fill_holes=True)

    if int(np.count_nonzero(bin_mask)) < 0.02 * (h * w):
        return img_u8.copy()

    x, y, bw, bh = cv2.boundingRect(bin_mask)
    side = max(int(bw), int(bh))
    pad = int(round(side * float(pad_ratio)))
    sq = max(16, side + 2 * pad)

    canvas = np.empty((sq, sq, 3), dtype=np.uint8)
    canvas[:, :] = np.asarray(bg_color, dtype=np.uint8).reshape(1, 1, 3)

    # Đặt tâm bounding box vào chính giữa khung vuông sq x sq
    dst_x0 = (sq - bw) // 2
    dst_y0 = (sq - bh) // 2
    src_x0 = max(0, x)
    src_y0 = max(0, y)
    src_x1 = min(w, x + bw)
    src_y1 = min(h, y + bh)

    copy_w = src_x1 - src_x0
    copy_h = src_y1 - src_y0
    if copy_w <= 0 or copy_h <= 0:
        return img_u8.copy()

    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = img_u8[src_y0:src_y1, src_x0:src_x1]
    return canvas


def _alpha_composite_bg(
    img_u8: np.ndarray,
    fg_mask: np.ndarray,
    bg_color: tuple[int, int, int] = PLANTVILLAGE_BG_RGB,
    feather: bool = True,
) -> np.ndarray:
    """Alpha-blend ảnh foreground lên màu nền đồng nhất với tùy chọn làm mềm biên mask."""
    alpha = fg_mask.astype(np.float32) / 255.0
    if feather:
        alpha = cv2.GaussianBlur(alpha, (5, 5), sigmaX=1.0)
    alpha3 = alpha[:, :, None]
    bg_arr = np.asarray(bg_color, dtype=np.float32).reshape(1, 1, 3)
    out = img_u8.astype(np.float32) * alpha3 + bg_arr * (1.0 - alpha3)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def extract_leaf_mask_grabcut(
    image: np.ndarray,
    margin_ratio: float = 0.08,
    iters: int = 4,
    work_max_side: int | None = 256,
) -> np.ndarray | None:
    """Trích xuất mặt nạ nhị phân lá (0/255) bằng OpenCV GrabCut khung trung tâm."""
    if not (0.0 < margin_ratio < 0.45):
        raise ValueError(f"margin_ratio phải nằm trong (0.0, 0.45), nhận được {margin_ratio}")
    if iters < 1:
        raise ValueError(f"iters phải >= 1, nhận được {iters}")

    img_u8 = _ensure_uint8_rgb(image)
    h, w = img_u8.shape[:2]

    if work_max_side is not None and max(h, w) > int(work_max_side):
        scale = float(work_max_side) / float(max(h, w))
        wh = max(16, int(round(h * scale)))
        ww = max(16, int(round(w * scale)))
        work_rgb = cv2.resize(img_u8, (ww, wh), interpolation=cv2.INTER_AREA)
    else:
        wh, ww = h, w
        work_rgb = img_u8

    mx = max(2, int(round(ww * margin_ratio)))
    my = max(2, int(round(wh * margin_ratio)))
    rect_w = ww - 2 * mx
    rect_h = wh - 2 * my
    if rect_w < 10 or rect_h < 10:
        return None

    mask = np.zeros((wh, ww), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    work_bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)

    try:
        cv2.grabCut(work_bgr, mask, (mx, my, rect_w, rect_h), bgd_model, fgd_model, int(iters), cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg_mask = _keep_largest_component(fg_mask, fill_holes=True)

    if int(np.count_nonzero(fg_mask)) < 0.05 * (wh * ww):
        return None

    if (wh, ww) != (h, w):
        fg_mask = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        fg_mask = np.where(fg_mask > 127, 255, 0).astype(np.uint8)
    return fg_mask


def remove_background_grabcut(
    image: np.ndarray,
    margin_ratio: float = 0.08,
    iters: int = 4,
    bg_color: tuple[int, int, int] = PLANTVILLAGE_BG_RGB,
    feather: bool = True,
    work_max_side: int | None = 256,
    tight_crop: bool = False,
    pad_ratio: float = 0.08,
    return_mask: bool = False,
):
    """Tách nền ảnh lá bằng OpenCV GrabCut (khung trung tâm) và thay bằng nền xám đồng nhất.

    Tự động thu nhỏ tạm ảnh lớn (work_max_side) khi chạy GrabCut để tăng tốc (~3–4x), sau đó áp
    mặt nạ lên ảnh gốc để giữ nguyên độ nét. Nếu tight_crop=True sẽ crop vuông sát vùng lá.
    """
    img_u8 = _ensure_uint8_rgb(image)
    fg_mask = extract_leaf_mask_grabcut(
        img_u8,
        margin_ratio=margin_ratio,
        iters=iters,
        work_max_side=work_max_side,
    )
    if fg_mask is None:
        fallback_mask = np.full(img_u8.shape[:2], 255, dtype=np.uint8)
        return (img_u8.copy(), fallback_mask) if return_mask else img_u8.copy()

    out = _alpha_composite_bg(img_u8, fg_mask, bg_color=bg_color, feather=feather)
    if tight_crop:
        out = crop_to_mask_square(out, fg_mask, pad_ratio=pad_ratio, bg_color=bg_color)
    return (out, fg_mask) if return_mask else out


def get_rembg_session(model_name: str = "u2net"):
    """Khởi tạo và cache session rembg (lazy-import để không lỗi khi môi trường thiếu rembg)."""
    if model_name in _REMBG_SESSIONS:
        return _REMBG_SESSIONS[model_name]

    import rembg

    providers = None
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
    except ImportError:
        providers = None

    if providers is not None:
        try:
            sess = rembg.new_session(model_name=model_name, providers=providers)
        except TypeError:
            sess = rembg.new_session(model_name=model_name)
    else:
        sess = rembg.new_session(model_name=model_name)

    _REMBG_SESSIONS[model_name] = sess
    return sess


def extract_leaf_mask_rembg(
    image: np.ndarray,
    model_name: str = "u2net",
    session=None,
    fill_holes: bool = True,
) -> np.ndarray:
    """Trích xuất mặt nạ nhị phân lá (0/255) bằng rembg (lazy import, hỗ trợ u2net / u2netp)."""
    import rembg

    img_u8 = _ensure_uint8_rgb(image)
    sess = session if session is not None else get_rembg_session(model_name=model_name)
    mask_pil = rembg.remove(Image.fromarray(img_u8), session=sess, only_mask=True)
    mask_arr = np.asarray(mask_pil.convert("L"), dtype=np.uint8)
    if mask_arr.shape[:2] != img_u8.shape[:2]:
        mask_arr = cv2.resize(mask_arr, (img_u8.shape[1], img_u8.shape[0]), interpolation=cv2.INTER_LINEAR)

    bin_mask = np.where(mask_arr >= 128, 255, 0).astype(np.uint8)
    bin_mask = _keep_largest_component(bin_mask, fill_holes=fill_holes)

    if int(np.count_nonzero(bin_mask)) < 0.02 * (img_u8.shape[0] * img_u8.shape[1]):
        return np.full(img_u8.shape[:2], 255, dtype=np.uint8)
    return bin_mask


def remove_background_rembg(
    image: np.ndarray,
    model_name: str = "u2net",
    session=None,
    bg_color: tuple[int, int, int] = PLANTVILLAGE_BG_RGB,
    feather: bool = True,
    tight_crop: bool = True,
    pad_ratio: float = 0.08,
    return_mask: bool = False,
):
    """Tách nền ảnh lá bằng mô hình học sâu rembg (lazy import) và thay bằng nền xám đồng nhất."""
    img_u8 = _ensure_uint8_rgb(image)
    fg_mask = extract_leaf_mask_rembg(img_u8, model_name=model_name, session=session, fill_holes=True)
    out = _alpha_composite_bg(img_u8, fg_mask, bg_color=bg_color, feather=feather)
    if tight_crop:
        out = crop_to_mask_square(out, fg_mask, pad_ratio=pad_ratio, bg_color=bg_color)
    return (out, fg_mask) if return_mask else out


def preprocess_image_v2(
    image: np.ndarray,
    size: tuple[int, int] = (224, 224),
    remove_bg: bool | str = False,
    tight_crop: bool = False,
    pad_ratio: float = 0.08,
    rembg_model: str = "u2net",
    rembg_session=None,
) -> np.ndarray:
    """Pipeline xử lý ảnh số processed_v2 (giữ biên, sắc nét viền bệnh, giữ màu gốc).

    Thứ tự: RGB uint8 -> [Tách nền (grabcut/rembg) + tùy chọn tight_crop] -> Bilateral(d=5, 15, 15) -> UnsharpMask(sigma=1.0, amount=0.35) -> Resize(INTER_AREA).
    """
    out = _ensure_uint8_rgb(image)
    if remove_bg is True or (isinstance(remove_bg, str) and remove_bg.lower() == "grabcut"):
        out = remove_background_grabcut(out, tight_crop=tight_crop, pad_ratio=pad_ratio)
    elif isinstance(remove_bg, str) and remove_bg.lower() == "rembg":
        out = remove_background_rembg(
            out,
            model_name=rembg_model,
            session=rembg_session,
            tight_crop=tight_crop,
            pad_ratio=pad_ratio,
        )
    elif remove_bg not in (False, None, "", "none"):
        raise ValueError(f"remove_bg='{remove_bg}' không hợp lệ. Chọn False, True/'grabcut', hoặc 'rembg'.")

    out = apply_bilateral_filter(out, d=5, sigma_color=15.0, sigma_space=15.0)
    out = apply_unsharp_mask(out, sigma=1.0, amount=0.35)
    return resize_image(out, size=size, interpolation="area")


class RandomBackgroundTransform:
    """Ghép lá lên nền ngẫu nhiên từ mask tách sẵn trên đĩa (chỉ dùng cho tập Train).

    Tuyệt đối không gọi rembg on-the-fly trong DataLoader.
    Mặc định: 30% giữ nền gốc, ~50% ghép lên ảnh nền tự nhiên/texture (làm mờ hậu cảnh DOF),
    ~20% nền gradient + nhiễu màu đa tỷ lệ + dải bóng nhẹ.
    """

    def __init__(
        self,
        bg_image_paths: Sequence[Path | str] | None = None,
        p: float = 0.7,
        natural_ratio: float = 5.0 / 7.0,
        feather_kernel: int = 5,
        dof_blur_kernels: tuple[int, ...] = (3, 5, 7),
        seed: int | None = None,
    ) -> None:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p phải nằm trong [0.0, 1.0], nhận được {p}")
        if not (0.0 <= natural_ratio <= 1.0):
            raise ValueError(f"natural_ratio phải nằm trong [0.0, 1.0], nhận được {natural_ratio}")
        if feather_kernel not in (0, 3, 5):
            raise ValueError(f"feather_kernel phải là 0, 3 hoặc 5, nhận được {feather_kernel}")

        self.bg_image_paths = [str(x) for x in bg_image_paths] if bg_image_paths else []
        self.p = float(p)
        self.natural_ratio = float(natural_ratio)
        self.feather_kernel = int(feather_kernel)
        self.dof_blur_kernels = tuple(int(k) for k in dof_blur_kernels if int(k) >= 3 and int(k) % 2 == 1)
        self._rng = random.Random(seed)

    def _sample_procedural_bg(self, h: int, w: int) -> np.ndarray:
        """Sinh nền gradient tông tự nhiên + nhiễu màu mờ + dải bóng mềm."""
        palettes = [
            ((35, 65, 25), (90, 130, 55)),    # lá xanh đậm -> xanh lá sáng
            ((65, 50, 35), (120, 95, 70)),    # đất nâu tối -> đất sáng
            ((40, 55, 45), (150, 165, 145)),  # bóng râm -> trời dịu
            ((25, 35, 22), (80, 100, 65)),    # tán rậm
            ((85, 80, 60), (165, 155, 125)),  # nền cỏ khô/đất cát
        ]
        c1, c2 = self._rng.choice(palettes)
        angle = self._rng.uniform(0.0, 2.0 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ny = yy / max(1.0, h - 1.0) - 0.5
        nx = xx / max(1.0, w - 1.0) - 0.5
        proj = nx * np.cos(angle) + ny * np.sin(angle) + 0.5
        proj = np.clip(proj, 0.0, 1.0)[:, :, None]

        c1_arr = np.asarray(c1, dtype=np.float32).reshape(1, 1, 3)
        c2_arr = np.asarray(c2, dtype=np.float32).reshape(1, 1, 3)
        bg = c1_arr * (1.0 - proj) + c2_arr * proj

        # Nhiễu màu tự nhiên tương quan nhẹ theo độ sáng (tránh nhiễu cầu vồng)
        seed_int = self._rng.randint(0, 2**31 - 1)
        np_rng = np.random.default_rng(seed_int)
        coarse_h, coarse_w = max(4, h // 16), max(4, w // 16)
        luma_noise = np_rng.normal(0.0, 18.0, size=(coarse_h, coarse_w, 1)).astype(np.float32)
        chroma_noise = np_rng.normal(0.0, 6.0, size=(coarse_h, coarse_w, 3)).astype(np.float32)
        noise_up = cv2.resize(luma_noise + chroma_noise, (w, h), interpolation=cv2.INTER_CUBIC)
        bg = cv2.GaussianBlur(bg + noise_up, (7, 7), sigmaX=0)

        # Dải bóng chéo nhẹ mô phỏng ánh nắng qua kẽ lá
        if self._rng.random() < 0.7:
            sh_center = self._rng.uniform(0.2, 0.8)
            sh_width = self._rng.uniform(0.12, 0.30)
            shadow = 1.0 - self._rng.uniform(0.20, 0.45) * np.exp(-0.5 * ((proj[:, :, 0] - sh_center) / sh_width) ** 2)
            bg = bg * shadow[:, :, None]

        return np.clip(bg, 0.0, 255.0).astype(np.uint8)

    def _sample_natural_bg(self, h: int, w: int) -> np.ndarray:
        """Crop ngẫu nhiên từ tập ảnh texture/tự nhiên (như DTD) + làm mờ nhẹ giả lập DOF."""
        if not self.bg_image_paths:
            return self._sample_procedural_bg(h, w)

        for _ in range(3):
            bg_path = self._rng.choice(self.bg_image_paths)
            try:
                with Image.open(bg_path) as im:
                    bg_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                bh, bw = bg_rgb.shape[:2]
                if bh < 32 or bw < 32:
                    continue
                min_side = min(bh, bw)
                crop_side = max(24, int(round(min_side * self._rng.uniform(0.5, 1.0))))
                top = self._rng.randint(0, max(0, bh - crop_side))
                left = self._rng.randint(0, max(0, bw - crop_side))
                crop = bg_rgb[top : top + crop_side, left : left + crop_side]
                resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
                if self.dof_blur_kernels:
                    k = self._rng.choice(self.dof_blur_kernels)
                    resized = cv2.GaussianBlur(resized, (k, k), sigmaX=0)
                return resized
            except OSError:
                continue

        return self._sample_procedural_bg(h, w)

    def __call__(self, image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        img_u8 = _ensure_uint8_rgb(image)
        if mask is None or self._rng.random() >= self.p:
            return img_u8

        h, w = img_u8.shape[:2]
        mask_arr = np.asarray(mask)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[:, :, 0]
        if mask_arr.shape[:2] != (h, w):
            mask_arr = cv2.resize(mask_arr, (w, h), interpolation=cv2.INTER_NEAREST)

        bin_mask = np.where(mask_arr > 127, 255, 0).astype(np.uint8)
        if int(np.count_nonzero(bin_mask)) < 0.05 * (h * w):
            return img_u8

        if self.bg_image_paths and self._rng.random() < self.natural_ratio:
            bg = self._sample_natural_bg(h, w)
        else:
            bg = self._sample_procedural_bg(h, w)

        alpha = bin_mask.astype(np.float32) / 255.0
        if self.feather_kernel in (3, 5):
            alpha = cv2.GaussianBlur(alpha, (self.feather_kernel, self.feather_kernel), sigmaX=0)
        alpha3 = alpha[:, :, None]
        out = img_u8.astype(np.float32) * alpha3 + bg.astype(np.float32) * (1.0 - alpha3)
        return np.clip(out, 0.0, 255.0).astype(np.uint8)


def build_bg_rand_dataset_and_transforms(
    train_dir: Path | str,
    mask_dir: Path | str,
    bg_image_paths: Sequence[Path | str] | None = None,
    image_size: tuple[int, int] = (224, 224),
    norm_mode: str = "processed_v2",
    p_bg: float = 0.7,
    feather_kernel: int = 5,
):
    """Tạo MaskedImageFolder (đọc ảnh + mask đã tách sẵn + RandomBackgroundTransform) và eval_transform sạch."""
    from torchvision import transforms
    from torchvision.datasets import ImageFolder

    mean, std = resolve_norm_stats(norm_mode=norm_mode)
    mean_list = [float(x) for x in mean]
    std_list = [float(x) for x in std]

    bg_transform = RandomBackgroundTransform(
        bg_image_paths=bg_image_paths,
        p=p_bg,
        natural_ratio=5.0 / 7.0,
        feather_kernel=feather_kernel,
    )

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_list, std=std_list),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_list, std=std_list),
    ])

    mask_root = Path(mask_dir)

    class MaskedImageFolder(ImageFolder):
        """ImageFolder đọc song song mask nhị phân tách sẵn từ mask_dir (không chạy rembg on-the-fly)."""

        def __getitem__(self, index: int):
            path, target = self.samples[index]
            img_path = Path(path)
            rgb = load_rgb_image(img_path)

            cls_name = img_path.parent.name
            mask_path_png = mask_root / cls_name / f"{img_path.stem}.png"
            mask_path_jpg = mask_root / cls_name / f"{img_path.stem}.jpg"
            mask_arr = None
            if mask_path_png.exists():
                mask_arr = cv2.imread(str(mask_path_png), cv2.IMREAD_GRAYSCALE)
            elif mask_path_jpg.exists():
                mask_arr = cv2.imread(str(mask_path_jpg), cv2.IMREAD_GRAYSCALE)

            mixed_rgb = bg_transform(rgb, mask_arr)
            sample = Image.fromarray(mixed_rgb)
            if self.transform is not None:
                sample = self.transform(sample)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return sample, target

    train_dataset = MaskedImageFolder(root=str(train_dir), transform=train_tf)
    return train_dataset, eval_tf, bg_transform, mean_list, std_list


def build_torchvision_transforms(
    image_size: tuple[int, int] = (224, 224),
    norm_mode: str = "processed_v2",
    use_augmentation: bool = True,
):
    """Tạo bộ transform torchvision tách biệt cho train/eval (lazy-import để an toàn khi thiếu Torch)."""
    from torchvision import transforms

    mean, std = resolve_norm_stats(norm_mode=norm_mode)
    mean_list = [float(x) for x in mean]
    std_list = [float(x) for x in std]

    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean_list, std=std_list),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean_list, std=std_list),
        ])

    eval_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_list, std=std_list),
    ])
    return train_transform, eval_transform, mean_list, std_list


def build_mixed_domain_sampler(
    dataset,
    outdoor_weight: float = DEFAULT_MIXED_V3_OUTDOOR_WEIGHT,
    outdoor_prefixes: Sequence[str] | str = OUTDOOR_PREFIXES,
    plantdoc_weight: float | None = None,
    plantdoc_prefix: str | None = None,
):
    """Tạo WeightedRandomSampler cân bằng miền cho dataset trộn PlantVillage + PlantDoc (+ PlantWild).

    Dùng lazy-import PyTorch để không lỗi DLL trên môi trường chỉ chạy xử lý ảnh.
    - Mặc định outdoor_weight=2.5 (khuyến nghị cho mixed_v3: ~32.8% đồng ruộng / ~67.2% PV mỗi batch).
    - Tương thích ngược 100% với code cũ truyền keyword plantdoc_weight / plantdoc_prefix.
    """
    weight = float(plantdoc_weight) if plantdoc_weight is not None else float(outdoor_weight)
    if weight <= 0:
        raise ValueError(f"Trọng số sampler phải > 0, nhận được {weight}")

    if plantdoc_prefix is not None:
        prefixes = (plantdoc_prefix,) if isinstance(plantdoc_prefix, str) else tuple(plantdoc_prefix)
    elif isinstance(outdoor_prefixes, str):
        prefixes = (outdoor_prefixes,)
    else:
        prefixes = tuple(outdoor_prefixes)

    import torch
    from torch.utils.data import WeightedRandomSampler

    weights = [
        weight if Path(path).name.startswith(prefixes) else 1.0
        for path, _ in dataset.samples
    ]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )
