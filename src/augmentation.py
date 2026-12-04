"""Augmentation cho tập huấn luyện bài toán nhận diện bệnh lá cây.

Chỉ áp dụng ngẫu nhiên trên tập Train, tuyệt đối không áp dụng lên Validation/Test.
Các phép biến đổi:
1. Horizontal Flip
2. Rotation
3. Brightness
4. Zoom / Crop
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def _get_rng(rng: np.random.Generator | None = None, seed: int | None = None) -> np.random.Generator:
    """Trả về bộ sinh số ngẫu nhiên tái lập được."""
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def random_horizontal_flip(
    image: np.ndarray,
    p: float = 0.5,
    rng: np.random.Generator | None = None,
    force: bool = False,
) -> np.ndarray:
    """Lật ngang ảnh theo xác suất p (hoặc ép lật khi force=True để minh họa)."""
    gen = _get_rng(rng)
    if force or gen.random() < p:
        return np.ascontiguousarray(image[:, ::-1, :])
    return image.copy()


def random_rotation(
    image: np.ndarray,
    max_angle: float = 15.0,
    p: float = 0.5,
    rng: np.random.Generator | None = None,
    angle: float | None = None,
) -> np.ndarray:
    """Xoay ảnh quanh tâm trong khoảng [-max_angle, +max_angle] độ với biên reflect."""
    gen = _get_rng(rng)
    if angle is None:
        if gen.random() >= p:
            return image.copy()
        rot_angle = float(gen.uniform(-max_angle, max_angle))
    else:
        rot_angle = float(angle)

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, rot_angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def random_brightness(
    image: np.ndarray,
    brightness_range: tuple[float, float] = (0.85, 1.15),
    p: float = 0.5,
    rng: np.random.Generator | None = None,
    factor: float | None = None,
) -> np.ndarray:
    """Điều chỉnh độ sáng nhẹ (nhân hệ số) giữ nguyên sắc độ triệu chứng bệnh."""
    low, high = brightness_range
    if low <= 0 or low > high:
        raise ValueError(f"brightness_range không hợp lệ: {brightness_range}")

    gen = _get_rng(rng)
    if factor is None:
        if gen.random() >= p:
            return image.copy()
        scale = float(gen.uniform(low, high))
    else:
        scale = float(factor)

    out = np.asarray(image, dtype=np.float32) * scale
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def random_zoom_crop(
    image: np.ndarray,
    scale_range: tuple[float, float] = (0.80, 1.0),
    p: float = 0.5,
    rng: np.random.Generator | None = None,
    scale: float | None = None,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Crop một vùng tỉ lệ [scale_min, scale_max] rồi resize về target_size (hoặc kích thước gốc)."""
    low, high = scale_range
    if not (0.1 <= low <= high <= 1.0):
        raise ValueError(f"scale_range phải nằm trong [0.1, 1.0], nhận được {scale_range}")

    gen = _get_rng(rng)
    if scale is None:
        if gen.random() >= p:
            return image.copy()
        crop_scale = float(gen.uniform(low, high))
    else:
        crop_scale = float(scale)

    h, w = image.shape[:2]
    crop_h = max(1, int(round(h * crop_scale)))
    crop_w = max(1, int(round(w * crop_scale)))

    max_y = max(0, h - crop_h)
    max_x = max(0, w - crop_w)
    top = int(gen.integers(0, max_y + 1)) if max_y > 0 else 0
    left = int(gen.integers(0, max_x + 1)) if max_x > 0 else 0

    cropped = image[top : top + crop_h, left : left + crop_w]
    out_h, out_w = (int(target_size[0]), int(target_size[1])) if target_size is not None else (h, w)
    return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


@dataclass
class TrainAugmenter:
    """Pipeline augmentation có kiểm soát seed, chỉ dùng cho tập Train."""

    flip_prob: float = 0.5
    rotate_prob: float = 0.5
    max_angle: float = 15.0
    brightness_prob: float = 0.5
    brightness_range: tuple[float, float] = (0.85, 1.15)
    zoom_crop_prob: float = 0.5
    scale_range: tuple[float, float] = (0.80, 1.0)
    target_size: tuple[int, int] | None = None
    seed: int = 42
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def reset_seed(self) -> None:
        """Đặt lại bộ sinh số ngẫu nhiên về seed ban đầu."""
        self._rng = np.random.default_rng(self.seed)

    def reseed(self, seed: int) -> None:
        """Cập nhật seed mới (hữu ích cho từng DataLoader worker khi multiprocessing)."""
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def __call__(self, image: np.ndarray, split: str = "train") -> np.ndarray:
        """Áp dụng chuỗi augmentation khi split == 'train'."""
        if split != "train":
            raise ValueError(
                f"Không được phép áp dụng augmentation trên tập '{split}'. Chỉ áp dụng cho 'train'."
            )
        out = random_horizontal_flip(image, p=self.flip_prob, rng=self._rng)
        out = random_rotation(out, max_angle=self.max_angle, p=self.rotate_prob, rng=self._rng)
        out = random_zoom_crop(
            out,
            scale_range=self.scale_range,
            p=self.zoom_crop_prob,
            rng=self._rng,
            target_size=self.target_size,
        )
        out = random_brightness(out, brightness_range=self.brightness_range, p=self.brightness_prob, rng=self._rng)
        return out
