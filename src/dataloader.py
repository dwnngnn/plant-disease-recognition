"""Builder tạo PyTorch DataLoader từ các Dataset đã chia sẵn (train/val/test)."""

from __future__ import annotations

import random
import warnings
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import TrainingConfig, validate_num_classes


def seed_worker(worker_id: int) -> None:
    """Khởi tạo seed độc lập cho mỗi DataLoader worker để tránh trùng ngẫu nhiên."""
    worker_info = torch.utils.data.get_worker_info()
    worker_seed = int(worker_info.seed) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    dataset = worker_info.dataset
    augmenter = getattr(dataset, "augmenter", None)
    if augmenter is not None and hasattr(augmenter, "reseed"):
        augmenter.reseed(worker_seed)


def _validate_dataset(dataset: Dataset[Any], split_name: str) -> None:
    """Kiểm tra Dataset đầu vào hợp lệ và không rỗng."""
    if dataset is None:
        raise ValueError(f"Dataset '{split_name}' không được phép là None.")
    if len(dataset) == 0:  # type: ignore[arg-type]
        raise ValueError(f"Dataset '{split_name}' đang rỗng (0 mẫu).")


def extract_train_class_counts(train_dataset: Dataset[Any], num_classes: int) -> np.ndarray:
    """Trích xuất số lượng mẫu từng lớp trên tập train để tính trọng số lớp.

    Ưu tiên đọc thuộc tính `labels` hoặc `targets` để tránh decode ảnh không cần thiết.
    """
    _validate_dataset(train_dataset, "train")
    validate_num_classes(num_classes)

    raw_labels: Any = None
    for attr in ("labels", "targets"):
        if hasattr(train_dataset, attr):
            raw_labels = getattr(train_dataset, attr)
            break

    if raw_labels is None and hasattr(train_dataset, "samples"):
        raw_labels = [sample[1] for sample in train_dataset.samples]
    if raw_labels is None and hasattr(train_dataset, "dataset") and hasattr(train_dataset, "indices"):
        base_targets = getattr(train_dataset.dataset, "targets", None)
        if base_targets is None:
            base_targets = getattr(train_dataset.dataset, "labels", None)
        if base_targets is not None:
            raw_labels = [base_targets[int(i)] for i in train_dataset.indices]
    if raw_labels is None:
        raise ValueError("train_dataset cần cung cấp .labels, .targets, .samples hoặc Subset của dataset hỗ trợ nhãn.")

    labels_arr = np.asarray(raw_labels, dtype=np.int64)
    if labels_arr.ndim != 1 or len(labels_arr) == 0:
        raise ValueError("Danh sách nhãn của train_dataset không hợp lệ hoặc rỗng.")
    if labels_arr.min() < 0 or labels_arr.max() >= num_classes:
        min_lbl, max_lbl = int(labels_arr.min()), int(labels_arr.max())
        raise ValueError(
            f"Nhãn lớp ngoài phạm vi [0, {num_classes - 1}]: min={min_lbl}, max={max_lbl}"
        )

    counts = np.bincount(labels_arr, minlength=num_classes)
    if np.any(counts <= 0):
        empty_classes = np.where(counts <= 0)[0].tolist()
        raise ValueError(f"Có lớp không có mẫu nào trong tập train: {empty_classes}")
    return counts


def build_dataloaders(
    train_dataset: Dataset[Any],
    val_dataset: Dataset[Any],
    test_dataset: Dataset[Any],
    config: TrainingConfig,
    pin_memory: bool | None = None,
) -> dict[str, DataLoader[Any]]:
    """Tạo bộ DataLoader tối ưu cho train/val/test từ các Dataset đã chuẩn bị sẵn.

    Tham số:
    - train_dataset, val_dataset, test_dataset: Các PyTorch Dataset đã tiền xử lý và chia tập.
    - config: Cấu hình `TrainingConfig` quyết định `batch_size`, `num_workers`, `seed`.
    - pin_memory: Tự động bật khi có CUDA (nếu truyền `None`).
    """
    _validate_dataset(train_dataset, "train")
    _validate_dataset(val_dataset, "val")
    _validate_dataset(test_dataset, "test")

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    worker_init = seed_worker if config.num_workers > 0 else None

    train_generator = torch.Generator()
    train_generator.manual_seed(config.seed)

    drop_last = False
    if len(train_dataset) % config.batch_size == 1:
        drop_last = True
        warnings.warn(
            "Kích thước batch cuối chỉ có 1 mẫu; bật drop_last=True cho train để tránh lỗi BatchNorm.",
            RuntimeWarning,
            stacklevel=2,
        )

    common_kwargs: dict[str, Any] = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": use_pin_memory,
        "worker_init_fn": worker_init,
    }

    return {
        "train": DataLoader(
            train_dataset,
            shuffle=True,
            generator=train_generator,
            drop_last=drop_last,
            **common_kwargs,
        ),
        "val": DataLoader(val_dataset, shuffle=False, **common_kwargs),
        "test": DataLoader(test_dataset, shuffle=False, **common_kwargs),
    }
