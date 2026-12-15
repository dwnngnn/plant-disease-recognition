"""Tạo PyTorch DataLoader cho train/val/test."""

import warnings

import torch
from torch.utils.data import DataLoader

from src.dataset import seed_worker


def _check_not_empty(dataset, split_name):
    if dataset is None or len(dataset) == 0:
        raise ValueError(f"Dataset '{split_name}' đang rỗng hoặc là None.")


def build_dataloaders(train_dataset, val_dataset, test_dataset, config, pin_memory=None):
    """Trả về dict {"train", "val", "test"} gồm các DataLoader."""
    _check_not_empty(train_dataset, "train")
    _check_not_empty(val_dataset, "val")
    _check_not_empty(test_dataset, "test")

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_generator = torch.Generator()
    train_generator.manual_seed(config.seed)

    # Batch cuối chỉ có 1 mẫu sẽ làm BatchNorm báo lỗi -> bỏ batch đó
    drop_last = len(train_dataset) % config.batch_size == 1
    if drop_last:
        warnings.warn(
            "Batch cuối của train chỉ có 1 mẫu; bật drop_last=True để tránh lỗi BatchNorm.",
            RuntimeWarning,
            stacklevel=2,
        )

    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker if config.num_workers > 0 else None,
        "persistent_workers": config.num_workers > 0,
    }
    return {
        "train": DataLoader(
            train_dataset, shuffle=True, generator=train_generator, drop_last=drop_last, **common
        ),
        "val": DataLoader(val_dataset, shuffle=False, **common),
        "test": DataLoader(test_dataset, shuffle=False, **common),
    }