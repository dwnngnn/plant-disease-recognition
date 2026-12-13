"""Builder khởi tạo Loss Function, Optimizer và Learning Rate Scheduler."""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from src.config import validate_model_name, validate_num_classes

SIMPLE_CNN_LR = 1e-3
RESNET_BACKBONE_LR = 1e-4
RESNET_HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
COSINE_ETA_MIN = 1e-6

MODEL_SCHEDULE_PARAMS: dict[str, tuple[int, int]] = {
    "simple_cnn": (30, 7),         # (max_epochs, early_stopping_patience)
    "resnet18_improved": (25, 5),  # (max_epochs, early_stopping_patience)
}


def get_differential_param_groups(model: nn.Module, backbone_lr: float = 1e-4, head_lr: float = 1e-3) -> list[dict[str, object]]:
    """Group trainable backbone and classifier parameters at separate learning rates."""
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc.")]
    if not backbone or not head:
        raise ValueError("Không thể tách Differential LR: thiếu backbone hoặc head fc.")
    return [{"params": backbone, "lr": backbone_lr}, {"params": head, "lr": head_lr}]


def compute_smoothed_class_weights(
    train_counts: Sequence[int] | np.ndarray,
    num_classes: int,
) -> torch.Tensor:
    """Tính trọng số lớp làm mượt từ số lượng mẫu train.

    Công thức:
    - `weights = (N / (K * counts)) ** 0.5`: làm mượt chênh lệch tần suất bằng căn bậc hai.
    - Chia cho trung bình giúp vector dễ đọc quanh 1.0; với CrossEntropyLoss(reduction="mean"),
      hệ số tỷ lệ chung bị triệt tiêu khi kết quả được chia tổng trọng số target trong batch.
    """
    validate_num_classes(num_classes)
    counts = np.asarray(train_counts, dtype=np.float64)
    if counts.ndim != 1 or len(counts) != num_classes:
        raise ValueError(
            f"train_counts phải là mảng 1 chiều có độ dài {num_classes}, nhận được {counts.shape}"
        )
    if not np.all(np.isfinite(counts)) or np.any(counts <= 0):
        raise ValueError("Mọi phần tử trong train_counts phải là số hữu hạn > 0.")

    total_samples = float(counts.sum())
    weights = (total_samples / (float(num_classes) * counts)) ** 0.5
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_loss_fn(
    model_name: str,
    num_classes: int,
    device: torch.device,
    use_class_weights: bool = True,
    train_counts: Sequence[int] | np.ndarray | None = None,
) -> nn.Module:
    """Khởi tạo hàm mất mát phù hợp với từng chiến lược mô hình."""
    validate_model_name(model_name)
    validate_num_classes(num_classes)

    if model_name == "simple_cnn":
        if use_class_weights:
            warnings.warn("simple_cnn không dùng class weights; cấu hình được chuẩn hóa về False.", RuntimeWarning, stacklevel=2)
        return nn.CrossEntropyLoss()

    weight_tensor: torch.Tensor | None = None
    if use_class_weights:
        if train_counts is None:
            raise ValueError("Cần cung cấp train_counts khi bật use_class_weights=True.")
        weight_tensor = compute_smoothed_class_weights(train_counts, num_classes).to(device)

    return nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=LABEL_SMOOTHING)


def build_optimizer(model: nn.Module, model_name: str) -> torch.optim.Optimizer:
    """Khởi tạo Optimizer: Adam cho SimpleCNN hoặc AdamW Differential LR cho ResNet-18."""
    validate_model_name(model_name)

    if model_name == "simple_cnn":
        return torch.optim.Adam(model.parameters(), lr=SIMPLE_CNN_LR, weight_decay=WEIGHT_DECAY)

    param_groups = get_differential_param_groups(
        model,
        backbone_lr=RESNET_BACKBONE_LR,
        head_lr=RESNET_HEAD_LR,
    )
    return torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    model_name: str,
    max_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Khởi tạo Scheduler: ReduceLROnPlateau cho SimpleCNN hoặc CosineAnnealingLR cho ResNet-18."""
    validate_model_name(model_name)
    if max_epochs < 1:
        raise ValueError(f"max_epochs phải >= 1, nhận được {max_epochs}")

    if model_name == "simple_cnn":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=3,
        )

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epochs,
        eta_min=COSINE_ETA_MIN,
    )


def get_training_schedule_params(model_name: str) -> tuple[int, int]:
    """Trả về cặp (max_epochs, early_stopping_patience) chuẩn cho từng mô hình."""
    validate_model_name(model_name)
    return MODEL_SCHEDULE_PARAMS[model_name]
