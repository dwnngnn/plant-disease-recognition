"""Shared, weights-only checkpoint loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.models import build_model


def load_checkpoint_data(checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load a plain-data checkpoint safely and report malformed files clearly."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Không thể đọc checkpoint an toàn tại {path}: {exc}") from exc
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint không hợp lệ (thiếu model_state_dict): {path}")
    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    fallback_model_name: str = "resnet18_improved",
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Nạp mô hình ở chế độ `eval()`, danh sách `class_names` và metadata từ checkpoint `.pth`."""
    checkpoint = load_checkpoint_data(checkpoint_path, device)
    class_names = list(checkpoint.get("class_names", []))
    if not class_names:
        raise ValueError(f"Checkpoint thiếu hoặc rỗng 'class_names': {checkpoint_path}")

    cfg = checkpoint.get("config") or {}
    model_name = str(cfg.get("model_name", cfg.get("MODEL_NAME", fallback_model_name)))
    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), class_names, checkpoint
