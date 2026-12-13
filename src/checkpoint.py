"""Shared, weights-only checkpoint loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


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
