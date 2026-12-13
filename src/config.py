"""Cấu hình huấn luyện gắn với từng mô hình và các hàm tiện ích runtime (seed, device, AMP)."""

from __future__ import annotations

import random
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

VALID_MODEL_NAMES: tuple[str, ...] = ("simple_cnn", "resnet18_improved")
_AUTO: Any = object()


def validate_model_name(model_name: str) -> None:
    """Kiểm tra tên mô hình hợp lệ trước khi khởi tạo kiến trúc hoặc tối ưu hóa."""
    if model_name not in VALID_MODEL_NAMES:
        raise ValueError(
            f"model_name='{model_name}' không hợp lệ. Chỉ chấp nhận: {VALID_MODEL_NAMES}"
        )


def validate_num_classes(num_classes: int) -> None:
    """Kiểm tra số lớp phân loại hợp lệ (>= 2)."""
    if num_classes < 2:
        raise ValueError(f"num_classes phải >= 2, nhận được {num_classes}")


@dataclass
class TrainingConfig:
    """Cấu hình thực nghiệm tinh gọn cho RTX 2050 (4GB VRAM) và CPU fallback.

    Các trường tự chuẩn hóa theo `model_name` nếu không truyền tường minh:
    - `resnet18_improved`: `use_class_weights=True`, `norm_mode="imagenet"`, `max_grad_norm=1.0`.
    - `simple_cnn`: `use_class_weights=False`, `norm_mode="train"`, `max_grad_norm=None`.
    """

    model_name: str = "resnet18_improved"
    use_class_weights: bool = field(default=_AUTO)

    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    num_classes: int = 15
    max_grad_norm: float | None = field(default=_AUTO)
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results/metrics/model"
    figures_dir: str = "./results/figures/model"
    norm_mode: str = field(default=_AUTO)
    norm_mean: tuple[float, float, float] | None = None
    norm_std: tuple[float, float, float] | None = None
    input_size: tuple[int, int] = (224, 224)
    preprocess_kwargs: dict[str, Any] | None = None
    run_id: str | None = None

    def __post_init__(self) -> None:
        validate_model_name(self.model_name)
        validate_num_classes(self.num_classes)
        is_resnet = self.model_name == "resnet18_improved"
        if self.use_class_weights is _AUTO:
            self.use_class_weights = is_resnet
        if self.norm_mode is _AUTO:
            self.norm_mode = "imagenet" if is_resnet else "train"
        if self.max_grad_norm is _AUTO:
            self.max_grad_norm = 1.0 if is_resnet else None
        elif self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm phải > 0 hoặc None, nhận được {self.max_grad_norm}")

        if self.run_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", self.run_id):
            raise ValueError("run_id chỉ được chứa chữ, số, dấu chấm, gạch ngang hoặc gạch dưới.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size phải >= 1, nhận được {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers phải >= 0, nhận được {self.num_workers}")

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint_dir) / f"best_{self.experiment_id}.pth"

    @property
    def experiment_id(self) -> str:
        return self.run_id or f"{self.model_name}_cw{int(self.use_class_weights)}_seed{self.seed}"

    @property
    def results_path(self) -> Path:
        """Thư mục lưu file JSON kết quả thực nghiệm."""
        return Path(self.results_dir)

    @property
    def figures_path(self) -> Path:
        """Thư mục lưu biểu đồ đường cong huấn luyện của mô hình."""
        return Path(self.figures_dir)

    def to_dict(self) -> dict[str, Any]:
        """Xuất cấu hình dạng dict thuần JSON-serializable để lưu vào checkpoint và báo cáo."""
        return asdict(self)


def sync_preprocessing_config(config: TrainingConfig, dataset: Any) -> None:
    """Đồng bộ hợp đồng tiền xử lý (`norm_mode`, `norm_mean`, `norm_std`, `input_size`, `preprocess_kwargs`) từ Dataset."""
    prep = getattr(dataset, "preprocess_kwargs", None)
    if not prep:
        return
    config.norm_mode = str(prep.get("norm_mode", config.norm_mode))
    config.norm_mean = tuple(float(v) for v in prep["mean"]) if prep.get("mean") is not None else None
    config.norm_std = tuple(float(v) for v in prep["std"]) if prep.get("std") is not None else None
    size = prep.get("size", config.input_size)
    config.input_size = (int(size[0]), int(size[1]))
    config.preprocess_kwargs = dict(prep)


def set_seed(seed: int = 42) -> None:
    """Cố định seed cho Python, NumPy và PyTorch để đảm bảo tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Trả về thiết bị tính toán khả dụng (CUDA GPU RTX 2050 hoặc CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_runtime_flags(device: torch.device) -> tuple[bool, bool]:
    """Tự động bật AMP FP16 và `pin_memory` khi chạy trên CUDA (RTX 2050), tắt trên CPU."""
    has_cuda = device.type == "cuda"
    return has_cuda, has_cuda


def amp_context(
    enabled: bool,
    device: torch.device,
) -> torch.amp.autocast | nullcontext[None]:
    """Trả về context manager AMP FP16 trên CUDA hoặc `nullcontext()` khi tắt/chạy CPU."""
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda")
    return nullcontext()
