"""Cấu hình thực nghiệm tối ưu trực tiếp cho GPU RTX 2050 (4GB VRAM) và hỗ trợ CPU."""

from __future__ import annotations

import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

VALID_MODEL_NAMES: tuple[str, ...] = ("simple_cnn", "resnet18_improved")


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
    """Cấu hình chuẩn cho phần cứng RTX 2050 (Windows/Local) và CPU fallback.

    Các tham số chính:
    - model_name: Chọn `"simple_cnn"` hoặc `"resnet18_improved"`.
    - use_class_weights: Bật/tắt class weights cho `"resnet18_improved"`.
    - batch_size: Mặc định 32 tối ưu cho VRAM 4GB của RTX 2050.
    - grad_accum_steps: Số bước tích lũy gradient (mặc định 1).
    - num_workers: Mặc định 0 để đọc dữ liệu an toàn trên Windows/Jupyter.
    """

    model_name: str = "resnet18_improved"
    use_class_weights: bool = True

    batch_size: int = 32
    grad_accum_steps: int = 1
    num_workers: int = 0
    seed: int = 42
    num_classes: int = 15
    max_grad_norm: float = 1.0
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results/metrics"
    norm_mode: str = "imagenet"
    norm_mean: tuple[float, float, float] | None = (0.485, 0.456, 0.406)
    norm_std: tuple[float, float, float] | None = (0.229, 0.224, 0.225)
    input_size: tuple[int, int] = (224, 224)
    run_id: str | None = None
    overwrite: bool = False
    warmup_runs: int = 20
    benchmark_runs: int = 100

    def __post_init__(self) -> None:
        validate_model_name(self.model_name)
        validate_num_classes(self.num_classes)
        if self.run_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", self.run_id):
            raise ValueError("run_id chỉ được chứa chữ, số, dấu chấm, gạch ngang hoặc gạch dưới.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size phải >= 1, nhận được {self.batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps phải >= 1, nhận được {self.grad_accum_steps}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers phải >= 0, nhận được {self.num_workers}")
        if self.max_grad_norm <= 0:
            raise ValueError(f"max_grad_norm phải > 0, nhận được {self.max_grad_norm}")
        if self.warmup_runs < 0 or self.benchmark_runs < 1:
            raise ValueError("warmup_runs phải >= 0 và benchmark_runs phải >= 1")

    def __getattr__(self, name: str) -> Any:
        """Tương thích notebook cũ trong giai đoạn chuyển sang tên snake_case."""
        aliases = {"MODEL_NAME": "model_name", "USE_CLASS_WEIGHTS": "use_class_weights"}
        if name in aliases:
            import warnings
            warnings.warn(f"{name} đã deprecated; dùng {aliases[name]}.", DeprecationWarning, stacklevel=2)
            return object.__getattribute__(self, aliases[name])
        raise AttributeError(name)

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.checkpoint_dir) / f"best_{self.experiment_id}.pth"

    @property
    def experiment_id(self) -> str:
        return self.run_id or f"{self.model_name}_cw{int(self.use_class_weights)}_seed{self.seed}"

    @property
    def results_path(self) -> Path:
        """Thư mục lưu file JSON/NPZ kết quả test để bàn giao."""
        return Path(self.results_dir)

    def to_dict(self) -> dict[str, Any]:
        """Xuất cấu hình dạng dict thuần JSON-serializable để lưu vào checkpoint và báo cáo."""
        return asdict(self)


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
