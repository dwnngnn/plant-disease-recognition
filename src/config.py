"""Cấu hình huấn luyện và các hàm tiện ích (seed, device)."""

import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

VALID_MODEL_NAMES = ("simple_cnn", "resnet18_improved")


def validate_model_name(model_name):
    """Kiểm tra tên mô hình hợp lệ."""
    if model_name not in VALID_MODEL_NAMES:
        raise ValueError(f"model_name='{model_name}' không hợp lệ. Chỉ chấp nhận: {VALID_MODEL_NAMES}")


def validate_num_classes(num_classes):
    """Số lớp phải >= 2."""
    if num_classes < 2:
        raise ValueError(f"num_classes phải >= 2, nhận được {num_classes}")


@dataclass
class TrainingConfig:
    """Cấu hình thực nghiệm (RTX 2050 4GB hoặc CPU).

    Nếu không truyền norm_mode thì tự chọn:
    resnet18_improved -> "imagenet", simple_cnn -> "train".
    """

    model_name: str = "resnet18_improved"
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    num_classes: int = 15
    output_root: str = "./results/metrics"
    norm_mode: str = None
    norm_mean: tuple = None
    norm_std: tuple = None
    input_size: tuple = (224, 224)
    preprocess_kwargs: dict = None
    run_id: str = None

    def __post_init__(self):
        validate_model_name(self.model_name)
        validate_num_classes(self.num_classes)
        if self.norm_mode is None:
            self.norm_mode = "imagenet" if self.model_name == "resnet18_improved" else "train"
        if self.run_id is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", self.run_id):
            raise ValueError("run_id chỉ được chứa chữ, số, dấu chấm, gạch ngang hoặc gạch dưới.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size phải >= 1, nhận được {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers phải >= 0, nhận được {self.num_workers}")

    @property
    def experiment_id(self):
        if self.run_id:
            return self.run_id
        cw_tag = "cw1" if self.model_name == "resnet18_improved" else "cw0"
        return f"{self.model_name}_{cw_tag}_seed{self.seed}"

    @property
    def output_root_path(self):
        return Path(self.output_root)

    @property
    def checkpoint_path(self):
        return self.output_root_path / "checkpoints" / f"best_{self.experiment_id}.pth"

    @property
    def training_dir(self):
        return self.output_root_path / "training"

    @property
    def evaluation_dir(self):
        return self.output_root_path / "evaluation"

    @property
    def performance_dir(self):
        return self.output_root_path / "performance"

    def to_dict(self):
        """Xuất dict thuần để lưu vào checkpoint và báo cáo."""
        return asdict(self)


def sync_preprocessing_config(config, dataset):
    """Chép thông số tiền xử lý từ Dataset vào config (norm_mode, mean, std, size...)."""
    prep = getattr(dataset, "preprocess_kwargs", None)
    if not prep:
        return
    config.norm_mode = str(prep.get("norm_mode", config.norm_mode))
    mean, std = prep.get("mean"), prep.get("std")
    config.norm_mean = tuple(float(v) for v in mean) if mean is not None else None
    config.norm_std = tuple(float(v) for v in std) if std is not None else None
    size = prep.get("size", config.input_size)
    config.input_size = (int(size[0]), int(size[1]))
    config.preprocess_kwargs = dict(prep)


def set_seed(seed=42):
    """Cố định seed để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Dùng GPU nếu có, không thì CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")