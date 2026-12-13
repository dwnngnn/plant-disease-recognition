"""Định nghĩa kiến trúc mô hình gốc (SimpleCNN) và mô hình chính (ResNet-18 Improved)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tv_models
from torchvision.models import ResNet18_Weights

from src.config import validate_model_name, validate_num_classes

SIMPLE_CNN_CHANNELS: tuple[int, ...] = (32, 64, 128, 256)
SIMPLE_CNN_DROPOUT = 0.4
RESNET18_DROPOUT = 0.25


def _validate_classifier_args(num_classes: int, dropout: float) -> None:
    """Kiểm tra tham số chung của đầu phân loại."""
    validate_num_classes(num_classes)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout phải nằm trong [0.0, 1.0), nhận được {dropout}")


class ConvBlock(nn.Module):
    """Khối trích xuất đặc trưng cơ bản: Conv2d(3x3) -> BatchNorm2d -> ReLU -> MaxPool2d(2).

    Nguyên lý:
    - `Conv2d(..., bias=False)` kết hợp với `BatchNorm2d` để tránh tham số bias dư thừa,
      giúp chuẩn hóa activation và ổn định gradient khi train từ đầu.
    - `MaxPool2d(kernel_size=2, stride=2)` giảm một nửa kích thước không gian (H, W).
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleCNN(nn.Module):
    """Mô hình CNN gốc tự xây (Baseline) cho bài toán phân loại 15 lớp bệnh lá cây.

    Nguyên lý hoạt động:
    - Backbone gồm 4 `ConvBlock` tăng dần số kênh (`32 -> 64 -> 128 -> 256`) để học đặc trưng
      từ cạnh/màu cơ bản đến tổn thương bệnh phức tạp trên lá.
    - `AdaptiveAvgPool2d(1)` giảm mạnh số tham số trước tầng Linear, hạn chế overfitting.
    - Khởi tạo trọng số Kaiming/He giúp bảo toàn phương sai tín hiệu qua các tầng ReLU.

    Tham số quan trọng:
    - num_classes: Số lớp phân loại đầu ra (mặc định 15).
    - dropout: Tỷ lệ Dropout trước tầng Linear cuối (mặc định 0.4).
    """

    def __init__(
        self,
        num_classes: int = 15,
        dropout: float = SIMPLE_CNN_DROPOUT,
        channels: tuple[int, ...] = SIMPLE_CNN_CHANNELS,
    ) -> None:
        super().__init__()
        _validate_classifier_args(num_classes, dropout)
        if not channels:
            raise ValueError("channels phải chứa ít nhất 1 tầng tích chập.")

        blocks: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(channels[-1], num_classes),
        )
        self._init_kaiming_weights()

    def _init_kaiming_weights(self) -> None:
        """Khởi tạo trọng số chuẩn Kaiming/He cho các tầng Conv2d/Linear dùng ReLU."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_resnet18_improved(
    num_classes: int = 15,
    pretrained: bool = True,
    dropout: float = RESNET18_DROPOUT,
) -> nn.Module:
    """Khởi tạo mô hình ResNet-18 cho Transfer Learning và Fine-Tuning toàn mạng.

    Ghi chú thiết kế:
    - Kiến trúc giữ nguyên backbone ResNet-18 chuẩn và thay tầng `fc` gốc bằng
      `Dropout(0.25) -> Linear(512, num_classes)`.
    - Hậu tố "improved" phản ánh chiến lược huấn luyện tổng thể so với baseline `SimpleCNN`:
      trọng số pretrained ImageNet (`ResNet18_Weights.DEFAULT`), Dropout 0.25, Smoothed Class
      Weights (p=0.5), Label Smoothing (0.05), Differential Learning Rate (1e-4 / 1e-3) và
      Gradient Clipping (max_norm=1.0).

    Tham số quan trọng:
    - num_classes: Số lớp đầu ra (mặc định 15).
    - pretrained: Có nạp trọng số pretrained ImageNet hay không (mặc định True).
    - dropout: Xác suất Dropout trước tầng Linear cuối (mặc định 0.25).
    """
    _validate_classifier_args(num_classes, dropout)

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = tv_models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(model_name: str, num_classes: int = 15, pretrained: bool = True) -> nn.Module:
    """Factory khởi tạo mô hình theo tên cấu hình đã kiểm tra hợp lệ."""
    validate_model_name(model_name)
    validate_num_classes(num_classes)

    if model_name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=SIMPLE_CNN_DROPOUT)
    return build_resnet18_improved(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=RESNET18_DROPOUT,
    )


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Đếm tổng số tham số và số tham số được phép cập nhật gradient."""
    params = list(model.parameters())
    return {
        "total": sum(p.numel() for p in params),
        "trainable": sum(p.numel() for p in params if p.requires_grad),
    }


def print_parameter_summary(model: nn.Module, model_name: str) -> dict[str, int]:
    """In bảng tóm tắt `Total Params` và `Trainable Params` của mô hình."""
    stats = count_parameters(model)
    print(
        f"[{model_name}] Total Params: {stats['total']:,} | "
        f"Trainable Params: {stats['trainable']:,}"
    )
    return stats
