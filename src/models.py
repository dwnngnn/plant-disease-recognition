"""Hai mô hình: SimpleCNN (baseline) và ResNet-18 improved (chính)."""

import torch.nn as nn
from torchvision import models as tv_models
from torchvision.models import ResNet18_Weights

from src.config import validate_model_name, validate_num_classes

SIMPLE_CNN_CHANNELS = (32, 64, 128, 256)
SIMPLE_CNN_DROPOUT = 0.4
RESNET18_DROPOUT = 0.25


def _check_args(num_classes, dropout):
    validate_num_classes(num_classes)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout phải nằm trong [0.0, 1.0), nhận được {dropout}")


class ConvBlock(nn.Module):
    """Conv3x3 -> BatchNorm -> ReLU -> MaxPool2 (giảm một nửa H, W)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.block(x)


class SimpleCNN(nn.Module):
    """CNN tự xây: 4 ConvBlock (32->64->128->256) -> AvgPool -> Dropout -> Linear."""

    def __init__(self, num_classes=15, dropout=SIMPLE_CNN_DROPOUT):
        super().__init__()
        _check_args(num_classes, dropout)

        blocks = []
        in_channels = 3
        for out_channels in SIMPLE_CNN_CHANNELS:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(in_channels, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        """Khởi tạo Kaiming cho Conv/Linear, BatchNorm = (1, 0)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_resnet18_improved(num_classes=15, pretrained=True, dropout=RESNET18_DROPOUT):
    """ResNet-18 pretrained ImageNet, thay tầng fc bằng Dropout -> Linear."""
    _check_args(num_classes, dropout)
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = tv_models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def build_model(model_name, num_classes=15, pretrained=True):
    """Tạo mô hình theo tên."""
    validate_model_name(model_name)
    if model_name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    return build_resnet18_improved(num_classes=num_classes, pretrained=pretrained)


def count_parameters(model):
    """Đếm tổng tham số và tham số có gradient."""
    params = list(model.parameters())
    return {
        "total": sum(p.numel() for p in params),
        "trainable": sum(p.numel() for p in params if p.requires_grad),
    }


def print_parameter_summary(model, model_name):
    """In và trả về số tham số."""
    stats = count_parameters(model)
    print(f"[{model_name}] Total Params: {stats['total']:,} | Trainable Params: {stats['trainable']:,}")
    return stats