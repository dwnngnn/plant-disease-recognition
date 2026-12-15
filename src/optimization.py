"""Tạo Loss, Optimizer và Scheduler cho từng mô hình."""

import torch
import torch.nn as nn

SIMPLE_CNN_LR = 1e-3
RESNET_BACKBONE_LR = 1e-4
RESNET_HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
COSINE_ETA_MIN = 1e-6

# (số epoch tối đa, patience của early stopping)
MODEL_SCHEDULE_PARAMS = {
    "simple_cnn": (50, 7),
    "resnet18_improved": (15, 5),
}


def get_differential_param_groups(
    model,
    backbone_lr=RESNET_BACKBONE_LR,
    head_lr=RESNET_HEAD_LR,
    weight_decay=WEIGHT_DECAY,
):
    """Chia tham số thành backbone/head (head = tên bắt đầu bằng "fc.").

    Bias và BatchNorm (ndim <= 1) không áp weight decay.
    """
    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = param.ndim <= 1
        if name.startswith("fc."):
            (head_no_decay if no_decay else head_decay).append(param)
        else:
            (backbone_no_decay if no_decay else backbone_decay).append(param)

    if not (backbone_decay or backbone_no_decay) or not (head_decay or head_no_decay):
        raise ValueError("Không thể tách Differential LR: thiếu backbone hoặc head fc.")

    groups = [
        (backbone_decay, backbone_lr, weight_decay),
        (backbone_no_decay, backbone_lr, 0.0),
        (head_decay, head_lr, weight_decay),
        (head_no_decay, head_lr, 0.0),
    ]
    return [{"params": p, "lr": lr, "weight_decay": wd} for p, lr, wd in groups if p]


def build_loss_fn(model_name):
    """SimpleCNN: CrossEntropy thường. ResNet: có label smoothing."""
    if model_name == "simple_cnn":
        return nn.CrossEntropyLoss()
    return nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)


def build_optimizer(model, model_name):
    """SimpleCNN: Adam. ResNet: AdamW với learning rate khác nhau cho backbone/head."""
    if model_name == "simple_cnn":
        return torch.optim.Adam(model.parameters(), lr=SIMPLE_CNN_LR, weight_decay=WEIGHT_DECAY)
    return torch.optim.AdamW(get_differential_param_groups(model))


def build_scheduler(optimizer, model_name, max_epochs):
    """SimpleCNN: ReduceLROnPlateau (theo Macro-F1). ResNet: CosineAnnealingLR."""
    if max_epochs < 1:
        raise ValueError(f"max_epochs phải >= 1, nhận được {max_epochs}")
    if model_name == "simple_cnn":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=COSINE_ETA_MIN)


def get_training_schedule_params(model_name):
    """Trả về (max_epochs, early_stopping_patience)."""
    return MODEL_SCHEDULE_PARAMS[model_name]