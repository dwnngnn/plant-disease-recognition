"""Module huấn luyện, lưu/nạp checkpoint và Early Stopping theo chuẩn SRP."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.checkpoint import load_checkpoint_data
from src.config import TrainingConfig, amp_context, resolve_runtime_flags

__all__ = [
    "evaluate_one_epoch",
    "fit_model",
    "load_checkpoint",
    "save_checkpoint",
    "train_one_epoch",
]


class _NoOpGradScaler:
    """GradScaler-compatible CPU path without CUDA initialization or warnings."""

    @staticmethod
    def scale(loss: torch.Tensor) -> torch.Tensor:
        return loss

    @staticmethod
    def unscale_(optimizer: torch.optim.Optimizer) -> None:
        return None

    @staticmethod
    def step(optimizer: torch.optim.Optimizer) -> None:
        optimizer.step()

    @staticmethod
    def update() -> None:
        return None


def _optimizer_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | _NoOpGradScaler,
    max_grad_norm: float | None,
) -> None:
    """Thực hiện unscale, gradient clipping (nếu bật) và cập nhật trọng số."""
    if max_grad_norm is not None and max_grad_norm > 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | _NoOpGradScaler,
    device: torch.device,
    amp_enabled: bool,
    pin_memory: bool,
    max_grad_norm: float | None = 1.0,
) -> tuple[float, float]:
    """Huấn luyện mô hình qua 1 epoch với AMP FP16 và Gradient Clipping.

    Trả về `(train_loss, train_accuracy)`.
    """
    if len(loader) == 0:
        raise ValueError("train_loader rỗng (0 batch).")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_correct = torch.zeros((), device=device, dtype=torch.int64)
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=pin_memory)
        labels = labels.to(device, non_blocking=pin_memory)

        with amp_context(amp_enabled, device):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        _optimizer_step(model, optimizer, scaler, max_grad_norm)

        batch_size = labels.size(0)
        total_loss += loss.detach().to(torch.float64) * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum()
        total_samples += batch_size

    return float((total_loss / total_samples).item()), float((total_correct / total_samples).item())


def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    pin_memory: bool,
) -> tuple[float, float, float]:
    """Đánh giá mô hình trên tập validation qua 1 epoch (không cập nhật gradient).

    Trả về `(val_loss, val_accuracy, val_macro_f1)`.
    """
    if len(loader) == 0:
        raise ValueError("val_loader rỗng (0 batch).")

    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    num_classes: int | None = None

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=pin_memory)
            labels = labels.to(device, non_blocking=pin_memory)

            with amp_context(amp_enabled, device):
                logits = model(images)
                loss = criterion(logits, labels)
                num_classes = int(logits.shape[1])

            total_loss += loss.detach().to(torch.float64) * labels.size(0)
            total_samples += labels.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    val_loss = float((total_loss / total_samples).item())
    val_acc = float((y_pred == y_true).mean())
    assert num_classes is not None
    val_macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )
    return val_loss, val_acc, val_macro_f1


def save_checkpoint(
    checkpoint_path: str | Path,
    epoch: int,
    model: nn.Module,
    best_val_macro_f1: float,
    val_loss: float,
    class_names: list[str],
    config: TrainingConfig | dict[str, Any],
) -> Path:
    """Lưu gọn trọng số mô hình tốt nhất cùng metadata vào file `.pth` theo chuẩn nguyên tử."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    config_payload = config.to_dict() if isinstance(config, TrainingConfig) else dict(config)
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "best_val_macro_f1": float(best_val_macro_f1),
        "val_loss": float(val_loss),
        "class_names": list(class_names),
        "config": config_payload,
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Kiểm tra tồn tại và nạp trọng số mô hình từ file checkpoint `.pth`."""
    checkpoint = load_checkpoint_data(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return checkpoint


def _step_scheduler(scheduler: Any, val_macro_f1: float) -> None:
    """Cập nhật Learning Rate theo loại Scheduler đang dùng."""
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_macro_f1)
    else:
        scheduler.step()


def _build_history_entry(
    epoch: int,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    val_macro_f1: float,
    lr: float,
    epoch_sec: float,
) -> dict[str, Any]:
    """Đóng gói chỉ số của một epoch để lưu vào lịch sử huấn luyện."""
    return {
        "epoch": epoch,
        "train_loss": round(train_loss, 6),
        "train_acc": round(train_acc, 6),
        "val_loss": round(val_loss, 6),
        "val_acc": round(val_acc, 6),
        "val_macro_f1": round(val_macro_f1, 6),
        "lr": lr,
        "epoch_time_sec": round(epoch_sec, 2),
    }


def _log_epoch_progress(
    epoch: int,
    max_epochs: int,
    entry: dict[str, Any],
    is_best: bool,
) -> None:
    """In log tiến trình ngắn gọn cho từng epoch."""
    marker = " *BEST*" if is_best else ""
    print(
        f"Epoch [{epoch:02d}/{max_epochs:02d}] "
        f"Train Loss: {entry['train_loss']:.4f} | Acc: {entry['train_acc']:.4f} | "
        f"Val Loss: {entry['val_loss']:.4f} | Acc: {entry['val_acc']:.4f} | "
        f"Macro-F1: {entry['val_macro_f1']:.4f} | "
        f"LR: {entry['lr']:.2e} | {entry['epoch_time_sec']:.1f}s{marker}"
    )


def fit_model(
    model: nn.Module,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    config: TrainingConfig,
    class_names: list[str],
    device: torch.device,
    max_epochs: int,
    early_stopping_patience: int,
) -> dict[str, Any]:
    """Điều phối vòng lặp huấn luyện, lưu `best_{run_id}.pth` và Early Stopping.

    Chỉ lưu checkpoint khi `val_macro_f1` đạt đỉnh mới để tránh chọn nhầm mô hình bị overfit
    hoặc thiên vị các lớp chiếm đa số.
    """
    if len(class_names) != config.num_classes:
        raise ValueError(
            f"Số lượng class_names ({len(class_names)}) không khớp num_classes ({config.num_classes})."
        )
    if max_epochs < 1 or early_stopping_patience < 1:
        raise ValueError("max_epochs và early_stopping_patience phải >= 1.")

    model = model.to(device)
    config.run_id = config.experiment_id
    amp_enabled, pin_memory = resolve_runtime_flags(device)
    if amp_enabled and device.type == "cuda":
        scaler: torch.amp.GradScaler | _NoOpGradScaler = torch.amp.GradScaler("cuda", enabled=True)
    else:
        scaler = _NoOpGradScaler()

    best_val_macro_f1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    history: list[dict[str, Any]] = []
    ckpt_path = config.checkpoint_path

    print(
        f"Bắt đầu train '{config.model_name}' trên {device} | "
        f"batch_size={config.batch_size}, num_workers={config.num_workers}, "
        f"max_grad_norm={config.max_grad_norm}, AMP={amp_enabled}, pin_memory={pin_memory}"
    )

    for epoch in range(1, max_epochs + 1):
        start_time = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            pin_memory=pin_memory,
            max_grad_norm=config.max_grad_norm,
        )
        val_loss, val_acc, val_macro_f1 = evaluate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            pin_memory=pin_memory,
        )

        # Lấy LR của nhóm cuối (head LR khi dùng Differential LR, hoặc LR duy nhất của Adam).
        current_lr = float(optimizer.param_groups[-1]["lr"])
        _step_scheduler(scheduler, val_macro_f1)
        epoch_sec = time.perf_counter() - start_time

        entry = _build_history_entry(
            epoch, train_loss, train_acc, val_loss, val_acc, val_macro_f1, current_lr, epoch_sec
        )
        history.append(entry)

        is_best = val_macro_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            no_improve_epochs = 0
            save_checkpoint(
                checkpoint_path=ckpt_path,
                epoch=epoch,
                model=model,
                best_val_macro_f1=best_val_macro_f1,
                val_loss=val_loss,
                class_names=class_names,
                config=config,
            )
        else:
            no_improve_epochs += 1

        _log_epoch_progress(epoch, max_epochs, entry, is_best)

        if no_improve_epochs >= early_stopping_patience:
            print(
                f"Early stopping tại epoch {epoch}: "
                f"val_macro_f1 không cải thiện trong {early_stopping_patience} epoch liên tiếp."
            )
            break

    print(
        f"Hoàn tất huấn luyện '{config.model_name}' | Best Epoch: {best_epoch} | "
        f"Best Val Macro-F1: {best_val_macro_f1:.4f} | Checkpoint: {ckpt_path}"
    )
    return {
        "model_name": config.model_name,
        "run_id": config.experiment_id,
        "checkpoint_path": str(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "history": history,
    }
