"""Module huấn luyện, lưu/nạp checkpoint và Early Stopping theo chuẩn SRP."""

from __future__ import annotations

import time
import os
import csv
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.config import TrainingConfig, resolve_runtime_flags
from src.checkpoint import load_checkpoint_data
import random

def get_device() -> torch.device:
    """Xác định thiết bị huấn luyện: GPU hoặc CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    """Thiết lập seed để tăng khả năng tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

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
    scaler: torch.amp.GradScaler,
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
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    pin_memory: bool,
    grad_accum_steps: int = 1,
    max_grad_norm: float | None = 1.0,
) -> tuple[float, float]:
    """Huấn luyện mô hình qua 1 epoch với hỗ trợ AMP, Gradient Accumulation và Clipping.

    Trả về `(train_loss, train_accuracy)`.
    """
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps phải >= 1, nhận được {grad_accum_steps}")
    num_batches = len(loader)
    if num_batches == 0:
        raise ValueError("train_loader rỗng (0 batch).")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_correct = torch.zeros((), device=device, dtype=torch.int64)
    total_samples = 0

    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=pin_memory)
        labels = labels.to(device, non_blocking=pin_memory)

        amp_context = torch.amp.autocast("cuda", enabled=True) if amp_enabled and device.type == "cuda" else nullcontext()
        with amp_context:
            logits = model(images)
            raw_loss = criterion(logits, labels)
            window_start = ((step - 1) // grad_accum_steps) * grad_accum_steps
            actual_steps = min(grad_accum_steps, num_batches - window_start)
            scaled_loss = raw_loss / actual_steps

        scaler.scale(scaled_loss).backward()

        should_step = (step % grad_accum_steps == 0) or (step == num_batches)
        if should_step:
            _optimizer_step(model, optimizer, scaler, max_grad_norm)

        batch_size = labels.size(0)
        total_loss += raw_loss.detach().to(torch.float64) * batch_size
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
    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    num_classes: int | None = None

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=pin_memory)
            labels = labels.to(device, non_blocking=pin_memory)

            amp_context = torch.amp.autocast("cuda", enabled=True) if amp_enabled and device.type == "cuda" else nullcontext()
            with amp_context:
                logits = model(images)
                loss = criterion(logits, labels)
                num_classes = int(logits.shape[1])

            total_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    val_loss = total_loss / total_samples
    val_acc = float((y_pred == y_true).mean())
    assert num_classes is not None
    val_macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0))
    return val_loss, val_acc, val_macro_f1


def save_checkpoint(
    checkpoint_path: str | Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_macro_f1: float,
    val_loss: float,
    class_names: list[str],
    history: list[dict[str, Any]],
    config: TrainingConfig | dict[str, Any],
) -> Path:
    """Lưu trạng thái mô hình tốt nhất vào file `.pth` theo chuẩn định nghĩa."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    config_payload = config.to_dict() if isinstance(config, TrainingConfig) else dict(config)
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_macro_f1": float(best_val_macro_f1),
        "val_loss": float(val_loss),
        "class_names": list(class_names),
        "history": list(history),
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
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
) -> dict[str, Any]:
    """Kiểm tra tồn tại và nạp trọng số từ file checkpoint `.pth`."""
    checkpoint = load_checkpoint_data(checkpoint_path, device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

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
    """Điều phối vòng lặp huấn luyện, lưu `best_{MODEL_NAME}.pth` và Early Stopping.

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
    dataset = getattr(train_loader, "dataset", None)
    preprocess = getattr(dataset, "preprocess_kwargs", {})
    if preprocess:
        config.norm_mode = str(preprocess.get("norm_mode", config.norm_mode))
        config.norm_mean = tuple(float(v) for v in preprocess["mean"]) if preprocess.get("mean") is not None else None
        config.norm_std = tuple(float(v) for v in preprocess["std"]) if preprocess.get("std") is not None else None
        config.input_size = tuple(int(v) for v in preprocess.get("size", config.input_size))
    config.run_id = config.experiment_id
    checkpoint_config = config.to_dict()
    checkpoint_config["preprocess_kwargs"] = dict(preprocess) if preprocess else None
    amp_enabled, pin_memory = resolve_runtime_flags(device)
    if amp_enabled and device.type == "cuda":
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except (AttributeError, TypeError):  # PyTorch versions before torch.amp.GradScaler
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    else:
        scaler = _NoOpGradScaler()
    clip_norm = config.max_grad_norm if config.model_name == "resnet18_improved" else None

    best_val_macro_f1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    history: list[dict[str, Any]] = []
    ckpt_path = config.checkpoint_path
    if ckpt_path.exists() and not config.overwrite:
        warnings.warn(f"Checkpoint đích đã tồn tại và sẽ được cập nhật: {ckpt_path}", RuntimeWarning, stacklevel=2)

    print(
        f"Bắt đầu train '{config.model_name}' trên {device} | "
        f"batch_size={config.batch_size}, grad_accum={config.grad_accum_steps}, "
        f"num_workers={config.num_workers}, AMP={amp_enabled}, pin_memory={pin_memory}"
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
            grad_accum_steps=config.grad_accum_steps,
            max_grad_norm=clip_norm,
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
                optimizer=optimizer,
                scheduler=scheduler,
                best_val_macro_f1=best_val_macro_f1,
                val_loss=val_loss,
                class_names=class_names,
                history=history,
                config=checkpoint_config,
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

