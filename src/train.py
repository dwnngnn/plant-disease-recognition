"""Huấn luyện, lưu/nạp checkpoint và Early Stopping."""

import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.checkpoint import load_checkpoint_data

__all__ = [
    "evaluate_one_epoch",
    "fit_model",
    "load_checkpoint",
    "save_checkpoint",
    "train_one_epoch",
]


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp_enabled):
    """Train 1 epoch. Trả về (train_loss, train_accuracy)."""
    if len(loader) == 0:
        raise ValueError("train_loader rỗng (0 batch).")

    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def evaluate_one_epoch(model, loader, criterion, device, amp_enabled, num_classes):
    """Đánh giá 1 epoch trên tập val. Trả về (val_loss, val_accuracy, val_macro_f1)."""
    if len(loader) == 0:
        raise ValueError("val_loader rỗng (0 batch).")

    model.eval()
    total_loss, total_samples = 0.0, 0
    all_preds, all_targets = [], []

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            with torch.amp.autocast(device.type, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    macro_f1 = f1_score(
        y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0
    )
    return total_loss / total_samples, float((y_pred == y_true).mean()), float(macro_f1)


def save_checkpoint(checkpoint_path, epoch, model, best_val_macro_f1, val_loss, class_names, config):
    """Lưu trọng số + metadata (ghi file tạm rồi đổi tên để không hỏng file cũ)."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = config.to_dict() if hasattr(config, "to_dict") else dict(config)
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "best_val_macro_f1": float(best_val_macro_f1),
        "val_loss": float(val_loss),
        "class_names": list(class_names),
        "config": config_dict,
    }
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return path


def load_checkpoint(checkpoint_path, model, device):
    """Nạp trọng số vào model, trả về toàn bộ checkpoint."""
    checkpoint = load_checkpoint_data(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return checkpoint


def _step_scheduler(scheduler, val_macro_f1):
    """ReduceLROnPlateau cần metric, các scheduler khác thì không."""
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_macro_f1)
    else:
        scheduler.step()


def fit_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    config,
    class_names,
    device,
    max_epochs,
    early_stopping_patience,
):
    """Vòng lặp huấn luyện. Chỉ lưu checkpoint khi val_macro_f1 cao nhất mới."""
    if max_epochs < 1 or early_stopping_patience < 1:
        raise ValueError("max_epochs và early_stopping_patience phải >= 1.")

    model = model.to(device)
    config.run_id = config.experiment_id
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_f1, best_epoch = -1.0, 0
    best_acc, best_acc_epoch = -1.0, 0
    best_loss, best_loss_epoch = float("inf"), 0
    no_improve = 0
    history = []

    print(
        f"Bắt đầu train '{config.model_name}' trên {device} | "
        f"batch_size={config.batch_size}, num_workers={config.num_workers}, AMP={amp_enabled}"
    )

    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, amp_enabled
        )
        val_loss, val_acc, val_f1 = evaluate_one_epoch(
            model, val_loader, criterion, device, amp_enabled, config.num_classes
        )

        lr = float(optimizer.param_groups[-1]["lr"])  # LR của head (hoặc LR duy nhất)
        _step_scheduler(scheduler, val_f1)

        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_macro_f1": round(val_f1, 6),
            "lr": lr,
            "epoch_time_sec": round(time.perf_counter() - start, 2),
        }
        history.append(entry)

        if val_acc > best_acc:
            best_acc, best_acc_epoch = val_acc, epoch
        if val_loss < best_loss:
            best_loss, best_loss_epoch = val_loss, epoch

        is_best = val_f1 > best_f1
        if is_best:
            best_f1, best_epoch, no_improve = val_f1, epoch, 0
            save_checkpoint(
                config.checkpoint_path, epoch, model, best_f1, val_loss, class_names, config
            )
        else:
            no_improve += 1

        print(
            f"Epoch [{epoch:02d}/{max_epochs:02d}] "
            f"Train Loss: {entry['train_loss']:.4f} | Acc: {entry['train_acc']:.4f} | "
            f"Val Loss: {entry['val_loss']:.4f} | Acc: {entry['val_acc']:.4f} | "
            f"Macro-F1: {entry['val_macro_f1']:.4f} | {entry['epoch_time_sec']:.1f}s"
            f"{' *BEST*' if is_best else ''}"
        )

        if no_improve >= early_stopping_patience:
            print(f"Early stopping tại epoch {epoch}: val_macro_f1 không cải thiện "
                  f"trong {early_stopping_patience} epoch liên tiếp.")
            break

    total_time = round(sum(e["epoch_time_sec"] for e in history), 2)
    print(
        f"Hoàn tất '{config.model_name}' | Best Epoch: {best_epoch} | "
        f"Best Val Macro-F1: {best_f1:.4f} | Best Val Acc: {best_acc:.4f} | "
        f"Tổng thời gian: {total_time:.1f}s | Checkpoint: {config.checkpoint_path}"
    )
    return {
        "model_name": config.model_name,
        "run_id": config.experiment_id,
        "checkpoint_path": str(config.checkpoint_path),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_acc": best_acc,
        "best_val_acc_epoch": best_acc_epoch,
        "best_val_loss": best_loss,
        "best_val_loss_epoch": best_loss_epoch,
        "total_training_time_sec": total_time,
        "history": history,
    }