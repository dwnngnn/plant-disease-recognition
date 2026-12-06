from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_best(model: nn.Module, checkpoint_path: str | Path, device: torch.device | str | None = None) -> nn.Module:
    dev = torch.device(device) if device is not None else get_device()
    state = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    return model.to(dev)


def _run_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any = None,
    amp: bool = False,
) -> tuple[float, float, float]:
    """Chạy 1 epoch (train nếu có optimizer, ngược lại eval). Trả về (loss, acc, macro-F1)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, total_samples = 0.0, 0
    preds, targets = [], []

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(labels.cpu().numpy())

    y_pred, y_true = np.concatenate(preds), np.concatenate(targets)
    return (
        total_loss / max(total_samples, 1),
        float((y_pred == y_true).mean()),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )


def plot_training_curves(history_df: pd.DataFrame, figure_path: str | Path, title: str, best_epoch: int) -> Path:
    path = Path(figure_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        ("Loss", "Loss", [("Train Loss", "train_loss", "-"), ("Val Loss", "val_loss", "-")]),
        ("Accuracy & Macro-F1", "Score", [
            ("Train Acc", "train_acc", "-"), ("Val Acc", "val_acc", "-"), ("Val Macro-F1", "val_macro_f1", "--"),
        ]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, ylabel, lines) in zip(axes, panels):
        for label, col, style in lines:
            ax.plot(history_df["epoch"], history_df[col], style, label=label, marker="o", markersize=3)
        ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
        ax.set(title=f"{title} — {name}", xlabel="Epoch", ylabel=ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[1].set_ylim(0.0, 1.05)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def train_model(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    class_names: list[str],
    scheduler: Any = None,
    num_epochs: int = 20,
    device: torch.device | str | None = None,
    checkpoint_path: str | Path = "models/best_model.pth",
    history_csv_path: str | Path | None = None,
    figure_path: str | Path | None = None,
    model_name: str = "model",
    norm_mode: str = "train",
    seed: int = 42,
    early_stopping_patience: int | None = None,
    config: dict[str, Any] | None = None,
    retrain: bool = False,
    amp: bool = True,
) -> dict[str, Any]:
    """Train + validate, lưu checkpoint tốt nhất theo val macro-F1, tự resume nếu bị ngắt."""
    set_seed(seed)
    dev = torch.device(device) if device is not None else get_device()
    model = model.to(dev)

    best_path = Path(checkpoint_path)
    last_path = best_path.with_name(f"{best_path.stem}_last.pth")  # trạng thái để resume
    best_path.parent.mkdir(parents=True, exist_ok=True)

    use_amp = amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    signature = {
        "config": config or {},
        "num_epochs": num_epochs,
        "seed": seed,
        "norm_mode": norm_mode,
        "patience": early_stopping_patience,
    }

    rows: list[dict[str, Any]] = []
    best_f1, best_acc, best_loss, best_epoch = -1.0, 0.0, float("inf"), 0
    no_improve, elapsed, start_epoch, finished = 0, 0.0, 1, False

    if last_path.exists() and not retrain:
        state = torch.load(last_path, map_location=dev, weights_only=False)
        if state["signature"] != signature:
            raise RuntimeError("Thông số đã thay đổi so với lần train trước. Đặt RETRAIN = True để train lại từ đầu.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state["scheduler"] is not None:
            scheduler.load_state_dict(state["scheduler"])
        if state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        rows = state["history"]
        best_f1, best_acc, best_loss, best_epoch = state["best"]
        no_improve, elapsed = state["no_improve"], state["elapsed"]
        start_epoch, finished = state["epoch"] + 1, state["finished"]
        print(f"Nạp trạng thái cũ: đã chạy {state['epoch']} epoch | finished={finished}")

    if finished:
        print(f"{model_name}: đã huấn luyện xong trước đó, bỏ qua train (đặt RETRAIN = True để train lại).")
    else:
        print(f"Huấn luyện {model_name} trên {dev} | Epoch {start_epoch} -> {num_epochs} | AMP: {use_amp}")

    for epoch in range(start_epoch, num_epochs + 1):
        if finished:
            break
        t0 = time.time()
        train_loss, train_acc, _ = _run_epoch(model, train_loader, criterion, dev, optimizer, scaler, use_amp)
        val_loss, val_acc, val_f1 = _run_epoch(model, val_loader, criterion, dev, amp=use_amp)
        lr = float(optimizer.param_groups[0]["lr"])

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_f1 if scheduler.mode == "max" else val_loss)
        elif scheduler is not None:
            scheduler.step()

        ep_time = time.time() - t0
        elapsed += ep_time
        rows.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1,
            "lr": lr, "epoch_time_sec": round(ep_time, 2),
        })

        improved = val_f1 > best_f1
        if improved:
            best_f1, best_acc, best_loss, best_epoch = val_f1, val_acc, val_loss, epoch
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "num_classes": len(class_names),
                "class_names": class_names,
                "class_to_idx": {n: i for i, n in enumerate(class_names)},
                "norm_mode": norm_mode,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "best_val_acc": best_acc,
                "best_val_loss": best_loss,
                "config": config or {},
            }, best_path)
        else:
            no_improve += 1

        stop = early_stopping_patience is not None and no_improve >= early_stopping_patience
        finished = stop or epoch == num_epochs

        tmp = last_path.with_name(last_path.name + ".tmp")
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(),
            "history": rows,
            "best": (best_f1, best_acc, best_loss, best_epoch),
            "no_improve": no_improve,
            "elapsed": elapsed,
            "epoch": epoch,
            "finished": finished,
            "signature": signature,
        }, tmp)
        os.replace(tmp, last_path)

        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Macro-F1: {val_f1:.4f} | "
            f"LR: {lr:.2e} | {ep_time:.1f}s{' *BEST*' if improved else ''}"
        )
        if stop:
            print(f"Early stopping ở epoch {epoch} (không cải thiện {early_stopping_patience} epoch liên tiếp).")

    load_best(model, best_path, dev)
    history_df = pd.DataFrame(rows)

    if history_csv_path is not None:
        Path(history_csv_path).parent.mkdir(parents=True, exist_ok=True)
        history_df.to_csv(history_csv_path, index=False)
    if figure_path is not None:
        plot_training_curves(history_df, figure_path, model_name, best_epoch)

    print(
        f"Hoàn tất {model_name} | Best Epoch: {best_epoch} | "
        f"Best Val Macro-F1: {best_f1:.4f} | Best Val Acc: {best_acc:.4f}"
    )
    return {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "best_val_acc": best_acc,
        "best_val_loss": best_loss,
        "total_time_sec": round(elapsed, 2),
        "checkpoint_path": str(best_path),
        "history": history_df,
    }
