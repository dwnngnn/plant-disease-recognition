from __future__ import annotations

import json
import os
import random
import shutil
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


def prepare_data(root: str | Path, local: str | Path = "/content/plant-disease-recognition") -> Path:
    root, local = Path(root), Path(local)
    target = local / "data" / "splits"
    if target.exists():
        return local
    tmp = local / "data" / "splits_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(root / "data" / "splits", tmp)
    tmp.rename(target)
    return local


def _paths(checkpoint_path: str | Path) -> tuple[Path, Path, Path]:
    best = Path(checkpoint_path)
    return best, best.with_name(f"{best.stem}_last.pth"), best.with_name(f"{best.stem}_done.json")


def is_finished(checkpoint_path: str | Path) -> bool:
    return _paths(checkpoint_path)[2].exists()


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
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)
            all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            all_targets.append(labels.detach().cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return (
        total_loss / max(total_samples, 1),
        float((y_pred == y_true).mean()),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )


def _step_scheduler(scheduler: Any, val_loss: float, val_macro_f1: float) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_macro_f1 if scheduler.mode == "max" else val_loss)
    else:
        scheduler.step()


def plot_training_curves(
    history_df: pd.DataFrame,
    figure_path: str | Path,
    title: str = "Training & Validation Curves",
    best_epoch: int | None = None,
) -> Path:
    out_path = Path(figure_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history_df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history_df["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_ylabel("Loss")

    axes[1].plot(epochs, history_df["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs, history_df["val_acc"], label="Val Acc", marker="s", markersize=3)
    axes[1].plot(epochs, history_df["val_macro_f1"], label="Val Macro-F1", linestyle="--", marker="^", markersize=3)
    axes[1].set_title(f"{title} — Accuracy & Macro-F1")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)

    for ax in axes:
        if best_epoch:
            ax.axvline(best_epoch, color="gray", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def train_model(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any = None,
    num_epochs: int = 20,
    device: torch.device | str | None = None,
    checkpoint_path: str | Path = "models/best_model.pth",
    history_csv_path: str | Path | None = None,
    figure_path: str | Path | None = None,
    class_names: list[str] | None = None,
    model_name: str = "model",
    norm_mode: str = "train",
    seed: int = 42,
    early_stopping_patience: int | None = None,
    config: dict[str, Any] | None = None,
    retrain: bool = False,
    amp: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    dev = torch.device(device) if device is not None else get_device()
    model = model.to(dev)

    best_path, last_path, done_path = _paths(checkpoint_path)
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
    no_improve = 0
    elapsed = 0.0
    start_epoch = 1
    finished = False

    if retrain:
        done_path.unlink(missing_ok=True)
    elif last_path.exists():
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
        no_improve = state["no_improve"]
        elapsed = state["elapsed"]
        start_epoch = state["epoch"] + 1
        finished = state["finished"]
        print(f"Nạp trạng thái cũ: đã chạy {state['epoch']} epoch | finished={finished}")

    if not finished:
        print(f"Huấn luyện {model_name} trên {dev} | Epoch {start_epoch} -> {num_epochs} | AMP: {use_amp}")
        for epoch in range(start_epoch, num_epochs + 1):
            ep_start = time.time()
            train_loss, train_acc, train_f1 = _run_epoch(
                model, train_loader, criterion, dev, optimizer, scaler, use_amp
            )
            val_loss, val_acc, val_f1 = _run_epoch(model, val_loader, criterion, dev, amp=use_amp)
            current_lr = float(optimizer.param_groups[0]["lr"])
            _step_scheduler(scheduler, val_loss, val_f1)
            ep_time = time.time() - ep_start
            elapsed += ep_time

            rows.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "train_macro_f1": train_f1,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "lr": current_lr,
                    "epoch_time_sec": round(ep_time, 2),
                }
            )

            improved = val_f1 > best_f1
            if improved:
                best_f1, best_acc, best_loss, best_epoch = val_f1, val_acc, val_loss, epoch
                no_improve = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_name": model_name,
                        "num_classes": len(class_names) if class_names is not None else getattr(model, "num_classes", 15),
                        "class_names": class_names,
                        "class_to_idx": {n: i for i, n in enumerate(class_names)} if class_names is not None else None,
                        "norm_mode": norm_mode,
                        "seed": seed,
                        "best_epoch": best_epoch,
                        "best_val_macro_f1": best_f1,
                        "best_val_acc": best_acc,
                        "best_val_loss": best_loss,
                        "config": config or {},
                    },
                    best_path,
                )
            else:
                no_improve += 1

            stop = early_stopping_patience is not None and no_improve >= early_stopping_patience
            finished = stop or epoch == num_epochs

            tmp = last_path.with_name(last_path.name + ".tmp")
            torch.save(
                {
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
                },
                tmp,
            )
            os.replace(tmp, last_path)

            print(
                f"Epoch [{epoch:02d}/{num_epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Macro-F1: {val_f1:.4f} | "
                f"LR: {current_lr:.2e} | {ep_time:.1f}s{' *BEST*' if improved else ''}"
            )

            if stop:
                print(f"Early stopping ở epoch {epoch} (không cải thiện {early_stopping_patience} epoch liên tiếp).")
                break

        if finished:
            done_path.write_text(
                json.dumps({"best_epoch": best_epoch, "best_val_macro_f1": best_f1, "epochs_run": len(rows)}),
                encoding="utf-8",
            )
    else:
        print(f"{model_name}: đã huấn luyện xong trước đó, bỏ qua train (đặt RETRAIN = True để train lại).")

    load_best(model, best_path, dev)
    history_df = pd.DataFrame(rows)

    saved_csv = None
    if history_csv_path is not None:
        saved_csv = Path(history_csv_path)
        saved_csv.parent.mkdir(parents=True, exist_ok=True)
        history_df.to_csv(saved_csv, index=False)

    saved_fig = None
    if figure_path is not None:
        saved_fig = plot_training_curves(history_df, figure_path, title=model_name, best_epoch=best_epoch)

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
        "history_csv_path": str(saved_csv) if saved_csv is not None else None,
        "figure_path": str(saved_fig) if saved_fig is not None else None,
        "history": history_df,
    }
