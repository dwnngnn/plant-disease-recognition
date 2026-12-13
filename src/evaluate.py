"""Module đánh giá hiệu năng phân loại trên tập Test, đo tốc độ suy luận và lưu 1 file JSON kết quả duy nhất."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.config import TrainingConfig, amp_context, resolve_runtime_flags
from src.train import load_checkpoint

DEFAULT_WARMUP_RUNS = 20
DEFAULT_BENCHMARK_RUNS = 100


def collect_predictions(
    model: nn.Module,
    test_loader: DataLoader[Any],
    device: torch.device,
    amp_enabled: bool,
    pin_memory: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Chạy suy luận trên toàn bộ `test_loader` và thu thập `(y_true, y_pred)`."""
    if len(test_loader) == 0:
        raise ValueError("test_loader rỗng (0 batch).")

    model.eval()
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=pin_memory)
            with amp_context(amp_enabled, device):
                logits = model(images)
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_targets.append(labels.numpy())

    return np.concatenate(all_targets).astype(np.int64), np.concatenate(all_preds).astype(np.int64)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Tính Accuracy, Macro-P/R/F1, Classification Report từng lớp và Confusion Matrix."""
    if not class_names:
        raise ValueError("class_names không được phép rỗng.")
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true và y_pred phải khác rỗng và có cùng độ dài.")

    label_indices = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_indices,
        average="macro",
        zero_division=0,
    )
    report_dict = classification_report(
        y_true=y_true,
        y_pred=y_pred,
        labels=label_indices,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    cm_list: list[list[int]] = [[int(v) for v in row] for row in cm.tolist()]

    report_text = "\n".join(
        f"{name:32s} precision={values['precision']:.4f} recall={values['recall']:.4f} "
        f"f1={values['f1-score']:.4f} support={int(values['support'])}"
        for name, values in report_dict.items()
        if isinstance(values, dict) and "f1-score" in values
    )

    return {
        "num_samples": int(len(y_true)),
        "accuracy": acc,
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "per_class_report": report_dict,
        "confusion_matrix": cm_list,
        "classification_report_text": report_text,
    }


def _get_hardware_name(device: torch.device) -> str:
    """Lấy tên GPU (CUDA) hoặc thông tin CPU đang chạy benchmark."""
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(0))
    return f"CPU ({platform.processor() or platform.machine()})"


def _run_forward_passes(
    model: nn.Module,
    dummy_input: torch.Tensor,
    num_runs: int,
    amp_enabled: bool,
    device: torch.device,
) -> None:
    """Thực thi `num_runs` lượt forward và đồng bộ CUDA nếu chạy trên GPU."""
    for _ in range(num_runs):
        with amp_context(amp_enabled, device):
            _ = model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_inference_speed(
    model: nn.Module,
    device: torch.device,
    input_size: tuple[int, int, int, int] = (1, 3, 224, 224),
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    benchmark_runs: int = DEFAULT_BENCHMARK_RUNS,
    amp_enabled: bool = False,
) -> dict[str, Any]:
    """Đo độ trễ lan truyền tiến của mô hình (**model forward latency**, ms/img) và FPS ở `batch_size=1`.

    Lưu ý: Chỉ đo thời gian forward pass trên thiết bị tính toán (có warm-up và `torch.cuda.synchronize()`),
    chưa bao gồm thời gian đọc file ảnh từ đĩa và tiền xử lý trên CPU.
    """
    if input_size[0] != 1:
        raise ValueError(f"Benchmark độ trễ yêu cầu batch_size=1, nhận được {input_size[0]}")
    if warmup_runs < 0 or benchmark_runs < 1:
        raise ValueError("warmup_runs phải >= 0 và benchmark_runs phải >= 1")

    model.eval()
    dummy_input = torch.randn(input_size, device=device)

    with torch.inference_mode():
        if warmup_runs > 0:
            _run_forward_passes(model, dummy_input, warmup_runs, amp_enabled, device)

        start_time = time.perf_counter()
        _run_forward_passes(model, dummy_input, benchmark_runs, amp_enabled, device)
        total_sec = time.perf_counter() - start_time

    ms_per_img = (total_sec / benchmark_runs) * 1000.0
    fps = benchmark_runs / total_sec if total_sec > 0 else 0.0
    return {
        "hardware": _get_hardware_name(device),
        "batch_size": 1,
        "warmup_runs": warmup_runs,
        "benchmark_runs": benchmark_runs,
        "amp_enabled": amp_enabled,
        "latency_scope": "model_forward_only",
        "inference_time_ms": float(ms_per_img),
        "fps": float(fps),
    }


def print_evaluation_report(
    metrics: dict[str, Any],
    speed_stats: dict[str, Any],
    model_name: str,
) -> None:
    """In bảng tổng hợp hiệu năng phân loại, Classification Report và tốc độ phần cứng."""
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"KẾT QUẢ ĐÁNH GIÁ TẬP TEST — {model_name}")
    print(sep)
    print(f"Số mẫu Test          : {metrics['num_samples']}")
    print(f"Accuracy             : {metrics['accuracy']:.4f}")
    print(f"Macro-Precision      : {metrics['macro_precision']:.4f}")
    print(f"Macro-Recall         : {metrics['macro_recall']:.4f}")
    print(f"Macro-F1 (Trọng tâm) : {metrics['macro_f1']:.4f}")
    print("-" * 72)
    print("HIỆU NĂNG TÍNH TOÁN (Batch Size = 1 — Model Forward Latency):")
    print(f"Phần cứng            : {speed_stats['hardware']}")
    print(f"Model Forward Time   : {speed_stats['inference_time_ms']:.3f} ms/img (chưa gồm I/O & tiền xử lý CPU)")
    print(f"Throughput (FPS)     : {speed_stats['fps']:.2f} img/s")
    print("-" * 72)
    print("CLASSIFICATION REPORT TỪNG LỚP:")
    print(metrics["classification_report_text"])
    print(f"{sep}\n")


def save_test_artifacts(
    metrics: dict[str, Any],
    speed_stats: dict[str, Any],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_dir: str | Path,
    model_name: str,
    run_id: str | None = None,
    training_history: list[dict[str, Any]] | None = None,
) -> Path:
    """Gộp toàn bộ kết quả (metrics, confusion_matrix, predictions, benchmark, history) vào 1 file `.json` duy nhất."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact_id = run_id or model_name
    json_path = out_dir / f"{artifact_id}_test_metrics.json"

    json_payload: dict[str, Any] = {
        "model_name": model_name,
        "run_id": artifact_id,
        "class_names": list(class_names),
        "classification_metrics": {
            "num_samples": metrics["num_samples"],
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "per_class_report": metrics["per_class_report"],
            "confusion_matrix": metrics["confusion_matrix"],
        },
        "predictions": {
            "y_true": [int(v) for v in y_true.tolist()],
            "y_pred": [int(v) for v in y_pred.tolist()],
        },
        "hardware_benchmark": speed_stats,
    }
    if training_history is not None:
        json_payload["training_history"] = list(training_history)

    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return json_path


def save_training_curves(
    training_history: list[dict[str, Any]],
    output_dir: str | Path,
    run_id: str,
) -> Path:
    """Vẽ và lưu biểu đồ Train/Val Loss và Accuracy/Macro-F1 vào `results/figures/model/`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / f"{run_id}_training_curves.png"

    epochs = [int(e["epoch"]) for e in training_history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, [e["train_loss"] for e in training_history], label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, [e["val_loss"] for e in training_history], label="Val Loss", marker="o", markersize=3)
    ax1.set_title(f"{run_id} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, [e["train_acc"] for e in training_history], label="Train Acc", marker="o", markersize=3)
    ax2.plot(epochs, [e["val_acc"] for e in training_history], label="Val Acc", marker="o", markersize=3)
    ax2.plot(epochs, [e["val_macro_f1"] for e in training_history], label="Val Macro-F1", marker="s", markersize=3)
    ax2.set_title(f"{run_id} — Accuracy & Macro-F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def evaluate_on_test(
    model: nn.Module,
    test_loader: DataLoader[Any],
    class_names: list[str],
    checkpoint_path: str | Path,
    device: torch.device,
    config: TrainingConfig,
    training_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Nạp checkpoint tốt nhất, đánh giá trên tập Test, đo tốc độ và lưu 1 file JSON duy nhất."""
    checkpoint = load_checkpoint(checkpoint_path, model, device)
    ckpt_classes = checkpoint.get("class_names")
    if ckpt_classes is not None and list(ckpt_classes) != list(class_names):
        raise ValueError("Thứ tự class_names trong checkpoint không khớp với tập Test.")

    amp_enabled, pin_memory = resolve_runtime_flags(device)
    print("Đánh giá độc lập trên Test; không so sánh chéo val_loss giữa mô hình có hàm loss khác nhau.")
    y_true, y_pred = collect_predictions(model, test_loader, device, amp_enabled, pin_memory)
    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    speed_stats = benchmark_inference_speed(
        model=model,
        device=device,
        input_size=(1, 3, *config.input_size),
        amp_enabled=amp_enabled,
    )

    print_evaluation_report(metrics, speed_stats, config.model_name)
    json_path = save_test_artifacts(
        metrics=metrics,
        speed_stats=speed_stats,
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        output_dir=config.results_path,
        model_name=config.model_name,
        run_id=config.experiment_id,
        training_history=training_history,
    )
    print(f"Đã lưu toàn bộ kết quả thực nghiệm vào 1 file JSON duy nhất: {json_path}")

    figure_path: Path | None = None
    if training_history:
        figure_path = save_training_curves(
            training_history=training_history,
            output_dir=config.figures_path,
            run_id=config.experiment_id,
        )
        print(f"Đã lưu biểu đồ huấn luyện: {figure_path}")

    return {
        "metrics": metrics,
        "speed_stats": speed_stats,
        "y_true": y_true,
        "y_pred": y_pred,
        "json_path": str(json_path),
        "figure_path": str(figure_path) if figure_path is not None else None,
    }
