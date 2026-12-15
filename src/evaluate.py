"""Đánh giá trên tập Test, đo tốc độ suy luận và lưu các file kết quả chuẩn."""

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

from src.models import count_parameters
from src.train import load_checkpoint

REPORT_PREFIX = "=== MODEL: "
REPORT_SUFFIX = " ==="
HISTORY_FIELDS = ["model_name", "epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"]


def collect_predictions(model, test_loader, device, amp_enabled):
    """Chạy toàn bộ test_loader, trả về (y_true, y_pred)."""
    if len(test_loader) == 0:
        raise ValueError("test_loader rỗng (0 batch).")

    model.eval()
    preds, targets = [], []
    with torch.inference_mode():
        for images, labels in test_loader:
            with torch.amp.autocast(device.type, enabled=amp_enabled):
                logits = model(images.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(targets).astype(np.int64), np.concatenate(preds).astype(np.int64)


def compute_classification_metrics(y_true, y_pred, class_names):
    """Accuracy, Macro P/R/F1, Weighted F1 và classification report dạng text."""
    if not class_names:
        raise ValueError("class_names không được phép rỗng.")
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true và y_pred phải khác rỗng và có cùng độ dài.")

    labels = list(range(len(class_names)))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, digits=4, zero_division=0
    )
    return {
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report_text": str(report).strip(),
    }


def _hardware_name(device):
    if device.type == "cuda":
        return str(torch.cuda.get_device_name(0))
    return f"CPU ({platform.processor() or platform.machine()})"


def _forward_many(model, x, runs, amp_enabled, device):
    for _ in range(runs):
        with torch.amp.autocast(device.type, enabled=amp_enabled):
            model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_inference_speed(
    model, device, input_size=(1, 3, 224, 224), warmup_runs=20, benchmark_runs=100, amp_enabled=False
):
    """Đo thời gian forward (ms/ảnh) và FPS ở batch_size=1."""
    if input_size[0] != 1:
        raise ValueError(f"Benchmark độ trễ yêu cầu batch_size=1, nhận được {input_size[0]}")
    if warmup_runs < 0 or benchmark_runs < 1:
        raise ValueError("warmup_runs phải >= 0 và benchmark_runs phải >= 1")

    model.eval()
    x = torch.randn(input_size, device=device)
    with torch.inference_mode():
        _forward_many(model, x, warmup_runs, amp_enabled, device)
        start = time.perf_counter()
        _forward_many(model, x, benchmark_runs, amp_enabled, device)
        total_sec = time.perf_counter() - start

    ms_per_img = total_sec / benchmark_runs * 1000.0
    return {
        "device": _hardware_name(device),
        "batch_size": 1,
        "input_size": list(input_size[1:]),
        "warmup_runs": warmup_runs,
        "benchmark_runs": benchmark_runs,
        "amp_enabled": amp_enabled,
        "inference_time_ms_per_image": float(ms_per_img),
        "fps": float(1000.0 / ms_per_img) if ms_per_img > 0 else 0.0,
    }


def _update_json(path, model_name, entry):
    """Ghi entry vào file JSON theo khóa model_name, giữ nguyên các mô hình khác."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            pass
    data[model_name] = entry
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _save_training_history_csv(path, model_name, history):
    """Lưu lịch sử train của mọi mô hình vào chung 1 CSV (ghi đè phần của model này)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as f:
            rows = [
                {k: r.get(k, "") for k in HISTORY_FIELDS}
                for r in csv.DictReader(f)
                if r.get("model_name") != model_name
            ]
    for e in history:
        rows.append({
            "model_name": model_name,
            "epoch": int(e["epoch"]),
            "train_loss": float(e["train_loss"]),
            "val_loss": float(e["val_loss"]),
            "train_accuracy": float(e["train_acc"]),
            "val_accuracy": float(e["val_acc"]),
        })

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _save_classification_report_txt(path, model_name, report_text):
    """Lưu report của mọi mô hình vào chung 1 TXT (ghi đè phần của model này)."""
    path.parent.mkdir(parents=True, exist_ok=True)

    sections = {}
    current, lines = None, []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith(REPORT_PREFIX) and line.endswith(REPORT_SUFFIX):
                if current is not None:
                    sections[current] = "\n".join(lines).strip()
                current = line[len(REPORT_PREFIX):-len(REPORT_SUFFIX)].strip()
                lines = []
            elif current is not None:
                lines.append(line)
        if current is not None:
            sections[current] = "\n".join(lines).strip()

    sections[model_name] = report_text.strip()
    text = "\n\n".join(f"{REPORT_PREFIX}{k}{REPORT_SUFFIX}\n{v}" for k, v in sections.items())
    path.write_text(text + "\n", encoding="utf-8")
    return path


def print_evaluation_report(metrics, speed, model_name):
    """In tóm tắt kết quả ra console."""
    line = "=" * 72
    print(f"\n{line}\nKẾT QUẢ ĐÁNH GIÁ TẬP TEST — {model_name}\n{line}")
    print(f"Số mẫu Test          : {metrics['num_samples']}")
    print(f"Accuracy             : {metrics['accuracy']:.4f}")
    print(f"Macro-Precision      : {metrics['macro_precision']:.4f}")
    print(f"Macro-Recall         : {metrics['macro_recall']:.4f}")
    print(f"Macro-F1             : {metrics['macro_f1']:.4f}")
    print(f"Weighted-F1          : {metrics['weighted_f1']:.4f}")
    print("-" * 72)
    print(f"Phần cứng            : {speed['device']}")
    print(f"Inference Time       : {speed['inference_time_ms_per_image']:.3f} ms/img")
    print(f"Throughput (FPS)     : {speed['fps']:.2f} img/s")
    print(f"{line}\n")


def evaluate_on_test(model, test_loader, class_names, checkpoint_path, device, config, training_history=None):
    """Nạp checkpoint tốt nhất, đánh giá Test, đo tốc độ và ghi các file kết quả."""
    ckpt_file = Path(checkpoint_path)
    checkpoint = load_checkpoint(ckpt_file, model, device)
    ckpt_classes = checkpoint.get("class_names")
    if ckpt_classes is not None and list(ckpt_classes) != list(class_names):
        raise ValueError("Thứ tự class_names trong checkpoint không khớp với tập Test.")

    amp_enabled = device.type == "cuda"
    y_true, y_pred = collect_predictions(model, test_loader, device, amp_enabled)
    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    speed = benchmark_inference_speed(
        model, device, input_size=(1, 3, *config.input_size), amp_enabled=amp_enabled
    )
    print_evaluation_report(metrics, speed, config.model_name)

    saved = {"checkpoint": str(ckpt_file)}
    name = config.model_name

    # 1. Lịch sử và tóm tắt huấn luyện
    training_time = None
    if training_history:
        saved["training_history_csv"] = str(_save_training_history_csv(
            config.training_dir / "training_history.csv", name, training_history
        ))
        best = max(training_history, key=lambda e: float(e["val_macro_f1"]))
        training_time = round(sum(float(e.get("epoch_time_sec", 0.0)) for e in training_history), 2)
        saved["training_summary_json"] = str(_update_json(
            config.training_dir / "training_summary.json", name, {
                "model_name": name,
                "best_epoch": int(best["epoch"]),
                "best_validation_loss": float(best["val_loss"]),
                "best_validation_accuracy": float(best["val_acc"]),
                "best_validation_macro_f1": float(best["val_macro_f1"]),
                "training_time_seconds": training_time,
            }
        ))

    # 2. Kết quả đánh giá
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    saved["evaluation_metrics_json"] = str(_update_json(
        config.evaluation_dir / "evaluation_metrics.json", name, {k: metrics[k] for k in keys}
    ))
    saved["classification_report_txt"] = str(_save_classification_report_txt(
        config.evaluation_dir / "classification_report.txt", name, metrics["classification_report_text"]
    ))

    # 3. Hiệu năng
    saved["performance_metrics_json"] = str(_update_json(
        config.performance_dir / "performance_metrics.json", name, {
            "training_time_seconds": training_time,
            "inference_time_ms_per_image": speed["inference_time_ms_per_image"],
            "fps": speed["fps"],
            "model_size_mb": round(ckpt_file.stat().st_size / (1024.0 * 1024.0), 4),
            "number_of_parameters": count_parameters(model)["total"],
            "benchmark_conditions": {
                k: speed[k]
                for k in ("device", "batch_size", "input_size", "warmup_runs", "benchmark_runs", "amp_enabled")
            },
        }
    ))
    print(f"Đã cập nhật bộ kết quả tại: {config.output_root_path}")

    return {"metrics": metrics, "speed_stats": speed, "saved_files": saved}