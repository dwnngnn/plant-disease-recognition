"""Module suy luận và hiển thị kết quả dự đoán cho 1 ảnh đầu vào bất kỳ."""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.config import TrainingConfig, get_device, resolve_runtime_flags
from src.checkpoint import load_checkpoint_data
from src.models import build_model

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_inference_transform(mean: tuple[float, ...] = IMAGENET_MEAN,
                              std: tuple[float, ...] = IMAGENET_STD,
                              input_size: tuple[int, int] = (224, 224)) -> transforms.Compose:
    """Build the resize and normalization transform recorded in a checkpoint."""
    return transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def _load_pil_rgb_image(image_path: str | Path) -> Image.Image:
    """Đọc ảnh từ đường dẫn và ép về không gian màu RGB, kiểm tra lỗi rõ ràng."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh đầu vào tại: {path}")
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise UnidentifiedImageError(f"File không phải ảnh hợp lệ hoặc bị hỏng: {path}") from exc


def _load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    fallback_model_name: str,
) -> tuple[nn.Module, list[str]]:
    """Nạp mô hình và `class_names` từ file checkpoint đã lưu (chỉ đọc đĩa 1 lần)."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {ckpt_file}")

    checkpoint = load_checkpoint_data(ckpt_file, device)
    if (
        not isinstance(checkpoint, dict)
        or "model_state_dict" not in checkpoint
        or "class_names" not in checkpoint
    ):
        raise ValueError(
            f"Checkpoint không hợp lệ (thiếu 'model_state_dict' hoặc 'class_names'): {ckpt_file}"
        )

    class_names = list(checkpoint["class_names"])
    if not class_names:
        raise ValueError(f"Danh sách 'class_names' trong checkpoint bị rỗng: {ckpt_file}")

    ckpt_cfg = checkpoint.get("config") or {}
    model_name = str(ckpt_cfg.get("model_name", ckpt_cfg.get("MODEL_NAME", fallback_model_name)))

    model = build_model(model_name=model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names


def load_inference_model(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Load model and metadata once for repeated predictions in a session."""
    selected_device = device or get_device()
    checkpoint = load_checkpoint_data(checkpoint_path, selected_device)
    cfg = checkpoint.get("config") or {}
    model_name = str(cfg.get("model_name", cfg.get("MODEL_NAME", "resnet18_improved")))
    class_names = list(checkpoint.get("class_names", []))
    if not class_names:
        raise ValueError("Checkpoint thiếu class_names.")
    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(selected_device).eval(), class_names, checkpoint


def _preprocessing_from_checkpoint(checkpoint: dict[str, Any]) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, int]]:
    cfg = checkpoint.get("config") or {}
    if not all(key in cfg and cfg[key] is not None for key in ("norm_mean", "norm_std", "input_size")):
        model_name = cfg.get("model_name", cfg.get("MODEL_NAME", "unknown"))
        if model_name in ("simple_cnn", "unknown"):
            raise ValueError("Checkpoint cũ thiếu norm_mean/norm_std/input_size; không thể suy luận an toàn, đặc biệt với simple_cnn.")
        return IMAGENET_MEAN, IMAGENET_STD, (224, 224)
    mean, std, size = tuple(cfg["norm_mean"]), tuple(cfg["norm_std"]), tuple(cfg["input_size"])
    if len(mean) != 3 or len(std) != 3 or len(size) != 2 or any(float(v) <= 0 for v in std):
        raise ValueError("Thông tin preprocessing trong checkpoint không hợp lệ.")
    return mean, std, (int(size[0]), int(size[1]))


def _measure_single_forward(
    model: nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[torch.Tensor, float]:
    """Chạy 1 lượt forward ở `inference_mode` và đo chính xác thời gian suy luận (ms)."""
    is_cuda = device.type == "cuda"
    with torch.inference_mode():
        if is_cuda:
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        amp_context = torch.amp.autocast("cuda", enabled=True) if amp_enabled and is_cuda else nullcontext()
        with amp_context:
            logits = model(input_tensor)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return logits, elapsed_ms


def predict_single_image(
    image_path: str | Path,
    checkpoint_path: str | Path,
    config: TrainingConfig | None = None,
    top_k: int = 3,
    model: nn.Module | None = None,
    warmup: bool = False,
    checkpoint_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dự đoán nhãn bệnh và độ tự tin cho 1 ảnh lá cây bất kỳ từ checkpoint đã lưu.

    Tham số:
    - image_path: Đường dẫn file ảnh cần dự đoán.
    - checkpoint_path: Đường dẫn file checkpoint `best_{MODEL_NAME}.pth`.
    - config: `TrainingConfig` (dùng làm tên mô hình mặc định nếu checkpoint không ghi).
    - top_k: Số lượng nhãn có xác suất cao nhất cần trả về (mặc định 3).

    Trả về dict gồm `predicted_label`, `confidence` (%), `top_k_predictions`, `inference_time_ms`.
    """
    if top_k < 1:
        raise ValueError(f"top_k phải >= 1, nhận được {top_k}")

    rgb_image = _load_pil_rgb_image(image_path)
    device = get_device()
    amp_enabled, _ = resolve_runtime_flags(device)
    fallback_model = config.model_name if config is not None else "resnet18_improved"

    checkpoint = checkpoint_data or load_checkpoint_data(checkpoint_path, device)
    mean, std, input_size = _preprocessing_from_checkpoint(checkpoint)
    if model is None:
        class_names = list(checkpoint.get("class_names", []))
        if not class_names:
            raise ValueError("Checkpoint thiếu class_names.")
        cfg = checkpoint.get("config") or {}
        model_name = str(cfg.get("model_name", cfg.get("MODEL_NAME", fallback_model)))
        model = build_model(model_name, num_classes=len(class_names), pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device).eval()
    else:
        class_names = list(checkpoint.get("class_names", []))
        if not class_names:
            raise ValueError("Checkpoint thiếu class_names.")
        model = model.to(device).eval()
    input_tensor = build_inference_transform(mean, std, input_size)(rgb_image).unsqueeze(0).to(device)
    if warmup:
        _measure_single_forward(model, input_tensor, device, amp_enabled)
    logits, inference_time_ms = _measure_single_forward(model, input_tensor, device, amp_enabled)

    probs = torch.softmax(logits.float(), dim=1).squeeze(0)
    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(class_names)))
    top_predictions = [
        {"label": class_names[int(idx)], "probability_pct": round(float(prob) * 100.0, 2)}
        for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist())
    ]

    return {
        "predicted_label": top_predictions[0]["label"],
        "confidence": top_predictions[0]["probability_pct"],
        "top_k_predictions": top_predictions,
        "inference_time_ms": round(float(inference_time_ms), 3),
        "latency_mode": "warm_forward" if warmup else "first_forward",
    }


def display_prediction_result(
    image_path: str | Path,
    result: dict[str, Any],
    true_label: str | None = None,
) -> None:
    """In Top-3 nhãn dự đoán và hiển thị ảnh gốc kèm tiêu đề kết quả bằng matplotlib."""
    rgb_image = _load_pil_rgb_image(image_path)

    print(f"Ảnh đầu vào       : {Path(image_path).name}")
    if true_label is not None:
        print(f"Nhãn thật         : {true_label}")
    print(f"Thời gian suy luận: {result['inference_time_ms']:.3f} ms")
    print("Top-3 dự đoán:")
    for rank, item in enumerate(result["top_k_predictions"], start=1):
        print(f"  {rank}. {item['label']}: {item['probability_pct']:.2f}%")

    title = (
        f"Dự đoán: {result['predicted_label']} "
        f"({result['confidence']:.2f}% | {result['inference_time_ms']:.2f} ms)"
    )
    if true_label is not None:
        title = f"{title}\nNhãn thật: {true_label}"

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb_image)
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=10)
    plt.tight_layout()
    plt.show()
    plt.close(fig)
