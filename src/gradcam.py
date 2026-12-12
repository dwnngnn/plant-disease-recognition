"""Generate and save Grad-CAM explanations for trained plant-disease classifiers."""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.checkpoint import load_checkpoint_data
from src.config import get_device
from src.dataset import PlantVillageDataset
from src.models import build_model
from src.preprocessing import load_rgb_image


def select_target_layer(model: nn.Module) -> nn.Module:
    """Return the last convolution layer, which retains the most class-specific spatial detail."""
    conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("Model không có nn.Conv2d để tạo Grad-CAM.")
    return conv_layers[-1]


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module | None = None,
    class_index: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Return an input-sized CAM, predicted class index, and its softmax confidence.

    `input_tensor` must already have the same preprocessing as the model's training data
    and have shape ``(1, 3, H, W)``.
    """
    if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
        raise ValueError("input_tensor cần có shape (1, C, H, W).")

    layer = target_layer or select_target_layer(model)
    device = input_tensor.device
    was_training = model.training
    model.eval()

    captured: dict[str, torch.Tensor] = {}

    def capture_activation(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        if not isinstance(output, torch.Tensor):
            raise TypeError("Target layer cần trả về một Tensor.")
        captured["activation"] = output
        output.register_hook(lambda grad: captured.__setitem__("gradient", grad))

    hook = layer.register_forward_hook(capture_activation)
    model.zero_grad(set_to_none=True)
    try:
        differentiable_input = input_tensor.detach().clone().requires_grad_(True)
        logits = model(differentiable_input)
        if logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError("Model cần trả logits có shape (1, num_classes).")

        probabilities = torch.softmax(logits.float(), dim=1)
        predicted_index = int(probabilities.argmax(dim=1).item())
        selected_index = predicted_index if class_index is None else int(class_index)
        if selected_index < 0 or selected_index >= logits.shape[1]:
            raise ValueError(f"class_index nằm ngoài phạm vi [0, {logits.shape[1] - 1}].")
        confidence = float(probabilities[0, predicted_index].item())

        logits[0, selected_index].backward()
        if "activation" not in captured or "gradient" not in captured:
            raise RuntimeError("Không thu được activation/gradient từ convolution layer đã chọn.")

        activations = captured["activation"]
        gradients = captured["gradient"]
        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((channel_weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=tuple(input_tensor.shape[-2:]),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_min = cam.min()
        cam_max = cam.max()
        if float((cam_max - cam_min).item()) > 1e-12:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.detach().cpu().numpy().astype(np.float32), predicted_index, confidence
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def _make_heatmap(cam: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    """Convert a normalized 2-D CAM to an RGB heatmap at ``(height, width)``."""
    height, width = output_size
    cam_u8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    color_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    if color_rgb.shape[:2] != (height, width):
        color_rgb = cv2.resize(color_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    return color_rgb


def _safe_stem(path: str | Path) -> str:
    stem = Path(path).stem
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")
    return safe or "image"


def _save_gradcam_figure(
    original_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    output_path: Path,
    true_label: str,
    predicted_label: str,
    confidence: float,
    prediction_kind: str,
    show: bool,
) -> None:
    """Save a three-panel original, heatmap, and overlay figure; optionally display it."""
    overlay = np.clip(
        original_rgb.astype(np.float32) * 0.58 + heatmap_rgb.astype(np.float32) * 0.42,
        0,
        255,
    ).astype(np.uint8)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Ảnh gốc")
    axes[1].imshow(heatmap_rgb)
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    for axis in axes:
        axis.axis("off")

    status = "Dự đoán đúng" if prediction_kind == "correct" else "Dự đoán sai"
    figure.suptitle(
        f"{status} | Nhãn thật: {true_label} | Dự đoán: {predicted_label} "
        f"({confidence:.2%})",
        fontsize=11,
        wrap=True,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def generate_gradcam_examples(
    model: nn.Module,
    dataset: PlantVillageDataset,
    class_names: list[str],
    output_dir: str | Path = "results/gradcam",
    target_layer: nn.Module | None = None,
    num_correct: int = 2,
    num_incorrect: int = 2,
    batch_size: int = 32,
    device: torch.device | None = None,
    show: bool = True,
) -> list[dict[str, Any]]:
    """Find correct and incorrect examples in a labeled split and save Grad-CAM figures.

    The supplied dataset must apply the checkpoint's evaluation preprocessing and must
    not apply random augmentation. ``PlantVillageDataset`` satisfies the image-path and
    label metadata requirements used to save the original image alongside the CAM.
    """
    if num_correct < 0 or num_incorrect < 0 or num_correct + num_incorrect == 0:
        raise ValueError("num_correct/num_incorrect phải không âm và tổng phải lớn hơn 0.")
    if batch_size < 1:
        raise ValueError("batch_size phải >= 1.")
    if len(class_names) < 2:
        raise ValueError("class_names cần có ít nhất hai lớp.")
    if dataset.split not in ("val", "test"):
        raise ValueError("Grad-CAM examples chỉ được lấy từ split 'val' hoặc 'test'.")

    selected_device = device or next(model.parameters()).device
    model.to(selected_device)
    was_training = model.training
    model.eval()
    predictions: list[tuple[int, int]] = []
    correct_needed = num_correct
    incorrect_needed = num_incorrect

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        offset = 0
        for images, labels in loader:
            logits = model(images.to(selected_device, dtype=torch.float32))
            batch_predictions = logits.argmax(dim=1).cpu().tolist()
            batch_labels = labels.cpu().tolist()
            for batch_offset, (predicted_index, true_index) in enumerate(zip(batch_predictions, batch_labels)):
                is_correct = int(predicted_index) == int(true_index)
                if (is_correct and correct_needed > 0) or (not is_correct and incorrect_needed > 0):
                    index = offset + batch_offset
                    predictions.append((index, int(predicted_index)))
                    if is_correct:
                        correct_needed -= 1
                    else:
                        incorrect_needed -= 1
                if correct_needed == 0 and incorrect_needed == 0:
                    break
            offset += len(batch_labels)
            if correct_needed == 0 and incorrect_needed == 0:
                break

    results: list[dict[str, Any]] = []
    out_dir = Path(output_dir)
    layer = target_layer or select_target_layer(model)
    try:
        for index, scanned_prediction in predictions:
            processed_image, label = dataset[index]
            if not isinstance(processed_image, torch.Tensor):
                processed_image = torch.as_tensor(processed_image, dtype=torch.float32)
            input_tensor = processed_image.unsqueeze(0).to(selected_device, dtype=torch.float32)

            cam, predicted_index, confidence = compute_gradcam(
                model=model,
                input_tensor=input_tensor,
                target_layer=layer,
                class_index=scanned_prediction,
            )
            if predicted_index != scanned_prediction:
                warnings.warn(
                    f"Dự đoán thay đổi giữa lượt quét và lượt Grad-CAM ở index={index}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            true_index = int(label)
            true_label = class_names[true_index]
            predicted_label = class_names[predicted_index]
            prediction_kind = "correct" if predicted_index == true_index else "incorrect"

            image_path = dataset.root / dataset.paths[index]
            original_rgb = load_rgb_image(image_path)
            heatmap = _make_heatmap(cam, original_rgb.shape[:2])
            output_path = out_dir / (
                f"{prediction_kind}_{index:05d}_{_safe_stem(dataset.paths[index])}_gradcam.png"
            )
            _save_gradcam_figure(
                original_rgb=original_rgb,
                heatmap_rgb=heatmap,
                output_path=output_path,
                true_label=true_label,
                predicted_label=predicted_label,
                confidence=confidence,
                prediction_kind=prediction_kind,
                show=show,
            )
            result = {
                "index": index,
                "image_path": str(image_path),
                "kind": prediction_kind,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "output_path": str(output_path),
            }
            results.append(result)
            print(
                f"[{prediction_kind}] thật={true_label} | dự đoán={predicted_label} "
                f"| confidence={confidence:.2%} | lưu={output_path}"
            )
    finally:
        model.train(was_training)

    if correct_needed:
        print(f"Chỉ tìm được {num_correct - correct_needed}/{num_correct} ví dụ dự đoán đúng.")
    if incorrect_needed:
        print(f"Chỉ tìm được {num_incorrect - incorrect_needed}/{num_incorrect} ví dụ dự đoán sai.")
    return results


def _checkpoint_preprocessing(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Resolve the evaluation transform stored with a checkpoint."""
    config = checkpoint.get("config") or {}
    preprocessing = checkpoint.get("preprocess_kwargs") or config.get("preprocess_kwargs")
    if preprocessing is None:
        warnings.warn(
            "Checkpoint không lưu preprocess_kwargs; đang giả định resize bilinear và không dùng denoise/enhance.",
            RuntimeWarning,
            stacklevel=2,
        )
        preprocessing = {}

    preprocessing = dict(preprocessing)
    model_name = config.get("model_name", "simple_cnn")
    default_norm_mode = "imagenet" if model_name == "resnet18_improved" else "train"
    preprocessing.setdefault("size", tuple(config.get("input_size", (224, 224))))
    preprocessing.setdefault("interpolation", "bilinear")
    preprocessing.setdefault("denoise", None)
    preprocessing.setdefault("enhance", None)
    preprocessing.setdefault("normalize", True)
    preprocessing.setdefault("norm_mode", config.get("norm_mode", default_norm_mode))
    preprocessing.setdefault("mean", config.get("norm_mean"))
    preprocessing.setdefault("std", config.get("norm_std"))
    return preprocessing


def run_gradcam_from_checkpoint(
    checkpoint_path: str | Path,
    root: str | Path | None = None,
    split: str = "test",
    output_dir: str | Path | None = None,
    num_correct: int = 2,
    num_incorrect: int = 2,
    batch_size: int = 32,
    show: bool = True,
) -> list[dict[str, Any]]:
    """Load a checkpoint and its preprocessing, then generate split examples."""
    repo_root = Path(root).resolve() if root is not None else Path(__file__).resolve().parent.parent
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_absolute():
        checkpoint_file = repo_root / checkpoint_file
    device = get_device()
    checkpoint = load_checkpoint_data(checkpoint_file, device)
    class_names = list(checkpoint.get("class_names", []))
    config = checkpoint.get("config") or {}
    model_name = str(config.get("model_name", "simple_cnn"))
    if not class_names:
        raise ValueError("Checkpoint thiếu class_names.")

    model = build_model(model_name, num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    class_to_idx = {name: index for index, name in enumerate(class_names)}
    dataset = PlantVillageDataset(
        split=split,
        root=repo_root,
        class_to_idx=class_to_idx,
        preprocess_kwargs=_checkpoint_preprocessing(checkpoint),
        channel_first=True,
        return_tensor=True,
    )
    resolved_output_dir = Path(output_dir) if output_dir is not None else repo_root / "results" / "gradcam"
    if not resolved_output_dir.is_absolute():
        resolved_output_dir = repo_root / resolved_output_dir

    return generate_gradcam_examples(
        model=model,
        dataset=dataset,
        class_names=class_names,
        output_dir=resolved_output_dir,
        num_correct=num_correct,
        num_incorrect=num_incorrect,
        batch_size=batch_size,
        device=device,
        show=show,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save Grad-CAM examples from a model checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pth path, relative to the repository root.")
    parser.add_argument("--root", default=None, help="Repository root (defaults to the parent of src/).")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", default=None, help="Defaults to results/gradcam/ under the repository root.")
    parser.add_argument("--num-correct", type=int, default=2)
    parser.add_argument("--num-incorrect", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-show", action="store_true", help="Save figures without opening display windows.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_gradcam_from_checkpoint(
        checkpoint_path=args.checkpoint,
        root=args.root,
        split=args.split,
        output_dir=args.output_dir,
        num_correct=args.num_correct,
        num_incorrect=args.num_incorrect,
        batch_size=args.batch_size,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
