"""Pipeline tổng hợp kết nối Config, DataLoader, Model, Trainer và Evaluator."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from src.config import TrainingConfig, get_device, resolve_runtime_flags, set_seed
from src.dataloader import build_dataloaders, extract_train_class_counts
from src.evaluate import evaluate_on_test
from src.models import build_model, print_parameter_summary
from src.optimization import (
    build_loss_fn,
    build_optimizer,
    build_scheduler,
    get_training_schedule_params,
)
from src.train import fit_model


def _validate_class_names(class_names: list[str], num_classes: int) -> None:
    """Kiểm tra danh sách tên lớp đầu vào hợp lệ và khớp với `num_classes`."""
    if not class_names or len(class_names) != num_classes:
        raise ValueError(
            f"class_names phải có đúng {num_classes} tên lớp, nhận được {len(class_names)}."
        )


def run_experiment(
    train_dataset: Dataset[Any],
    val_dataset: Dataset[Any],
    test_dataset: Dataset[Any],
    class_names: list[str],
    config: TrainingConfig | None = None,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Chạy trọn vẹn quy trình: tạo DataLoader -> Train -> Lưu Best -> Test & Benchmark.

    Hàm nhận trực tiếp `train_dataset`, `val_dataset`, `test_dataset` và `class_names`
    đã được chuẩn bị sẵn từ bước tiền xử lý.
    """
    cfg = config if config is not None else TrainingConfig()
    if cfg.model_name == "simple_cnn" and cfg.use_class_weights:
        warnings.warn("simple_cnn không hỗ trợ class weights; use_class_weights được đặt thành False.", RuntimeWarning, stacklevel=2)
        cfg.use_class_weights = False
    repo_root = Path(__file__).resolve().parent.parent
    prep = getattr(train_dataset, "preprocess_kwargs", {})
    if prep:
        cfg.norm_mode = str(prep.get("norm_mode", cfg.norm_mode))
        cfg.norm_mean = tuple(float(v) for v in prep["mean"]) if prep.get("mean") is not None else None
        cfg.norm_std = tuple(float(v) for v in prep["std"]) if prep.get("std") is not None else None
        cfg.input_size = tuple(int(v) for v in prep.get("size", cfg.input_size))
    for field in ("checkpoint_dir", "results_dir"):
        value = Path(getattr(cfg, field))
        setattr(cfg, field, str(value.resolve() if value.is_absolute() else (repo_root / value).resolve()))
    _validate_class_names(class_names, cfg.num_classes)

    set_seed(cfg.seed)
    device = get_device()
    _, pin_memory = resolve_runtime_flags(device)

    loaders = build_dataloaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        config=cfg,
        pin_memory=pin_memory,
    )

    train_counts = None
    if cfg.model_name == "resnet18_improved" and cfg.use_class_weights:
        train_counts = extract_train_class_counts(train_dataset, cfg.num_classes)

    model = build_model(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        pretrained=pretrained,
    ).to(device)
    param_stats = print_parameter_summary(model, cfg.model_name)

    criterion = build_loss_fn(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        device=device,
        use_class_weights=cfg.use_class_weights,
        train_counts=train_counts,
    )
    optimizer = build_optimizer(model, cfg.model_name)
    max_epochs, early_stopping_patience = get_training_schedule_params(cfg.model_name)
    scheduler = build_scheduler(optimizer, cfg.model_name, max_epochs=max_epochs)

    train_summary = fit_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=cfg,
        class_names=class_names,
        device=device,
        max_epochs=max_epochs,
        early_stopping_patience=early_stopping_patience,
    )

    test_summary = evaluate_on_test(
        model=model,
        test_loader=loaders["test"],
        class_names=class_names,
        checkpoint_path=train_summary["checkpoint_path"],
        device=device,
        config=cfg,
    )

    return {
        "config": cfg.to_dict(),
        "params": param_stats,
        "train": train_summary,
        "test": test_summary,
    }


def _parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh để chạy trực tiếp pipeline trên dữ liệu PlantVillage có sẵn."""
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá PlantVillage trên RTX 2050.")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18_improved",
        choices=["simple_cnn", "resnet18_improved"],
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Kích thước batch (mặc định 32 cho RTX 2050).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Số worker đọc dữ liệu (mặc định 0 cho Windows).",
    )
    parser.add_argument("--no-class-weights", action="store_true", help="Tắt Smoothed Class Weights.")
    parser.add_argument("--run-id", type=str, default=None, help="Hậu tố định danh thực nghiệm.")
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè artifact cùng run_id.")
    return parser.parse_args()


def main() -> None:
    """Run from repository root with `python -m src.pipeline`.

    Relative checkpoint and result paths are resolved against this repository.
    If the module cannot be imported, change to the repository root first.
    """
    from src.augmentation import TrainAugmenter
    from src.dataset import PlantVillageDataset

    args = _parse_args()
    cfg = TrainingConfig(
        model_name=args.model,
        use_class_weights=not args.no_class_weights,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        run_id=args.run_id,
        overwrite=args.overwrite,
    )

    repo_root = Path(__file__).resolve().parent.parent
    norm_mode = "train" if cfg.model_name == "simple_cnn" else "imagenet"

    train_dataset = PlantVillageDataset(
        split="train",
        root=repo_root,
        augmenter=TrainAugmenter(seed=cfg.seed, target_size=(224, 224)),
        channel_first=True,
        norm_mode=norm_mode,
    )
    eval_datasets = {
        split: PlantVillageDataset(
            split=split,
            root=repo_root,
            class_to_idx=train_dataset.class_to_idx,
            channel_first=True,
            norm_mode=norm_mode,
        )
        for split in ("val", "test")
    }

    run_experiment(
        train_dataset=train_dataset,
        val_dataset=eval_datasets["val"],
        test_dataset=eval_datasets["test"],
        class_names=train_dataset.idx_to_class,
        config=cfg,
        pretrained=True,
    )


if __name__ == "__main__":
    main()
