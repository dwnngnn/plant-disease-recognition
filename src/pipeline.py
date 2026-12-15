"""Pipeline tổng hợp: Config -> DataLoader -> Model -> Train -> Test."""

import argparse
from pathlib import Path

from src.config import TrainingConfig, get_device, set_seed, sync_preprocessing_config
from src.dataloader import build_dataloaders
from src.evaluate import evaluate_on_test
from src.models import build_model, print_parameter_summary
from src.optimization import (
    build_loss_fn,
    build_optimizer,
    build_scheduler,
    get_training_schedule_params,
)
from src.train import fit_model


def run_experiment(train_dataset, val_dataset, test_dataset, class_names, config=None, pretrained=True):
    """Chạy trọn quy trình: tạo DataLoader -> Train -> Lưu best .pth -> Test -> Lưu kết quả."""
    cfg = config if config is not None else TrainingConfig()

    if len(class_names) != cfg.num_classes:
        raise ValueError(f"class_names phải có đúng {cfg.num_classes} tên lớp, nhận được {len(class_names)}.")

    # Đường dẫn tương đối sẽ tính từ thư mục gốc của repo
    repo_root = Path(__file__).resolve().parent.parent
    output_root = Path(cfg.output_root)
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    cfg.output_root = str(output_root.resolve())
    sync_preprocessing_config(cfg, train_dataset)

    set_seed(cfg.seed)
    device = get_device()

    loaders = build_dataloaders(
        train_dataset, val_dataset, test_dataset, cfg, pin_memory=device.type == "cuda"
    )

    model = build_model(cfg.model_name, num_classes=cfg.num_classes, pretrained=pretrained).to(device)
    param_stats = print_parameter_summary(model, cfg.model_name)

    criterion = build_loss_fn(cfg.model_name)
    optimizer = build_optimizer(model, cfg.model_name)
    max_epochs, patience = get_training_schedule_params(cfg.model_name)
    scheduler = build_scheduler(optimizer, cfg.model_name, max_epochs)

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
        early_stopping_patience=patience,
    )
    test_summary = evaluate_on_test(
        model=model,
        test_loader=loaders["test"],
        class_names=class_names,
        checkpoint_path=train_summary["checkpoint_path"],
        device=device,
        config=cfg,
        training_history=train_summary["history"],
    )
    return {
        "config": cfg.to_dict(),
        "params": param_stats,
        "train": train_summary,
        "test": test_summary,
    }

def _parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá PlantVillage.")
    parser.add_argument("--model", default="resnet18_improved", choices=["simple_cnn", "resnet18_improved"])
    parser.add_argument("--batch-size", type=int, default=32, help="Mặc định 32 cho RTX 2050.")
    parser.add_argument("--num-workers", type=int, default=0, help="Mặc định 0 cho Windows.")
    parser.add_argument("--run-id", default=None, help="Hậu tố định danh thực nghiệm.")
    return parser.parse_args()

def main():
    """Chạy từ thư mục gốc repo: python -m src.pipeline"""
    from src.augmentation import TrainAugmenter
    from src.dataset import PlantVillageDataset

    args = _parse_args()
    cfg = TrainingConfig(
        model_name=args.model,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        run_id=args.run_id,
    )
    repo_root = Path(__file__).resolve().parent.parent

    train_dataset = PlantVillageDataset(
        split="train",
        root=repo_root,
        augmenter=TrainAugmenter(seed=cfg.seed, target_size=cfg.input_size),
        norm_mode=cfg.norm_mode,
    )
    val_dataset, test_dataset = [
        PlantVillageDataset(
            split=split,
            root=repo_root,
            class_to_idx=train_dataset.class_to_idx,
            norm_mode=cfg.norm_mode,
        )
        for split in ("val", "test")
    ]

    run_experiment(
        train_dataset, val_dataset, test_dataset,
        class_names=train_dataset.idx_to_class,
        config=cfg,
    )

if __name__ == "__main__":
    main()