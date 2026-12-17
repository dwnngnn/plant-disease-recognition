"""Đọc dữ liệu từ các split đã tạo, tích hợp preprocessing và augmentation cho pipeline.

Triển khai:
- Đọc data/splits/train.csv, val.csv, test.csv với đường dẫn tương đối nhất quán.
- Đọc ảnh bằng PIL và chuyển về RGB (xử lý được cả ảnh RGBA/grayscale).
- Xây dựng ánh xạ nhãn nhất quán từ tập train (sorted, assert 15 lớp).
- Tích hợp augmentation (chỉ cho train) và preprocessing (dùng chung train/val/test).
- Hỗ trợ PyTorch Dataset / DataLoader (kể cả multiprocessing num_workers > 0) và fallback NumPy DataLoader.
- Kiểm tra chống data leakage giữa các tập.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd

from src.augmentation import TrainAugmenter
from src.preprocessing import load_rgb_image, preprocess_image, resolve_norm_stats

try:
    import torch
    from torch.utils.data import DataLoader as TorchDataLoader
    from torch.utils.data import Dataset as TorchDataset

    HAS_TORCH = True
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]
    TorchDataLoader = None  # type: ignore[assignment]
    TorchDataset = object  # type: ignore[assignment, misc]
    HAS_TORCH = False

VALID_SPLITS = ("train", "val", "test")
EXPECTED_NUM_CLASSES = 15

# Biến toàn cục cho từng worker process khi dùng fallback multiprocessing (spawn-safe)
_WORKER_DATASET: "PlantVillageDataset | None" = None


def get_repo_root(root: Path | str | None = None) -> Path:
    """Trả về thư mục gốc repository."""
    if root is not None:
        return Path(root).resolve()
    return Path(__file__).resolve().parent.parent


def load_split_dataframe(split: str, root: Path | str | None = None) -> pd.DataFrame:
    """Đọc CSV (path, label) cho một tập train/val/test."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split '{split}' không hợp lệ. Chọn một trong: {VALID_SPLITS}")
    repo_root = get_repo_root(root)
    csv_path = repo_root / "data" / "splits" / f"{split}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file split: {csv_path}")
    df = pd.read_csv(csv_path)
    expected_cols = {"path", "label"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"File {csv_path} thiếu cột bắt buộc {expected_cols}")
    return df


def build_class_mapping(train_df: pd.DataFrame) -> tuple[dict[str, int], list[str]]:
    """Tạo ánh xạ lớp -> chỉ số nhất quán theo thứ tự sorted từ tập train."""
    classes = sorted(train_df["label"].unique().tolist())
    assert len(classes) == EXPECTED_NUM_CLASSES, (
        f"Kỳ vọng {EXPECTED_NUM_CLASSES} lớp trong train.csv, tìm thấy {len(classes)}"
    )
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    return class_to_idx, classes


def save_class_mapping(
    class_to_idx: dict[str, int],
    classes: list[str],
    output_path: Path | str | None = None,
) -> Path:
    """Lưu ánh xạ nhãn chuẩn (0..14) ra file JSON để dùng thống nhất khi train/eval/app."""
    if output_path is None:
        output_path = get_repo_root() / "results" / "metrics" / "eda" / "class_mapping.json"
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_classes": len(classes),
        "class_to_idx": class_to_idx,
        "idx_to_class": classes,
        "id_to_label": {str(idx): name for idx, name in enumerate(classes)},
    }
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_file


def verify_split_dataframes_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Kiểm tra nhất quán tập nhãn và không trùng đường dẫn/tên file giữa 3 tập."""
    train_labels = set(train_df["label"].unique())
    val_labels = set(val_df["label"].unique())
    test_labels = set(test_df["label"].unique())
    assert len(train_labels) == EXPECTED_NUM_CLASSES
    assert train_labels == val_labels == test_labels, "Tập nhãn giữa train/val/test không khớp!"

    train_paths = set(train_df["path"])
    val_paths = set(val_df["path"])
    test_paths = set(test_df["path"])
    assert len(train_paths & val_paths) == 0, "Trùng đường dẫn giữa train và val!"
    assert len(train_paths & test_paths) == 0, "Trùng đường dẫn giữa train và test!"
    assert len(val_paths & test_paths) == 0, "Trùng đường dẫn giữa val và test!"


def seed_worker(worker_id: int) -> None:
    """Khởi tạo random seed độc lập cho mỗi DataLoader worker (tương thích PyTorch)."""
    if HAS_TORCH and torch is not None:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_seed = int(worker_info.seed) % (2**32)
            np.random.seed(worker_seed)
            random.seed(worker_seed)
            ds = worker_info.dataset
            if hasattr(ds, "augmenter") and isinstance(ds.augmenter, TrainAugmenter):
                ds.augmenter.reseed(worker_seed)
            return
    np.random.seed((42 + worker_id) % (2**32))
    random.seed(42 + worker_id)


def _mp_worker_init(
    dataset: "PlantVillageDataset",
    base_seed: int,
    worker_id_queue: Any,
    worker_init_fn: Callable[[int], None] | None,
) -> None:
    """Khởi tạo worker process độc lập cho PlantDataLoader khi num_workers > 0."""
    global _WORKER_DATASET
    worker_id = int(worker_id_queue.get())
    _WORKER_DATASET = dataset
    worker_seed = (int(base_seed) + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    if isinstance(_WORKER_DATASET.augmenter, TrainAugmenter):
        _WORKER_DATASET.augmenter.reseed(worker_seed)
    if worker_init_fn is not None:
        worker_init_fn(worker_id)


def _mp_worker_fetch(idx: int) -> tuple[np.ndarray, int]:
    """Đọc một mẫu từ dataset nằm trong worker process."""
    assert _WORKER_DATASET is not None
    return _WORKER_DATASET[int(idx)]


class PlantVillageDataset(TorchDataset):  # type: ignore[misc]
    """Dataset đọc ảnh RGB từ data/splits/*.csv, tích hợp augmentation (chỉ train) và preprocessing."""

    def __init__(
        self,
        split: str,
        root: Path | str | None = None,
        class_to_idx: dict[str, int] | None = None,
        augmenter: TrainAugmenter | Callable[[np.ndarray], np.ndarray] | None = None,
        preprocess_kwargs: dict[str, Any] | None = None,
        channel_first: bool = True,
        return_tensor: bool | None = None,
        norm_mode: str = "train",
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split '{split}' không hợp lệ. Chọn một trong: {VALID_SPLITS}")
        if split != "train" and augmenter is not None:
            raise ValueError(
                f"Không được phép truyền augmenter cho tập '{split}'. Augmentation chỉ áp dụng trên 'train'."
            )

        self.split = split
        self.root = get_repo_root(root)
        self.df = load_split_dataframe(split, root=self.root)

        if class_to_idx is None:
            train_df = self.df if split == "train" else load_split_dataframe("train", root=self.root)
            class_to_idx, classes = build_class_mapping(train_df)
        else:
            classes = [k for k, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]

        self.class_to_idx = class_to_idx
        self.idx_to_class = classes
        self.augmenter = augmenter
        self.channel_first = channel_first
        self.return_tensor = HAS_TORCH if return_tensor is None else bool(return_tensor)

        effective_norm_mode = (
            str(preprocess_kwargs["norm_mode"])
            if preprocess_kwargs and "norm_mode" in preprocess_kwargs
            else norm_mode
        )
        custom_mean = preprocess_kwargs.get("mean") if preprocess_kwargs else None
        custom_std = preprocess_kwargs.get("std") if preprocess_kwargs else None
        mean, std = resolve_norm_stats(
            norm_mode=effective_norm_mode,
            mean=custom_mean,
            std=custom_std,
            stats_csv=self.root / "results" / "metrics" / "eda" / "train_rgb_stats.csv",
        )
        self.norm_mode = effective_norm_mode
        default_prep: dict[str, Any] = {
            "size": (224, 224),
            "interpolation": "bilinear",
            "denoise": None,
            "enhance": None,
            "normalize": True,
            "norm_mode": effective_norm_mode,
            "mean": mean,
            "std": std,
        }
        if preprocess_kwargs:
            default_prep.update(preprocess_kwargs)
            if "mean" not in preprocess_kwargs or "std" not in preprocess_kwargs:
                default_prep["mean"] = mean
                default_prep["std"] = std
        self.preprocess_kwargs = default_prep

        self.paths = self.df["path"].tolist()
        self.labels = [self.class_to_idx[lbl] for lbl in self.df["label"].tolist()]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        img_path = self.root / self.paths[idx]
        try:
            image = load_rgb_image(img_path)

            if self.split == "train" and self.augmenter is not None:
                if isinstance(self.augmenter, TrainAugmenter):
                    image = self.augmenter(image, split=self.split)
                else:
                    image = self.augmenter(image)

            image = preprocess_image(image, **self.preprocess_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Lỗi khi đọc/tiền xử lý mẫu idx={idx}, path='{img_path}' (split='{self.split}'): {exc}"
            ) from exc

        if self.channel_first:
            image = np.ascontiguousarray(np.transpose(image, (2, 0, 1)))
        else:
            image = np.ascontiguousarray(image)

        if self.return_tensor and HAS_TORCH and torch is not None:
            return torch.from_numpy(image), self.labels[idx]
        return image, self.labels[idx]

    def get_class_weights(self) -> np.ndarray:
        """Tính trọng số nghịch đảo tần suất cho từng lớp trên split hiện tại (chủ yếu dùng cho train)."""
        counts = np.bincount(np.asarray(self.labels, dtype=np.int64), minlength=len(self.idx_to_class))
        total = float(counts.sum())
        num_classes = float(len(self.idx_to_class))
        weights = total / (num_classes * np.maximum(counts, 1))
        return weights.astype(np.float32)


class PlantDataLoader:
    """DataLoader hỗ trợ batch_size, shuffle, num_workers, pin_memory, worker_init_fn khi không dùng PyTorch."""

    def __init__(
        self,
        dataset: PlantVillageDataset,
        batch_size: int = 32,
        shuffle: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        worker_init_fn: Callable[[int], None] | None = None,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size phải > 0, nhận được {batch_size}")
        if num_workers < 0:
            raise ValueError(f"num_workers phải >= 0, nhận được {num_workers}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.worker_init_fn = worker_init_fn
        self.seed = seed
        self.drop_last = drop_last
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        indices = np.arange(len(self.dataset))
        epoch_seed = self.seed + self._epoch
        if self.shuffle:
            rng = np.random.default_rng(epoch_seed)
            rng.shuffle(indices)
        self._epoch += 1

        if self.num_workers == 0:
            for start in range(0, len(indices), self.batch_size):
                batch_idx = indices[start : start + self.batch_size]
                if self.drop_last and len(batch_idx) < self.batch_size:
                    continue
                imgs = []
                lbls = []
                for i in batch_idx:
                    img, lbl = self.dataset[int(i)]
                    imgs.append(img)
                    lbls.append(lbl)
                yield np.stack(imgs, axis=0), np.asarray(lbls, dtype=np.int64)
            return

        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        id_queue = manager.Queue()
        for wid in range(self.num_workers):
            id_queue.put(wid)

        try:
            with ProcessPoolExecutor(
                max_workers=self.num_workers,
                mp_context=ctx,
                initializer=_mp_worker_init,
                initargs=(self.dataset, epoch_seed, id_queue, self.worker_init_fn),
            ) as executor:
                for start in range(0, len(indices), self.batch_size):
                    batch_idx = indices[start : start + self.batch_size]
                    if self.drop_last and len(batch_idx) < self.batch_size:
                        continue
                    results = list(executor.map(_mp_worker_fetch, [int(i) for i in batch_idx]))
                    imgs = [r[0] for r in results]
                    lbls = [r[1] for r in results]
                    yield np.stack(imgs, axis=0), np.asarray(lbls, dtype=np.int64)
        finally:
            manager.shutdown()


def create_dataloaders(
    root: Path | str | None = None,
    batch_size: int = 32,
    preprocess_kwargs: dict[str, Any] | None = None,
    augmenter: TrainAugmenter | None = None,
    channel_first: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    worker_init_fn: Callable[[int], None] | None = None,
    drop_last: bool = False,
    use_torch: bool | None = None,
    norm_mode: str = "train",
) -> tuple[dict[str, PlantVillageDataset], dict[str, Any]]:
    """Khởi tạo đồng bộ Dataset và DataLoader cho train/val/test, đảm bảo không rò rỉ dữ liệu."""
    repo_root = get_repo_root(root)
    train_df = load_split_dataframe("train", root=repo_root)
    val_df = load_split_dataframe("val", root=repo_root)
    test_df = load_split_dataframe("test", root=repo_root)
    verify_split_dataframes_no_leakage(train_df, val_df, test_df)

    class_to_idx, _ = build_class_mapping(train_df)
    target_size = (224, 224)
    if preprocess_kwargs and "size" in preprocess_kwargs:
        target_size = tuple(preprocess_kwargs["size"])  # type: ignore[assignment]

    train_aug = augmenter if augmenter is not None else TrainAugmenter(seed=seed, target_size=target_size)
    use_torch_loader = HAS_TORCH if use_torch is None else (bool(use_torch) and HAS_TORCH)

    datasets = {
        "train": PlantVillageDataset(
            split="train",
            root=repo_root,
            class_to_idx=class_to_idx,
            augmenter=train_aug,
            preprocess_kwargs=preprocess_kwargs,
            channel_first=channel_first,
            return_tensor=use_torch_loader,
            norm_mode=norm_mode,
        ),
        "val": PlantVillageDataset(
            split="val",
            root=repo_root,
            class_to_idx=class_to_idx,
            augmenter=None,
            preprocess_kwargs=preprocess_kwargs,
            channel_first=channel_first,
            return_tensor=use_torch_loader,
            norm_mode=norm_mode,
        ),
        "test": PlantVillageDataset(
            split="test",
            root=repo_root,
            class_to_idx=class_to_idx,
            augmenter=None,
            preprocess_kwargs=preprocess_kwargs,
            channel_first=channel_first,
            return_tensor=use_torch_loader,
            norm_mode=norm_mode,
        ),
    }

    init_fn = worker_init_fn if worker_init_fn is not None else (seed_worker if num_workers > 0 else None)

    if use_torch_loader and HAS_TORCH and TorchDataLoader is not None and torch is not None:
        train_gen = torch.Generator()
        train_gen.manual_seed(seed)
        loaders: dict[str, Any] = {
            "train": TorchDataLoader(
                datasets["train"],
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=init_fn,
                generator=train_gen,
                drop_last=drop_last,
            ),
            "val": TorchDataLoader(
                datasets["val"],
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=init_fn,
                drop_last=False,
            ),
            "test": TorchDataLoader(
                datasets["test"],
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                worker_init_fn=init_fn,
                drop_last=False,
            ),
        }
        return datasets, loaders

    loaders = {
        "train": PlantDataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=init_fn,
            seed=seed,
            drop_last=drop_last,
        ),
        "val": PlantDataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=init_fn,
            seed=seed,
            drop_last=False,
        ),
        "test": PlantDataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=init_fn,
            seed=seed,
            drop_last=False,
        ),
    }
    return datasets, loaders
