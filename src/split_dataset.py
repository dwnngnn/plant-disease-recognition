"""Chia dữ liệu PlantVillage thành các tập train/val/test có kiểm tra ảnh hỏng, ảnh trùng và data leakage."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_NUM_CLASSES = 15
RANDOM_SEED = 42


def get_class_names(raw_dir: Path) -> list[str]:
    """Quét thư mục con trực tiếp của data/raw/ (sorted) và assert đúng 15 lớp."""
    classes = sorted(d.name for d in raw_dir.iterdir() if d.is_dir())
    assert len(classes) == EXPECTED_NUM_CLASSES, (
        f"Kỳ vọng {EXPECTED_NUM_CLASSES} lớp trong {raw_dir}, nhưng tìm thấy {len(classes)}: {classes}"
    )
    return classes


def compute_md5(file_path: Path, chunk_size: int = 8192) -> str:
    """Tính mã băm MD5 của một file."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_valid_image(file_path: Path) -> tuple[bool, str | None]:
    """Kiểm tra ảnh bằng PIL Image.open + verify()."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True, None
    except Exception as exc:
        return False, str(exc)


def scan_and_clean_raw(raw_dir: Path) -> dict:
    """Quét data/raw/, lọc file ảnh hợp lệ, loại ảnh hỏng và ảnh trùng MD5."""
    classes = get_class_names(raw_dir)
    total_files = 0
    corrupted_files: list[tuple[Path, str]] = []
    duplicate_files: list[tuple[Path, str, Path]] = []
    seen_hashes: dict[str, Path] = {}
    clean_records: list[tuple[Path, str, str]] = []

    for cls_name in classes:
        cls_dir = raw_dir / cls_name
        files = sorted(
            (p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS),
            key=lambda p: p.name,
        )
        for img_path in files:
            total_files += 1
            valid, err = is_valid_image(img_path)
            if not valid:
                corrupted_files.append((img_path, err or "Unknown PIL error"))
                continue

            file_md5 = compute_md5(img_path)
            if file_md5 in seen_hashes:
                duplicate_files.append((img_path, cls_name, seen_hashes[file_md5]))
                continue

            seen_hashes[file_md5] = img_path
            clean_records.append((img_path, cls_name, file_md5))

    return {
        "classes": classes,
        "total_files": total_files,
        "corrupted_files": corrupted_files,
        "duplicate_files": duplicate_files,
        "clean_records": clean_records,
    }


def collect_split_hashes(split_dir: Path, expected_classes: Iterable[str]) -> tuple[list[str], set[str]]:
    """Quét một thư mục split (train/val/test), kiểm tra lớp và trả về tập MD5."""
    split_classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
    expected_sorted = sorted(expected_classes)
    assert len(split_classes) == EXPECTED_NUM_CLASSES, (
        f"{split_dir.name} có {len(split_classes)} lớp, kỳ vọng {EXPECTED_NUM_CLASSES}"
    )
    assert split_classes == expected_sorted, (
        f"Danh sách lớp trong {split_dir.name} không khớp với data/raw/"
    )

    hashes: set[str] = set()
    for cls_name in split_classes:
        cls_dir = split_dir / cls_name
        files = sorted(
            (p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS),
            key=lambda p: p.name,
        )
        for img_path in files:
            hashes.add(compute_md5(img_path))
    return split_classes, hashes


def verify_splits_no_leakage(splits_dir: Path, expected_classes: list[str]) -> dict[str, set[str]]:
    """Kiểm tra mỗi tập có đúng 15 lớp và không có giao MD5 giữa train/val/test."""
    split_hashes: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        _, hashes = collect_split_hashes(splits_dir / split_name, expected_classes)
        split_hashes[split_name] = hashes

    assert len(split_hashes["train"] & split_hashes["val"]) == 0, "Phát hiện data leakage giữa train và val!"
    assert len(split_hashes["train"] & split_hashes["test"]) == 0, "Phát hiện data leakage giữa train và test!"
    assert len(split_hashes["val"] & split_hashes["test"]) == 0, "Phát hiện data leakage giữa val và test!"
    return split_hashes


def split_and_copy(root: Path | None = None) -> dict:
    """Thực hiện quét, làm sạch, chia stratified 70/15/15, copy ảnh và lưu CSV."""
    repo_root = root or Path(__file__).resolve().parent.parent
    raw_dir = repo_root / "data" / "raw"
    splits_dir = repo_root / "data" / "splits"

    scan_result = scan_and_clean_raw(raw_dir)
    classes = scan_result["classes"]
    corrupted_files = scan_result["corrupted_files"]
    duplicate_files = scan_result["duplicate_files"]
    clean_records = scan_result["clean_records"]

    print(f"Tổng số file ảnh quét được (.jpg/.jpeg/.png): {scan_result['total_files']}")
    print(f"Số ảnh hỏng đã loại: {len(corrupted_files)}")
    if corrupted_files:
        print("Danh sách ảnh hỏng:")
        for path, err in corrupted_files:
            print(f"  - {path.relative_to(repo_root).as_posix()}: {err}")
    else:
        print("Danh sách ảnh hỏng: (không có)")

    print(f"Số ảnh trùng MD5 đã loại (giữ 1 bản): {len(duplicate_files)}")
    print(f"Số ảnh hợp lệ còn lại sau làm sạch: {len(clean_records)}")

    labels = [rec[1] for rec in clean_records]
    train_records, temp_records = train_test_split(
        clean_records,
        test_size=0.30,
        stratify=labels,
        random_state=RANDOM_SEED,
    )
    temp_labels = [rec[1] for rec in temp_records]
    val_records, test_records = train_test_split(
        temp_records,
        test_size=0.50,
        stratify=temp_labels,
        random_state=RANDOM_SEED,
    )

    if splits_dir.exists():
        shutil.rmtree(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }

    for split_name, records in split_map.items():
        for cls_name in classes:
            (splits_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

        csv_rows: list[dict[str, str]] = []
        for src_path, cls_name, _ in sorted(records, key=lambda r: (r[1], r[0].name)):
            dst_path = splits_dir / split_name / cls_name / src_path.name
            shutil.copy2(src_path, dst_path)
            csv_rows.append(
                {
                    "path": dst_path.relative_to(repo_root).as_posix(),
                    "label": cls_name,
                }
            )

        csv_path = splits_dir / f"{split_name}.csv"
        pd.DataFrame(csv_rows, columns=["path", "label"]).to_csv(csv_path, index=False)
        print(f"Đã ghi {split_name}: {len(csv_rows)} ảnh -> {csv_path.relative_to(repo_root).as_posix()}")

    split_hashes = verify_splits_no_leakage(splits_dir, classes)
    print("Kiểm tra assert thành công:")
    print(f"  - Mỗi tập đều có đúng {EXPECTED_NUM_CLASSES} lớp.")
    print(
        f"  - Giao MD5: train∩val={len(split_hashes['train'] & split_hashes['val'])}, "
        f"train∩test={len(split_hashes['train'] & split_hashes['test'])}, "
        f"val∩test={len(split_hashes['val'] & split_hashes['test'])}"
    )

    return {
        "scan_result": scan_result,
        "split_counts": {k: len(v) for k, v in split_map.items()},
    }


if __name__ == "__main__":
    split_and_copy()
