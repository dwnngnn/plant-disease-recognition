"""Chuẩn hóa bộ dữ liệu kiểm thử ngoài miền (PlantDoc -> 13 lớp PlantVillage).

Quy trình:
1. Đọc ánh xạ nhãn chuẩn từ results/metrics/class_mapping.json.
2. Lọc đúng 13 lớp trùng khớp trong data/external_raw/{test,train}/ (ưu tiên duyệt test trước).
3. Kiểm tra ảnh hỏng bằng PIL.Image.open + verify(), loại ảnh trùng MD5 nội bộ và đối chiếu chống trùng với tập Train PlantVillage.
4. Copy ảnh sạch vào data/external/<plantvillage_label>/, xuất data/external/external_test.csv và results/metrics/external_dataset_summary.csv.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from src.split_dataset import compute_md5, is_valid_image

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Ánh xạ 1-1 giữa tên thư mục PlantDoc Classification và tên lớp gốc PlantVillage (13/15 lớp)
PLANTDOC_TO_PLANTVILLAGE: dict[str, str] = {
    "Bell_pepper_leaf_spot": "Pepper__bell___Bacterial_spot",
    "Bell_pepper_leaf": "Pepper__bell___healthy",
    "Potato_leaf_early_blight": "Potato___Early_blight",
    "Potato_leaf_late_blight": "Potato___Late_blight",
    "Tomato_leaf_bacterial_spot": "Tomato_Bacterial_spot",
    "Tomato_Early_blight_leaf": "Tomato_Early_blight",
    "Tomato_leaf_late_blight": "Tomato_Late_blight",
    "Tomato_mold_leaf": "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato_Septoria_leaf_spot",
    "Tomato_two_spotted_spider_mites_leaf": "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato_leaf_yellow_virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato_leaf_mosaic_virus": "Tomato__Tomato_mosaic_virus",
    "Tomato_leaf": "Tomato_healthy",
}


def load_class_mapping(repo_root: Path) -> tuple[dict[str, int], list[str]]:
    """Đọc class_mapping.json làm nguồn chuẩn duy nhất cho 15 lớp."""
    mapping_path = repo_root / "results" / "metrics" / "eda" / "class_mapping.json"
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    return dict(payload["class_to_idx"]), list(payload["idx_to_class"])


def collect_train_hashes(repo_root: Path) -> set[str]:
    """Thu thập tập MD5 của tập Train PlantVillage để bảo đảm 0 ảnh trùng với External Test."""
    train_csv = repo_root / "data" / "splits" / "train.csv"
    if not train_csv.exists():
        return set()
    train_df = pd.read_csv(train_csv)
    hashes: set[str] = set()
    for rel_path in train_df["path"]:
        full_path = repo_root / rel_path
        if full_path.exists():
            hashes.add(compute_md5(full_path))
    return hashes


def prepare_external_dataset(root: Path | None = None) -> dict:
    """Lọc, làm sạch và chuẩn hóa PlantDoc sang data/external/."""
    repo_root = root or Path(__file__).resolve().parent.parent
    raw_ext_dir = repo_root / "data" / "external_raw"
    out_ext_dir = repo_root / "data" / "external"
    metrics_dir = repo_root / "results" / "metrics" / "eda"

    if not raw_ext_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn PlantDoc: {raw_ext_dir}")

    class_to_idx, _ = load_class_mapping(repo_root)
    for src_cls, dst_cls in PLANTDOC_TO_PLANTVILLAGE.items():
        assert dst_cls in class_to_idx, f"Lớp ánh xạ '{dst_cls}' (từ '{src_cls}') không có trong class_mapping.json!"

    train_hashes = collect_train_hashes(repo_root)

    total_scanned = 0
    corrupted_files: list[tuple[Path, str]] = []
    duplicate_internal: list[tuple[Path, str, Path]] = []
    overlap_with_train: list[tuple[Path, str]] = []
    seen_hashes: dict[str, Path] = {}
    clean_records: list[dict[str, object]] = []

    # Duyệt 'test' trước 'train' để nếu có bản trùng nội bộ giữa 2 split thì ưu tiên giữ bản 'test'
    for pd_split in ("test", "train"):
        split_dir = raw_ext_dir / pd_split
        if not split_dir.exists():
            continue
        for src_cls in sorted(PLANTDOC_TO_PLANTVILLAGE):
            cls_dir = split_dir / src_cls
            if not cls_dir.exists():
                continue
            dst_cls = PLANTDOC_TO_PLANTVILLAGE[src_cls]
            files = sorted(
                (p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS),
                key=lambda p: p.name,
            )
            for img_path in files:
                total_scanned += 1
                valid, err = is_valid_image(img_path)
                if not valid:
                    corrupted_files.append((img_path, err or "Unknown PIL error"))
                    continue

                file_md5 = compute_md5(img_path)
                if file_md5 in train_hashes:
                    overlap_with_train.append((img_path, dst_cls))
                    continue
                if file_md5 in seen_hashes:
                    duplicate_internal.append((img_path, dst_cls, seen_hashes[file_md5]))
                    continue

                seen_hashes[file_md5] = img_path
                clean_records.append(
                    {
                        "src_path": img_path,
                        "label": dst_cls,
                        "class_id": int(class_to_idx[dst_cls]),
                        "source_class": src_cls,
                        "plantdoc_split": pd_split,
                        "md5": file_md5,
                    }
                )

    if out_ext_dir.exists():
        shutil.rmtree(out_ext_dir)
    out_ext_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: list[dict[str, object]] = []
    for rec in sorted(clean_records, key=lambda r: (int(r["class_id"]), str(r["plantdoc_split"]), Path(r["src_path"]).name)):
        src_path = Path(rec["src_path"])
        dst_cls = str(rec["label"])
        pd_split = str(rec["plantdoc_split"])

        dst_dir = out_ext_dir / dst_cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / f"{pd_split}__{src_path.name}"
        shutil.copy2(src_path, dst_path)

        csv_rows.append(
            {
                "path": dst_path.relative_to(repo_root).as_posix(),
                "label": dst_cls,
                "class_id": int(rec["class_id"]),
                "source_class": str(rec["source_class"]),
                "plantdoc_split": pd_split,
                "md5": str(rec["md5"]),
            }
        )

    ext_df = pd.DataFrame(
        csv_rows,
        columns=["path", "label", "class_id", "source_class", "plantdoc_split", "md5"],
    )
    ext_csv_path = out_ext_dir / "external_test.csv"
    ext_df.to_csv(ext_csv_path, index=False)

    # Tạo bảng tổng hợp theo từng lớp xuất ra results/metrics/external_dataset_summary.csv
    summary_rows: list[dict[str, object]] = []
    pv_to_pd = {v: k for k, v in PLANTDOC_TO_PLANTVILLAGE.items()}
    for pv_cls, cls_id in sorted(class_to_idx.items(), key=lambda kv: kv[1]):
        sub = ext_df[ext_df["label"] == pv_cls]
        n_test = int((sub["plantdoc_split"] == "test").sum())
        n_train = int((sub["plantdoc_split"] == "train").sum())
        summary_rows.append(
            {
                "class_id": cls_id,
                "label": pv_cls,
                "source_class": pv_to_pd.get(pv_cls, "(không có trong PlantDoc)"),
                "plantdoc_test": n_test,
                "plantdoc_train": n_train,
                "total": n_test + n_train,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_csv_path = metrics_dir / "external_dataset_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    # Hậu kiểm assert
    assert len(ext_df) == len(ext_df["md5"].unique()), "Phát hiện trùng MD5 trong external_test.csv!"
    assert set(ext_df["label"].unique()).issubset(set(class_to_idx.keys())), "Nhãn không khớp class_mapping.json!"
    assert len(set(ext_df["md5"]) & train_hashes) == 0, "Phát hiện ảnh trùng MD5 với tập Train PlantVillage!"

    print(f"Tổng số ảnh quét trong 13 lớp trùng khớp PlantDoc: {total_scanned}")
    print(f"Số ảnh hỏng đã loại (PIL verify):                  {len(corrupted_files)}")
    print(f"Số ảnh trùng MD5 nội bộ PlantDoc đã loại:          {len(duplicate_internal)}")
    print(f"Số ảnh trùng MD5 với Train PlantVillage đã loại:   {len(overlap_with_train)}")
    print(f"Tổng số ảnh sạch giữ lại trong data/external/:     {len(ext_df)}")
    print(f"  - Riêng PlantDoc test:                           {int((ext_df['plantdoc_split'] == 'test').sum())}")
    print(f"  - Riêng PlantDoc train:                          {int((ext_df['plantdoc_split'] == 'train').sum())}")
    print(f"Số lớp có dữ liệu external:                        {ext_df['label'].nunique()} / {len(class_to_idx)}")
    print(f"Đã ghi: {ext_csv_path.relative_to(repo_root).as_posix()}")
    print(f"Đã ghi: {summary_csv_path.relative_to(repo_root).as_posix()}")

    return {
        "total_scanned": total_scanned,
        "corrupted": len(corrupted_files),
        "duplicate_internal": len(duplicate_internal),
        "overlap_with_train": len(overlap_with_train),
        "kept": len(ext_df),
    }


if __name__ == "__main__":
    prepare_external_dataset()
