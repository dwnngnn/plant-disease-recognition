"""Xuất bộ dữ liệu trộn đa miền data_splits_mixed_v2.zip (PlantVillage + PlantDoc, chuẩn processed_v2).

Cấu trúc zip đầu ra (không kèm CSV, 0% trùng MD5 giữa 4 tập):
- train/<class_name>/*.jpg             : 14.436 PlantVillage train + ~1.094 plantdoc_train (85%) [15 lớp]
- val/<class_name>/*.jpg               :  3.094 PlantVillage val   + ~193   plantdoc_train (15%) [15 lớp]
- test_plantvillage/<class_name>/*.jpg :  3.094 PlantVillage test                                 [15 lớp]
- test_plantdoc/<class_name>/*.jpg     :    118 PlantDoc test gốc (plantdoc_split == "test")      [12 lớp]

Tất cả ảnh PlantDoc đều có tiền tố tên file 'plantdoc__' để bên train nhận biết và áp
WeightedRandomSampler dễ dàng mà không cần file CSV kèm theo.
"""

from __future__ import annotations

import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.preprocessing import load_rgb_image, preprocess_image_v2

ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}
DEFAULT_TARGET_SIZE = (224, 224)
PLANTDOC_PREFIX = "plantdoc__"
SEED = 42


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_jpeg_bytes(rgb_u8: np.ndarray, quality: int = 98) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _stats_from_jpeg_bytes(jpeg_bytes: bytes) -> tuple[np.ndarray, np.ndarray, int]:
    with Image.open(io.BytesIO(jpeg_bytes)) as dec:
        arr = np.asarray(dec, dtype=np.float64) / 255.0
    flat = arr.reshape(-1, 3)
    return flat.sum(axis=0), (flat**2).sum(axis=0), int(flat.shape[0])


def _process_plantdoc_row(
    item: tuple[str, str, Path, tuple[int, int], int],
) -> tuple[str, str, bytes, tuple[np.ndarray, np.ndarray, int] | None]:
    target_split, cls_name, src_path, target_size, jpeg_quality = item
    rgb = load_rgb_image(src_path)
    processed = preprocess_image_v2(rgb, size=target_size, remove_bg=False)
    jpeg_bytes = _encode_jpeg_bytes(processed, quality=jpeg_quality)
    arc_name = f"{target_split}/{cls_name}/{PLANTDOC_PREFIX}{src_path.stem}.jpg"
    stats = _stats_from_jpeg_bytes(jpeg_bytes) if target_split == "train" else None
    return target_split, arc_name, jpeg_bytes, stats


def _process_pv_fallback(
    item: tuple[str, str, Path, tuple[int, int], int],
) -> tuple[str, str, bytes, tuple[np.ndarray, np.ndarray, int] | None]:
    target_split, cls_name, src_path, target_size, jpeg_quality = item
    rgb = load_rgb_image(src_path)
    processed = preprocess_image_v2(rgb, size=target_size, remove_bg=False)
    jpeg_bytes = _encode_jpeg_bytes(processed, quality=jpeg_quality)
    arc_name = f"{target_split}/{cls_name}/{src_path.stem}.jpg"
    stats = _stats_from_jpeg_bytes(jpeg_bytes) if target_split == "train" else None
    return target_split, arc_name, jpeg_bytes, stats


def build_mixed_v2_zip(
    repo_root: Path | None = None,
    pv_v2_zip: Path | str | None = None,
    output_zip: Path | str | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    jpeg_quality: int = 98,
    max_workers: int = 8,
    seed: int = SEED,
) -> dict[str, object]:
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    pv_splits_dir = root / "data" / "splits"
    ext_csv = root / "data" / "external" / "external_test.csv"
    v2_zip_path = Path(pv_v2_zip) if pv_v2_zip is not None else root.parent / "data_splits_processed_v2.zip"
    out_path = Path(output_zip) if output_zip is not None else root.parent / "data_splits_mixed_v2.zip"

    if not ext_csv.is_file():
        raise FileNotFoundError(f"Không tìm thấy {ext_csv}")
    if not pv_splits_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy {pv_splits_dir}")

    # 1. Xác minh 15 tên lớp chuẩn PlantVillage và đối chiếu với 13 lớp PlantDoc
    pv_classes = sorted(p.name for p in (pv_splits_dir / "train").iterdir() if p.is_dir())
    assert len(pv_classes) == 15, f"Kỳ vọng 15 lớp PlantVillage, nhận được {len(pv_classes)}"
    pv_class_set = set(pv_classes)

    ext_df = pd.read_csv(ext_csv)
    pd_classes = sorted(ext_df["label"].unique().tolist())
    mismatched = set(pd_classes) - pv_class_set
    assert not mismatched, f"Phát hiện tên lớp PlantDoc không khớp PlantVillage: {mismatched}"
    print(f"Đã xác minh tên lớp: {len(pd_classes)} lớp PlantDoc khớp 100% tập con của {len(pv_classes)} lớp PlantVillage.")

    # 2. Chia plantdoc_train (1.287 ảnh) -> 85% train / 15% val (stratified); giữ 2 ảnh Tomato_Spider_mites ở train
    pd_test_df = ext_df[ext_df["plantdoc_split"] == "test"].copy()
    pd_train_all = ext_df[ext_df["plantdoc_split"] == "train"].copy()

    rare_cls = "Tomato_Spider_mites_Two_spotted_spider_mite"
    pd_rare_df = pd_train_all[pd_train_all["label"] == rare_cls].copy()
    pd_strat_df = pd_train_all[pd_train_all["label"] != rare_cls].copy()

    pd_tr_strat, pd_va_df = train_test_split(
        pd_strat_df,
        test_size=0.15,
        stratify=pd_strat_df["label"],
        random_state=seed,
    )
    pd_tr_df = pd.concat([pd_tr_strat, pd_rare_df], ignore_index=True)

    # 3. Kiểm tra chống trùng lặp MD5 gốc giữa TẤT CẢ 4 tập (train / val / test_plantvillage / test_plantdoc)
    raw_hashes: dict[str, set[str]] = {
        "train": set(),
        "val": set(),
        "test_plantvillage": set(),
        "test_plantdoc": set(),
    }
    split_map_pv = {"train": "train", "val": "val", "test": "test_plantvillage"}
    for pv_sp, dst_sp in split_map_pv.items():
        sp_dir = pv_splits_dir / pv_sp
        for cls_dir in sorted(p for p in sp_dir.iterdir() if p.is_dir()):
            for f in sorted(cls_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTS:
                    raw_hashes[dst_sp].add(_md5_file(f))

    for df_sub, dst_sp in ((pd_tr_df, "train"), (pd_va_df, "val"), (pd_test_df, "test_plantdoc")):
        for rel_p, md5_val in zip(df_sub["path"], df_sub["md5"]):
            raw_hashes[dst_sp].add(str(md5_val))

    keys = list(raw_hashes.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            overlap = raw_hashes[a] & raw_hashes[b]
            assert len(overlap) == 0, f"Phát hiện rò rỉ dữ liệu MD5 giữa {a} và {b}: {len(overlap)} ảnh!"
    print("Kiểm tra Anti-Leakage MD5 giữa cả 4 tập: 0 ảnh trùng lặp (PASSED).")

    # 4. Chuẩn bị danh sách PlantDoc items
    pd_items: list[tuple[str, str, Path, tuple[int, int], int]] = []
    for df_sub, dst_sp in ((pd_tr_df, "train"), (pd_va_df, "val"), (pd_test_df, "test_plantdoc")):
        for _, row in df_sub.iterrows():
            src_p = root / str(row["path"])
            pd_items.append((dst_sp, str(row["label"]), src_p, target_size, jpeg_quality))

    # 5. Ghi zip data_splits_mixed_v2.zip (tái dùng trực tiếp byte từ data_splits_processed_v2.zip nếu có)
    seen_arcs: set[str] = set()
    counts: dict[str, int] = {"train": 0, "val": 0, "test_plantvillage": 0, "test_plantdoc": 0}
    sum_c = np.zeros(3, dtype=np.float64)
    sum_sq_c = np.zeros(3, dtype=np.float64)
    train_pixels = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_STORED) as z_out:
        if v2_zip_path.is_file():
            print(f"Tái sử dụng trực tiếp ảnh PlantVillage processed_v2 từ: {v2_zip_path}")
            with zipfile.ZipFile(v2_zip_path, "r") as z_pv:
                for info in z_pv.infolist():
                    if info.is_dir() or not info.filename.lower().endswith(".jpg"):
                        continue
                    src_split, rest = info.filename.split("/", 1)
                    if src_split not in split_map_pv:
                        continue
                    dst_split = split_map_pv[src_split]
                    arc_name = f"{dst_split}/{rest}"
                    assert arc_name not in seen_arcs, f"Trùng đường dẫn trong zip: {arc_name}"
                    seen_arcs.add(arc_name)
                    raw_bytes = z_pv.read(info.filename)
                    z_out.writestr(arc_name, raw_bytes)
                    counts[dst_split] += 1
                    if dst_split == "train":
                        sc, ssq, npx = _stats_from_jpeg_bytes(raw_bytes)
                        sum_c += sc
                        sum_sq_c += ssq
                        train_pixels += npx
        else:
            print("Không thấy data_splits_processed_v2.zip -> xử lý trực tiếp từ data/splits/")
            pv_items: list[tuple[str, str, Path, tuple[int, int], int]] = []
            for pv_sp, dst_sp in split_map_pv.items():
                sp_dir = pv_splits_dir / pv_sp
                for cls_dir in sorted(p for p in sp_dir.iterdir() if p.is_dir()):
                    for f in sorted(cls_dir.iterdir()):
                        if f.is_file() and f.suffix.lower() in ALLOWED_EXTS:
                            pv_items.append((dst_sp, cls_dir.name, f, target_size, jpeg_quality))
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                for dst_split, arc_name, jpeg_bytes, stats in ex.map(_process_pv_fallback, pv_items, chunksize=32):
                    assert arc_name not in seen_arcs, f"Trùng đường dẫn trong zip: {arc_name}"
                    seen_arcs.add(arc_name)
                    z_out.writestr(arc_name, jpeg_bytes)
                    counts[dst_split] += 1
                    if dst_split == "train" and stats is not None:
                        sum_c += stats[0]
                        sum_sq_c += stats[1]
                        train_pixels += stats[2]

        print(f"Đang xử lý {len(pd_items)} ảnh PlantDoc theo chuẩn preprocess_image_v2...")
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for dst_split, arc_name, jpeg_bytes, stats in ex.map(_process_plantdoc_row, pd_items, chunksize=16):
                assert arc_name not in seen_arcs, f"Trùng đường dẫn trong zip: {arc_name}"
                seen_arcs.add(arc_name)
                z_out.writestr(arc_name, jpeg_bytes)
                counts[dst_split] += 1
                if dst_split == "train" and stats is not None:
                    sum_c += stats[0]
                    sum_sq_c += stats[1]
                    train_pixels += stats[2]

    total = sum(counts.values())
    assert total == 22029, f"Kỳ vọng 22.029 ảnh tổng, nhận được {total}"

    mean = sum_c / train_pixels
    var = np.maximum(sum_sq_c / train_pixels - mean**2, 0.0)
    std = np.sqrt(var)
    mean_r = [round(float(x), 4) for x in mean]
    std_r = [round(float(x), 4) for x in std]
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)

    print(f"DONE -> {out_path} ({size_mb} MB, {time.perf_counter() - t0:.1f}s)")
    print(f"Counts: {counts} | Total: {total}")
    print(f"PlantDoc split: train={len(pd_tr_df)}, val={len(pd_va_df)}, test_plantdoc={len(pd_test_df)}")
    print(f"MIXED_V2_MEAN = {tuple(mean_r)}")
    print(f"MIXED_V2_STD  = {tuple(std_r)}")

    return {
        "output_zip": str(out_path),
        "size_mb": size_mb,
        "total_images": total,
        "counts": counts,
        "plantdoc_counts": {"train": len(pd_tr_df), "val": len(pd_va_df), "test_plantdoc": len(pd_test_df)},
        "norm_mean": tuple(mean_r),
        "norm_std": tuple(std_r),
    }


if __name__ == "__main__":
    build_mixed_v2_zip()
