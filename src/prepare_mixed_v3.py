"""Xuất bộ dữ liệu trộn đa miền data_splits_mixed_v3.zip (PlantVillage + PlantDoc + PlantWild, chuẩn processed_v2).

Quy trình 3 lớp làm sạch & chống Data Leakage (ưu tiên giữ nguyên 100% tập Val/Test cũ):
- Bước 0: Lọc chất lượng ảnh PlantWild trước khi đối chiếu:
          * Loại ảnh thumbnail nhỏ vỡ nét / PlantVillage cào lại: min(width, height) < 140.
          * Loại ảnh stock nền trắng (cải cầu vồng, clipart, quả trên nền trắng): white_bg >= 35% (R,G,B >= 245).
- Bước 1: Đối chiếu PlantWild với (test_plantdoc 118, val_pd 193, val_pv 3.094, test_plantvillage 3.094).
          Dùng MD5 + pHash 64-bit (kèm lật ngang cho TẤT CẢ tập Eval: test_plantdoc, val_pd,
          val_pv, test_plantvillage; ngưỡng đồng nhất <= 8).
          Mọi ảnh trùng/gần trùng -> LUÔN XÓA bên PlantWild, giữ nguyên tập Val/Test cũ.
- Bước 2: Đối chiếu PlantWild với train cũ (PV + PlantDoc, MD5 + pHash <= 5, kèm flip cho train_pd),
          sau đó gom cụm trùng nội bộ PlantWild bằng Union-Find (MD5 trùng hoặc pHash <= 5):
          * Cụm có > 1 nhãn ánh xạ khác nhau (xung đột nhãn) -> XÓA TOÀN BỘ ảnh trong cụm.
          * Cụm cùng nhãn -> giữ 1 ảnh đại diện tất định theo đường dẫn.
- Bước 3: Chia Stratified PlantWild sạch 75% train / 10% val / 15% test_plantwild (seed=42, đủ 13 lớp).
- Bước 4: Xuất lưới ảnh mẫu trực quan plantwild_samples_grid.png (13 lớp x 3 ảnh).
- Bước 5: Sao chép nguyên byte ảnh từ data_splits_mixed_v2.zip (không nén lại), xử lý ảnh PlantWild
          theo preprocess_image_v2 (Bilateral -> UnsharpMask -> Resize 224x224 INTER_AREA -> JPEG q=98,
          subsampling=0), gắn tiền tố 'plantwild__', tính lại MIXED_V3_MEAN / MIXED_V3_STD và kiểm tra
          0 trùng MD5 chéo giữa cả 5 tập.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import random
import re
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from src.preprocessing import preprocess_image_v2

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_TARGET_SIZE = (224, 224)
DEFAULT_MIN_SIDE = 140
DEFAULT_MAX_WHITE_BG_FRAC = 0.35
PLANTDOC_PREFIX = "plantdoc__"
PLANTWILD_PREFIX = "plantwild__"
SEED = 42

# Whitelist ánh xạ 1-1 bệnh học từ PlantWild (13 lớp họ Cà) -> chuẩn PlantVillage (15 lớp)
# Ghi chú (*): 'bell pepper leaf spot' -> 'Pepper__bell___Bacterial_spot' theo đúng quy ước PlantDoc.
PLANTWILD_TO_PLANTVILLAGE: dict[str, str] = {
    "bell pepper leaf spot": "Pepper__bell___Bacterial_spot",
    "bell pepper leaf": "Pepper__bell___healthy",
    "potato early blight": "Potato___Early_blight",
    "potato late blight": "Potato___Late_blight",
    "potato leaf": "Potato___healthy",
    "tomato bacterial leaf spot": "Tomato_Bacterial_spot",
    "tomato early blight": "Tomato_Early_blight",
    "tomato late blight": "Tomato_Late_blight",
    "tomato leaf mold": "Tomato_Leaf_Mold",
    "tomato septoria leaf spot": "Tomato_Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "tomato mosaic virus": "Tomato__Tomato_mosaic_virus",
    "tomato leaf": "Tomato_healthy",
}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned[:60] or "img"


def phash64(pil_img: Image.Image) -> np.uint64:
    """Tính 64-bit DCT perceptual hash thuần cv2 + numpy + PIL (không phụ thuộc imagehash)."""
    gray = pil_img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct = cv2.dct(arr)
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:]))
    bits = low > med
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return np.uint64(val)


def _phash_from_bytes(raw_bytes: bytes, with_flip: bool = False) -> tuple[np.uint64, ...]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        h1 = phash64(rgb)
        if not with_flip:
            return (h1,)
        h2 = phash64(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        return (h1, h2)


def hamming_vec(h: np.uint64, arr: np.ndarray) -> np.ndarray:
    """Khoảng cách Hamming giữa 1 hash uint64 và mảng uint64."""
    xor = np.bitwise_xor(arr, h)
    u8 = xor.view(np.uint8).reshape(-1, 8)
    return np.unpackbits(u8, axis=1).sum(axis=1)


def _encode_jpeg_bytes(rgb_u8: np.ndarray, quality: int = 98) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _stats_from_jpeg_bytes(jpeg_bytes: bytes) -> tuple[np.ndarray, np.ndarray, int]:
    with Image.open(io.BytesIO(jpeg_bytes)) as dec:
        arr = np.asarray(dec, dtype=np.float64) / 255.0
    flat = arr.reshape(-1, 3)
    return flat.sum(axis=0), (flat**2).sum(axis=0), int(flat.shape[0])


def _process_plantwild_item(
    item: tuple[int, str, str, str, bytes, tuple[int, int], int],
) -> tuple[str, str, bytes, str, tuple[np.ndarray, np.ndarray, int] | None]:
    idx, dst_split, dst_cls, archive_path, raw_bytes, target_size, jpeg_quality = item
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    processed = preprocess_image_v2(rgb, size=target_size, remove_bg=False)
    jpeg_bytes = _encode_jpeg_bytes(processed, quality=jpeg_quality)
    stem = _safe_stem(Path(archive_path).stem)
    arc_name = f"{dst_split}/{dst_cls}/{PLANTWILD_PREFIX}{idx:05d}_{stem}.jpg"
    out_md5 = _md5_bytes(jpeg_bytes)
    stats = _stats_from_jpeg_bytes(jpeg_bytes) if dst_split == "train" else None
    return dst_split, arc_name, jpeg_bytes, out_md5, stats


def _save_samples_grid(
    records: list[dict[str, object]],
    pw_zip_path: Path,
    grid_path: Path,
    samples_per_class: int = 3,
    seed: int = SEED,
) -> None:
    """Xuất lưới ảnh mẫu trực quan (13 lớp x samples_per_class ảnh) để kiểm tra mắt chất lượng ảnh PlantWild."""
    rng = random.Random(seed)
    by_cls: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in records:
        by_cls[str(r["dst_cls"])].append(r)

    ordered_classes = sorted(by_cls.keys())
    n_rows = len(ordered_classes)
    n_cols = samples_per_class

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * 3.6 + 3.2, n_rows * 2.55),
        squeeze=False,
    )
    fig.subplots_adjust(left=0.28, right=0.985, top=0.955, bottom=0.015, wspace=0.08, hspace=0.24)
    fig.suptitle(
        "PlantWild Clean Samples Grid (13 classes x 3, min_side>=140, white_bg<35%, pHash<=8 eval dedup)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    with zipfile.ZipFile(pw_zip_path, "r") as zf:
        for row_i, dst_cls in enumerate(ordered_classes):
            pool = sorted(by_cls[dst_cls], key=lambda x: str(x["archive_path"]))
            chosen = rng.sample(pool, min(n_cols, len(pool)))
            src_cls = str(pool[0]["src_cls"])
            for col_j in range(n_cols):
                ax = axes[row_i, col_j]
                ax.axis("off")
                if col_j >= len(chosen):
                    continue
                rec = chosen[col_j]
                raw = zf.read(str(rec["archive_path"]))
                with Image.open(io.BytesIO(raw)) as im:
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    ax.imshow(rgb)
                short_name = Path(str(rec["archive_path"])).name
                if len(short_name) > 28:
                    short_name = short_name[:25] + "..."
                ax.set_title(f"{short_name} ({w}x{h})", fontsize=7.5, pad=3)

            # Nhãn hàng nằm gọn ở cột trái
            axes[row_i, 0].text(
                -0.06,
                0.5,
                f"{dst_cls}\n(<- {src_cls} | kept={len(pool)})",
                transform=axes[row_i, 0].transAxes,
                ha="right",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )

    grid_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(grid_path, dpi=140)
    plt.close(fig)
    print(f"Đã xuất lưới ảnh mẫu: {grid_path} ({n_rows}x{n_cols})")


def build_mixed_v3_zip(
    repo_root: Path | None = None,
    plantwild_zip: Path | str | None = None,
    mixed_v2_zip: Path | str | None = None,
    output_zip: Path | str | None = None,
    grid_path: Path | str | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    jpeg_quality: int = 98,
    min_side: int = DEFAULT_MIN_SIDE,
    max_white_bg_frac: float = DEFAULT_MAX_WHITE_BG_FRAC,
    max_workers: int = 8,
    seed: int = SEED,
) -> dict[str, object]:
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    pw_zip_path = (
        Path(plantwild_zip)
        if plantwild_zip is not None
        else Path(r"C:\Users\Admin\Downloads\archive (3).zip")
    )
    v2_zip_path = (
        Path(mixed_v2_zip) if mixed_v2_zip is not None else root.parent / "data_splits_mixed_v2.zip"
    )
    out_path = Path(output_zip) if output_zip is not None else root.parent / "data_splits_mixed_v3.zip"
    grid_out = (
        Path(grid_path)
        if grid_path is not None
        else root / "results" / "figures" / "preprocessing" / "plantwild_samples_grid.png"
    )

    if not pw_zip_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy PlantWild zip: {pw_zip_path}")
    if not v2_zip_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy data_splits_mixed_v2.zip: {v2_zip_path}")

    # 1. Xác minh toàn bộ 13 lớp ánh xạ là tập con chính xác của 15 lớp chuẩn trong mixed_v2
    split_phash: dict[str, list[np.uint64]] = defaultdict(list)
    split_md5: dict[str, set[str]] = defaultdict(set)
    v2_classes: set[str] = set()
    v2_counts: Counter[str] = Counter()

    print(f"Đang lập chỉ mục MD5 + pHash từ {v2_zip_path} ...")
    with zipfile.ZipFile(v2_zip_path, "r") as z_v2:
        for info in z_v2.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".jpg"):
                continue
            parts = info.filename.split("/")
            sp, cls = parts[0], parts[1]
            v2_counts[sp] += 1
            if sp == "train":
                v2_classes.add(cls)
            raw = z_v2.read(info.filename)
            split_md5[sp].add(_md5_bytes(raw))
            fname = Path(info.filename).name
            is_pd = fname.startswith(PLANTDOC_PREFIX)
            if sp == "test_plantdoc":
                split_phash["test_plantdoc"].extend(_phash_from_bytes(raw, with_flip=True))
            elif sp == "val" and is_pd:
                split_phash["val_pd"].extend(_phash_from_bytes(raw, with_flip=True))
            elif sp == "val":
                split_phash["val_pv"].extend(_phash_from_bytes(raw, with_flip=True))
            elif sp == "test_plantvillage":
                split_phash["test_pv"].extend(_phash_from_bytes(raw, with_flip=True))
            elif sp == "train" and is_pd:
                split_phash["train_pd"].extend(_phash_from_bytes(raw, with_flip=True))
            elif sp == "train":
                split_phash["train_pv"].extend(_phash_from_bytes(raw, with_flip=False))

    assert len(v2_classes) == 15, f"Kỳ vọng 15 lớp trong mixed_v2 train, nhận được {len(v2_classes)}"
    mismatched = set(PLANTWILD_TO_PLANTVILLAGE.values()) - v2_classes
    assert not mismatched, f"Phát hiện tên lớp PlantWild ánh xạ không khớp 15 lớp chuẩn: {mismatched}"
    assert v2_counts["test_plantvillage"] == 3094, f"Sai số lượng test_plantvillage: {v2_counts['test_plantvillage']}"
    assert v2_counts["test_plantdoc"] == 118, f"Sai số lượng test_plantdoc: {v2_counts['test_plantdoc']}"

    # Bổ sung MD5 ảnh gốc (trước khi resize/encode v2) nếu thư mục nguồn còn trên máy
    for sub, key in (("external", "raw_ext"), ("splits", "raw_pv")):
        d = root / "data" / sub
        if d.is_dir():
            for f in d.rglob("*"):
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTS:
                    split_md5[key].add(_md5_file(f))

    phash_arrs = {k: np.array(v, dtype=np.uint64) for k, v in split_phash.items()}
    print(f"Đã lập chỉ mục mixed_v2 xong sau {time.perf_counter() - t0:.1f}s: {dict(v2_counts)}")

    # 2. Quét toàn bộ 13 lớp ánh xạ trong PlantWild zip + Bước 0: Lọc chất lượng (min_side, white_bg)
    drop_counts: Counter[str] = Counter()
    raw_per_cls: Counter[str] = Counter()
    pw_records: list[dict[str, object]] = []
    corrupted = 0
    with zipfile.ZipFile(pw_zip_path, "r") as z_pw:
        for info in z_pw.infolist():
            if info.is_dir():
                continue
            ext = Path(info.filename).suffix.lower()
            if ext not in ALLOWED_EXTS:
                continue
            parts = [p for p in info.filename.split("/") if p]
            sp_idx = next((i for i, p in enumerate(parts) if p.lower() in ("train", "val", "test")), None)
            if sp_idx is None or sp_idx + 2 >= len(parts):
                continue
            src_cls = parts[sp_idx + 1]
            if src_cls not in PLANTWILD_TO_PLANTVILLAGE:
                continue
            dst_cls = PLANTWILD_TO_PLANTVILLAGE[src_cls]
            raw = z_pw.read(info.filename)
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    rgb = im.convert("RGB")
                    w, h_img = rgb.size
                    arr_u8 = np.asarray(rgb, dtype=np.uint8)
            except Exception:
                corrupted += 1
                continue

            raw_per_cls[dst_cls] += 1
            if min(w, h_img) < min_side:
                drop_counts[f"step0_quality_min_side<{min_side}"] += 1
                continue
            white_frac = float(
                ((arr_u8[:, :, 0] >= 245) & (arr_u8[:, :, 1] >= 245) & (arr_u8[:, :, 2] >= 245)).mean()
            )
            if white_frac >= max_white_bg_frac:
                drop_counts[f"step0_quality_white_bg>={int(round(max_white_bg_frac * 100))}%"] += 1
                continue

            h = phash64(rgb)
            pw_records.append(
                {
                    "src_cls": src_cls,
                    "dst_cls": dst_cls,
                    "archive_path": info.filename,
                    "md5": _md5_bytes(raw),
                    "phash": h,
                }
            )

    pw_records.sort(key=lambda r: (str(r["src_cls"]), str(r["archive_path"])))
    total_raw_valid = sum(raw_per_cls.values())
    print(
        f"Đã quét PlantWild (13 lớp whitelist): {total_raw_valid} ảnh hợp lệ, {corrupted} ảnh hỏng; "
        f"qua lọc chất lượng (min_side>={min_side}, white_bg<{int(round(max_white_bg_frac * 100))}%): "
        f"{len(pw_records)} ảnh ({time.perf_counter() - t0:.1f}s)"
    )

    # 3. Bước 1: Lọc chống Data Leakage vs Eval cũ (Val + Test, kèm flip & <= 8) -> LUÔN XÓA bên PlantWild
    kept_step1: list[dict[str, object]] = []

    eval_md5 = split_md5["test_plantdoc"] | split_md5["test_plantvillage"] | split_md5["val"]
    for rec in pw_records:
        md5 = str(rec["md5"])
        h = np.uint64(rec["phash"])
        if md5 in eval_md5:
            drop_counts["step1_md5_eval"] += 1
            continue
        d_pd_te = int(hamming_vec(h, phash_arrs["test_plantdoc"]).min())
        if d_pd_te <= 8:
            drop_counts["step1_phash_test_pd<=5" if d_pd_te <= 5 else "step1_phash_test_pd_6..8"] += 1
            continue
        if int(hamming_vec(h, phash_arrs["val_pd"]).min()) <= 8:
            drop_counts["step1_phash_val_pd<=8"] += 1
            continue
        d_va_pv = int(hamming_vec(h, phash_arrs["val_pv"]).min())
        if d_va_pv <= 8:
            drop_counts["step1_phash_val_pv<=5" if d_va_pv <= 5 else "step1_phash_val_pv_6..8"] += 1
            continue
        d_te_pv = int(hamming_vec(h, phash_arrs["test_pv"]).min())
        if d_te_pv <= 8:
            drop_counts["step1_phash_test_pv<=5" if d_te_pv <= 5 else "step1_phash_test_pv_6..8"] += 1
            continue
        kept_step1.append(rec)

    # 4. Bước 2a: Lọc trùng với tập Train cũ (PV + PlantDoc)
    train_md5 = split_md5["train"] | split_md5["raw_ext"] | split_md5["raw_pv"]
    kept_step2a: list[dict[str, object]] = []
    for rec in kept_step1:
        md5 = str(rec["md5"])
        h = np.uint64(rec["phash"])
        if md5 in train_md5:
            drop_counts["step2_md5_existing_train"] += 1
            continue
        if int(hamming_vec(h, phash_arrs["train_pd"]).min()) <= 5:
            drop_counts["step2_phash_existing_train_pd<=5"] += 1
            continue
        if int(hamming_vec(h, phash_arrs["train_pv"]).min()) <= 5:
            drop_counts["step2_phash_existing_train_pv<=5"] += 1
            continue
        kept_step2a.append(rec)

    # 5. Bước 2b: Gom cụm trùng nội bộ PlantWild (MD5 hoặc pHash <= 5) bằng Union-Find
    #    - Cụm xung đột khác nhãn -> XÓA TOÀN BỘ ảnh trong cụm
    #    - Cụm cùng nhãn -> giữ 1 ảnh đại diện tất định (phần tử đầu tiên theo thứ tự đã sort)
    n_rem = len(kept_step2a)
    uf = _UnionFind(n_rem)
    md5_first: dict[str, int] = {}
    hashes_rem = np.array([r["phash"] for r in kept_step2a], dtype=np.uint64)

    for i in range(n_rem):
        m = str(kept_step2a[i]["md5"])
        if m in md5_first:
            uf.union(md5_first[m], i)
        else:
            md5_first[m] = i
        if i + 1 < n_rem:
            dists = hamming_vec(hashes_rem[i], hashes_rem[i + 1 :])
            hits = np.nonzero(dists <= 5)[0]
            for offset in hits:
                uf.union(i, i + 1 + int(offset))

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n_rem):
        clusters[uf.find(i)].append(i)

    kept_clean: list[dict[str, object]] = []
    for members in clusters.values():
        labels_in_cluster = {str(kept_step2a[i]["dst_cls"]) for i in members}
        if len(labels_in_cluster) > 1:
            drop_counts["step2_pw_cross_label_clusters"] += 1
            drop_counts["step2_pw_cross_label_images_dropped"] += len(members)
            continue
        kept_clean.append(kept_step2a[members[0]])
        if len(members) > 1:
            drop_counts["step2_pw_same_label_dropped"] += len(members) - 1

    kept_clean.sort(key=lambda r: (str(r["dst_cls"]), str(r["archive_path"])))
    print("\n=== TỔNG KẾT LỌC CHẤT LƯỢNG & CHỐNG LEAKAGE (MD5 + pHash) ===")
    for k, v in sorted(drop_counts.items()):
        print(f"  {k:40s}: {v}")
    print(f"  {'kept_clean_plantwild':40s}: {len(kept_clean)} / {total_raw_valid}")

    # 6. Bước 3: Chia Stratified PlantWild sạch 75% train / 10% val / 15% test_plantwild
    indices = np.arange(len(kept_clean))
    labels = [str(r["dst_cls"]) for r in kept_clean]

    rem_idx, test_idx = train_test_split(
        indices,
        test_size=0.15,
        stratify=labels,
        random_state=seed,
    )
    rem_labels = [labels[i] for i in rem_idx]
    tr_idx, va_idx = train_test_split(
        rem_idx,
        test_size=10.0 / 85.0,
        stratify=rem_labels,
        random_state=seed,
    )

    pw_split_map: dict[int, str] = {}
    for i in tr_idx:
        pw_split_map[int(i)] = "train"
    for i in va_idx:
        pw_split_map[int(i)] = "val"
    for i in test_idx:
        pw_split_map[int(i)] = "test_plantwild"

    pw_per_cls_split: dict[str, Counter[str]] = defaultdict(Counter)
    for i, rec in enumerate(kept_clean):
        sp = pw_split_map[i]
        pw_per_cls_split[str(rec["dst_cls"])][sp] += 1

    expected_13 = set(PLANTWILD_TO_PLANTVILLAGE.values())
    for sp in ("train", "val", "test_plantwild"):
        present = {c for c, cnt in pw_per_cls_split.items() if cnt[sp] > 0}
        assert present == expected_13, f"Split {sp} thiếu lớp PlantWild: {expected_13 - present}"

    print("\n=== PHÂN BỐ 13 LỚP PLANTWILD SẠCH (75% / 10% / 15%) ===")
    for dst_cls in sorted(expected_13):
        c = pw_per_cls_split[dst_cls]
        kept_tot = sum(c.values())
        print(
            f"  {dst_cls:44s} | raw={raw_per_cls[dst_cls]:3d} -> clean={kept_tot:3d} "
            f"(tr={c['train']:3d}, va={c['val']:2d}, te_pw={c['test_plantwild']:2d})"
        )

    # 7. Bước 4: Xuất lưới ảnh mẫu trực quan
    _save_samples_grid(kept_clean, pw_zip_path, grid_out, samples_per_class=3, seed=seed)

    # 8. Bước 5: Ghi data_splits_mixed_v3.zip (copy byte-for-byte từ mixed_v2 + xử lý v2 cho PlantWild)
    print(f"\nĐang đóng gói {out_path} ...")
    seen_arcs: set[str] = set()
    counts: Counter[str] = Counter()
    train_source_counts: Counter[str] = Counter()
    val_source_counts: Counter[str] = Counter()
    out_md5_by_split: dict[str, set[str]] = defaultdict(set)

    sum_c = np.zeros(3, dtype=np.float64)
    sum_sq_c = np.zeros(3, dtype=np.float64)
    train_pixels = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_STORED) as z_out:
        # Copy nguyên byte từ data_splits_mixed_v2.zip (giữ nguyên 100% ảnh PV + PlantDoc)
        with zipfile.ZipFile(v2_zip_path, "r") as z_v2:
            for info in z_v2.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".jpg"):
                    continue
                arc_name = info.filename
                assert arc_name not in seen_arcs, f"Trùng đường dẫn trong zip: {arc_name}"
                seen_arcs.add(arc_name)
                raw_bytes = z_v2.read(arc_name)
                z_out.writestr(arc_name, raw_bytes)

                sp = arc_name.split("/", 1)[0]
                counts[sp] += 1
                out_md5_by_split[sp].add(_md5_bytes(raw_bytes))
                is_pd = Path(arc_name).name.startswith(PLANTDOC_PREFIX)
                if sp == "train":
                    train_source_counts["plantdoc" if is_pd else "plantvillage"] += 1
                    sc, ssq, npx = _stats_from_jpeg_bytes(raw_bytes)
                    sum_c += sc
                    sum_sq_c += ssq
                    train_pixels += npx
                elif sp == "val":
                    val_source_counts["plantdoc" if is_pd else "plantvillage"] += 1

        # Đọc bytes PlantWild sạch rồi xử lý đa luồng theo chuẩn preprocess_image_v2
        pw_items: list[tuple[int, str, str, str, bytes, tuple[int, int], int]] = []
        with zipfile.ZipFile(pw_zip_path, "r") as z_pw:
            for idx, rec in enumerate(kept_clean):
                sp = pw_split_map[idx]
                arc_p = str(rec["archive_path"])
                pw_items.append(
                    (idx, sp, str(rec["dst_cls"]), arc_p, z_pw.read(arc_p), target_size, jpeg_quality)
                )

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for sp, arc_name, jpeg_bytes, out_md5, stats in ex.map(
                _process_plantwild_item, pw_items, chunksize=16
            ):
                assert arc_name not in seen_arcs, f"Trùng đường dẫn trong zip: {arc_name}"
                seen_arcs.add(arc_name)
                z_out.writestr(arc_name, jpeg_bytes)
                counts[sp] += 1
                out_md5_by_split[sp].add(out_md5)
                if sp == "train":
                    train_source_counts["plantwild"] += 1
                    if stats is not None:
                        sum_c += stats[0]
                        sum_sq_c += stats[1]
                        train_pixels += stats[2]
                elif sp == "val":
                    val_source_counts["plantwild"] += 1

    # Kiểm tra Anti-Leakage MD5 chéo trên cả 5 tập sau encode
    split_names = sorted(out_md5_by_split.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            ov = out_md5_by_split[a] & out_md5_by_split[b]
            assert len(ov) == 0, f"Phát hiện trùng MD5 sau encode giữa {a} và {b}: {len(ov)}"
    print("Kiểm tra Anti-Leakage MD5 chéo cả 5 tập sau đóng gói: 0 trùng lặp (PASSED).")

    # Tính MIXED_V3_MEAN / MIXED_V3_STD chính xác trên toàn tập train/
    mean = sum_c / train_pixels
    var = np.maximum(sum_sq_c / train_pixels - mean**2, 0.0)
    std = np.sqrt(var)
    mean_r = tuple(round(float(x), 4) for x in mean)
    std_r = tuple(round(float(x), 4) for x in std)

    pv_tr = train_source_counts["plantvillage"]
    outdoor_tr = train_source_counts["plantdoc"] + train_source_counts["plantwild"]
    total = sum(counts.values())
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)

    print(f"\nDONE -> {out_path} ({size_mb} MB, {time.perf_counter() - t0:.1f}s)")
    print(f"Split counts: {dict(sorted(counts.items()))} | Total: {total}")
    print(f"Train sources: {dict(train_source_counts)} (outdoor={outdoor_tr})")
    print(f"Val sources:   {dict(val_source_counts)} (outdoor={val_source_counts['plantdoc'] + val_source_counts['plantwild']})")
    print(f"MIXED_V3_MEAN = {mean_r}")
    print(f"MIXED_V3_STD  = {std_r}")
    print("\nTỷ lệ ảnh đồng ruộng (PlantDoc + PlantWild) kỳ vọng mỗi batch:")
    for w in (1.0, 2.0, 2.5, 3.0):
        ratio = (w * outdoor_tr) / (pv_tr + w * outdoor_tr) * 100.0
        print(f"  outdoor_weight={w:.1f} -> Outdoor {ratio:5.2f}% | PlantVillage {100.0 - ratio:5.2f}%")

    return {
        "output_zip": str(out_path),
        "grid_path": str(grid_out),
        "size_mb": size_mb,
        "total_images": total,
        "counts": dict(counts),
        "train_sources": dict(train_source_counts),
        "val_sources": dict(val_source_counts),
        "drop_counts": dict(drop_counts),
        "plantwild_clean_total": len(kept_clean),
        "norm_mean": mean_r,
        "norm_std": std_r,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data_splits_mixed_v3.zip (PV + PlantDoc + PlantWild)")
    parser.add_argument("--plantwild-zip", type=str, default=r"C:\Users\Admin\Downloads\archive (3).zip")
    parser.add_argument("--mixed-v2-zip", type=str, default=None)
    parser.add_argument("--output-zip", type=str, default=None)
    parser.add_argument("--grid-path", type=str, default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    build_mixed_v3_zip(
        plantwild_zip=args.plantwild_zip,
        mixed_v2_zip=args.mixed_v2_zip,
        output_zip=args.output_zip,
        grid_path=args.grid_path,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
