"""Xuất bộ dữ liệu trộn đa miền data_splits_mixed_v3.zip (PV + PlantDoc + PlantWild, chuẩn processed_v2).

Quy trình chính:
0. Lọc chất lượng PlantWild: min_side >= 140, tỷ lệ nền trắng (RGB>=245) < 35%.
1. Anti-leakage vs Val/Test cũ (MD5 + pHash 64-bit kèm lật ngang, <= 8) -> luôn xóa bên PlantWild.
2. Lọc trùng Train cũ (MD5 + pHash <= 5) + Union-Find nội bộ PlantWild (xóa cả 2 phía nếu khác nhãn).
3. Chia Stratified PlantWild sạch 75% train / 10% val / 15% test_outdoor (đủ 13 lớp, seed=42).
4. Tùy chọn xuất lưới ảnh mẫu plantwild_samples_grid.png (13 lớp x 3 ảnh).
5. Copy nguyên byte từ data_splits_mixed_v2.zip (đổi test_plantdoc -> test_outdoor) + xử lý preprocess_image_v2 cho PlantWild (JPEG q=98).
"""

from __future__ import annotations

import hashlib, io, random, re, time, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, matplotlib, numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from src.preprocessing import preprocess_image_v2

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_TARGET_SIZE, DEFAULT_MIN_SIDE, DEFAULT_MAX_WHITE_BG_FRAC = (224, 224), 140, 0.35
PLANTDOC_PREFIX, PLANTWILD_PREFIX, SEED = "plantdoc__", "plantwild__", 42

# Whitelist 13 lớp họ Cà từ PlantWild -> chuẩn 15 lớp PlantVillage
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
    def __init__(self, n: int) -> None: self.parent = list(range(n))
    def find(self, x: int) -> int:
        while self.parent[x] != x: self.parent[x] = self.parent[self.parent[x]]; x = self.parent[x]
        return x
    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.parent[max(ra, rb)] = min(ra, rb)

def _md5_bytes(data: bytes) -> str: return hashlib.md5(data).hexdigest()

def phash64(pil_img: Image.Image) -> np.uint64:
    """Tính 64-bit DCT perceptual hash thuần cv2 + numpy + PIL."""
    arr = np.asarray(pil_img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    low = cv2.dct(arr)[:8, :8].flatten()
    val = 0
    for b in low > float(np.median(low[1:])): val = (val << 1) | int(b)
    return np.uint64(val)

def _phash_pair(raw: bytes, with_flip: bool = False) -> tuple[np.uint64, ...]:
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        return (phash64(rgb), phash64(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))) if with_flip else (phash64(rgb),)

def hamming_vec(h: np.uint64, arr: np.ndarray) -> np.ndarray:
    """Khoảng cách Hamming giữa 1 hash uint64 và mảng uint64."""
    return np.unpackbits(np.bitwise_xor(arr, h).view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def _process_pw_item(item: tuple[int, str, str, str, bytes, tuple[int, int], int]):
    idx, sp, dst_cls, arc_p, raw, target_size, jpeg_q = item
    with Image.open(io.BytesIO(raw)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    proc = preprocess_image_v2(rgb, size=target_size, remove_bg=False)
    buf = io.BytesIO()
    Image.fromarray(proc).save(buf, format="JPEG", quality=jpeg_q, subsampling=0)
    jpeg = buf.getvalue()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(arc_p).stem).strip("_")[:60] or "img"
    arc_name = f"{sp}/{dst_cls}/{PLANTWILD_PREFIX}{idx:05d}_{stem}.jpg"
    stats = None
    if sp == "train":
        with Image.open(io.BytesIO(jpeg)) as dec:
            flat = (np.asarray(dec, dtype=np.float64) / 255.0).reshape(-1, 3)
        stats = (flat.sum(axis=0), (flat**2).sum(axis=0), int(flat.shape[0]))
    return sp, arc_name, jpeg, _md5_bytes(jpeg), stats


def _save_samples_grid(records: list[dict], pw_zip: Path, grid_path: Path, per_cls: int = 3, seed: int = SEED) -> None:
    rng = random.Random(seed)
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_cls[r["dst_cls"]].append(r)
    classes = sorted(by_cls)
    fig, axes = plt.subplots(len(classes), per_cls, figsize=(per_cls * 3.6 + 3.0, len(classes) * 2.5), squeeze=False)
    fig.subplots_adjust(left=0.28, right=0.985, top=0.955, bottom=0.015, wspace=0.08, hspace=0.24)
    fig.suptitle("PlantWild Clean Samples (13 classes x 3)", fontsize=13, fontweight="bold", y=0.98)
    with zipfile.ZipFile(pw_zip, "r") as zf:
        for i, cls in enumerate(classes):
            chosen = rng.sample(sorted(by_cls[cls], key=lambda x: x["path"]), min(per_cls, len(by_cls[cls])))
            for j, rec in enumerate(chosen):
                ax = axes[i, j]
                ax.axis("off")
                with Image.open(io.BytesIO(zf.read(rec["path"]))) as im:
                    rgb = im.convert("RGB")
                    ax.imshow(rgb)
                    ax.set_title(f"{Path(rec['path']).name[:25]} ({rgb.size[0]}x{rgb.size[1]})", fontsize=7.5, pad=3)
            axes[i, 0].text(-0.06, 0.5, f"{cls}\n(n={len(by_cls[cls])})", transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8.5, fontweight="bold")
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(grid_path, dpi=140)
    plt.close(fig)


def build_mixed_v3_zip(
    repo_root: Path | None = None, plantwild_zip: Path | str = r"C:\Users\Admin\Downloads\archive (3).zip",
    mixed_v2_zip: Path | str | None = None, output_zip: Path | str | None = None, grid_path: Path | str | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE, jpeg_quality: int = 98, min_side: int = DEFAULT_MIN_SIDE,
    max_white_bg_frac: float = DEFAULT_MAX_WHITE_BG_FRAC, max_workers: int = 8, seed: int = SEED,
) -> dict[str, object]:
    t0 = time.perf_counter()
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parent.parent
    pw_zip, v2_zip = Path(plantwild_zip), Path(mixed_v2_zip) if mixed_v2_zip else root.parent / "data_splits_mixed_v2.zip"
    out_zip = Path(output_zip) if output_zip else root.parent / "data_splits_mixed_v3.zip"

    # 1. Lập chỉ mục MD5 + pHash từ data_splits_mixed_v2.zip
    split_phash: dict[str, list[np.uint64]] = defaultdict(list)
    split_md5: dict[str, set[str]] = defaultdict(set)
    with zipfile.ZipFile(v2_zip, "r") as z_v2:
        for info in z_v2.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".jpg"):
                continue
            sp = info.filename.split("/", 1)[0]
            raw = z_v2.read(info.filename)
            split_md5[sp].add(_md5_bytes(raw))
            is_pd = Path(info.filename).name.startswith(PLANTDOC_PREFIX)
            key = f"{sp}_pd" if (sp in ("val", "train") and is_pd) else sp
            split_phash[key].extend(_phash_pair(raw, with_flip=(key != "train")))
    for sub in ("external", "splits"):
        d = root / "data" / sub
        if d.is_dir():
            for f in d.rglob("*"):
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTS:
                    split_md5["raw_train"].add(_md5_bytes(f.read_bytes()))
    arrs = {k: np.array(v, dtype=np.uint64) for k, v in split_phash.items()}

    # 2. Quét PlantWild (13 lớp whitelist) + Bước 0 lọc chất lượng
    drops: Counter[str] = Counter()
    pw_recs: list[dict] = []
    with zipfile.ZipFile(pw_zip, "r") as z_pw:
        for info in z_pw.infolist():
            if info.is_dir() or Path(info.filename).suffix.lower() not in ALLOWED_EXTS:
                continue
            parts = [p for p in info.filename.split("/") if p]
            sp_i = next((i for i, p in enumerate(parts) if p.lower() in ("train", "val", "test")), None)
            if sp_i is None or sp_i + 2 >= len(parts) or parts[sp_i + 1] not in PLANTWILD_TO_PLANTVILLAGE:
                continue
            raw = z_pw.read(info.filename)
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    rgb = im.convert("RGB")
                    arr = np.asarray(rgb, dtype=np.uint8)
            except Exception:
                drops["corrupted"] += 1
                continue
            if min(rgb.size) < min_side:
                drops["min_side"] += 1
                continue
            if float(((arr[:, :, 0] >= 245) & (arr[:, :, 1] >= 245) & (arr[:, :, 2] >= 245)).mean()) >= max_white_bg_frac:
                drops["white_bg"] += 1
                continue
            pw_recs.append({"dst_cls": PLANTWILD_TO_PLANTVILLAGE[parts[sp_i + 1]], "path": info.filename, "md5": _md5_bytes(raw), "phash": phash64(rgb)})
    pw_recs.sort(key=lambda r: (r["dst_cls"], r["path"]))

    # 3. Bước 1 (Anti-leakage vs Val/Test cũ, <=8 kèm flip) + Bước 2a (trùng Train cũ, <=5)
    eval_md5 = split_md5["test_plantdoc"] | split_md5["test_plantvillage"] | split_md5["val"]
    train_md5 = split_md5["train"] | split_md5["raw_train"]
    kept_pre: list[dict] = []
    for r in pw_recs:
        h = r["phash"]
        if r["md5"] in eval_md5 or any(int(hamming_vec(h, arrs[k]).min()) <= 8 for k in ("test_plantdoc", "val_pd", "val", "test_plantvillage")):
            drops["step1_eval_leak"] += 1
        elif r["md5"] in train_md5 or any(int(hamming_vec(h, arrs[k]).min()) <= 5 for k in ("train_pd", "train")):
            drops["step2_train_dup"] += 1
        else:
            kept_pre.append(r)

    # 4. Bước 2b: Union-Find nội bộ PlantWild (cụm xung đột khác nhãn -> xóa cả cụm)
    n, uf, seen_md5 = len(kept_pre), _UnionFind(len(kept_pre)), {}
    h_arr = np.array([r["phash"] for r in kept_pre], dtype=np.uint64)
    for i, r in enumerate(kept_pre):
        if r["md5"] in seen_md5:
            uf.union(seen_md5[r["md5"]], i)
        else:
            seen_md5[r["md5"]] = i
        if i + 1 < n:
            for off in np.nonzero(hamming_vec(h_arr[i], h_arr[i + 1 :]) <= 5)[0]:
                uf.union(i, i + 1 + int(off))
    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)
    clean: list[dict] = []
    for mem in clusters.values():
        if len({kept_pre[i]["dst_cls"] for i in mem}) > 1:
            drops["cross_label_conflict"] += len(mem)
        else:
            clean.append(kept_pre[mem[0]])
            drops["same_label_dup"] += len(mem) - 1
    clean.sort(key=lambda r: (r["dst_cls"], r["path"]))

    # 5. Chia Stratified 75% train / 10% val / 15% test_outdoor (gộp chung với test_plantdoc)
    idx, labels = np.arange(len(clean)), [r["dst_cls"] for r in clean]
    rem_i, te_i = train_test_split(idx, test_size=0.15, stratify=labels, random_state=seed)
    tr_i, va_i = train_test_split(rem_i, test_size=10.0 / 85.0, stratify=[labels[i] for i in rem_i], random_state=seed)
    sp_map = {int(i): "train" for i in tr_i} | {int(i): "val" for i in va_i} | {int(i): "test_outdoor" for i in te_i}
    if grid_path: _save_samples_grid(clean, pw_zip, Path(grid_path), seed=seed)

    # 6. Ghi data_splits_mixed_v3.zip (4 thư mục: train / val / test_plantvillage / test_outdoor) + check 0 MD5 chéo
    counts, md5_by_sp, seen_arcs = Counter(), defaultdict(set), set()
    sum_c, sum_sq, n_px = np.zeros(3), np.zeros(3), 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as z_out:
        with zipfile.ZipFile(v2_zip, "r") as z_v2:
            for info in z_v2.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".jpg"):
                    continue
                src_sp, rest = info.filename.split("/", 1)
                sp = "test_outdoor" if src_sp == "test_plantdoc" else src_sp
                arc = f"{sp}/{rest}"
                raw = z_v2.read(info.filename)
                assert arc not in seen_arcs
                z_out.writestr(arc, raw)
                seen_arcs.add(arc)
                counts[sp] += 1
                md5_by_sp[sp].add(_md5_bytes(raw))
                if sp == "train":
                    with Image.open(io.BytesIO(raw)) as dec:
                        flat = (np.asarray(dec, dtype=np.float64) / 255.0).reshape(-1, 3)
                    sum_c += flat.sum(axis=0); sum_sq += (flat**2).sum(axis=0); n_px += int(flat.shape[0])
        with zipfile.ZipFile(pw_zip, "r") as z_pw:
            items = [(i, sp_map[i], r["dst_cls"], r["path"], z_pw.read(r["path"]), target_size, jpeg_quality) for i, r in enumerate(clean)]
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for sp, arc, jpeg, m, st in ex.map(_process_pw_item, items, chunksize=16):
                assert arc not in seen_arcs
                seen_arcs.add(arc); z_out.writestr(arc, jpeg); counts[sp] += 1; md5_by_sp[sp].add(m)
                if st:
                    sum_c += st[0]; sum_sq += st[1]; n_px += st[2]

    sps = sorted(md5_by_sp)
    for i in range(len(sps)):
        for j in range(i + 1, len(sps)):
            assert not (md5_by_sp[sps[i]] & md5_by_sp[sps[j]]), f"MD5 overlap: {sps[i]} vs {sps[j]}"
    mean = sum_c / n_px
    std = np.sqrt(np.maximum(sum_sq / n_px - mean**2, 0.0))
    res = {"output_zip": str(out_zip), "counts": dict(counts), "drops": dict(drops), "mean": tuple(round(float(x), 4) for x in mean), "std": tuple(round(float(x), 4) for x in std), "sec": round(time.perf_counter() - t0, 1)}
    print(res)
    return res


if __name__ == "__main__":
    build_mixed_v3_zip(grid_path=Path(__file__).resolve().parent.parent / "results/figures/preprocessing/plantwild_samples_grid.png")
