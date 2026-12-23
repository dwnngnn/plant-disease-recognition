"""Xuất bộ ảnh đã xử lý processed_v2 từ data/splits/ ra file zip (không kèm CSV).

Quy trình sử dụng trực tiếp hàm chuẩn trong src.preprocessing:
1. load_rgb_image() -> RGB uint8
2. preprocess_image_v2() -> Bilateral(d=5, 15, 15) -> UnsharpMask(sigma=1.0, amount=0.35) -> Resize(224x224, INTER_AREA)
3. Lưu JPEG chất lượng cao (quality=98, subsampling=0) vào <split>/<class_name>/<stem>.jpg
4. Tính Mean/Std RGB thực tế trên tập Train sau giải mã JPEG.
"""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from src.preprocessing import load_rgb_image, preprocess_image_v2

ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}
DEFAULT_TARGET_SIZE = (224, 224)


def _process_entry(
    item: tuple[str, str, Path, tuple[int, int], int],
) -> tuple[str, bool, bytes, np.ndarray | None]:
    split, cls_name, src_path, target_size, jpeg_quality = item
    rgb = load_rgb_image(src_path)
    processed = preprocess_image_v2(rgb, size=target_size)

    buf = io.BytesIO()
    Image.fromarray(processed).save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
    jpeg_bytes = buf.getvalue()

    arc_name = f"{split}/{cls_name}/{src_path.stem}.jpg"
    stats_pair = None
    if split == "train":
        with Image.open(io.BytesIO(jpeg_bytes)) as dec:
            arr = np.asarray(dec, dtype=np.float64) / 255.0
        flat = arr.reshape(-1, 3)
        stats_pair = np.vstack([flat.sum(axis=0), (flat**2).sum(axis=0)])

    return arc_name, split == "train", jpeg_bytes, stats_pair


def build_processed_v2_zip(
    splits_root: Path | str | None = None,
    output_zip: Path | str | None = None,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    jpeg_quality: int = 98,
    max_workers: int = 8,
) -> dict[str, object]:
    """Đóng gói toàn bộ data/splits/{train,val,test} sang data_splits_processed_v2.zip."""
    repo_root = Path(__file__).resolve().parent.parent
    src_root = Path(splits_root) if splits_root is not None else repo_root / "data" / "splits"
    out_path = Path(output_zip) if output_zip is not None else repo_root.parent / "data_splits_processed_v2.zip"

    items: list[tuple[str, str, Path, tuple[int, int], int]] = []
    seen_arcs: set[str] = set()
    counts: dict[str, int] = {}

    for split in ("train", "val", "test"):
        split_dir = src_root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục split: {split_dir}")
        split_count = 0
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for f in sorted(cls_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTS:
                    arc = f"{split}/{cls_dir.name}/{f.stem}.jpg"
                    if arc in seen_arcs:
                        raise ValueError(f"Phát hiện đường dẫn trùng trong zip: {arc}")
                    seen_arcs.add(arc)
                    items.append((split, cls_dir.name, f, target_size, jpeg_quality))
                    split_count += 1
        counts[split] = split_count

    sum_c = np.zeros(3, dtype=np.float64)
    sum_sq_c = np.zeros(3, dtype=np.float64)
    train_pixels = 0
    written = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for arc_name, is_train, jpeg_bytes, stats_pair in ex.map(_process_entry, items, chunksize=32):
                zf.writestr(arc_name, jpeg_bytes)
                written += 1
                if is_train and stats_pair is not None:
                    sum_c += stats_pair[0]
                    sum_sq_c += stats_pair[1]
                    train_pixels += target_size[0] * target_size[1]

    mean = sum_c / train_pixels
    var = np.maximum(sum_sq_c / train_pixels - mean**2, 0.0)
    std = np.sqrt(var)
    mean_r = [round(float(x), 4) for x in mean]
    std_r = [round(float(x), 4) for x in std]

    print(f"Đã xuất {written} ảnh -> {out_path}")
    print(f"Phân bổ: {counts}")
    print(f"Train RGB Mean [0-1]: {mean_r}")
    print(f"Train RGB Std  [0-1]: {std_r}")
    return {
        "output_zip": str(out_path),
        "total_images": written,
        "counts": counts,
        "norm_mean": mean_r,
        "norm_std": std_r,
    }


if __name__ == "__main__":
    build_processed_v2_zip()
