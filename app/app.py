"""Streamlit interface for leaf disease recognition and prediction history."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.checkpoint import load_model_from_checkpoint
from src.config import amp_context, get_device, resolve_runtime_flags
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD, preprocess_image


APP_TITLE = "Plant Disease Recognition"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
HISTORY_DB = ROOT / "results" / "app_history.sqlite3"
CHECKPOINTS = {
    "ResNet18": ROOT / "checkpoints" / "best_resnet18_improved_cw1_seed42.pth",
    "CNN": ROOT / "checkpoints" / "best_simple_cnn_cw0_seed42.pth",
}


def _connect_db() -> sqlite3.Connection:
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(HISTORY_DB, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _initialize_history() -> None:
    with closing(_connect_db()) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    image_blob BLOB NOT NULL,
                    checkpoint_name TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    inference_time_ms REAL NOT NULL,
                    top_predictions_json TEXT NOT NULL
                )
                """
            )


def _save_prediction(
    image_name: str,
    image_bytes: bytes,
    checkpoint_name: str,
    prediction: dict[str, Any],
) -> int:
    with closing(_connect_db()) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions (
                    created_at, image_name, image_sha256, image_blob, checkpoint_name,
                    predicted_label, confidence, inference_time_ms, top_predictions_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                    image_name,
                    hashlib.sha256(image_bytes).hexdigest(),
                    sqlite3.Binary(image_bytes),
                    checkpoint_name,
                    prediction["predicted_label"],
                    float(prediction["confidence"]),
                    float(prediction["inference_time_ms"]),
                    json.dumps(prediction["top_k_predictions"], ensure_ascii=False),
                ),
            )
        return int(cursor.lastrowid)


def _load_history(limit: int = 30) -> list[sqlite3.Row]:
    with closing(_connect_db()) as connection:
        return list(
            connection.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        )


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def _get_model(checkpoint_path: str, checkpoint_mtime_ns: int):
    del checkpoint_mtime_ns  # Included in the cache key to reload changed checkpoints.
    return load_model_from_checkpoint(checkpoint_path, device=get_device())


def _format_label(label: str) -> str:
    plant, condition = _split_class_label(label)
    plant = " ".join(plant.replace("_", " ").split())
    condition = " ".join(condition.replace("_", " ").split())
    return f"{plant} — {condition}" if condition else plant


def _split_class_label(label: str) -> tuple[str, str]:
    """Split PlantVillage labels, including legacy Tomato_* class names."""
    normalized = label.strip()

    # Tomato classes in this dataset mix single, double, and triple underscores
    # after the crop name (for example Tomato_healthy and Tomato__Target_Spot).
    if normalized.startswith("Tomato_"):
        return "Tomato", normalized[len("Tomato_") :].lstrip("_")

    if "___" in normalized:
        plant, condition = normalized.split("___", maxsplit=1)
        return plant, condition

    if "_" in normalized:
        plant, condition = normalized.split("_", maxsplit=1)
        return plant, condition

    return normalized, ""


def _preprocessing_from_checkpoint(
    checkpoint: dict[str, Any],
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, int]]:
    cfg = checkpoint.get("config") or {}
    if not all(key in cfg and cfg[key] is not None for key in ("norm_mean", "norm_std", "input_size")):
        model_name = cfg.get("model_name", cfg.get("MODEL_NAME", "unknown"))
        if model_name in ("simple_cnn", "unknown"):
            raise ValueError("Checkpoint thiếu norm_mean/norm_std/input_size.")
        return IMAGENET_MEAN, IMAGENET_STD, (224, 224)
    mean, std, size = tuple(cfg["norm_mean"]), tuple(cfg["norm_std"]), tuple(cfg["input_size"])
    return mean, std, (int(size[0]), int(size[1]))


def _run_prediction(
    rgb_image: Image.Image,
    checkpoint_path: Path,
    top_k: int = 3,
) -> dict[str, Any]:
    device = get_device()
    amp_enabled, _ = resolve_runtime_flags(device)
    model, class_names, checkpoint = _get_model(
        str(checkpoint_path), checkpoint_path.stat().st_mtime_ns
    )
    mean, std, input_size = _preprocessing_from_checkpoint(checkpoint)
    processed = preprocess_image(
        np.asarray(rgb_image.convert("RGB"), dtype=np.uint8),
        size=input_size,
        interpolation="bilinear",
        denoise=None,
        enhance=None,
        normalize=True,
        mean=mean,
        std=std,
    )
    input_tensor = (
        torch.from_numpy(np.ascontiguousarray(np.transpose(processed, (2, 0, 1))))
        .unsqueeze(0)
        .to(device)
    )

    is_cuda = device.type == "cuda"
    with torch.inference_mode():
        with amp_context(amp_enabled, device):
            _ = model(input_tensor)  # warm-up
        if is_cuda:
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        with amp_context(amp_enabled, device):
            logits = model(input_tensor)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    probs = torch.softmax(logits.float(), dim=1).squeeze(0)
    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(class_names)))
    top_predictions = [
        {"label": class_names[int(idx)], "probability_pct": round(float(prob) * 100.0, 2)}
        for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist())
    ]
    return {
        "predicted_label": top_predictions[0]["label"],
        "confidence": top_predictions[0]["probability_pct"],
        "top_k_predictions": top_predictions,
        "inference_time_ms": round(float(elapsed_ms), 3),
        "latency_mode": "warm_forward",
    }


def _disease_details(label: str) -> tuple[str, str, str]:
    plant_name, condition_name = _split_class_label(label)
    plant = " ".join(plant_name.replace("_", " ").split())
    condition = " ".join(condition_name.replace("_", " ").split())
    is_healthy = condition.casefold() == "healthy"
    if not condition:
        return (
            plant,
            "Chưa xác định tình trạng",
            "Không tách được tình trạng từ nhãn mô hình. Hãy kiểm tra tên lớp trong checkpoint.",
        )
    status = "Có vẻ khỏe mạnh" if is_healthy else "Có dấu hiệu cần kiểm tra"
    if is_healthy:
        guidance = (
            "Ảnh được xếp vào nhóm lá khỏe mạnh. Tiếp tục theo dõi cây và chụp lại "
            "nếu xuất hiện đốm, đổi màu hoặc vùng lá héo."
        )
    else:
        guidance = (
            "Ảnh được xếp vào nhóm có dấu hiệu bệnh. Kiểm tra thêm các lá khác và "
            "mặt dưới lá; nên xác nhận triệu chứng trước khi áp dụng biện pháp xử lý."
        )
    return plant, status, guidance


def _display_prediction(
    prediction: dict[str, Any],
    image_bytes: bytes,
) -> None:
    predicted_label = prediction["predicted_label"]
    confidence = float(prediction["confidence"])
    plant, status, guidance = _disease_details(predicted_label)

    st.markdown('<div class="section-heading">Kết quả chẩn đoán</div>', unsafe_allow_html=True)
    image_col, result_col = st.columns([0.9, 1.1], gap="large")
    image_col.image(image_bytes, caption="Ảnh đã phân tích", width="stretch")
    result_col.markdown(
        f'<div class="result-status">{status}</div>'
        f'<div class="result-disease">{_format_label(predicted_label)}</div>'
        f'<div class="result-plant">Cây: {plant}</div>',
        unsafe_allow_html=True,
    )
    inference_time_ms = float(prediction["inference_time_ms"])
    metric_col1, metric_col2 = result_col.columns(2)
    metric_col1.metric("Độ tin cậy", f"{confidence:.2f}%")
    metric_col2.metric("Thời gian", f"{inference_time_ms:.2f} ms")
    result_col.markdown("**Thông tin thêm**")
    result_col.write(guidance)

    if confidence < 60:
        st.warning(
            "Mô hình chưa chắc chắn về kết quả. Hãy chụp lại lá rõ nét, đủ sáng và "
            "chiếm phần lớn khung hình."
        )

    st.markdown('<div class="section-heading small-heading">Các khả năng hàng đầu</div>', unsafe_allow_html=True)
    top_predictions = prediction["top_k_predictions"]
    for item in top_predictions:
        label = item["label"]
        probability = float(item["probability_pct"])
        st.write(f"{_format_label(label)} — {probability:.2f}%")
        st.progress(min(max(probability / 100.0, 0.0), 1.0))
    st.caption(
        "Kết quả là dự đoán tự động từ ảnh; confidence softmax không phải mức đảm bảo "
        "chẩn đoán. Thông tin chăm sóc ở đây chỉ mang tính tham khảo."
    )


def _render_history() -> None:
    st.markdown('<div class="section-heading">Lịch sử chẩn đoán</div>', unsafe_allow_html=True)
    st.write("Xem lại ảnh, kết quả và các khả năng mô hình đã nhận diện trước đó.")
    history = _load_history()
    if not history:
        st.info("Chưa có lần nhận dạng nào. Tải ảnh lá lên để bắt đầu.")
        return

    for row in history:
        with st.expander(
            f"🌿 {_format_label(row['predicted_label'])} · {row['confidence']:.2f}% · "
            f"{row['created_at']} · {row['image_name']}"
        ):
            image_col, result_col = st.columns([0.8, 1.2], gap="large")
            image_col.image(bytes(row["image_blob"]), width="stretch")
            plant, status, guidance = _disease_details(row["predicted_label"])
            result_col.markdown(f"**{status}**")
            result_col.subheader(_format_label(row["predicted_label"]))
            result_col.write(f"Cây: {plant}")
            result_col.write(f"Mô hình: {row['checkpoint_name']}")
            result_col.write(f"Thời gian suy luận: {row['inference_time_ms']:.2f} ms")
            result_col.write(guidance)
            result_col.write("Các khả năng hàng đầu:")
            for item in json.loads(row["top_predictions_json"]):
                result_col.write(
                    f"- {_format_label(item['label'])}: {item['probability_pct']:.2f}%"
                )


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --paper: #ffffff;
            --canvas: #f2faf3;
            --ink: #26372d;
            --muted: #6c8072;
            --green: #72aa79;
            --green-light: #e3f4e6;
            --line: #dcecdf;
            font-family: Arial, "Segoe UI", sans-serif;
        }
        html, body, [class*="css"], button, input, textarea { font-family: Arial, "Segoe UI", sans-serif !important; }
        .stApp { background: radial-gradient(ellipse at 88% 3%, #e5f6e8 0, transparent 32%), var(--canvas); color:var(--ink); }
        [data-testid="stHeader"] { background: transparent; }
        .block-container { max-width: 1120px; padding-top: 1.1rem; padding-bottom: 3rem; }
        h1, h2, h3, p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color:var(--ink); font-family: Arial, "Segoe UI", sans-serif; }
        .topnav { display:flex; align-items:center; justify-content:space-between; min-height:3.5rem; padding:.3rem 0 .9rem; border-bottom:1px solid var(--line); margin-bottom:2rem; }
        .brand { color:var(--ink); font-size:1.2rem; font-weight:700; }
        .brand-mark { display:inline-flex; width:2rem; height:2rem; align-items:center; justify-content:center; margin-right:.45rem; border-radius:.7rem; background:var(--green-light); box-shadow:0 2px 7px #527c4a12; }
        .top-pill { border:1px solid #cde6d1; border-radius:999px; padding:.45rem .8rem; color:#527c59; background:#f8fff8; font-size:.9rem; }
        .welcome { margin:.7rem 0 .35rem; color:var(--ink); font-size:clamp(1.8rem,3.4vw,2.7rem); font-weight:750; line-height:1.15; }
        .intro-copy { max-width:700px; margin-bottom:1.6rem; color:var(--muted); font-size:1.05rem; }
        .section-heading { margin:1.2rem 0 .4rem; color:var(--ink); font-size:1.4rem; font-weight:700; }
        .small-heading { margin-top:1.8rem; font-size:1.15rem; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:.4rem; border-bottom:1px solid var(--line); }
        [data-testid="stTabs"] [data-baseweb="tab"] { height:2.8rem; padding:0 1rem; border-radius:.6rem .6rem 0 0; color:var(--muted); }
        [data-testid="stTabs"] [aria-selected="true"] { background:var(--green-light); color:#416c49; }
        [data-testid="stFileUploaderDropzone"] { position:relative; min-height:10rem; border:1px dashed #a8d2ad; border-radius:.9rem; background:#fbfffb; }
        [data-testid="stFileUploaderDropzone"] * { color:transparent !important; font-size:0 !important; }
        [data-testid="stFileUploaderDropzone"]::before,
        [data-testid="stFileUploaderDropzone"]::after { position:absolute; left:1rem; right:1rem; z-index:1; text-align:center; pointer-events:none; }
        [data-testid="stFileUploaderDropzone"]::before { top:34%; content:"Kéo thả tệp vào đây hoặc chọn từ máy"; color:var(--ink); font-size:1.08rem; font-weight:700; }
        [data-testid="stFileUploaderDropzone"]::after { top:57%; content:"Hỗ trợ file 10MB • JPG, PNG, WEBP"; color:var(--muted); font-size:.88rem; }
        [data-testid="stFileUploaderDropzone"] button { position:absolute; inset:0; z-index:2; width:100%; height:100%; border:0; background:transparent; opacity:0; cursor:pointer; }
        div.stButton > button { min-height:2.6rem; border:0; border-radius:.65rem; background:#6ba878; color:white; font-weight:650; }
        div.stButton > button:hover { border:0; background:#568f63; color:white; }
        [data-testid="stMetric"] { padding:.7rem .9rem; border:1px solid var(--line); border-radius:.8rem; background:var(--paper); }
        .result-status { color:#568f63; font-size:.82rem; font-weight:750; letter-spacing:.04em; text-transform:uppercase; }
        .result-disease { margin:.35rem 0; color:var(--ink); font-size:1.65rem; font-weight:700; }
        .result-plant { margin-bottom:.9rem; color:var(--muted); }
        [data-testid="stExpander"] { margin:.45rem 0; border:1px solid var(--line); border-radius:.85rem; background:var(--paper); }
        [data-testid="stProgress"] > div > div { background:var(--green); }
        hr { border-color:var(--line); }
        @media (max-width: 700px) { .block-container { padding:1rem .8rem 2rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _history_stats() -> tuple[int, int, str]:
    week_ago = (datetime.now().astimezone() - timedelta(days=7)).isoformat(timespec="seconds")
    with closing(_connect_db()) as connection:
        total = int(connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
        recent = int(
            connection.execute(
                "SELECT COUNT(*) FROM predictions WHERE created_at >= ?", (week_ago,)
            ).fetchone()[0]
        )
        common = connection.execute(
            "SELECT predicted_label, COUNT(*) AS n FROM predictions "
            "GROUP BY predicted_label ORDER BY n DESC LIMIT 1"
        ).fetchone()
    common_label = _format_label(common["predicted_label"]) if common else "Chưa có"
    return total, recent, common_label


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🌿", layout="wide")
    _inject_styles()
    _initialize_history()

    available_checkpoints = {
        label: path for label, path in CHECKPOINTS.items() if path.is_file()
    }
    if not available_checkpoints:
        st.error("Không tìm thấy checkpoint trong thư mục `checkpoints/`.")
        st.stop()

    st.markdown(
        '<div class="topnav"><div class="brand"><span class="brand-mark">🌿</span>'
        f'Plant Disease Recognition</div><div class="top-pill">{_history_stats()[0]} lượt đã lưu</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="welcome">Nhận diện bệnh trên lá cây</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="intro-copy">Tải ảnh lá lên để xem dự đoán của mô hình, thông tin tham khảo và lịch sử chẩn đoán.</div>',
        unsafe_allow_html=True,
    )

    diagnosis_tab, history_tab = st.tabs(["🌱  Chẩn đoán mới", "◷  Lịch sử"])
    with diagnosis_tab:
        st.markdown('<div class="section-heading">Tải ảnh để bắt đầu</div>', unsafe_allow_html=True)
        st.write("Chọn ảnh rõ nét, đủ sáng và để chiếc lá chiếm phần lớn khung hình.")

        available_labels = list(available_checkpoints)
        selected_label = st.selectbox(
            "Mô hình nhận dạng",
            available_labels,
            index=0,
            help="ResNet18 cải tiến được chọn mặc định; có thể đổi sang SimpleCNN.",
        )
        checkpoint_path = available_checkpoints[selected_label]
        upload_col, tips_col = st.columns([1.25, 0.75], gap="large")
        with upload_col:
            upload = st.file_uploader(
                "Tải ảnh lá cây",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=False,
                help="Hỗ trợ file 10MB • JPG, PNG, WEBP.",
            )
        with tips_col:
            st.markdown("#### Ảnh dễ nhận diện hơn")
            st.markdown(
                "- Lấy nét rõ trên lá\n"
                "- Dùng ánh sáng tự nhiên\n"
                "- Để lá chiếm phần lớn ảnh\n"
                "- Tránh nhiều lá chồng lên nhau"
            )

        if upload is not None:
            if upload.size > MAX_UPLOAD_BYTES:
                st.error("Ảnh vượt quá giới hạn 10 MB.")
                st.stop()
            image_bytes = upload.getvalue()
            try:
                with Image.open(BytesIO(image_bytes)) as image:
                    image.load()
                    rgb_image = image.convert("RGB")
                st.image(
                    rgb_image,
                    caption=upload.name,
                    width=420,
                )
            except (UnidentifiedImageError, OSError, ValueError):
                st.error("Không đọc được ảnh này. Hãy chọn lại tệp ảnh hợp lệ.")
                st.stop()

            run_button = st.button("🌿  Chẩn đoán ảnh", type="primary")
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            if run_button:
                st.session_state.pop("latest_prediction", None)
                try:
                    with st.spinner("Đang xem xét chiếc lá..."):
                        prediction = _run_prediction(rgb_image, checkpoint_path)
                        history_id = _save_prediction(
                            upload.name, image_bytes, checkpoint_path.name, prediction
                        )
                        st.session_state["latest_prediction"] = {
                            "image_hash": image_hash,
                            "prediction": prediction,
                            "history_id": history_id,
                            "checkpoint_path": str(checkpoint_path),
                        }
                except (ValueError, FileNotFoundError, OSError, RuntimeError, sqlite3.Error) as exc:
                    st.error(f"Không thể nhận dạng ảnh: {exc}")

            latest = st.session_state.get("latest_prediction")
            if (
                latest
                and latest["image_hash"] == image_hash
                and latest["checkpoint_path"] == str(checkpoint_path)
            ):
                st.divider()
                _display_prediction(latest["prediction"], image_bytes)
                st.caption(f"Đã lưu vào lịch sử · lượt nhận dạng #{latest['history_id']}")

    with history_tab:
        _render_history()

    st.markdown(
        '<div style="text-align:center;color:#839087;padding-top:2rem">'
        'Plant Disease Recognition</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
