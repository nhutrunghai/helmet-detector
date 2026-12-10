# MỤC ĐÍCH TỔNG QUÁT: TIẾP NHẬN ẢNH TĨNH, CHẠY NHẬN DIỆN VÀ HIỂN THỊ KẾT QUẢ.
"""Đọc và phân tích ảnh tĩnh, độc lập với phiên theo dõi video."""

import hashlib
import warnings
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import BEST_MODEL_PATH, CONFIDENCE_THRESHOLD
from src.core.xu_ly_anh import RealtimeHelmetDetector
from src.core.mo_hinh_yolo import tao_bo_nhan_dien
from src.core.xu_ly_anh import xu_ly_mot_anh
from src.interface.translate import CLASS_LABELS

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
RESULT_KEY = "helmet_image_analysis"


def decode_uploaded_image(content: bytes) -> np.ndarray:
    """Kiểm tra trước khi cấp phát pixel, xoay đúng hướng và trả về ảnh BGR."""
    if not content:
        raise ValueError("Tệp ảnh trống.")
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError("Ảnh vượt quá 20 MB. Hãy chọn tệp nhỏ hơn.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(content)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Chỉ hỗ trợ ảnh JPG, JPEG, PNG hoặc WebP.")
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ValueError("Ảnh vượt quá 25 triệu điểm ảnh. Hãy giảm kích thước ảnh.")
                if getattr(source, "is_animated", False):
                    raise ValueError("Chưa hỗ trợ ảnh động. Hãy chọn một ảnh tĩnh.")
                image = ImageOps.exif_transpose(source).convert("RGBA")
                background = Image.new("RGBA", image.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(background, image).convert("RGB")
                return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("Ảnh có kích thước quá lớn. Hãy giảm kích thước ảnh.") from error
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise ValueError("Tệp ảnh bị hỏng hoặc không hợp lệ. Hãy chọn ảnh khác.") from error


def analyze_image(image_bgr: np.ndarray, confidence: float) -> dict:
    """Analyze one image without tracker state or writes to the violation history."""
    if not BEST_MODEL_PATH.is_file():
        raise FileNotFoundError("Không tìm thấy mô hình models/best.pt.")
    # Giữ factory riêng để có thể thay model giả lập khi kiểm thử.
    detector = tao_bo_nhan_dien(
        confidence=confidence,
        theo_doi=False,
        weights_path=BEST_MODEL_PATH,
        factory=RealtimeHelmetDetector,
    )
    annotated, results = xu_ly_mot_anh(
        image_bgr,
        detector,
        anh_tinh=True,
    )
    encoded, buffer = cv2.imencode(".png", annotated)
    if not encoded:
        raise RuntimeError("Không thể tạo ảnh kết quả.")
    return {"image_bytes": buffer.tobytes(), "results": results}


def render_page():
    """Keep the most recent image result available across Streamlit reruns."""
    st.title("Phân tích ảnh")
    upload = st.file_uploader(
        "Tệp ảnh",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_detection_upload",
        help="JPG, JPEG, PNG hoặc WebP; tối đa 20 MB và 25 triệu điểm ảnh.",
    )
    if upload is None:
        st.session_state.pop(RESULT_KEY, None)
        return

    content = upload.getvalue()
    try:
        image_bgr = decode_uploaded_image(content)
    except ValueError as error:
        st.session_state.pop(RESULT_KEY, None)
        st.error(str(error))
        return

    image_name = Path(upload.name).name
    height, width = image_bgr.shape[:2]
    st.caption(f"{image_name} · {width} × {height}")
    confidence_column, action_column = st.columns(2, vertical_alignment="bottom")
    with confidence_column:
        confidence = st.slider(
            "Ngưỡng xe/người",
            min_value=0.10,
            max_value=0.95,
            value=CONFIDENCE_THRESHOLD,
            step=0.05,
            key="image_detection_confidence",
        )
    with action_column:
        analyze = st.button(
            "Phân tích ảnh",
            icon=":material/image_search:",
            type="primary",
            width="stretch",
            key="image_detection_analyze",
            disabled=not BEST_MODEL_PATH.is_file(),
        )
    if not BEST_MODEL_PATH.is_file():
        st.error("Không tìm thấy mô hình models/best.pt.")

    identity = (hashlib.sha256(content).hexdigest(), image_name, confidence)
    cached = st.session_state.get(RESULT_KEY)
    if cached is not None and cached["identity"] != identity:
        st.session_state.pop(RESULT_KEY, None)
        cached = None
    if analyze:
        st.session_state.pop(RESULT_KEY, None)
        cached = None
        try:
            with st.spinner("Đang phân tích ảnh..."):
                cached = {**analyze_image(image_bgr, confidence), "identity": identity}
            st.session_state[RESULT_KEY] = cached
        except Exception as error:
            st.error(f"Không thể phân tích ảnh: {error}")

    with st.container(key="image_comparison"):
        source_column, result_column = st.columns(2, gap="medium")
        with source_column:
            st.subheader("Ảnh gốc")
            st.image(image_bgr, channels="BGR", width="stretch")
        with result_column:
            st.subheader("Kết quả nhận diện")
            if cached is None:
                st.info("Chưa có kết quả.")
            else:
                st.image(cached["image_bytes"], width="stretch")

    if cached is None:
        return
    results = cached["results"]
    bike_column, helmet_column, no_helmet_column = st.columns(3)
    bike_column.metric("Xe máy và người lái", results["bike_count"])
    helmet_column.metric("Có mũ", results["helmet_count"])
    no_helmet_column.metric("Không mũ", results["no_helmet_count"])

    if not results["boxes"]:
        st.info("Không phát hiện xe máy hoặc mũ bảo hiểm trong ảnh.")
    else:
        st.dataframe(
            [
                {
                    "Đối tượng": CLASS_LABELS.get(box["class_name"], box["class_name"]),
                    "Độ tin cậy": f"{box['confidence']:.1%}",
                    "Tọa độ khung (x1, y1, x2, y2)": ", ".join(
                        str(int(value)) for value in box["box"]
                    ),
                }
                for box in results["boxes"]
            ],
            hide_index=True,
            width="stretch",
        )
    st.caption("Kết quả dự đoán trên ảnh tĩnh; chưa xác minh qua nhiều khung hình và không ghi vào lịch sử vi phạm.")
    st.download_button(
        "Tải ảnh kết quả",
        icon=":material/download:",
        data=cached["image_bytes"],
        file_name=f"{Path(image_name).stem}_da_phan_tich.png",
        mime="image/png",
        on_click="ignore",
    )


render_image_detection_page = render_page
