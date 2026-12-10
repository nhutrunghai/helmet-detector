# MỤC ĐÍCH TỔNG QUÁT: KHỞI TẠO GIAO DIỆN, MENU VÀ ĐIỀU HƯỚNG CÁC TRANG.
"""Khung giao diện chung và bộ điều hướng của ứng dụng."""

import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st


@lru_cache(maxsize=1)
def font_css() -> str:
    root = Path(__file__).resolve().parents[2] / "assets" / "fonts"
    rules = []
    for weight, name in ((400, "Regular"), (600, "SemiBold")):
        path = root / f"JetBrainsMono-{name}.woff2"
        if path.is_file():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            rules.append(
                "@font-face {font-family: 'JetBrains Mono';"
                f"src: url(data:font/woff2;base64,{encoded}) format('woff2');"
                f"font-weight: {weight};font-display: swap;}}"
            )
    return "\n".join(rules)


def apply_styles() -> None:
    st.markdown(
        "<style>" + font_css() + """
        :root {
            --ink: #252b30;
            --accent: #176b53;
            --surface: #f2f4f5;
        }
        html, body, [data-testid="stAppViewContainer"] {
            color: var(--ink);
            font-family: 'JetBrains Mono', 'Segoe UI', sans-serif;
            letter-spacing: 0;
        }
        [data-testid="stMarkdownContainer"], input, textarea, button, select,
        [data-testid="stWidgetLabel"], [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', 'Segoe UI', sans-serif;
            letter-spacing: 0;
        }
        .block-container {
            max-width: 1440px;
            padding: 2.5rem 2rem 2rem;
        }
        h1, h2, h3, h4 {
            font-family: 'JetBrains Mono', 'Segoe UI', sans-serif !important;
            letter-spacing: 0 !important;
            overflow-wrap: anywhere;
        }
        h1, h2 {font-size: 1.5rem !important; font-weight: 600;}
        h3 {font-size: 1.1rem !important;}
        h4 {font-size: .95rem !important;}
        [data-testid="stSidebar"] {background: var(--surface);}
        [data-testid="stSidebar"] .stRadio label {
            min-height: 44px;
            cursor: pointer;
        }
        [data-testid="stMetric"] {
            padding: .75rem 0;
            background: transparent;
            border: none;
        }
        [data-testid="stMetricValue"] {font-size: 1.6rem;}
        [data-testid="stMetricLabel"] {white-space: normal;}
        [data-testid="stMetricLabel"] p {white-space: normal; overflow-wrap: anywhere;}
        [data-testid="stAlert"] {border: 0; border-radius: 8px;}
        [data-testid="stFileUploaderDropzone"] {
            border: 1px dashed #b5bec3;
            border-radius: 8px;
            background: #f7f8f9;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {display: none;}
        [data-testid="stFileUploaderDropzone"] button p {font-size: 0;}
        [data-testid="stFileUploaderDropzone"] button p::after {
            content: 'Chọn tệp';
            font-size: .9rem;
        }
        button {min-height: 42px; border-radius: 8px !important;}
        button p {white-space: normal !important; overflow-wrap: anywhere;}
        button:focus-visible, input:focus-visible {
            outline: 2px solid var(--accent);
            outline-offset: 3px;
        }
        /* The toolbar also contains the button that reopens the sidebar. */
        [data-testid="stMainMenu"] {display: none;}
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"] button {
            min-width: 2.75rem;
            min-height: 2.75rem;
        }
        [data-testid="stMarkdownContainer"] code {overflow-wrap: anywhere;}
        .class-legend {display: grid; gap: 12px; margin: 1rem 0; font-size: .8rem;}
        .class-legend span {display: flex; align-items: center; gap: 10px;}
        .dot {width: 9px; height: 9px; border-radius: 50%; flex: 0 0 9px;}
        .bike {background: #2868a6;}
        .helmet {background: #177451;}
        .no-helmet {background: #bc3d35;}
        .st-key-video_comparison,
        .st-key-image_comparison {
            max-width: 1160px;
        }
        .st-key-video_result {
            max-width: 640px;
        }
        .st-key-video_comparison video,
        .st-key-video_comparison [data-testid="stImage"] img,
        .st-key-image_comparison [data-testid="stImage"] img,
        .st-key-video_result video {
            border-radius: 8px;
            object-fit: contain;
        }
        .video-preview-empty {
            display: grid;
            place-items: center;
            width: 100%;
            border-radius: 8px;
            background: var(--surface);
            color: #606a70;
            font-size: .85rem;
        }
        @media (max-width: 767px) {
            .block-container {padding: 3rem 1rem 1.5rem;}
            [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
            [data-testid="stColumn"] {min-width: min(100%, 260px); flex: 1 1 260px;}
            h1, h2 {font-size: 1.35rem !important;}
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: .01ms !important;
                transition-duration: .01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_app() -> None:
    """Khởi tạo giao diện chung và điều hướng giữa các trang."""
    from src.config import BEST_MODEL_PATH
    from src.interface.pages.phan_tich_anh import render_page as render_image_page
    from src.interface.pages.phan_tich_video import render_page as render_video_page
    from src.interface.pages.tong_quan import render_page as render_overview_page
    from src.interface.pages.lich_su import render_page as render_history_page

    apply_styles()
    pages = {
        "Tổng quan": render_overview_page,
        "Phân tích video": render_video_page,
        "Phân tích ảnh": render_image_page,
        "Lịch sử ghi nhận": render_history_page,
    }

    with st.sidebar:
        st.markdown("### Giám sát mũ bảo hiểm")
        st.caption("YOLOv8 · ByteTrack")
        selected_page = st.radio("Chức năng", list(pages), key="navigation")
        st.divider()
        st.markdown("#### Mô hình")
        if BEST_MODEL_PATH.is_file():
            st.caption("Sẵn sàng · best.pt")
        else:
            st.error("Thiếu tệp models/best.pt")
        st.markdown(
            '<div class="class-legend">'
            '<span><i class="dot bike"></i>Xe máy và người lái</span>'
            '<span><i class="dot helmet"></i>Có mũ bảo hiểm</span>'
            '<span><i class="dot no-helmet"></i>Không có mũ bảo hiểm</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption("Mã nguồn kế thừa: AarohiAgarwal/helmet_detection")

    pages[selected_page]()
