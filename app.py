"""Điểm khởi chạy ứng dụng Streamlit."""

import streamlit as st

from src.interface.giao_dien import render_app

st.set_page_config(
    page_title="Giám sát mũ bảo hiểm",
    page_icon=":material/two_wheeler:",
    layout="wide",
    initial_sidebar_state="auto",
)

render_app()
