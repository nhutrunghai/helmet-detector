# MỤC ĐÍCH TỔNG QUÁT: CHUYỂN TÊN LỚP VÀ THÔNG TIN NỘI BỘ SANG TIẾNG VIỆT.
"""Nhãn hiển thị tiếng Việt; giá trị lưu trong model và cơ sở dữ liệu không đổi."""

import pandas as pd

CLASS_LABELS = {
    "All": "Tất cả",
    "BikeWithRider": "Xe máy và người lái",
    "NoHelmet": "Không có mũ",
    "Helmet": "Có mũ",
}
SOURCE_LABELS = {
    "All": "Tất cả",
    "uploaded_video": "Video",
}
COLUMN_LABELS = {
    "id": "Mã bản ghi",
    "timestamp": "Thời gian",
    "class_name": "Đối tượng",
    "confidence": "Độ tin cậy",
    "track_id": "Mã theo dõi",
    "source_type": "Nguồn",
    "screenshot_path": "Ảnh ghi nhận",
    "bike_count": "Xe trong khung hình",
    "helmet_count": "Có mũ trong khung hình",
    "no_helmet_count": "Không mũ trong khung hình",
    "bbox_coords": "Tọa độ khung",
}


def class_label(value: str) -> str:
    return CLASS_LABELS.get(value, value)


def source_label(value: str) -> str:
    return SOURCE_LABELS.get(value, value)


def localize_records(records: pd.DataFrame) -> pd.DataFrame:
    result = records.copy()
    if "class_name" in result:
        result["class_name"] = result["class_name"].map(class_label)
    if "source_type" in result:
        result["source_type"] = result["source_type"].map(source_label)
    return result.rename(columns=COLUMN_LABELS)
