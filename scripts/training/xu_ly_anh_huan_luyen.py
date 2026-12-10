"""CẤU HÌNH CÁC PHÉP XỬ LÝ ẢNH DO ULTRALYTICS THỰC HIỆN KHI TRAIN."""

from typing import Dict


def tao_cau_hinh_xu_ly_anh(imgsz: int = 640) -> Dict[str, float | int]:
    """Trả về cấu hình tiền xử lý và augmentation truyền cho model.train()."""
    return {
        # Resize và letterbox được Ultralytics thực hiện trước khi đưa batch vào model.
        "imgsz": imgsz,
        # Các phép biến đổi hình học.
        "degrees": 5.0,
        "translate": 0.03,
        "scale": 0.50,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.50,
        "flipud": 0.0,
        # Các phép biến đổi màu sắc.
        "hsv_h": 0.015,
        "hsv_s": 0.70,
        "hsv_v": 0.40,
        # Ghép bốn ảnh thành một ảnh huấn luyện.
        "mosaic": 1.0,
        "close_mosaic": 10,
    }


__all__ = ["tao_cau_hinh_xu_ly_anh"]
