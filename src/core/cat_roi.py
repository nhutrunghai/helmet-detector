"""CÁC HÀM CẮT VÀ QUẢN LÝ VÙNG ROI (VÙNG QUAN TÂM) TRÊN ẢNH."""

from src.core.xu_ly_anh import (
    HEAD_ROI_HEIGHT_RATIO,
    HEAD_ROI_MARGIN_X,
    HEAD_ROI_TOP_MARGIN_Y,
)


def tinh_toa_do_roi(box_xe, kich_thuoc_anh):
    """Tính vùng ROI phía trên khung xe để quét lại vùng đầu."""
    x1, y1, x2, y2 = [int(value) for value in box_xe]
    chieu_cao, chieu_rong = kich_thuoc_anh[:2]
    rong_xe = max(1, x2 - x1)
    cao_xe = max(1, y2 - y1)

    trai = max(0, int(x1 - rong_xe * HEAD_ROI_MARGIN_X))
    tren = max(0, int(y1 - cao_xe * HEAD_ROI_TOP_MARGIN_Y))
    phai = min(chieu_rong, int(x2 + rong_xe * HEAD_ROI_MARGIN_X))
    duoi = min(chieu_cao, int(y1 + cao_xe * HEAD_ROI_HEIGHT_RATIO))
    return [trai, tren, phai, duoi]


def cat_vung_roi(anh, box_roi):
    """Cắt ảnh theo tọa độ ROI và trả về ảnh con."""
    x1, y1, x2, y2 = [int(value) for value in box_roi]
    return anh[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
