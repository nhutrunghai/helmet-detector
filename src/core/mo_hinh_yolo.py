"""Nạp model YOLO khi thật sự bắt đầu phân tích."""

from pathlib import Path
from typing import Callable

from src.config import BEST_MODEL_PATH, CONFIDENCE_THRESHOLD
from src.core.xu_ly_anh import RealtimeHelmetDetector


def tao_bo_nhan_dien(
    confidence: float = CONFIDENCE_THRESHOLD,
    theo_doi: bool = False,
    weights_path: Path = BEST_MODEL_PATH,
    factory: Callable = RealtimeHelmetDetector,
) -> RealtimeHelmetDetector:
    """Tạo bộ nhận diện; model chỉ được nạp khi hàm này được gọi."""
    return factory(
        weights_path=Path(weights_path),
        conf_threshold=confidence,
        enable_tracking=theo_doi,
    )
