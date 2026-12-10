# MỤC ĐÍCH TỔNG QUÁT: CẤU HÌNH TẬP TRUNG CHO TOÀN BỘ ỨNG DỤNG.
"""
Central Configuration Module for Motorcycle Helmet Detection System.
"""

from pathlib import Path

# Các đường dẫn cơ sở
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Đường dẫn dataset, trỏ trực tiếp đến EdgeVision đã tải lên
DATASET_ROOT = PROJECT_ROOT / "dataset" / "EdgeVision Dataset" / "EdgeVision-Dataset"
IMAGES_DIR = DATASET_ROOT / "images"
LABELS_YOLO_DIR = DATASET_ROOT / "labels" / "yolo"
LABELS_VOC_DIR = DATASET_ROOT / "labels" / "voc_xml"
LABELS_COCO_DIR = DATASET_ROOT / "labels" / "coco"

# Đường dẫn dataset đã xử lý, làm sạch, tăng cường và chia tập
PROCESSED_DATASET_ROOT = PROJECT_ROOT / "dataset" / "processed"
PROCESSED_IMAGES_DIR = PROCESSED_DATASET_ROOT / "images"
PROCESSED_LABELS_DIR = PROCESSED_DATASET_ROOT / "labels"

# Đường dẫn tệp cấu hình dữ liệu và các tập đã tạo
DATA_YAML_PATH = PROJECT_ROOT / "dataset" / "data.yaml"

# Đường dẫn kết quả và sản phẩm sinh ra
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_PATH = DATABASE_DIR / "violations.db"
ALERTS_DIR = PROJECT_ROOT / "alerts"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Trọng số model mặc định
DEFAULT_PRETRAINED_MODEL = "yolov8n.pt"  # Nano for fast real-time inference
BEST_MODEL_PATH = MODELS_DIR / "best.pt"

# Định nghĩa các lớp
CLASS_NAMES = {
    0: "BikeWithRider",
    1: "NoHelmet",
    2: "Helmet"
}
CLASS_MAPPING = CLASS_NAMES

# Màu hiển thị, dùng thứ tự BGR của OpenCV: xanh dương, đỏ, xanh lá
CLASS_COLORS = {
    0: (255, 0, 0),      # Blue for BikeWithRider
    1: (0, 0, 255),      # Red for NoHelmet (Violation)
    2: (0, 255, 0)       # Green for Helmet (Compliant)
}

# Tham số nhận diện và theo dõi
CONFIDENCE_THRESHOLD = 0.40
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640

# Vùng đầu nhỏ hơn nhiều so với khung xe/người trong camera giao thông.
# Dùng ngưỡng confidence riêng thấp hơn và quét lại vùng đã cắt quanh người lái.
HEAD_CONFIDENCE_THRESHOLD = 0.25
HEAD_ROI_CONFIDENCE_THRESHOLD = 0.30
HEAD_ROI_IMAGE_SIZE = 640
HEAD_ROI_MARGIN_X = 0.10
HEAD_ROI_TOP_MARGIN_Y = 0.15
HEAD_ROI_HEIGHT_RATIO = 0.65
HEAD_ROI_MIN_WIDTH = 70
HEAD_ROI_MIN_HEIGHT = 70
HEAD_ROI_MAX_PER_FRAME = 4

# Cấu hình lưu bằng chứng vi phạm
SAVE_ALERT_CROPS = True

