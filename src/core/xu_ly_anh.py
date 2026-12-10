# MỤC ĐÍCH TỔNG QUÁT: PHÁT HIỆN MŨ BẢO HIỂM, XỬ LÝ KẾT QUẢ VÀ VẼ KHUNG NHẬN DIỆN.
"""
Bộ máy nhận diện mũ bảo hiểm theo thời gian thực, kết hợp ByteTrack
và ghép vùng đầu với xe theo vị trí.
Xử lý các frame video, theo dõi xe qua nhiều frame và kiểm tra bằng hình học
xem vùng mũ hoặc vi phạm có thuộc đúng người đi xe máy hay không.
"""

import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Đảm bảo thư mục gốc của dự án có trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_PATH,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    HEAD_CONFIDENCE_THRESHOLD,
    HEAD_ROI_CONFIDENCE_THRESHOLD,
    HEAD_ROI_HEIGHT_RATIO,
    HEAD_ROI_IMAGE_SIZE,
    HEAD_ROI_MARGIN_X,
    HEAD_ROI_MAX_PER_FRAME,
    HEAD_ROI_MIN_HEIGHT,
    HEAD_ROI_MIN_WIDTH,
    HEAD_ROI_TOP_MARGIN_Y,
    IOU_THRESHOLD,
)
from src.core.ghep_dau_voi_xe import SpatialAssociator, RiderTrackRegistry

# Màu BGR:
# Helmet: xanh lá (0, 255, 0)
# NoHelmet: đỏ (0, 0, 255)
# BikeWithRider: xanh dương (255, 0, 0)
COLOR_HELMET = (0, 255, 0)
COLOR_NO_HELMET = (0, 0, 255)
COLOR_BIKE = (255, 0, 0)
COLOR_PENDING = (0, 165, 255)
COLOR_UNKNOWN = (120, 120, 120)

COLOR_MAP = {
    0: COLOR_BIKE,       # BikeWithRider
    1: COLOR_NO_HELMET,  # NoHelmet
    2: COLOR_HELMET      # Helmet
}

DISPLAY_NAMES = {
    "BikeWithRider": "Xe máy",
    "NoHelmet": "Không mũ",
    "Helmet": "Có mũ",
}


@lru_cache(maxsize=16)
def _label_font(font_size: int = 20):
    for path in (
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), font_size)
    return ImageFont.load_default()


class RealtimeHelmetDetector:
    """
    YOLOv8 Real-Time Inference and ByteTrack Engine with Spatial Association.
    Associates rider and head detections reliably.
    """

    # KHỞI TẠO BỘ NHẬN DIỆN VÀ NẠP MODEL.
    def __init__(
        self,
        weights_path: Optional[Path] = None,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
        device: str = "auto",
        enable_tracking: bool = True,
        enable_head_roi: bool = True,
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.enable_tracking = enable_tracking
        self.enable_head_roi = enable_head_roi
        self.model = None
        self.roi_model = None
        self.rider_tracker = None
        self.model_path = None
        self.track_registry = RiderTrackRegistry()
        self.cuda_enabled = False
        self.device_name = "CPU"
        self.temporal_smoother = None

        self._load_custom_model(weights_path)

    # TÌM, NẠP MODEL BEST.PT VÀ KHỞI TẠO BYTE TRACK.
    def _load_custom_model(self, explicit_path: Optional[Path]):
        """Locates and loads the custom trained best.pt model."""
        import torch
        from ultralytics import YOLO

        if self.device == "auto":
            self.cuda_enabled = torch.cuda.is_available()
            self.device = "0" if self.cuda_enabled else "cpu"
        elif self.device in {"0", "cuda"}:
            self.cuda_enabled = torch.cuda.is_available()
            self.device = "0" if self.cuda_enabled else "cpu"

        if self.cuda_enabled:
            self.device_name = torch.cuda.get_device_name(0)

        candidates = []
        if explicit_path:
            candidates.append(Path(explicit_path))

        candidates.append(BEST_MODEL_PATH)
        runs_dir = PROJECT_ROOT / "runs" / "detect"
        candidates.extend(sorted(list(runs_dir.glob("**/weights/best.pt")), key=os.path.getmtime, reverse=True))

        target = None
        for cand in candidates:
            if cand.exists() and cand.stat().st_size > 1000:
                target = cand
                break

        if target is None:
            raise FileNotFoundError(
                "Custom trained 'best.pt' not found! "
                "Per project requirements, generic COCO weights cannot be used as a substitute. "
                "Please ensure model training has produced 'models/best.pt'."
            )

        print(f"[Detector] Loading custom trained model: {target}")
        self.model = YOLO(str(target))
        self.roi_model = YOLO(str(target))
        if self.enable_tracking:
            from ultralytics.trackers.byte_tracker import BYTETracker

            # Chỉ theo dõi các khung BikeWithRider lớn.
            # Khung mũ được loại khỏi theo dõi vì kích thước nhỏ và xuất hiện không ổn định,
            # nếu theo dõi sẽ làm mã người lái bị dao động.
            self.rider_tracker = BYTETracker(
                SimpleNamespace(
                    track_high_thresh=0.25,
                    track_low_thresh=0.10,
                    new_track_thresh=0.25,
                    track_buffer=30,
                    match_thresh=0.80,
                    fuse_score=True,
                )
            )
        self.model_path = target
        from src.core.xac_minh_video import TemporalTrackSmoother

        self.temporal_smoother = TemporalTrackSmoother()

        if hasattr(self.model, "names") and isinstance(self.model.names, dict):
            print(f"[Detector] Verified Model Classes: {self.model.names}")

    # TRẢ VỀ DANH SÁCH TÊN CÁC LỚP NHẬN DIỆN.
    @property
    def class_names(self) -> Dict[int, str]:
        """Returns verified dataset class names dictionary."""
        if self.model and hasattr(self.model, "names") and isinstance(self.model.names, dict):
            return self.model.names
        return CLASS_NAMES

    # CHUYỂN DỮ LIỆU TENSOR CỦA YOLO VỀ NUMPY ARRAY.
    @staticmethod
    def _as_numpy(value) -> np.ndarray:
        """Convert torch or NumPy values returned by Ultralytics to an array."""
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
        return np.asarray(value)

    # THAY ĐỔI NGƯỠNG TIN CẬY CỦA KẾT QUẢ NHẬN DIỆN.
    def set_confidence(self, new_conf: float):
        """Dynamically adjusts confidence threshold (clamped between 0.05 and 0.95)."""
        self.conf_threshold = max(0.05, min(0.95, round(new_conf, 2)))

    # NHẬN DIỆN FRAME, GHÉP ĐẦU VỚI XE VÀ VẼ KẾT QUẢ.
    def process_frame(
        self, frame: np.ndarray, *, single_image: bool = False
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Runs YOLOv8 + ByteTrack inference, performs spatial rider-head matching,
        and renders color-coded bounding boxes and association badges.
        Single images use spatial matches only, without tracking or temporal votes.
        """
        results_data = {
            "boxes": [],
            "bike_count": 0,
            "no_helmet_count": 0,
            "helmet_count": 0,
            "violation": False,
            "associated_riders": [],
            "unassociated_heads": [],
            "violator_track_ids": [],
            "pending_count": 0,
            "unverified_count": 0,
            "head_roi_count": 0,
            "latency_ms": 0.0
        }

        if self.model is None or frame is None:
            return frame, results_data

        start_time = time.time()
        h, w = frame.shape[:2]
        annotated = frame.copy()

        # Chạy dự đoán trên toàn frame. Phần theo dõi bên dưới chỉ áp dụng cho
        # lớp BikeWithRider để các khung mũ nhỏ không ảnh hưởng mã xe.
        # Ngưỡng thấp hơn giúp model trả về các ứng viên mũ nhỏ;
        # xe sẽ được lọc lại theo ngưỡng người dùng chọn sau đó.
        inference_confidence = min(self.conf_threshold, HEAD_CONFIDENCE_THRESHOLD)
        preds = self.model.predict(
            source=frame,
            conf=inference_confidence,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        raw_bikes = []
        raw_heads = []

        if preds and len(preds) > 0 and preds[0].boxes is not None:
            boxes = preds[0].boxes
            for idx, box in enumerate(boxes):
                xyxy = self._as_numpy(box.xyxy[0]).astype(int)
                conf = float(self._as_numpy(box.conf[0]))
                cls_id = int(self._as_numpy(box.cls[0]))
                cls_name = CLASS_NAMES.get(cls_id, f"Class_{cls_id}")

                class_threshold = (
                    self.conf_threshold if cls_id == 0 else HEAD_CONFIDENCE_THRESHOLD
                )
                if conf < class_threshold:
                    continue

                x1, y1, x2, y2 = xyxy
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                box_coords = [x1, y1, x2, y2]

                box_record = {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": conf,
                    "track_id": None,
                    "box": box_coords,
                    "source": "full_frame",
                }
                results_data["boxes"].append(box_record)

                if cls_id == 0:
                    results_data["bike_count"] += 1
                    raw_bikes.append(box_record)
                elif cls_id == 1:
                    results_data["no_helmet_count"] += 1
                    raw_heads.append(box_record)
                elif cls_id == 2:
                    results_data["helmet_count"] += 1
                    raw_heads.append(box_record)

        if not single_image:
            self._assign_rider_track_ids(raw_bikes, frame)

        # Một xe máy có thể chở nhiều người. Luôn quét lại các vùng đủ điều kiện
        # để mũ của người này không che mất người ngồi sau không đội mũ.
        roi_candidates = []
        for bike in raw_bikes:
            if not self.enable_head_roi:
                bike["head_scan_state"] = "not_scanned"
                continue
            x1, y1, x2, y2 = bike["box"]
            if (x2 - x1) < HEAD_ROI_MIN_WIDTH or (y2 - y1) < HEAD_ROI_MIN_HEIGHT:
                bike["head_scan_state"] = "too_small"
                continue
            roi_candidates.append(bike)

        if len(roi_candidates) > HEAD_ROI_MAX_PER_FRAME:
            roi_candidates.sort(
                key=lambda item: (
                    (item["box"][2] - item["box"][0])
                    * (item["box"][3] - item["box"][1])
                ),
                reverse=True,
            )
            for skipped in roi_candidates[HEAD_ROI_MAX_PER_FRAME:]:
                skipped["head_scan_state"] = "not_scanned"
            roi_candidates = roi_candidates[:HEAD_ROI_MAX_PER_FRAME]

        roi_heads = self._detect_heads_in_rider_rois(frame, roi_candidates)
        raw_heads.extend(roi_heads)
        raw_heads = self._deduplicate_heads(raw_heads)
        results_data["boxes"] = [
            box for box in results_data["boxes"] if box["class_id"] == 0
        ] + raw_heads
        results_data["head_roi_count"] = sum(
            head.get("source") == "rider_roi" for head in raw_heads
        )
        results_data["no_helmet_count"] = sum(
            head["class_id"] == 1 for head in raw_heads
        )
        results_data["helmet_count"] = sum(
            head["class_id"] == 2 for head in raw_heads
        )

        # Ghép vùng đầu với xe theo vị trí.
        associated_riders, unassociated_heads = SpatialAssociator.associate_heads_to_riders(
            raw_bikes, raw_heads
        )
        if not single_image and self.temporal_smoother is not None:
            self.temporal_smoother.stabilize_riders(associated_riders)

        for rider in associated_riders:
            if rider["heads"]:
                if any(head.get("source") == "rider_roi" for head in rider["heads"]):
                    rider["head_scan_state"] = "rider_roi"
                else:
                    rider["head_scan_state"] = "full_frame"
            elif rider.get("head_scan_state") is None:
                rider["head_scan_state"] = "not_found"

        results_data["associated_riders"] = associated_riders
        results_data["unassociated_heads"] = unassociated_heads
        results_data["pending_count"] = sum(
            rider["compliance_status"].startswith("PENDING")
            for rider in associated_riders
        )
        results_data["unverified_count"] = sum(
            rider["compliance_status"].startswith("UNVERIFIED")
            for rider in associated_riders
        )

        # 1. Vẽ xe và vùng đầu đã ghép
        for r in associated_riders:
            rx1, ry1, rx2, ry2 = r["box"]
            track_tag = f"Xe #{r['track_id']}" if r["track_id"] is not None else "Xe máy"
            status = r["compliance_status"]

            if r["has_violation"]:
                results_data["violation"] = True
                if r["track_id"] is not None:
                    results_data["violator_track_ids"].append(r["track_id"])

                # Vi phạm: tô nổi bật khung xe bằng màu ĐỎ
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), COLOR_NO_HELMET, 3)
                r_label = f"{track_tag} - Không mũ"
                badge_color = COLOR_NO_HELMET
            elif status.startswith("COMPLIANT"):
                # Có mũ: khung xe màu xanh dương
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), COLOR_BIKE, 2)
                r_label = f"{track_tag} (Phát hiện mũ)"
                badge_color = COLOR_BIKE
            elif status.startswith("PENDING"):
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), COLOR_PENDING, 2)
                votes = r.get("verification_votes", 0)
                required = r.get("verification_required", 4)
                r_label = f"{track_tag} (Xác minh {votes}/{required})"
                badge_color = COLOR_PENDING
            else:
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), COLOR_UNKNOWN, 2)
                if r.get("head_scan_state") == "too_small":
                    unknown_label = "Quá nhỏ"
                elif r.get("head_scan_state") == "not_scanned":
                    unknown_label = "Chưa quét"
                elif r.get("head_scan_state") == "scan_failed":
                    unknown_label = "Lỗi quét"
                elif status.endswith("Tracker ID Unavailable)"):
                    unknown_label = "Mất ID"
                else:
                    unknown_label = "Chưa thấy đầu"
                r_label = f"{track_tag} ({unknown_label})"
                badge_color = COLOR_UNKNOWN

            # Nhãn trạng thái của xe
            self._draw_label_badge(
                annotated,
                r_label,
                rx1,
                ry1,
                badge_color,
                text_color=(255, 255, 255),
                large=single_image,
            )

            # Vẽ vùng đầu đã ghép và đường nối
            for h_obj in r["heads"]:
                hx1, hy1, hx2, hy2 = h_obj["box"]
                h_cls = h_obj["class_id"]
                h_color = COLOR_MAP.get(h_cls, (255, 255, 255))
                h_conf_pct = h_obj["confidence"] * 100.0
                h_name = DISPLAY_NAMES.get(h_obj["class_name"], h_obj["class_name"])

                cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), h_color, 2)
                h_badge = f"{h_name} {h_conf_pct:.1f}%"
                text_col = (0, 0, 0) if h_cls == 2 else (255, 255, 255)
                self._draw_label_badge(
                    annotated,
                    h_badge,
                    hx1,
                    hy1,
                    h_color,
                    text_color=text_col,
                    large=single_image,
                )

                # Đường nối giữa vùng đầu và tâm xe
                r_center = (int((rx1 + rx2) / 2), int(ry1 + 0.25 * (ry2 - ry1)))
                h_center = (int((hx1 + hx2) / 2), int((hy1 + hy2) / 2))
                cv2.line(annotated, h_center, r_center, h_color, 1, cv2.LINE_AA)

        # 2. Vẽ các vùng đầu chưa ghép
        for uh in unassociated_heads:
            ux1, uy1, ux2, uy2 = uh["box"]
            u_cls = uh["class_id"]
            u_color = COLOR_MAP.get(u_cls, (200, 200, 200))
            u_conf = uh["confidence"] * 100.0
            u_name = DISPLAY_NAMES.get(uh["class_name"], uh["class_name"])

            # Vẽ đường viền mảnh hoặc nét đứt
            cv2.rectangle(annotated, (ux1, uy1), (ux2, uy2), u_color, 2)
            u_label = f"{u_name} ({u_conf:.1f}%) [Chưa ghép]"
            self._draw_label_badge(
                annotated,
                u_label,
                ux1,
                uy1,
                (100, 100, 100),
                text_color=(255, 255, 255),
                large=single_image,
            )

        results_data["detections"] = results_data["boxes"]
        results_data["latency_ms"] = (time.time() - start_time) * 1000.0
        return annotated, results_data

    # TÍNH MỨC ĐỘ GIAO NHAU GIỮA HAI KHUNG.
    @staticmethod
    def _box_iou(box_a: List[int], box_b: List[int]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = max(1, box_a[2] - box_a[0]) * max(1, box_a[3] - box_a[1])
        area_b = max(1, box_b[2] - box_b[0]) * max(1, box_b[3] - box_b[1])
        return intersection / max(1, area_a + area_b - intersection)

    # GÁN MÃ THEO DÕI ỔN ĐỊNH CHO CÁC XE QUA NHIỀU FRAME.
    def _assign_rider_track_ids(
        self,
        bikes: List[Dict[str, Any]],
        frame: np.ndarray,
    ) -> None:
        """Assign stable IDs to rider boxes without tracking helmet detections."""
        if not self.enable_tracking or self.rider_tracker is None:
            return

        try:
            from ultralytics.engine.results import Boxes

        # Giữ ngưỡng tạo track mới của ByteTrack khớp với ngưỡng BikeWithRider
        # mà người dùng chọn. Nếu không, khi chọn 0.10-0.20 người dùng sẽ thấy
        # các khung không bao giờ nhận được mã theo dõi.
            track_threshold = max(0.10, float(self.conf_threshold))
            self.rider_tracker.args.track_high_thresh = track_threshold
            self.rider_tracker.args.new_track_thresh = track_threshold
            self.rider_tracker.args.track_low_thresh = max(
                0.05,
                min(track_threshold - 0.01, 0.20),
            )

        # BYTETracker cần dữ liệu dạng [x1, y1, x2, y2, confidence, class_id].
            data = np.asarray(
                [
                    [
                        *bike["box"],
                        bike["confidence"],
                        bike["class_id"],
                    ]
                    for bike in bikes
                ],
                dtype=np.float32,
            )
            if data.size == 0:
                data = np.empty((0, 6), dtype=np.float32)

        # Cho ByteTrack cập nhật tuổi của track bị mất kể cả frame không có xe.
            tracked_rows = self.rider_tracker.update(
                Boxes(data, frame.shape[:2]),
                img=frame,
            )
        except Exception:
        # Frame vẫn được hiển thị nhưng ở trạng thái chưa xác minh nếu theo dõi bị lỗi tạm thời.
        # Xác nhận theo thời gian không bao giờ chốt trạng thái cho xe không có mã.
            return

        for row in tracked_rows:
            detection_index = int(row[7])
            if not 0 <= detection_index < len(bikes):
                continue

            bikes[detection_index]["track_id"] = int(row[4])

    # LOẠI BỎ CÁC DỰ ĐOÁN VÙNG ĐẦU BỊ TRÙNG NHAU.
    @classmethod
    def _deduplicate_heads(cls, heads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Suppress overlapping same-head predictions from full-frame and ROI passes."""
        kept: List[Dict[str, Any]] = []
        for head in sorted(heads, key=lambda item: item["confidence"], reverse=True):
            if any(cls._box_iou(head["box"], prior["box"]) >= 0.60 for prior in kept):
                continue
            kept.append(head)
        return kept

    # CẮT ROI PHÍA TRÊN XE VÀ NHẬN DIỆN LẠI VÙNG ĐẦU.
    def _detect_heads_in_rider_rois(
        self,
        frame: np.ndarray,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Retry helmet detection on enlarged upper rider regions."""
        if not candidates:
            return []

        height, width = frame.shape[:2]
        crops = []
        metadata = []
        for rider in candidates:
            x1, y1, x2, y2 = rider["box"]
            rider_width = x2 - x1
            rider_height = y2 - y1
            left = max(0, int(x1 - rider_width * HEAD_ROI_MARGIN_X))
            top = max(0, int(y1 - rider_height * HEAD_ROI_TOP_MARGIN_Y))
            right = min(width, int(x2 + rider_width * HEAD_ROI_MARGIN_X))
            bottom = min(height, int(y1 + rider_height * HEAD_ROI_HEIGHT_RATIO))
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                rider["head_scan_state"] = "not_found"
                continue
            crops.append(crop)
            metadata.append((rider, left, top))
            rider["head_scan_state"] = "not_found"

        if not crops:
            return []

        try:
            predictions = self.roi_model.predict(
                source=crops,
                imgsz=HEAD_ROI_IMAGE_SIZE,
                classes=[1, 2],
                conf=HEAD_ROI_CONFIDENCE_THRESHOLD,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as error:
            for rider, _, _ in metadata:
                rider["head_scan_state"] = "scan_failed"
                rider["head_scan_error"] = str(error)
            return []

        roi_heads = []
        for prediction, (rider, offset_x, offset_y) in zip(predictions, metadata):
            if prediction.boxes is None:
                continue
            found = False
            for box in prediction.boxes:
                cls_id = int(self._as_numpy(box.cls[0]))
                confidence = float(self._as_numpy(box.conf[0]))
                local_box = self._as_numpy(box.xyxy[0]).astype(int)
                x1, y1, x2, y2 = local_box
                mapped_box = [
                    max(0, min(width - 1, int(x1 + offset_x))),
                    max(0, min(height - 1, int(y1 + offset_y))),
                    max(0, min(width - 1, int(x2 + offset_x))),
                    max(0, min(height - 1, int(y2 + offset_y))),
                ]
                if mapped_box[2] <= mapped_box[0] or mapped_box[3] <= mapped_box[1]:
                    continue
                is_match, _ = SpatialAssociator.is_head_on_rider(
                    mapped_box,
                    rider["box"],
                )
                if not is_match:
                    continue

                roi_heads.append(
                    {
                        "class_id": cls_id,
                        "class_name": CLASS_NAMES.get(cls_id, f"Class_{cls_id}"),
                        "confidence": confidence,
                        "track_id": None,
                        "box": mapped_box,
                        "source": "rider_roi",
                    }
                )
                found = True

            if found:
                rider["head_scan_state"] = "rider_roi"

        return roi_heads

    # VẼ NHÃN VÀO KHUNG HÌNH.
    @staticmethod
    def _draw_label_badge(
        image: np.ndarray,
        text: str,
        x: int,
        y: int,
        bg_color: Tuple[int, int, int],
        text_color: Tuple[int, int, int],
        *,
        large: bool = False,
    ):
        if not large:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.50
            thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(
                text,
                font,
                font_scale,
                thickness,
            )
            y1 = max(0, y - text_height - baseline - 4)
            cv2.rectangle(
                image,
                (x, y1),
                (x + text_width + 6, y),
                bg_color,
                -1,
            )
            cv2.putText(
                image,
                text,
                (x + 3, y - 3),
                font,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA,
            )
            return

        height, width = image.shape[:2]
        font_size = max(24, min(42, round(min(width, height) / 32)))
        font = _label_font(font_size)
        if isinstance(font, ImageFont.ImageFont):
            text = text.encode("ascii", "replace").decode("ascii")
        ink = Image.new("RGB", (1, 1))
        stroke_width = max(1, font_size // 16)
        measured = ImageDraw.Draw(ink).textbbox(
            (0, 0),
            text,
            font=font,
            stroke_width=stroke_width,
        )
        text_width = measured[2] - measured[0]
        text_height = measured[3] - measured[1]
        horizontal_padding = max(10, round(font_size * 0.42))
        vertical_padding = max(7, round(font_size * 0.30))
        badge_width = min(width, text_width + horizontal_padding * 2)
        badge_height = min(height, text_height + vertical_padding * 2)
        left = max(0, min(x, width - badge_width))
        top = max(0, y - badge_height) if y >= badge_height else min(height - badge_height, y + 2)
        crop = image[top:top + badge_height, left:left + badge_width]
        if crop.size == 0:
            return
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        badge = Image.fromarray(rgb)
        painter = ImageDraw.Draw(badge)
        painter.rectangle(
            (0, 0, badge_width, badge_height),
            fill=tuple(reversed(bg_color)),
        )
        painter.text(
            (horizontal_padding, vertical_padding - measured[1]),
            text,
            font=font,
            fill=tuple(reversed(text_color)),
            stroke_width=stroke_width,
            stroke_fill=(0, 0, 0) if text_color == (255, 255, 255) else (255, 255, 255),
        )
        crop[:] = cv2.cvtColor(np.asarray(badge), cv2.COLOR_RGB2BGR)

    # VẼ BẢNG THÔNG TIN FPS, SỐ LƯỢNG VÀ CẢNH BÁO.
    @staticmethod
    def draw_telemetry_hud(
        image: np.ndarray,
        results_data: Dict[str, Any],
        fps: float,
        conf_threshold: float,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        annotated = image.copy()

        banner_h = 50
        overlay = annotated[0:banner_h, 0:w].copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.75, annotated[0:banner_h, 0:w], 0.25, 0, annotated[0:banner_h, 0:w])

        bike_cnt = results_data.get("bike_count", 0)
        helmet_cnt = results_data.get("helmet_count", 0)
        no_helmet_cnt = results_data.get("no_helmet_count", 0)

        # Giữ HUD trong video hẹp vẫn dễ đọc. Các giá trị chi tiết đã
        # được hiển thị dưới dạng chỉ số co giãn trong giao diện Streamlit.
        if w < 620:
            cv2.putText(
                annotated,
                f"Xe: {bike_cnt}  |  Khong mu: {no_helmet_cnt}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(annotated, f"Xe: {bike_cnt}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 120, 0), 2, cv2.LINE_AA)
            cv2.putText(annotated, f"Co mu: {helmet_cnt}", (110, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(annotated, f"Khong mu: {no_helmet_cnt}", (265, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 255), 2, cv2.LINE_AA)
            if w >= 1000:
                right_info = f"FPS: {fps:.1f} | Tin cay: {conf_threshold:.2f}"
                cv2.putText(
                    annotated,
                    right_info,
                    (w - 360, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    annotated,
                    f"FPS: {fps:.1f}",
                    (w - 100, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Hiển thị hoặc xóa banner cảnh báo đỏ khi phát hiện NoHelmet
        if results_data.get("violation", False):
            alert_bar = annotated[h - 45:h, 0:w].copy()
            cv2.rectangle(alert_bar, (0, 0), (w, 45), (0, 0, 220), -1)
            cv2.addWeighted(alert_bar, 0.85, annotated[h - 45:h, 0:w], 0.15, 0, annotated[h - 45:h, 0:w])
            warning = (
                "CANH BAO: PHAT HIEN NGUOI KHONG CO MU"
                if w >= 700
                else "PHAT HIEN KHONG MU"
            )
            (warning_width, _), _ = cv2.getTextSize(
                warning,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                2,
            )
            cv2.putText(annotated, warning, (max(10, (w - warning_width) // 2), h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        return annotated


def xu_ly_mot_anh(
    image_bgr: np.ndarray,
    bo_nhan_dien: "RealtimeHelmetDetector",
    *,
    anh_tinh: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Chạy toàn bộ quy trình nhận diện trên một ảnh BGR."""
    return bo_nhan_dien.process_frame(image_bgr, single_image=anh_tinh)


def xu_ly_mot_frame(
    frame_bgr: np.ndarray,
    bo_nhan_dien: "RealtimeHelmetDetector",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Video dùng lại chính quy trình xử lý ảnh cho từng frame."""
    return xu_ly_mot_anh(frame_bgr, bo_nhan_dien, anh_tinh=False)
