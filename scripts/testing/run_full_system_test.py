"""Kiem thu tich hop cac chuc nang cot loi cua he thong."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEST_MODEL_PATH, DATA_YAML_PATH
from src.core.detector import RealtimeHelmetDetector
from src.core.tracking import RiderTrackRegistry, SpatialAssociator
from src.storage.database import DatabaseManager


def test_1_model_and_class_mappings():
    print("\n[TEST 1] Model va mapping lop")
    assert BEST_MODEL_PATH.exists(), f"Khong tim thay model: {BEST_MODEL_PATH}"
    assert DATA_YAML_PATH.exists(), f"Khong tim thay data.yaml: {DATA_YAML_PATH}"

    with DATA_YAML_PATH.open("r", encoding="utf-8") as file:
        yaml_data = yaml.safe_load(file)

    expected_classes = {0: "BikeWithRider", 1: "NoHelmet", 2: "Helmet"}
    names = yaml_data.get("names", {})
    if isinstance(names, list):
        names = {index: name for index, name in enumerate(names)}
    assert names == expected_classes

    detector = RealtimeHelmetDetector(
        weights_path=BEST_MODEL_PATH,
        conf_threshold=0.35,
        enable_tracking=False,
    )
    assert detector.class_names == expected_classes
    print("  -> Dat")


def test_2_dataset_preprocessing_and_integrity():
    print("\n[TEST 2] Dataset da xu ly va chia tap")
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    for split in ("train", "val", "test"):
        assert (processed_dir / "images" / split).exists()
        assert (processed_dir / "labels" / split).exists()

    train_count = len(list((processed_dir / "images" / "train").glob("*.jpg")))
    val_count = len(list((processed_dir / "images" / "val").glob("*.jpg")))
    test_count = len(list((processed_dir / "images" / "test").glob("*.jpg")))
    assert train_count >= 1674
    assert val_count == 478
    assert test_count == 240
    print(f"  - Train={train_count}, Val={val_count}, Test={test_count}")
    print("  -> Dat")


def test_3_realtime_detection_and_tracking():
    print("\n[TEST 3] Phat hien khung hinh va theo doi doi tuong")
    detector = RealtimeHelmetDetector(
        weights_path=BEST_MODEL_PATH,
        conf_threshold=0.30,
        enable_tracking=True,
    )
    frame = np.ones((720, 1280, 3), dtype=np.uint8) * 128
    annotated, result = detector.process_frame(frame)
    assert annotated.shape == frame.shape
    for key in ("bike_count", "helmet_count", "no_helmet_count", "detections", "associated_riders"):
        assert key in result
    print("  -> Dat")


def test_4_violation_spatial_association():
    print("\n[TEST 4] Ghep vung dau voi xe va ngan ghi trung")
    rider = {
        "box": [200, 150, 450, 600],
        "class_id": 0,
        "class_name": "BikeWithRider",
        "confidence": 0.90,
        "track_id": 12,
    }
    no_helmet = {
        "box": [270, 160, 370, 280],
        "class_id": 1,
        "class_name": "NoHelmet",
        "confidence": 0.88,
    }
    isolated = {
        "box": [800, 300, 890, 400],
        "class_id": 1,
        "class_name": "NoHelmet",
        "confidence": 0.82,
    }

    associated, unassociated = SpatialAssociator.associate_heads_to_riders(
        [rider], [no_helmet, isolated]
    )
    assert len(associated) == 1
    assert associated[0]["has_violation"] is True
    assert len(unassociated) == 1

    registry = RiderTrackRegistry()
    assert registry.should_record_violation(track_id=12) is True
    assert registry.should_record_violation(track_id=12) is False
    print("  -> Dat")


def test_5_sqlite_database_and_history_export():
    print("\n[TEST 5] Luu lich su va xuat CSV")
    test_db_path = PROJECT_ROOT / "database" / "test_verify.db"
    export_path = PROJECT_ROOT / "database" / "test_export.csv"
    for path in (test_db_path, export_path):
        if path.exists():
            path.unlink()

    test_db = DatabaseManager(db_path=test_db_path)
    test_db.log_detection(
        class_name="NoHelmet",
        confidence=0.9123,
        source_type="uploaded_video",
        track_id=42,
        screenshot_path="alerts/sample.jpg",
        bike_count=1,
        no_helmet_count=1,
        bbox_coords="[270, 160, 370, 280]",
    )
    test_db.log_detection(
        class_name="Helmet",
        confidence=0.9542,
        source_type="uploaded_video",
        track_id=43,
        bike_count=1,
        helmet_count=1,
    )

    assert len(test_db.get_detections_df()) == 2
    assert len(test_db.get_detections_df(class_filter="NoHelmet")) == 1
    test_db.export_to_csv(export_path)
    assert len(pd.read_csv(export_path)) == 2

    for path in (test_db_path, export_path):
        if path.exists():
            path.unlink()
    print("  -> Dat")


def test_6_video_processing_pipeline():
    print("\n[TEST 6] Xu ly video mau")
    test_video = PROJECT_ROOT / "video_input" / "demo" / "test_clip.mp4"
    assert test_video.exists(), f"Khong tim thay video mau: {test_video}"

    capture = cv2.VideoCapture(str(test_video))
    detector = RealtimeHelmetDetector(
        weights_path=BEST_MODEL_PATH,
        conf_threshold=0.30,
        enable_tracking=True,
    )
    frames_tested = 0
    while capture.isOpened() and frames_tested < 5:
        ok, frame = capture.read()
        if not ok:
            break
        annotated, result = detector.process_frame(frame)
        assert annotated.shape == frame.shape
        assert "detections" in result
        frames_tested += 1
    capture.release()
    assert frames_tested > 0
    print(f"  - Da xu ly {frames_tested} frame")
    print("  -> Dat")


def main():
    print("=" * 68)
    print("FULL INTEGRATION TEST - HELMET DETECTION SYSTEM")
    print("=" * 68)
    started_at = time.time()

    test_1_model_and_class_mappings()
    test_2_dataset_preprocessing_and_integrity()
    test_3_realtime_detection_and_tracking()
    test_4_violation_spatial_association()
    test_5_sqlite_database_and_history_export()
    test_6_video_processing_pipeline()

    elapsed = time.time() - started_at
    print(f"\nALL 6 TEST SUITES PASSED IN {elapsed:.2f}s")


if __name__ == "__main__":
    main()
