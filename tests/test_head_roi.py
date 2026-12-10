from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from ultralytics.engine.results import Boxes

import src.core.detector as detection
from src.core.detector import RealtimeHelmetDetector
from src.core.temporal import TemporalTrackSmoother


def detector():
    engine = RealtimeHelmetDetector.__new__(RealtimeHelmetDetector)
    engine.model = Mock()
    engine.roi_model = Mock()
    engine.enable_tracking = False
    engine.enable_head_roi = True
    engine.rider_tracker = None
    engine.temporal_smoother = TemporalTrackSmoother()
    engine.conf_threshold = 0.4
    engine.iou_threshold = 0.45
    engine.device = "cpu"
    return engine


def prediction(rows, shape=(400, 400)):
    data = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    return SimpleNamespace(boxes=Boxes(data, shape))


def test_roi_maps_local_boxes_to_source_without_creating_tracking_ids():
    engine = detector()
    engine.roi_model.predict.return_value = [
        prediction([[30, 45, 60, 75, 0.8, 1]])
    ]
    rider = {"box": [100, 100, 200, 300]}

    heads = engine._detect_heads_in_rider_rois(
        np.zeros((400, 400, 3), dtype=np.uint8), [rider]
    )

    assert len(heads) == 1
    assert heads[0]["box"] == [120, 115, 150, 145]
    assert heads[0]["track_id"] is None
    assert heads[0]["source"] == "rider_roi"
    assert rider["head_scan_state"] == "rider_roi"


def test_roi_rejects_lower_body_and_outside_head_predictions():
    engine = detector()
    engine.roi_model.predict.return_value = [
        prediction(
            [
                    [20, 175, 60, 210, 0.8, 1],
                [150, 45, 180, 75, 0.9, 2],
            ]
        )
    ]
    rider = {"box": [100, 100, 200, 300]}

    heads = engine._detect_heads_in_rider_rois(
        np.zeros((400, 400, 3), dtype=np.uint8), [rider]
    )

    assert heads == []


def test_roi_failure_is_reported_without_inventing_head_evidence():
    engine = detector()
    engine.roi_model.predict.side_effect = RuntimeError("ROI unavailable")
    rider = {"box": [100, 100, 200, 300]}

    heads = engine._detect_heads_in_rider_rois(
        np.zeros((400, 400, 3), dtype=np.uint8), [rider]
    )

    assert heads == []
    assert rider["head_scan_state"] == "scan_failed"
    assert rider["head_scan_error"] == "ROI unavailable"


def test_overlapping_conflicting_heads_keep_stronger_prediction():
    heads = [
        {"box": [10, 10, 40, 40], "confidence": 0.5, "class_id": 2},
        {"box": [11, 11, 41, 41], "confidence": 0.9, "class_id": 1},
        {"box": [60, 10, 90, 40], "confidence": 0.7, "class_id": 2},
    ]

    result = RealtimeHelmetDetector._deduplicate_heads(heads)

    assert result == [heads[1], heads[2]]


def test_full_frame_heads_survive_without_tracker_ids_and_use_separate_threshold():
    engine = detector()
    engine.model.predict.return_value = [
        prediction(
            [
                [100, 100, 200, 300, 0.8, 0],
                [120, 110, 150, 140, 0.3, 1],
            ]
        )
    ]
    engine.roi_model.predict.return_value = [prediction([])]

    _, result = engine.process_frame(np.zeros((400, 400, 3), dtype=np.uint8))

    assert result["bike_count"] == 1
    assert result["no_helmet_count"] == 1
    assert len(result["associated_riders"][0]["heads"]) == 1
    assert result["associated_riders"][0]["has_violation"] is False


def test_roi_batch_is_bounded_to_four_riders():
    engine = detector()
    engine.model.predict.return_value = [
        prediction([[10 + i * 90, 50, 90 + i * 90, 250, 0.8, 0] for i in range(5)], (500, 600))
    ]
    engine.roi_model.predict.return_value = [prediction([]) for _ in range(4)]

    _, result = engine.process_frame(np.zeros((500, 600, 3), dtype=np.uint8))

    assert len(engine.roi_model.predict.call_args.kwargs["source"]) == 4
    assert sum(r["head_scan_state"] == "not_scanned" for r in result["associated_riders"]) == 1


@pytest.mark.parametrize("position", [(0, 0), (395, 395)])
def test_vietnamese_badge_is_nonblank_and_stays_within_frame(position):
    image = np.zeros((400, 400, 3), dtype=np.uint8)
    RealtimeHelmetDetector._draw_label_badge(
        image, "Xe #1 - Xác minh 2/4", *position, (0, 100, 200), (255, 255, 255)
    )
    assert image.any()

def test_default_badge_renderer_keeps_original_video_text_size(monkeypatch):
    font_loader = Mock()
    monkeypatch.setattr(detection, "_label_font", font_loader)
    image = np.zeros((800, 800, 3), dtype=np.uint8)

    RealtimeHelmetDetector._draw_label_badge(
        image, "Xe #1 - Khong mu", 10, 80, (0, 0, 255), (255, 255, 255)
    )

    assert image.any()
    font_loader.assert_not_called()

def test_large_badge_renderer_is_available_for_single_images(monkeypatch):
    font_loader = Mock(wraps=detection._label_font)
    monkeypatch.setattr(detection, "_label_font", font_loader)
    image = np.zeros((800, 800, 3), dtype=np.uint8)

    RealtimeHelmetDetector._draw_label_badge(
        image,
        "Xe may",
        10,
        80,
        (0, 0, 255),
        (255, 255, 255),
        large=True,
    )

    assert image.any()
    font_loader.assert_called_once_with(25)
