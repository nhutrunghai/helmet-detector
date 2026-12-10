import numpy as np
from types import SimpleNamespace

from src.core.detector import RealtimeHelmetDetector


def _tracker():
    from ultralytics.trackers.byte_tracker import BYTETracker

    return BYTETracker(
        SimpleNamespace(
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
            track_buffer=30,
            match_thresh=0.80,
            fuse_score=True,
        )
    )


def test_rider_tracker_assigns_id_without_tracking_head_boxes():
    detector = RealtimeHelmetDetector.__new__(RealtimeHelmetDetector)
    detector.enable_tracking = True
    detector.rider_tracker = _tracker()
    detector.conf_threshold = 0.40
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bikes = [
        {
            "box": [100, 80, 260, 360],
            "confidence": 0.90,
            "class_id": 0,
        }
    ]

    detector._assign_rider_track_ids(bikes, frame)

    assert bikes[0]["track_id"] is not None


def test_rider_tracker_ages_empty_frames_without_fabricating_a_detection():
    detector = RealtimeHelmetDetector.__new__(RealtimeHelmetDetector)
    detector.enable_tracking = True
    detector.rider_tracker = _tracker()
    detector.conf_threshold = 0.40
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    detector._assign_rider_track_ids(
        [{"box": [100, 80, 260, 360], "confidence": 0.90, "class_id": 0}],
        frame,
    )
    bikes = []

    detector._assign_rider_track_ids(bikes, frame)

    assert bikes == []
    assert detector.rider_tracker.frame_id == 2


def test_low_user_threshold_can_create_a_rider_id():
    detector = RealtimeHelmetDetector.__new__(RealtimeHelmetDetector)
    detector.enable_tracking = True
    detector.conf_threshold = 0.10
    detector.rider_tracker = _tracker()
    bikes = [{"box": [100, 80, 260, 360], "confidence": 0.15, "class_id": 0}]

    detector._assign_rider_track_ids(bikes, np.zeros((480, 640, 3), dtype=np.uint8))

    assert bikes[0]["track_id"] is not None
