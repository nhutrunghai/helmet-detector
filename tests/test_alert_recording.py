from src.interface import dashboard
from src.core.tracking import RiderTrackRegistry


class FakeViolationManager:
    def __init__(self):
        self.records = []

    def record_violation(self, **kwargs):
        self.records.append(kwargs)


def _results(heads):
    return {
        "associated_riders": [
            {
                "track_id": 17,
                "has_violation": True,
                "heads": heads,
            }
        ],
        "bike_count": 1,
        "no_helmet_count": 1 if heads else 0,
        "violation": True,
    }


def test_dashboard_video_recorder_waits_for_current_evidence():
    registry = RiderTrackRegistry()
    manager = FakeViolationManager()
    head = {"class_id": 1, "confidence": 0.88, "box": [10, 20, 30, 40]}

    missing = _results([])
    observed = _results([head])
    assert dashboard._record_video_violations(None, missing, registry, manager) == 0
    assert registry.recorded_track_ids == set()
    assert dashboard._record_video_violations(None, observed, registry, manager) == 1
    assert dashboard._record_video_violations(None, observed, registry, manager) == 0
    assert len(manager.records) == 1
