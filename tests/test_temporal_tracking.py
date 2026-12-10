from src.core.temporal import TemporalTrackSmoother


def rider(track_id=7, class_id=1):
    heads = [] if class_id is None else [{"class_id": class_id}]
    return {
        "track_id": track_id,
        "heads": heads,
        "has_violation": class_id == 1,
        "compliance_status": "VIOLATION" if class_id == 1 else "COMPLIANT",
    }


def test_violation_requires_four_of_six_observations():
    smoother = TemporalTrackSmoother()

    for _ in range(3):
        current = rider()
        smoother.stabilize_riders([current])
        assert current["has_violation"] is False
        assert current["compliance_status"].startswith("PENDING")

    current = rider()
    smoother.stabilize_riders([current])
    assert current["has_violation"] is True
    assert current["compliance_status"].startswith("VIOLATION")


def test_decision_resists_one_frame_classification_flip():
    smoother = TemporalTrackSmoother()

    for _ in range(4):
        current = rider(class_id=1)
        smoother.stabilize_riders([current])

    current = rider(class_id=2)
    smoother.stabilize_riders([current])
    assert current["has_violation"] is True
    assert current["compliance_status"].startswith("VIOLATION")


def test_old_track_decision_expires_after_missing_head_observations():
    smoother = TemporalTrackSmoother(max_unobserved_frames=3)
    for _ in range(4):
        smoother.stabilize_riders([rider()])

    for _ in range(5):
        current = rider(class_id=None)
        smoother.stabilize_riders([current])

    current = rider(class_id=None)
    smoother.stabilize_riders([current])
    assert current["has_violation"] is False
    assert current["compliance_status"].startswith("UNVERIFIED")


def test_missing_head_is_not_reported_as_temporal_verification():
    smoother = TemporalTrackSmoother()
    current = rider(class_id=None)

    smoother.stabilize_riders([current])

    assert current["head_observed"] is False
    assert current["verification_votes"] == 0
    assert current["compliance_status"].startswith("UNVERIFIED")


def test_pending_status_reports_vote_progress():
    smoother = TemporalTrackSmoother()

    for _ in range(2):
        current = rider(class_id=1)
        smoother.stabilize_riders([current])

    assert current["compliance_status"].startswith("PENDING")
    assert current["verification_votes"] == 2
    assert current["verification_required"] == 4


def test_tracked_boxes_use_light_exponential_smoothing():
    smoother = TemporalTrackSmoother(box_alpha=0.5)
    assert smoother.smooth_box(5, [0, 0, 100, 100]) == [0, 0, 100, 100]
    assert smoother.smooth_box(5, [20, 20, 120, 120]) == [10, 10, 110, 110]
    assert smoother.smooth_box(None, [20, 20, 120, 120]) == [20, 20, 120, 120]


def test_missing_tracker_id_cannot_confirm_a_single_frame_violation():
    smoother = TemporalTrackSmoother()
    current = rider(track_id=None, class_id=1)

    smoother.stabilize_riders([current])

    assert current["has_violation"] is False
    assert current["verification_votes"] == 0
    assert current["compliance_status"].startswith("UNVERIFIED")
