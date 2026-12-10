# MỤC ĐÍCH TỔNG QUÁT: ỔN ĐỊNH KẾT QUẢ NHẬN DIỆN QUA NHIỀU KHUNG HÌNH VIDEO.
"""Ổn định kết quả nhận diện theo thời gian cho các đối tượng được theo dõi."""

from collections import defaultdict, deque
from typing import Any


class TemporalTrackSmoother:
    """Làm mượt kết luận và khung xe qua các frame gần nhau."""

    def __init__(
        self,
        history_size: int = 6,
        min_votes: int = 4,
        max_unobserved_frames: int = 12,
        box_alpha: float = 0.65,
    ):
        if not 1 <= min_votes <= history_size:
            raise ValueError("min_votes must be between 1 and history_size")
        self.history_size = history_size
        self.min_votes = min_votes
        self.max_unobserved_frames = max_unobserved_frames
        self.box_alpha = box_alpha
        self.frame_index = 0
        self.histories: dict[int, deque[str]] = defaultdict(
            lambda: deque(maxlen=history_size)
        )
        self.decisions: dict[int, str] = {}
        self.last_observed: dict[int, int] = {}
        self.boxes: dict[int, tuple[float, float, float, float]] = {}
        self.box_last_seen: dict[int, int] = {}

    def smooth_box(self, track_id: int | None, box: list[int]) -> list[int]:
        """Apply a light EMA to a track box to reduce detector jitter."""
        if track_id is None:
            return box

        current = tuple(float(value) for value in box)
        previous = self.boxes.get(track_id)
        if previous is not None:
            alpha = self.box_alpha
            current = tuple(
                alpha * value + (1.0 - alpha) * old
                for value, old in zip(current, previous)
            )

        self.boxes[track_id] = current
        self.box_last_seen[track_id] = self.frame_index
        return [round(value) for value in current]

    def stabilize_riders(self, riders: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Use a 4-of-6 vote and expose meaningful verification progress."""
        self.frame_index += 1

        for rider in riders:
            track_id = rider.get("track_id")
            if track_id is None:
                self._set_untracked_status(rider)
                continue

            track_id = int(track_id)
            heads = rider.get("heads", [])
            observed = None
            observed_confidence = None
            if any(head.get("class_id") == 1 for head in heads):
                observed = "violation"
                observed_confidence = max(
                    float(head.get("confidence", 0.0))
                    for head in heads
                    if head.get("class_id") == 1
                )
            elif any(head.get("class_id") == 2 for head in heads):
                observed = "compliant"
                observed_confidence = max(
                    float(head.get("confidence", 0.0))
                    for head in heads
                    if head.get("class_id") == 2
                )

            last_observed = self.last_observed.get(track_id)
            if (
                last_observed is not None
                and self.frame_index - last_observed > self.max_unobserved_frames
            ):
                self.histories.pop(track_id, None)
                self.decisions.pop(track_id, None)
                self.last_observed.pop(track_id, None)

            if observed:
                history = self.histories[track_id]
                history.append(observed)
                self.last_observed[track_id] = self.frame_index
                violation_votes = history.count("violation")
                compliant_votes = history.count("compliant")

                if violation_votes >= self.min_votes:
                    self.decisions[track_id] = "violation"
                elif compliant_votes >= self.min_votes:
                    self.decisions[track_id] = "compliant"

            decision = self.decisions.get(track_id)
            history = self.histories.get(track_id, ())
            violation_votes = history.count("violation")
            compliant_votes = history.count("compliant")
            verification_votes = max(violation_votes, compliant_votes)

            rider["head_observed"] = observed is not None
            rider["verification_votes"] = verification_votes
            rider["verification_required"] = self.min_votes
            rider["state_confidence"] = observed_confidence

            if decision == "violation":
                rider["has_violation"] = True
                rider["compliance_status"] = "VIOLATION (No Helmet)"
            elif decision == "compliant":
                rider["has_violation"] = False
                rider["compliance_status"] = "COMPLIANT (Helmet Verified)"
            elif observed:
                rider["has_violation"] = False
                rider["compliance_status"] = "PENDING (Temporal Confirmation)"
            else:
                rider["has_violation"] = False
                rider["compliance_status"] = "UNVERIFIED (No Head Detected)"

        stale_ids = [
            track_id
            for track_id, last_seen in self.last_observed.items()
            if self.frame_index - last_seen > self.max_unobserved_frames
        ]
        for track_id in stale_ids:
            self.histories.pop(track_id, None)
            self.decisions.pop(track_id, None)
            self.last_observed.pop(track_id, None)

        stale_boxes = [
            track_id
            for track_id, last_seen in self.box_last_seen.items()
            if self.frame_index - last_seen > self.max_unobserved_frames * 4
        ]
        for track_id in stale_boxes:
            self.boxes.pop(track_id, None)
            self.box_last_seen.pop(track_id, None)

        return riders

    def _set_untracked_status(self, rider: dict[str, Any]) -> None:
        """Avoid confirming violations from isolated frames without a stable ID."""
        heads = rider.get("heads", [])
        rider["head_observed"] = bool(heads)
        rider["verification_votes"] = 0
        rider["verification_required"] = self.min_votes
        rider["state_confidence"] = max(
            (float(head.get("confidence", 0.0)) for head in heads),
            default=None,
        )
        rider["has_violation"] = False
        rider["compliance_status"] = "UNVERIFIED (Tracker ID Unavailable)"
