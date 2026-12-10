"""Small, reproducible rider-level check on HELMET's raw frames and CSV labels.

This is not head-detection mAP or an independent model validation benchmark.
Motorcycle annotations describe occupants collectively, not individual heads.
"""

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.core.xu_ly_anh import RealtimeHelmetDetector


def match_riders(riders, labels, threshold=0.5):
    if not riders or not labels:
        return []
    overlaps = np.array(
        [
            [
                RealtimeHelmetDetector._box_iou(rider["box"], label["box"])
                for label in labels
            ]
            for rider in riders
        ]
    )
    overlaps[overlaps < threshold] = 0
    rows, columns = linear_sum_assignment(-overlaps)
    return [(int(i), int(j)) for i, j in zip(rows, columns) if overlaps[i, j] > 0]


def evaluate(args, roi_enabled):
    mode = "full_frame_plus_roi" if roi_enabled else "full_frame_only"
    reports = []
    for clip in args.clips:
        frames = sorted((args.frames_root / clip).glob("*.jpg"), key=lambda p: int(p.stem))
        if not frames:
            raise FileNotFoundError(f"No raw frames found for {clip}")
        by_frame = defaultdict(list)
        with zipfile.ZipFile(args.annotations) as archive:
            rows = csv.DictReader(
                io.TextIOWrapper(archive.open(f"annotation/{clip}.csv"), encoding="utf-8-sig")
            )
            for row in rows:
                x, y, w, h = (int(row[field]) for field in ("x", "y", "w", "h"))
                by_frame[int(row["frame_id"])].append(
                    {"box": [x, y, x + w, y + h], "violation": "NoHelmet" in row["label"]}
                )
        engine = RealtimeHelmetDetector(enable_head_roi=roi_enabled)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        counts = Counter()
        latencies = []
        for path in frames:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot decode {path}")
            annotated, result = engine.process_frame(image)
            riders = result["associated_riders"]
            labels = by_frame[int(path.stem)]
            pairs = match_riders(riders, labels)
            counts["frames"] += 1
            counts["gt_rider_frames"] += len(labels)
            counts["detected_rider_frames"] += len(riders)
            counts["matched_rider_frames"] += len(pairs)
            counts["unmatched_gt_rider_frames"] += len(labels) - len(pairs)
            counts["unmatched_detection_frames"] += len(riders) - len(pairs)
            for i, j in pairs:
                rider = riders[i]
                status = rider["compliance_status"].split()[0]
                if status in {"VIOLATION", "COMPLIANT"}:
                    correct = rider["has_violation"] == labels[j]["violation"]
                    counts["correct_decided_frames" if correct else "wrong_decided_frames"] += 1
                    if not correct:
                        counts["false_violation_frames" if rider["has_violation"] else "missed_violation_frames"] += 1
                else:
                    counts[status.lower() + "_matched_frames"] += 1
            for key in (
                "correct_decided_frames", "wrong_decided_frames",
                "pending_matched_frames", "unverified_matched_frames",
            ):
                counts.setdefault(key, 0)
            latencies.append(result["latency_ms"])
            if roi_enabled and path.stem in {"20", "50", "80"}:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(args.output.parent / f"{clip}_{path.stem}_roi.jpg"),
                    annotated,
                )
        report = {
            "clip": clip,
            "mode": mode,
            **dict(counts),
            "mean_ms": round(float(np.mean(latencies[5:])), 2),
            "p95_ms": round(float(np.percentile(latencies[5:], 95)), 2),
        }
        reports.append(report)
        print(json.dumps(report), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", default=["Yangon_II_13", "Yangon_II_27", "Yangon_II_39"])
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "helmet_pipeline_check.json")
    args = parser.parse_args()
    started = time.perf_counter()
    report = {
        "scope": "One-to-one motorcycle matching at IoU >= 0.5, numerically ordered raw frames. "
                 "Frame counts are NOT unique people. This is not head-level mAP or a held-out accuracy claim.",
        "results": evaluate(args, False) + evaluate(args, True),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
