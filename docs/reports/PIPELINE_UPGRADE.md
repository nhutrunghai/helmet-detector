# Helmet pipeline upgrade - 2026-11-17

## Implementation

- Existing `models/best.pt` weights are unchanged; no model was trained here.
- Full-frame YOLO prediction retains head candidates independently of tracking.
- ByteTrack only receives BikeWithRider detections.
- Helmet/NoHelmet use confidence 0.25 on full frames and 0.30 on rider crops.
- Up to four sufficiently large rider regions are rescanned per frame.
- Crops cover the upper 65% of the rider box with side/top padding.
- Head boxes are mapped back, geometrically associated and deduplicated.
- Temporal decisions require four matching observations within the last six
  head observations. Gaps expire after 12 processed frames without head evidence.
- Missing heads are UNVERIFIED, not perpetual temporal PENDING.
- A rider with no tracking ID cannot create a confirmed violation.
- Alert recording requires a current NoHelmet head and deduplicates by rider ID.
- Live inference retains input up to 1920 pixels wide. Display output is capped
  at 960 pixels wide and JPEG quality 72 after inference.
- The live UI refreshes up to about 6.7 times per second and displays frames
  through Streamlit's image handler instead of embedding Base64 in HTML.
- Vietnamese frame labels use a cached TrueType font, not OpenCV Hershey text.
- The live Start button is re-enabled after completion, stop or error.

## Reproduce

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m compileall -q src tests scripts
.\.venv\Scripts\python.exe test_dashboard_backend.py
.\.venv\Scripts\python.exe scripts\evaluate_helmet_pipeline.py --frames-root E:\HELMET_Myanmar\raw\part_7\part_7 --annotations E:\HELMET_Myanmar\archives\annotation.zip
```

The evaluation script reads raw JPEGs in numeric frame order and matches
motorcycles one-to-one to ground truth at IoU >= 0.5. It compares the current
pipeline with ROI disabled/enabled, not the unmodified upstream repository.
It does not write violations to the application database.

## Small-sample evaluation

Clips: Yangon_II_13, Yangon_II_27, Yangon_II_39, 100 frames each.
Detailed machine-readable output: `helmet_pipeline_check.json`.

| Metric (motorcycle-frame observations) | Full frame only | Full frame + ROI |
| --- | ---: | ---: |
| Ground-truth observations | 1055 | 1055 |
| Matched detections | 323 | 323 |
| Correct decided observations among matches | 26 | 221 |
| Wrong decided observations among matches | 85 | 4 |
| Pending among matches | 26 | 40 |
| Unverified among matches | 186 | 58 |
| Unmatched ground-truth observations | 732 | 732 |
| Unmatched detections | 36 | 36 |

These are frame observations, not unique people. The large number of missed
motorcycles is deliberately reported. The results are not head-level mAP,
overall accuracy, a representative held-out benchmark or evidence of safe
deployment. Successive frames are correlated, only three selected clips were
used, and the original checkpoint's training data overlap has not been verified.

The CSV labels describe all occupants of a motorcycle; their boxes are NOT
individual head annotations suitable for direct head-detector training.
Recognizing one helmet does not certify that every occupant wears a helmet.

Additional ROI inference costs time. Reported latency excludes model loading and
does not include camera capture, web transport or display. No 30 FPS guarantee
is made. Production use still needs camera-specific labeled evaluation and
likely fine-tuning with actual head boxes.

## Operational checks

- Automated temporal, rider-tracking, ROI, label-rendering and alert tests.
- Existing database/chart/backend smoke test.
- Live worker: source opens, produces JPEG frames and stops its thread cleanly;
  this test runs with violation recording disabled.
- Browser: video simulation starts, reaches completion and can start again.
- Physical webcam hardware and live RTSP traffic cameras were not tested.
