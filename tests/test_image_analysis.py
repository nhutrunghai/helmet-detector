from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.core import image_analysis
from src.core.detector import RealtimeHelmetDetector
from src.core.temporal import TemporalTrackSmoother


def image_bytes(mode="RGB", color=(200, 30, 10), format="PNG", **kwargs):
    output = BytesIO()
    Image.new(mode, (120, 80), color).save(output, format=format, **kwargs)
    return output.getvalue()


@pytest.mark.parametrize("format", ["JPEG", "PNG", "WEBP"])
def test_decodes_supported_formats_to_bgr(format):
    image = image_analysis.decode_uploaded_image(image_bytes(format=format))
    assert image.shape == (80, 120, 3)
    assert image.dtype == np.uint8
    np.testing.assert_allclose(image[0, 0], [10, 30, 200], atol=3)


def test_grayscale_and_transparent_images():
    gray = image_analysis.decode_uploaded_image(image_bytes("L", 90))
    assert gray.shape == (80, 120, 3)
    assert np.all(gray == 90)
    transparent = image_analysis.decode_uploaded_image(image_bytes("RGBA", (0, 0, 0, 0)))
    assert np.all(transparent == 255)


def test_respects_exif_rotation():
    exif = Image.Exif()
    exif[274] = 6
    image = image_analysis.decode_uploaded_image(image_bytes(format="JPEG", exif=exif))
    assert image.shape == (120, 80, 3)


@pytest.mark.parametrize("content", [b"", b"not an image", image_bytes(format="GIF")])
def test_rejects_empty_corrupt_and_unsupported_images(content):
    with pytest.raises(ValueError):
        image_analysis.decode_uploaded_image(content)


def test_rejects_byte_and_pixel_limits(monkeypatch):
    content = image_bytes()
    monkeypatch.setattr(image_analysis, "MAX_IMAGE_BYTES", 10)
    with pytest.raises(ValueError):
        image_analysis.decode_uploaded_image(content)
    monkeypatch.setattr(image_analysis, "MAX_IMAGE_BYTES", len(content))
    monkeypatch.setattr(image_analysis, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(ValueError):
        image_analysis.decode_uploaded_image(content)


def test_rejects_animated_webp():
    output = BytesIO()
    Image.new("RGB", (120, 80), "red").save(
        output, format="WEBP", save_all=True,
        append_images=[Image.new("RGB", (120, 80), "blue")], duration=100, loop=0,
    )
    with pytest.raises(ValueError):
        image_analysis.decode_uploaded_image(output.getvalue())


def make_detector(monkeypatch, head_class=1, include_bike=True):
    boxes = []
    if include_bike:
        boxes.append(SimpleNamespace(
            xyxy=np.array([[40, 30, 240, 280]]),
            conf=np.array([0.9]), cls=np.array([0]),
        ))
    if head_class is not None:
        boxes.append(SimpleNamespace(
            xyxy=np.array([[90, 40, 150, 100]]),
            conf=np.array([0.85]), cls=np.array([head_class]),
        ))

    def load(detector, weights):
        detector.model = SimpleNamespace(predict=Mock(return_value=[
            SimpleNamespace(boxes=boxes),
        ]))
        detector.temporal_smoother = TemporalTrackSmoother()

    monkeypatch.setattr(RealtimeHelmetDetector, "_load_custom_model", load)
    detector = RealtimeHelmetDetector(enable_tracking=False, enable_head_roi=False)
    detector._assign_rider_track_ids = Mock()
    return detector


@pytest.mark.parametrize(
    "head_class, expected", [(1, "VIOLATION"), (2, "COMPLIANT"), (None, "UNVERIFIED")]
)
def test_image_uses_spatial_status_without_tracker_or_temporal_votes(monkeypatch, head_class, expected):
    detector = make_detector(monkeypatch, head_class)
    annotated, result = detector.process_frame(
        np.zeros((320, 320, 3), np.uint8), single_image=True,
    )
    assert annotated.shape == (320, 320, 3)
    assert result["associated_riders"][0]["compliance_status"].startswith(expected)
    assert result["associated_riders"][0]["track_id"] is None
    assert result["pending_count"] == 0
    assert result["violation"] == (head_class == 1)
    assert detector.temporal_smoother.frame_index == 0
    detector._assign_rider_track_ids.assert_not_called()


@pytest.mark.parametrize(("single_image", "expected_large"), [(True, True), (False, False)])
def test_badge_size_is_selected_by_input_mode(monkeypatch, single_image, expected_large):
    detector = make_detector(monkeypatch)
    draw_badge = Mock()
    monkeypatch.setattr(
        RealtimeHelmetDetector,
        "_draw_label_badge",
        staticmethod(draw_badge),
    )

    detector.process_frame(
        np.zeros((320, 320, 3), np.uint8),
        single_image=single_image,
    )

    assert draw_badge.call_count >= 1
    assert all(
        call.kwargs["large"] is expected_large
        for call in draw_badge.call_args_list
    )

def test_unassociated_head_does_not_create_rider_violation(monkeypatch):
    detector = make_detector(monkeypatch, include_bike=False)
    _, result = detector.process_frame(np.zeros((320, 320, 3), np.uint8), single_image=True)
    assert result["no_helmet_count"] == 1
    assert len(result["unassociated_heads"]) == 1
    assert result["violation"] is False


def test_video_still_requires_four_votes_and_does_not_reuse_image_decision(monkeypatch):
    detector = make_detector(monkeypatch)
    detector._assign_rider_track_ids.side_effect = (
        lambda bikes, frame: [bike.update(track_id=7) for bike in bikes]
    )
    frame = np.zeros((320, 320, 3), np.uint8)
    detector.process_frame(frame, single_image=True)
    for _ in range(3):
        _, result = detector.process_frame(frame)
        assert result["violation"] is False
        assert result["pending_count"] == 1
    _, result = detector.process_frame(frame)
    assert result["violation"] is True


def test_analysis_outputs_decodable_png_and_uses_image_mode(monkeypatch, tmp_path):
    weights = tmp_path / "best.pt"
    weights.touch()
    monkeypatch.setattr(image_analysis, "BEST_MODEL_PATH", weights)
    detector = make_detector(monkeypatch)
    factory = Mock(return_value=detector)
    monkeypatch.setattr(image_analysis, "RealtimeHelmetDetector", factory)
    result = image_analysis.analyze_image(np.zeros((320, 320, 3), np.uint8), 0.55)
    factory.assert_called_once_with(weights_path=weights, conf_threshold=0.55, enable_tracking=False)
    decoded = cv2.imdecode(np.frombuffer(result["image_bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (320, 320, 3)
    assert result["results"]["no_helmet_count"] == 1


def test_missing_model_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(image_analysis, "BEST_MODEL_PATH", tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        image_analysis.analyze_image(np.zeros((80, 120, 3), np.uint8), 0.4)


@pytest.fixture
def image_page(monkeypatch, tmp_path):
    uploaded = BytesIO(image_bytes())
    uploaded.name = "sample.png"
    upload_mock = Mock(return_value=uploaded)
    monkeypatch.setattr(image_analysis.st, "file_uploader", upload_mock)
    weights = tmp_path / "best.pt"
    weights.touch()
    monkeypatch.setattr(image_analysis, "BEST_MODEL_PATH", weights)
    analysis_mock = Mock(return_value={
        "image_bytes": image_bytes(),
        "results": {"bike_count": 0, "helmet_count": 0, "no_helmet_count": 0, "boxes": []},
    })
    monkeypatch.setattr(image_analysis, "analyze_image", analysis_mock)
    app = AppTest.from_string(
        "from src.core.image_analysis import render_image_detection_page\n"
        "render_image_detection_page()\n",
        default_timeout=15,
    ).run()
    assert not app.exception
    return app, upload_mock, analysis_mock


def test_result_survives_rerun_but_is_cleared_on_threshold_change(image_page):
    app, _, analysis = image_page
    app.button(key="image_detection_analyze").click().run()
    assert not app.exception
    assert len(app.metric) == 3
    app.run()
    assert len(app.metric) == 3
    assert analysis.call_count == 1
    app.slider(key="image_detection_confidence").set_value(0.6).run()
    assert len(app.metric) == 0
    assert analysis.call_count == 1


@pytest.mark.parametrize("change", ["clear", "replace", "invalid"])
def test_input_change_clears_previous_result(image_page, change):
    app, upload, _ = image_page
    app.button(key="image_detection_analyze").click().run()
    if change == "clear":
        upload.return_value = None
    else:
        uploaded = BytesIO(image_bytes(color=(0, 0, 0)) if change == "replace" else b"bad")
        uploaded.name = "other.png"
        upload.return_value = uploaded
    app.run()
    assert not app.exception
    assert len(app.metric) == 0
    if change == "invalid":
        assert len(app.error) == 1


def test_analysis_error_clears_old_result(image_page):
    app, _, analysis = image_page
    app.button(key="image_detection_analyze").click().run()
    analysis.side_effect = RuntimeError("inference unavailable")
    app.button(key="image_detection_analyze").click().run()
    assert not app.exception
    assert len(app.metric) == 0
    assert "inference unavailable" in app.error[0].value
