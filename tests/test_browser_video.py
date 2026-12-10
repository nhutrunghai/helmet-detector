import pytest
import cv2
import numpy as np

from src.interface.dashboard import _browser_video_path, _transcode_to_browser_mp4


def _write_video(video_path, codec="mp4v"):
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*codec),
        10.0,
        (64, 48),
    )
    assert writer.isOpened()
    for intensity in (20, 120, 220):
        writer.write(np.full((48, 64, 3), intensity, dtype=np.uint8))
    writer.release()


def _codec_name(video_path):
    capture = cv2.VideoCapture(str(video_path))
    try:
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        return "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))
    finally:
        capture.release()


def test_browser_transcode_creates_h264_mp4(tmp_path):
    source = tmp_path / "opencv_output.mp4"
    _write_video(source)

    browser_mp4 = tmp_path / "browser_ready.mp4"
    _transcode_to_browser_mp4(source, browser_mp4)

    assert browser_mp4.is_file()
    assert browser_mp4.stat().st_size > 0
    assert _codec_name(browser_mp4).lower() in {"h264", "avc1"}


def test_browser_video_keeps_an_h264_mp4_source(tmp_path):
    source = tmp_path / "source.mp4"
    raw_source = tmp_path / "raw.mp4"
    _write_video(raw_source)
    _transcode_to_browser_mp4(raw_source, source)

    assert _browser_video_path(source) == source


def test_failed_transcode_keeps_previous_browser_video(tmp_path):
    invalid_source = tmp_path / "invalid.mp4"
    invalid_source.write_bytes(b"not a video")
    target = tmp_path / "browser_ready.mp4"
    previous_result = b"previous working output"
    target.write_bytes(previous_result)

    with pytest.raises(RuntimeError, match="Không chuyển mã được video"):
        _transcode_to_browser_mp4(invalid_source, target)

    assert target.read_bytes() == previous_result
    assert list(tmp_path.glob(".browser_ready.*.mp4")) == []
