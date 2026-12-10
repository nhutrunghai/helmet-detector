# MỤC ĐÍCH TỔNG QUÁT: ĐIỀU PHỐI CÁC TRANG STREAMLIT VÀ QUY TRÌNH PHÂN TÍCH.
"""Các trang Streamlit tiếng Việt cho theo dõi mũ, lịch sử và phân tích video."""

import hashlib
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import cv2
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ffmpeg_path():
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError(
            "Chưa có bộ mã hóa video. Hãy chạy "
            "`\\.venv\\Scripts\\python.exe -m pip install imageio-ffmpeg`."
        ) from error
    return imageio_ffmpeg.get_ffmpeg_exe()


def _transcode_to_browser_mp4(source_path: Path, target_path: Path):
    """Create an H.264/AAC MP4 that browser video elements can decode."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = target_path.with_name(
        f".{target_path.stem}.{uuid.uuid4().hex}.mp4"
    )
    command = [
        _ffmpeg_path(),
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(temporary_path),
    ]
    try:
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Chuyển mã video quá 10 phút. Hãy dùng video ngắn hơn.") from error
        if (
            completed.returncode != 0
            or not temporary_path.is_file()
            or temporary_path.stat().st_size == 0
        ):
            detail = completed.stderr.strip()[-1000:] or "Không có thông tin lỗi từ FFmpeg."
            raise RuntimeError(f"Không chuyển mã được video: {detail}")
        os.replace(temporary_path, target_path)
        return target_path
    finally:
        temporary_path.unlink(missing_ok=True)


def _browser_video_path(source_path: Path):
    """Return a cached browser-compatible copy without changing the source file."""
    source_path = Path(source_path)
    cap = cv2.VideoCapture(str(source_path))
    if cap.isOpened():
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))
        pixel_format = int(cap.get(cv2.CAP_PROP_CODEC_PIXEL_FORMAT))
        pixel_name = "".join(chr((pixel_format >> (8 * index)) & 0xFF) for index in range(4))
        cap.release()
        if (
            source_path.suffix.lower() == ".mp4"
            and codec.lower() in {"h264", "avc1"}
            and pixel_name == "I420"
        ):
            return source_path
    else:
        cap.release()

    stat = source_path.stat()
    cache_key = hashlib.sha256(
        f"{source_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode()
    ).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "helmet_detection_browser_videos"
    target_path = cache_dir / f"{source_path.stem}_{cache_key}.mp4"
    if target_path.is_file() and target_path.stat().st_size > 0:
        return target_path
    return _transcode_to_browser_mp4(source_path, target_path)


from src.config import BEST_MODEL_PATH
from src.storage.database import db
from src.core.mo_hinh_yolo import tao_bo_nhan_dien
from src.core.xu_ly_anh import xu_ly_mot_frame
from src.interface.translate import CLASS_LABELS, SOURCE_LABELS, localize_records
from src.core.ghep_dau_voi_xe import RiderTrackRegistry
from src.storage.luu_vi_pham import ViolationManager


def render_overview_page():
    """Render the project overview without aggregate statistics."""
    st.title("Tổng quan")
    st.caption("Hệ thống phân tích ảnh và video phát hiện tình trạng đội mũ bảo hiểm.")

    if BEST_MODEL_PATH.is_file():
        st.success("Mô hình YOLOv8 đã sẵn sàng.")
    else:
        st.error("Không tìm thấy mô hình `models/best.pt`.")
    st.caption(f"Tệp mô hình: `{BEST_MODEL_PATH}`")

    st.subheader("Các chức năng chính")
    st.markdown(
        "- **Phân tích video:** nhận diện xe, mũ và theo dõi xe qua nhiều khung hình.\n"
        "- **Phân tích ảnh:** nhận diện một ảnh tĩnh, không cần theo dõi qua thời gian.\n"
        "- **Lịch sử ghi nhận:** xem ảnh bằng chứng và các lần vi phạm đã lưu."
    )


def render_violation_history_page():
    """Render local history filters, export, table, and attached evidence."""
    st.title("Lịch sử ghi nhận")
    st.caption("Lọc các lượt phân tích đã ghi vào máy này.")

    search_column, class_column, source_column = st.columns([1.5, 1, 1])
    with search_column:
        search = st.text_input("Tìm theo thời gian, đối tượng hoặc đường dẫn")
    with class_column:
        class_filter = st.selectbox(
            "Đối tượng",
            list(CLASS_LABELS),
            format_func=lambda value: CLASS_LABELS[value],
        )
    with source_column:
        source_filter = st.selectbox(
            "Nguồn",
            list(SOURCE_LABELS),
            format_func=lambda value: SOURCE_LABELS[value],
        )

    records = db.get_detections_df(
        class_filter=class_filter,
        source_filter=source_filter,
        search_query=search,
        limit=100,
    )
    export_column, count_column = st.columns([1, 2])
    with export_column:
        st.download_button(
            "Tải bảng CSV",
            data=localize_records(records).to_csv(index=False).encode("utf-8-sig"),
            file_name="lich_su_mu_bao_hiem.csv",
            mime="text/csv",
        )
    with count_column:
        st.caption(f"Có {len(records)} bản ghi khớp bộ lọc.")

    if records.empty:
        st.info("Không có bản ghi phù hợp với bộ lọc.")
        return

    visible_columns = [
        "id",
        "timestamp",
        "class_name",
        "confidence",
        "track_id",
        "source_type",
        "screenshot_path",
    ]
    st.dataframe(
        localize_records(records[visible_columns]),
        use_container_width=True,
        hide_index=True,
    )
    evidence = records[
        records["screenshot_path"].notna() & (records["screenshot_path"] != "")
    ]
    if evidence.empty:
        return

    st.subheader("Ảnh ghi nhận")
    selected_id = st.selectbox("Chọn mã bản ghi", evidence["id"].tolist())
    selected = evidence[evidence["id"] == selected_id].iloc[0]
    evidence_path = Path(selected["screenshot_path"])
    image_column, details_column = st.columns([1.5, 1])
    with image_column:
        if evidence_path.is_file():
            st.image(
                str(evidence_path),
                caption=(
                    f"{CLASS_LABELS.get(selected['class_name'], selected['class_name'])}"
                    f" · {selected['timestamp']}"
                ),
                use_container_width=True,
            )
        else:
            st.warning("Ảnh này được ghi trên máy khác hoặc không còn tồn tại.")
    with details_column:
        st.markdown(
            f"""#### Chi tiết bản ghi {selected_id}
            - **Thời gian:** `{selected['timestamp']}`
            - **Đối tượng:** {CLASS_LABELS.get(selected['class_name'], selected['class_name'])}
            - **Độ tin cậy:** `{selected['confidence']:.1%}`
            - **Mã theo dõi:** `{selected['track_id']}`
            - **Nguồn:** {SOURCE_LABELS.get(selected['source_type'], selected['source_type'])}
            """
        )



def render_video_detection_page():
    """Render video source selection and the full tracking pipeline."""
    st.title("Phân tích video")
    st.caption(
        "Chọn video giao thông mẫu hoặc tải video từ máy. "
        "Đầu ra có khung nhận diện và mã theo dõi."
    )

    sample_root = PROJECT_ROOT / "video_input"
    sample_descriptions = {
        "cctv_xe_may_thua_01.mp4": "Camera cố định, xe máy thưa · 6 giây",
        "cctv_xe_may_thua_02.mp4": "CCTV ngã tư, xe máy thưa · 5 giây",
        "cctv_xe_may_vua_01.mp4": "Camera cố định, xe máy mức vừa · 6 giây",
    }
    source = st.radio(
        "Nguồn video",
        ["Video mẫu", "Tải video từ máy"],
        horizontal=True,
    )
    video_path = None
    video_name = None

    if source == "Video mẫu":
        available = {
            name: sample_root / name
            for name in sorted(
                path.name for path in sample_root.glob("*.mp4") if path.is_file()
            )
        }
        if not available:
            st.info("Chưa có video mẫu. Hãy chọn mục “Tải video từ máy”.")
            return
        selected_name = st.selectbox(
            "Chọn video",
            list(available),
            format_func=lambda name: sample_descriptions.get(name, name),
        )
        video_path = available[selected_name]
        video_name = selected_name
    else:
        upload = st.file_uploader(
            "Tệp video",
            type=["mp4", "avi", "mov", "mkv"],
            help="Chọn video MP4, AVI, MOV hoặc MKV.",
        )
        if upload is None:
            return
        video_name = Path(upload.name).name
        content = upload.getvalue()
        upload_hash = hashlib.sha256(content).hexdigest()[:16]
        upload_dir = Path(tempfile.gettempdir()) / "helmet_detection_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        video_path = upload_dir / f"{upload_hash}{Path(video_name).suffix.lower()}"
        if not video_path.is_file():
            video_path.write_bytes(content)

    try:
        with st.spinner("Đang chuẩn bị video để phát trên web..."):
            browser_video_path = _browser_video_path(video_path)
    except (OSError, RuntimeError) as error:
        st.error(f"Không thể chuẩn hóa video để phát trên web: {error}")
        return

    properties = _video_properties(video_path)
    analysis_video_path = video_path
    if properties is None:
        analysis_video_path = browser_video_path
        properties = _video_properties(analysis_video_path)
    if properties is None:
        st.error("Không đọc được video. Thử tệp MP4 hoặc kiểm tra lại tệp.")
        return
    total_frames, source_fps, width, height = properties
    duration = total_frames / source_fps if source_fps else 0
    st.caption(
        f"{video_name} · {width} × {height} · "
        f"{total_frames:,} khung hình · {duration:.1f} giây"
    )
    with st.container(key="video_comparison"):
        source_column, preview_column = st.columns(2, gap="medium")
        with source_column:
            st.subheader("Video gốc")
            st.video(str(browser_video_path), format="video/mp4")
        with preview_column:
            st.subheader("Khung đang phân tích")
            preview = st.empty()
            preview.markdown(
                '<div class="video-preview-empty" '
                f'style="aspect-ratio: {width} / {height};">'
                "Chưa phân tích</div>",
                unsafe_allow_html=True,
            )
            progress_placeholder = st.empty()
    if video_name == "01_repo2_test_clip.mp4":
        st.info("Video này ghép từ ảnh tĩnh; dùng hai video đường phố để thử theo dõi đối tượng.")

    confidence_column, action_column = st.columns([1, 1])
    with confidence_column:
        confidence = st.slider(
            "Ngưỡng xe/người",
            min_value=0.10,
            max_value=0.95,
            value=0.40,
            step=0.05,
            help="Ngưỡng tối thiểu cho xe và người lái. Vùng mũ dùng ngưỡng riêng để hạn chế bỏ sót vật thể nhỏ.",
        )
    with action_column:
        st.write("")
        analyze = st.button("Phân tích video", type="primary", use_container_width=True)
    if analyze:
        _analyze_video(
            video_path=analysis_video_path,
            video_name=video_name,
            total_frames=total_frames,
            source_fps=source_fps,
            confidence=confidence,
            preview=preview,
            progress_placeholder=progress_placeholder,
        )


def _video_properties(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None
    properties = (
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        cap.get(cv2.CAP_PROP_FPS) or 25.0,
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return properties if properties[0] > 0 and properties[2] > 0 else None


def _analyze_video(
    video_path,
    video_name,
    total_frames,
    source_fps,
    confidence,
    preview,
    progress_placeholder,
):
    if not BEST_MODEL_PATH.is_file():
        st.error("Không tìm thấy mô hình `models/best.pt`.")
        return

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_name = f"{Path(video_name).stem}_da_phan_tich.mp4"
    output_path = output_dir / result_name
    raw_output_path = output_dir / f"{Path(video_name).stem}_da_phan_tich_raw.mp4"
    detector = tao_bo_nhan_dien(confidence=confidence, theo_doi=True)
    violation_mgr = ViolationManager()
    track_registry = RiderTrackRegistry()
    progress = progress_placeholder.progress(0, text="Đang chuẩn bị video...")
    cap = cv2.VideoCapture(str(video_path))
    writer = None
    processed_count = 0
    helmet_observations = 0
    unique_violators = 0
    highest_bike_count = 0

    try:
        if not cap.isOpened():
            st.error("Không mở lại được video để phân tích.")
            return
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(raw_output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps,
            (width, height),
        )
        if not writer.isOpened():
            st.error("Không tạo được video đầu ra.")
            return

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            processed_count += 1
            annotated, results = xu_ly_mot_frame(frame, detector)
            highest_bike_count = max(highest_bike_count, results["bike_count"])
            helmet_observations += results["helmet_count"]
            unique_violators += _record_video_violations(
                annotated,
                results,
                track_registry,
                violation_mgr,
            )
            output_frame = detector.draw_telemetry_hud(
                annotated,
                results,
                fps=source_fps,
                conf_threshold=confidence,
            )
            writer.write(output_frame)
            if processed_count % 10 == 0 or processed_count == total_frames:
                complete = min(1.0, processed_count / total_frames)
                progress.progress(
                    complete,
                    text=f"Đang phân tích · {processed_count:,}/{total_frames:,} khung hình",
                )
                preview.image(
                    cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True,
                )
    except Exception as error:
        st.error(f"Không thể phân tích video: {error}")
        return
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if (
        processed_count == 0
        or not raw_output_path.is_file()
        or raw_output_path.stat().st_size == 0
    ):
        st.error("Không tạo được kết quả. Hãy thử một video khác.")
        return

    try:
        progress.progress(1.0, text="Đang xuất video để phát trên web...")
        _transcode_to_browser_mp4(raw_output_path, output_path)
    except (OSError, RuntimeError) as error:
        st.error(
            f"Đã phân tích nhưng không tạo được video phát trên web: {error}. "
            f"Video gốc vẫn còn tại {raw_output_path}."
        )
        return
    raw_output_path.unlink(missing_ok=True)

    progress.progress(1.0, text="Phân tích xong.")
    st.success(f"Đã phân tích {processed_count:,} khung hình.")
    bike_column, helmet_column, violation_column = st.columns(3)
    bike_column.metric(
        "Xe máy và người lái",
        highest_bike_count,
        help="Số lượng cao nhất trong một khung hình.",
    )
    helmet_column.metric("Lượt có mũ", helmet_observations)
    violation_column.metric("Người được ghép với nhãn không mũ", unique_violators)
    st.caption(
        "Lượt có mũ có thể tính cùng một người ở nhiều khung hình. "
        "Kết quả dùng cho học tập, không phải bằng chứng xử phạt."
    )
    with st.container(key="video_result"):
        st.subheader("Video có khung nhận diện")
        st.video(str(output_path), format="video/mp4")
        st.download_button(
            "Tải video kết quả",
            data=output_path.read_bytes(),
            file_name=result_name,
            mime="video/mp4",
            on_click="ignore",
        )


def _record_video_violations(annotated, results, track_registry, violation_mgr):
    if not results["violation"]:
        return 0

    new_violations = 0
    for rider in results.get("associated_riders", []):
        if not rider.get("has_violation", False):
            continue
        no_helmet = next(
            (head for head in rider["heads"] if head["class_id"] == 1),
            None,
        )
        if no_helmet is None:
            continue
        track_id = rider.get("track_id")
        if not track_registry.should_record_violation(track_id):
            continue
        confidence = no_helmet["confidence"]
        bbox = no_helmet["box"]
        record = violation_mgr.record_violation(
            frame=annotated,
            confidence=confidence,
            track_id=track_id,
            association_status=f"Đã ghép với người lái #{track_id}",
            bbox=bbox,
            bike_count=results["bike_count"],
            no_helmet_count=results["no_helmet_count"],
            source_type="uploaded_video",
        )
        new_violations += 1
    return new_violations

