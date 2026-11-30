import math
import queue
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
import onnxruntime as ort
import streamlit as st

from src.detector import YOLOv8OnnxDetector, get_static_input_size
from src.pipeline import iter_tracked_frames
from src.tracker import SortTracker

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"

# Detection mode presets: (model_file, input_size, conf, iou, threads, description)
DETECTION_MODES: dict[str, dict[str, Any]] = {
    "Balanced (YOLO26n 640)": {
        "model": "yolo26n.onnx",
        "input_size": 640,
        "conf": 0.25,
        "iou": 0.50,
        "threads": 2,
        "desc": "Best speed/accuracy trade-off (~11 FPS, mAP50≈0.49).",
    },
    "Accuracy (YOLO26n 768)": {
        "model": "yolo26n.onnx",
        "input_size": 768,
        "conf": 0.25,
        "iou": 0.50,
        "threads": None,
        "desc": "Higher resolution for small objects (~8 FPS, mAP50≈0.50).",
    },
    "High Accuracy (YOLOv8s 640)": {
        "model": "yolov8s.onnx",
        "input_size": 640,
        "conf": 0.25,
        "iou": 0.50,
        "threads": None,
        "desc": "Larger model, highest detection accuracy (~3.5 FPS, mAP50≈0.66).",
    },
    "Legacy (YOLOv8n 640)": {
        "model": "yolov8n.onnx",
        "input_size": 640,
        "conf": 0.25,
        "iou": 0.50,
        "threads": None,
        "desc": "Original baseline model (~8 FPS, mAP50≈0.46).",
    },
}


def _resolve_model_path(model_filename: str) -> Path | None:
    path = MODELS_DIR / model_filename
    return path if path.is_file() else None


def _available_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    return sorted(p.name for p in MODELS_DIR.glob("*.onnx") if p.is_file())


@st.cache_resource
def _load_onnx_session(
    model_path_str: str,
    mtime_ns: int,
    intra_op_num_threads: int | None,
) -> ort.InferenceSession:
    """Load and cache an ONNX Runtime CPU session keyed by file path, mtime, and thread count."""
    _ = mtime_ns  # Used in cache key to invalidate when model file changes on disk.
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_num_threads is not None:
        sess_options.intra_op_num_threads = intra_op_num_threads
    return ort.InferenceSession(
        model_path_str,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )


def _get_cached_session(
    model_path: Path,
    intra_op_num_threads: int | None = None,
) -> ort.InferenceSession:
    mtime_ns = model_path.stat().st_mtime_ns
    return _load_onnx_session(str(model_path), mtime_ns, intra_op_num_threads)


def _get_model_static_size(
    model_path: Path,
    intra_op_num_threads: int | None = None,
) -> tuple[int, int] | None:
    sess = _get_cached_session(model_path, intra_op_num_threads=intra_op_num_threads)
    return get_static_input_size(sess)


def _cleanup_temp_file(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


class VideoProcessingWorker:
    """Background worker that streams tracked frames into a bounded queue with cancellation."""

    def __init__(
        self,
        source: int | Path | None,
        detector: YOLOv8OnnxDetector,
        tracker: SortTracker,
        *,
        max_frames: int | None = None,
        upload_bytes: bytes | None = None,
        upload_suffix: str = ".mp4",
        queue_size: int = 2,
    ) -> None:
        if not isinstance(queue_size, int) or isinstance(queue_size, bool) or queue_size <= 0:
            raise ValueError("queue_size must be a positive integer.")
        if not isinstance(max_frames, int) and max_frames is not None:
            raise TypeError("max_frames must be an integer or None.")
        if max_frames is not None and max_frames < 0:
            raise ValueError("max_frames must be non-negative or None.")

        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.max_frames = max_frames
        self.upload_bytes = upload_bytes
        self.upload_suffix = upload_suffix
        self.stop_event = threading.Event()
        self.frame_queue: queue.Queue[tuple[Any, int, float]] = queue.Queue(maxsize=queue_size)
        self.state = "CREATED"
        self.stop_timeout: float | None = None
        self._thread: threading.Thread | None = None
        self._state_lock = threading.RLock()
        self.error: str | None = None
        self.finished = False
        self.frames_processed = 0
        self._temp_path: Path | None = None

    def start(self) -> None:
        with self._state_lock:
            if self.state != "CREATED":
                return
            self.state = "RUNNING"
            self._thread = threading.Thread(target=self._run, daemon=True)
            thread = self._thread
        thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be a finite non-negative number.")

        with self._state_lock:
            if self.state in {"CREATED", "FINISHED", "FAILED"}:
                return
            self.state = "STOPPING"
            self.stop_timeout = timeout
            thread = self._thread

        self.stop_event.set()
        self._drain_queue()

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._drain_queue()

        with self._state_lock:
            if thread is not None and thread.is_alive():
                self.error = (
                    f"Stop timed out after {timeout:.2f}s; processing is still stopping. "
                    "Temporary resources remain until the worker exits."
                )
                return
            self.stop_timeout = None

    def is_running(self) -> bool:
        return self.state == "RUNNING"

    def _drain_queue(self) -> None:
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def _push_latest(self, item: tuple[Any, int, float]) -> None:
        while not self.stop_event.is_set():
            try:
                self.frame_queue.put(item, timeout=0.05)
                return
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

    def _run(self) -> None:
        frame_stream = None
        try:
            active_source: int | Path | None = self.source
            if self.upload_bytes is not None:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=self.upload_suffix or ".mp4"
                ) as tmp:
                    self._temp_path = Path(tmp.name)
                    tmp.write(self.upload_bytes)
                active_source = self._temp_path

            if active_source is None:
                raise ValueError("No video source provided.")

            frame_stream = iter_tracked_frames(
                active_source, self.detector, self.tracker, max_frames=self.max_frames
            )
            for annotated, tracks, fps in frame_stream:
                if self.stop_event.is_set():
                    break
                rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                self.frames_processed += 1
                self._push_latest((rgb_frame, len(tracks), fps))
        except Exception as exc:
            self.error = str(exc)
        finally:
            close_error: Exception | None = None
            if frame_stream is not None:
                try:
                    frame_stream.close()
                except Exception as exc:
                    close_error = exc

            try:
                _cleanup_temp_file(self._temp_path)
            except Exception as exc:
                if close_error is None:
                    close_error = exc
            finally:
                self._temp_path = None
                with self._state_lock:
                    if close_error is not None:
                        if self.error:
                            self.error = f"{self.error}; cleanup error: {close_error}"
                        else:
                            self.error = f"Cleanup error: {close_error}"
                        self.state = "FAILED"
                    elif self.stop_event.is_set():
                        self.state = "FINISHED"
                    elif self.error is not None:
                        self.state = "FAILED"
                    else:
                        self.state = "FINISHED"
                    self.finished = True


def _validate_run_inputs(
    source_mode: str,
    uploaded: Any,
    raw_path: str,
    max_frames: int,
) -> tuple[int | Path | None, bytes | None, str, str | None]:
    """Validate UI inputs before launching a worker.

    Returns ``(video_source, upload_bytes, upload_suffix, error_message)``.
    """
    if max_frames < 0:
        return None, None, ".mp4", "Max frames must be 0 or greater."

    if source_mode == "Upload video":
        if uploaded is None:
            return None, None, ".mp4", "Please upload a video file first."
        data = uploaded.getvalue()
        if not data:
            return None, None, ".mp4", "Uploaded video file is empty."
        suffix = Path(uploaded.name).suffix or ".mp4"
        return None, data, suffix, None

    if source_mode == "Local file path":
        cleaned = raw_path.strip()
        if not cleaned:
            return None, None, ".mp4", "Please enter a local video file path."
        path = Path(cleaned)
        if not path.exists():
            return None, None, ".mp4", f"Video file not found: {path}"
        if not path.is_file():
            return None, None, ".mp4", f"Video path is not a file: {path}"
        return path, None, ".mp4", None

    return 0, None, ".mp4", None


def main() -> None:
    st.set_page_config(page_title="Object Detection & Tracking", layout="wide")
    st.title("Object Detection & Tracking")
    st.caption(
        "CPU-compatible YOLO (ONNX) object detection paired with SORT multi-frame tracking. "
        "Confidence scores indicate the model's output probability for each detected class "
        "and are **not** calibrated probabilities that a detection is correct."
    )

    available_models = _available_models()

    with st.sidebar:
        st.subheader("Detection Mode")
        mode_names = list(DETECTION_MODES.keys())
        selected_mode = st.selectbox("Preset", mode_names, index=0)
        preset = DETECTION_MODES[selected_mode]
        st.caption(preset["desc"])

        st.divider()
        st.subheader("Model & Thresholds")
        model_options = available_models if available_models else [preset["model"]]
        default_model_idx = (
            model_options.index(preset["model"]) if preset["model"] in model_options else 0
        )
        selected_model = st.selectbox("Model", model_options, index=default_model_idx)
        model_path = _resolve_model_path(selected_model)

        conf_threshold = st.slider("Confidence threshold", 0.05, 0.90, float(preset["conf"]), 0.05)
        iou_threshold = st.slider("NMS IoU threshold", 0.20, 0.80, float(preset["iou"]), 0.05)

        static_size: tuple[int, int] | None = None
        if model_path is not None:
            try:
                static_size = _get_model_static_size(
                    model_path, intra_op_num_threads=preset.get("threads")
                )
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Failed to inspect ONNX model `{selected_model}`: {exc}")
                return

        if static_size is not None:
            input_size_tuple = static_size
            st.caption(f"Input size: {static_size[0]}×{static_size[1]} (fixed by model)")
        else:
            input_size = st.select_slider(
                "Input size", options=[416, 480, 544, 640, 768, 832], value=preset["input_size"]
            )
            input_size_tuple = (input_size, input_size)

        st.divider()
        st.subheader("Video Source")
        source_mode = st.radio("Source", ["Upload video", "Local file path", "Webcam (index 0)"])
        max_frames = int(
            st.number_input("Max frames (0 = full video)", min_value=0, value=120, step=10)
        )

    if model_path is None:
        st.error(
            f"Model weights not found at `{MODELS_DIR / selected_model}`. "
            "See README.md for model download instructions."
        )
        return

    uploaded = None
    raw_path = ""
    if source_mode == "Upload video":
        uploaded = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov", "mkv"])
    elif source_mode == "Local file path":
        raw_path = st.text_input("Video file path", placeholder="/path/to/video.mp4")
    else:
        st.info("Webcam capture only starts when you click Start.")

    col_start, col_stop = st.columns([1, 5])
    with col_start:
        start_clicked = st.button("Start", type="primary")
    with col_stop:
        stop_clicked = st.button("Stop")

    existing_worker: VideoProcessingWorker | None = st.session_state.get("worker")

    if stop_clicked:
        if existing_worker is not None:
            existing_worker.stop(timeout=2.0)
            st.session_state.pop("last_frame", None)
            if existing_worker.state == "STOPPING":
                st.warning("Stop requested; processing is still shutting down.")
                return
            st.session_state.worker = None
        st.session_state.pop("last_frame", None)
        st.info("Processing stopped.")
        return

    if start_clicked:
        if existing_worker is not None:
            if existing_worker.state in {"RUNNING", "STOPPING"}:
                st.warning("A processing job is already active. Stop it before starting another.")
                return
            st.session_state.worker = None

        st.session_state.pop("last_frame", None)

        video_source, upload_bytes, upload_suffix, validation_err = _validate_run_inputs(
            source_mode, uploaded, raw_path, max_frames
        )
        if validation_err is not None:
            st.warning(validation_err)
            return

        try:
            session = _get_cached_session(model_path, intra_op_num_threads=preset.get("threads"))
            detector = YOLOv8OnnxDetector(
                model_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                input_size=input_size_tuple,
                session=session,
                class_aware_nms=True,
                intra_op_num_threads=preset.get("threads"),
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            st.error(f"Model initialization error: {exc}")
            return

        tracker = SortTracker(max_age=15, min_hits=1, iou_threshold=0.3, class_aware=True)
        limit = max_frames if max_frames > 0 else None
        worker = VideoProcessingWorker(
            video_source,
            detector,
            tracker,
            max_frames=limit,
            upload_bytes=upload_bytes,
            upload_suffix=upload_suffix,
        )
        st.session_state.worker = worker
        st.session_state.active_mode_label = selected_mode.split("(")[0].strip()
        worker.start()

    worker: VideoProcessingWorker | None = st.session_state.get("worker")
    if worker is None:
        st.info("Select a video source and click Start to run detection and tracking.")
        return

    mode_label = st.session_state.get("active_mode_label", selected_mode.split("(")[0].strip())

    @st.fragment(run_every=0.20)
    def _render_stream() -> None:
        active_worker: VideoProcessingWorker | None = st.session_state.get("worker")
        if active_worker is None:
            return

        frame_slot = st.empty()
        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        fps_slot = metrics_col1.empty()
        count_slot = metrics_col2.empty()
        mode_slot = metrics_col3.empty()
        mode_slot.metric("Mode", mode_label)

        latest = None
        while not active_worker.frame_queue.empty():
            try:
                latest = active_worker.frame_queue.get_nowait()
            except queue.Empty:
                break

        if latest is not None:
            rgb_frame, track_count, fps = latest
            st.session_state.last_frame = (rgb_frame, track_count, fps)
        elif "last_frame" in st.session_state:
            rgb_frame, track_count, fps = st.session_state.last_frame
        else:
            rgb_frame = None
            track_count = 0
            fps = 0.0

        if rgb_frame is not None:
            frame_slot.image(rgb_frame, channels="RGB", use_container_width=True)
            fps_slot.metric("Processing FPS", f"{fps:.1f}")
            count_slot.metric("Tracked objects", track_count)

        if active_worker.error is not None:
            st.error(f"Video processing error: {active_worker.error}")
            st.session_state.worker = None
        elif active_worker.finished and active_worker.frame_queue.empty():
            if active_worker.frames_processed == 0:
                st.warning("No readable frames were found in the video source.")
            else:
                st.success(f"Completed ({active_worker.frames_processed} frames processed).")
            st.session_state.worker = None

    _render_stream()


if __name__ == "__main__":
    main()
