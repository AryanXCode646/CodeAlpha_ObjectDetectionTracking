import argparse
import time
from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np

from src.detector import YOLOv8OnnxDetector
from src.tracker import SortTracker, TrackedObject


def draw_tracks(
    frame: np.ndarray,
    tracks: list[TrackedObject],
    fps: float | None = None,
) -> np.ndarray:
    """Draw bounding boxes, class labels, confidence scores, and tracking IDs."""
    annotated = frame.copy()
    for obj in tracks:
        x1, y1, x2, y2 = [round(v) for v in obj.bbox]
        color = ((obj.track_id * 67) % 200 + 55, (obj.track_id * 131) % 200 + 55, 80)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        text = f"ID {obj.track_id}: {obj.label} ({obj.confidence:.2f})"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y = max(y1 - 8, th + 6)
        cv2.rectangle(annotated, (x1, text_y - th - 6), (x1 + tw + 6, text_y + 2), color, -1)
        cv2.putText(
            annotated,
            text,
            (x1 + 3, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

    hud = f"Objects: {len(tracks)}"
    if fps is not None:
        hud = f"Proc FPS: {fps:.1f} | {hud}"
    cv2.putText(
        annotated,
        hud,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 128),
        2,
        cv2.LINE_AA,
    )
    return annotated


def iter_tracked_frames(
    source: int | str | Path,
    detector: YOLOv8OnnxDetector,
    tracker: SortTracker,
    max_frames: int | None = None,
) -> Generator[tuple[np.ndarray, list[TrackedObject], float], None, None]:
    """Stream frames from a video file or camera index with detection and tracking.

    Yields ``(annotated_frame, tracks, processing_fps)`` where ``processing_fps``
    measures detection + tracking throughput per frame.
    """
    if max_frames is not None and (
        not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 0
    ):
        raise ValueError(f"max_frames must be a non-negative integer or None, got {max_frames!r}.")

    if isinstance(source, bool):
        raise TypeError("Video source cannot be a boolean.")
    if isinstance(source, int):
        if source < 0:
            raise ValueError(f"Camera index must be >= 0, got {source}.")
        cap_source: int | str = source
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {source}")
        if not path.is_file():
            raise ValueError(f"Video source is not a file: {source}")
        cap_source = str(path)
    else:
        raise TypeError(f"Unsupported video source type: {type(source).__name__}")

    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source}")

    frame_count = 0
    try:
        while True:
            if max_frames is not None and frame_count >= max_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            start = time.perf_counter()
            detections = detector.detect(frame)
            tracks = tracker.update(detections)
            elapsed = max(time.perf_counter() - start, 1e-6)
            fps = 1.0 / elapsed

            annotated = draw_tracks(frame, tracks, fps=fps)
            frame_count += 1
            yield annotated, tracks, fps
    finally:
        cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO ONNX + SORT Object Detection and Tracking")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source", type=str, default=None, help="Path to local video file")
    source_group.add_argument("--webcam", action="store_true", help="Use default webcam (index 0)")
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolo26n.onnx",
        help="Path to YOLO ONNX model",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold")
    parser.add_argument(
        "--input-size", type=int, default=640, help="Input resolution (single side)"
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit (>= 0)")
    args = parser.parse_args()

    if args.input_size <= 0:
        parser.error("--input-size must be a positive integer.")
    if args.max_frames is not None and args.max_frames < 0:
        parser.error("--max-frames must be >= 0.")
    if not np.isfinite(args.conf) or not 0.0 < args.conf <= 1.0:
        parser.error("--conf must be in (0.0, 1.0].")
    if not np.isfinite(args.iou) or not 0.0 < args.iou <= 1.0:
        parser.error("--iou must be in (0.0, 1.0].")

    source: int | str = 0 if args.webcam else str(args.source)
    detector = YOLOv8OnnxDetector(
        args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        input_size=(args.input_size, args.input_size),
        class_aware_nms=True,
    )
    tracker = SortTracker(max_age=15, min_hits=1, iou_threshold=0.3, class_aware=True)

    frames_processed = 0
    proc_fps_sum = 0.0
    pipeline_start = time.perf_counter()
    try:
        for annotated, _tracks, proc_fps in iter_tracked_frames(
            source, detector, tracker, max_frames=args.max_frames
        ):
            frames_processed += 1
            proc_fps_sum += proc_fps
            cv2.imshow("CodeAlpha Object Detection & Tracking", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()

    total_elapsed = max(time.perf_counter() - pipeline_start, 1e-6)
    if frames_processed == 0:
        print("No readable frames were processed.")
    else:
        mean_proc_fps = proc_fps_sum / frames_processed
        e2e_fps = frames_processed / total_elapsed
        print(
            f"Processed {frames_processed} frames | "
            f"Mean processing FPS: {mean_proc_fps:.1f} | "
            f"End-to-end pipeline FPS: {e2e_fps:.1f}"
        )


if __name__ == "__main__":
    main()
