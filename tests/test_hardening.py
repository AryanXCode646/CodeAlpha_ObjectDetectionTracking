import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.app import (
    VideoProcessingWorker,
    _available_models,
    _resolve_model_path,
    _validate_run_inputs,
)
from src.detector import (
    Detection,
    YOLOv8OnnxDetector,
    _unscale_and_clip_xyxy,
    get_static_input_size,
    letterbox_image,
    parse_yolo26_output,
    parse_yolo_output,
    parse_yolov8_output,
)
from src.pipeline import iter_tracked_frames
from src.pipeline import main as pipeline_main
from src.tracker import SortTracker, compute_iou_matrix


def _mock_session(
    input_shape: list[int | str] | None = None,
    outputs: list[np.ndarray] | None = None,
    num_inputs: int = 1,
) -> MagicMock:
    session = MagicMock()
    inputs = []
    for i in range(num_inputs):
        inp = MagicMock()
        inp.name = f"images_{i}" if i > 0 else "images"
        inp.shape = input_shape if input_shape is not None else ["batch", 3, "height", "width"]
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    if outputs is not None:
        session.run.return_value = outputs
    return session


class TestDetectorHardening(unittest.TestCase):
    def test_letterbox_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            letterbox_image(np.zeros((100,), dtype=np.uint8), (640, 640))
        valid_img = np.zeros((100, 100, 3), dtype=np.uint8)
        for bad_size in [(0, 640), (640, -1), (640,), (True, 640)]:
            with self.assertRaises(ValueError):
                letterbox_image(valid_img, bad_size)  # type: ignore[arg-type]

    def test_letterbox_rectangular_and_odd_padding_round_trip(self) -> None:
        # 301x501 -> target (640, 480) exercises rectangular target + odd padding
        img = np.zeros((301, 501, 3), dtype=np.uint8)
        padded, scale, pad = letterbox_image(img, (640, 480))
        self.assertEqual(padded.shape, (480, 640, 3))
        self.assertEqual(pad[0], float(int(pad[0])))
        self.assertEqual(pad[1], float(int(pad[1])))

        ox1, oy1, ox2, oy2 = 50.0, 40.0, 250.0, 200.0
        rx1, ry1, rx2, ry2 = _unscale_and_clip_xyxy(
            np.array([ox1 * scale + pad[0]]),
            np.array([oy1 * scale + pad[1]]),
            np.array([ox2 * scale + pad[0]]),
            np.array([oy2 * scale + pad[1]]),
            orig_shape=(301, 501),
            scale=scale,
            pad=pad,
        )
        self.assertAlmostEqual(float(rx1[0]), ox1, places=4)
        self.assertAlmostEqual(float(ry1[0]), oy1, places=4)
        self.assertAlmostEqual(float(rx2[0]), ox2, places=4)
        self.assertAlmostEqual(float(ry2[0]), oy2, places=4)

    def test_yolov8_filters_non_finite_and_invalid_confidence(self) -> None:
        raw = np.zeros((1, 84, 5), dtype=np.float32)
        # 0: NaN box coordinate
        raw[0, 0, 0], raw[0, 1, 0], raw[0, 2, 0], raw[0, 3, 0] = np.nan, 320, 50, 50
        raw[0, 4, 0] = 0.9
        # 1: Inf width
        raw[0, 0, 1], raw[0, 1, 1], raw[0, 2, 1], raw[0, 3, 1] = 320, 320, np.inf, 50
        raw[0, 4, 1] = 0.9
        # 2: NaN class score on class 0, valid score on class 1
        raw[0, 0, 2], raw[0, 1, 2], raw[0, 2, 2], raw[0, 3, 2] = 100, 100, 40, 40
        raw[0, 4, 2] = np.nan
        raw[0, 5, 2] = 0.85
        # 3: Invalid confidence > 1.0
        raw[0, 0, 3], raw[0, 1, 3], raw[0, 2, 3], raw[0, 3, 3] = 200, 200, 40, 40
        raw[0, 4, 3] = 1.5
        # 4: Zero width box
        raw[0, 0, 4], raw[0, 1, 4], raw[0, 2, 4], raw[0, 3, 4] = 300, 300, 0.0, 40
        raw[0, 4, 4] = 0.9

        dets = parse_yolov8_output(raw, (640, 640), 1.0, (0.0, 0.0), conf_threshold=0.5)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 1)
        self.assertAlmostEqual(dets[0].confidence, 0.85, places=4)

    def test_yolo26_filters_non_finite_invalid_conf_and_invalid_class(self) -> None:
        raw = np.array(
            [
                [
                    [np.nan, 10, 50, 50, 0.9, 0.0],  # NaN coord
                    [10, 10, 50, 50, np.inf, 0.0],  # Inf conf
                    [10, 10, 50, 50, 1.2, 0.0],  # conf > 1.0
                    [10, 10, 50, 50, 0.9, -1.0],  # negative class id
                    [10, 10, 50, 50, 0.9, 1.4],  # fractional class id
                    [10, 10, 50, 50, 0.9, np.nan],  # NaN class id
                    [20, 20, 80, 90, 0.82, 2.0],  # valid car
                ]
            ],
            dtype=np.float32,
        )
        dets = parse_yolo26_output(raw, (640, 640), 1.0, (0.0, 0.0), conf_threshold=0.5)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].class_id, 2)
        self.assertEqual(dets[0].label, "car")

    def test_empty_tensor_outputs_return_empty_list(self) -> None:
        self.assertEqual(
            parse_yolov8_output(np.zeros((1, 84, 0), dtype=np.float32), (640, 640), 1.0, (0, 0)),
            [],
        )
        self.assertEqual(
            parse_yolo26_output(np.zeros((1, 0, 6), dtype=np.float32), (640, 640), 1.0, (0, 0)),
            [],
        )

    def test_unsupported_output_shapes_raise(self) -> None:
        for shape in [(84, 10), (1, 1, 84, 10), (2, 84, 10), (1, 4, 10)]:
            with self.assertRaises(ValueError):
                parse_yolo_output(np.zeros(shape, dtype=np.float32), (640, 640), 1.0, (0, 0))

    def test_class_aware_nms_works_beyond_7680px_coordinates(self) -> None:
        # On a 10000x10000 image, class 0 at x=8000 and class 1 at x=320 would collide
        # under max_wh=7680 offset; explicit per-class NMS keeps both cleanly.
        raw = np.zeros((1, 84, 2), dtype=np.float32)
        raw[0, 0, 0], raw[0, 1, 0], raw[0, 2, 0], raw[0, 3, 0] = 8000.0, 8000.0, 100.0, 100.0
        raw[0, 4, 0] = 0.90  # class 0
        raw[0, 0, 1], raw[0, 1, 1], raw[0, 2, 1], raw[0, 3, 1] = 320.0, 320.0, 100.0, 100.0
        raw[0, 5, 1] = 0.85  # class 1

        dets = parse_yolov8_output(
            raw, (10000, 10000), 1.0, (0.0, 0.0), conf_threshold=0.3, class_aware_nms=True
        )
        self.assertEqual(len(dets), 2)

    def test_detector_validates_inputs_and_onnx_metadata(self) -> None:
        # Missing input tensors
        with self.assertRaises(ValueError):
            YOLOv8OnnxDetector("unused.onnx", session=_mock_session(num_inputs=0))
        # Multiple input tensors
        with self.assertRaises(ValueError):
            YOLOv8OnnxDetector("unused.onnx", session=_mock_session(num_inputs=2))
        # Invalid input_size / threads / NaN threshold
        sess = _mock_session()
        with self.assertRaises(ValueError):
            YOLOv8OnnxDetector("unused.onnx", input_size=(0, 640), session=sess)
        with self.assertRaises(ValueError):
            YOLOv8OnnxDetector("unused.onnx", intra_op_num_threads=0, session=sess)
        with self.assertRaises(ValueError):
            YOLOv8OnnxDetector("unused.onnx", conf_threshold=float("nan"), session=sess)

        # Static rectangular model mismatch & match
        rect_sess = _mock_session(input_shape=[1, 3, 480, 640])
        self.assertEqual(get_static_input_size(rect_sess), (640, 480))
        with self.assertRaises(ValueError):
            YOLOv8OnnxDetector("rect.onnx", input_size=(640, 640), session=rect_sess)
        det = YOLOv8OnnxDetector("rect.onnx", input_size=(640, 480), session=rect_sess)
        self.assertEqual(det.static_input_size, (640, 480))

    def test_detector_detect_validates_frame_and_empty_outputs(self) -> None:
        sess = _mock_session(outputs=[])
        det = YOLOv8OnnxDetector("unused.onnx", session=sess)
        # 2D grayscale frame rejected
        with self.assertRaises(ValueError):
            det.detect(np.zeros((100, 100), dtype=np.uint8))
        # 4-channel frame rejected
        with self.assertRaises(ValueError):
            det.detect(np.zeros((100, 100, 4), dtype=np.uint8))
        # Empty session outputs rejected
        with self.assertRaises(ValueError):
            det.detect(np.zeros((100, 100, 3), dtype=np.uint8))


class TestTrackerHardening(unittest.TestCase):
    def test_iou_invalid_inputs_and_inverted_boxes(self) -> None:
        with self.assertRaises(ValueError):
            compute_iou_matrix(
                np.zeros((2, 3), dtype=np.float32), np.zeros((1, 4), dtype=np.float32)
            )
        with self.assertRaises(ValueError):
            compute_iou_matrix(
                np.array([[np.nan, 0, 10, 10]], dtype=np.float32),
                np.array([[0, 0, 10, 10]], dtype=np.float32),
            )
        # Doubly inverted box (x2<x1 and y2<y1) must have zero area and zero IoU
        inverted = np.array([[50, 50, 10, 10]], dtype=np.float32)
        normal = np.array([[0, 0, 100, 100]], dtype=np.float32)
        self.assertEqual(float(compute_iou_matrix(inverted, normal)[0, 0]), 0.0)

    def test_invalid_tracker_configuration_raises(self) -> None:
        with self.assertRaises(ValueError):
            SortTracker(max_age=-1)
        with self.assertRaises(ValueError):
            SortTracker(min_hits=0)
        with self.assertRaises(ValueError):
            SortTracker(iou_threshold=0.0)
        with self.assertRaises(ValueError):
            SortTracker(iou_threshold=1.5)
        with self.assertRaises(ValueError):
            SortTracker(high_conf_threshold=0.0)
        with self.assertRaises(ValueError):
            SortTracker(iou_threshold=float("nan"))

    def test_invalid_detection_coordinates_raise(self) -> None:
        tracker = SortTracker()
        for bad_det in [
            Detection(bbox=(float("nan"), 0, 10, 10), confidence=0.9, class_id=0, label="person"),
            Detection(bbox=(0, 0, float("inf"), 10), confidence=0.9, class_id=0, label="person"),
            Detection(bbox=(50, 10, 10, 50), confidence=0.9, class_id=0, label="person"),
            Detection(bbox=(0, 0, 10, 10), confidence=1.2, class_id=0, label="person"),
        ]:
            with self.assertRaises(ValueError):
                tracker.update([bad_det])

    def test_gated_hungarian_does_not_sacrifice_valid_match(self) -> None:
        # Directly verifies that sub-threshold pairs (0.25 + 0.20 = 0.45 > 0.40)
        # cannot outscore a valid match (0.40 >= 0.30).
        tracker = SortTracker(max_age=5, min_hits=1, iou_threshold=0.30, class_aware=False)
        t0 = Detection(bbox=(0.0, 0.0, 10.0, 10.0), confidence=0.9, class_id=0, label="person")
        t1 = Detection(bbox=(100.0, 0.0, 110.0, 10.0), confidence=0.9, class_id=0, label="person")
        initial = tracker.update([t0, t1])
        id0 = initial[0].track_id

        # Construct detections with IoU matrix [[0.40, 0.25], [0.20, 0.00]] against [T0, T1].
        # Simply mock compute_iou_matrix to test the exact 2x2 mathematical case cleanly.
        d0 = Detection(bbox=(0.0, 0.0, 10.0, 10.0), confidence=0.9, class_id=0, label="person")
        d1 = Detection(bbox=(200.0, 0.0, 210.0, 10.0), confidence=0.9, class_id=0, label="person")
        iou_mat = np.array([[0.40, 0.25], [0.20, 0.00]], dtype=np.float32)
        with patch("src.tracker.compute_iou_matrix", return_value=iou_mat):
            matches, unmatched_dets, unmatched_trks = tracker._associate(
                [0, 1], [d0, d1], [0, 1], [(0, 0, 10, 10), (100, 0, 110, 10)]
            )
        self.assertEqual(matches, [(0, 0)])
        self.assertEqual(unmatched_dets, [1])
        self.assertEqual(unmatched_trks, [1])
        self.assertEqual(tracker._tracks[0].track_id, id0)

    def test_adversarial_association_respects_class_and_gates(self) -> None:
        tracker = SortTracker(max_age=5, min_hits=1, iou_threshold=0.30, class_aware=True)
        person = Detection(bbox=(0, 0, 10, 10), confidence=0.9, class_id=0, label="person")
        car = Detection(bbox=(100, 0, 110, 10), confidence=0.9, class_id=2, label="car")
        tracker.update([person, car])

        det_person = Detection(bbox=(1, 0, 11, 10), confidence=0.9, class_id=0, label="person")
        det_car = Detection(bbox=(101, 0, 111, 10), confidence=0.9, class_id=2, label="car")
        iou = np.array([[0.80, 0.25], [0.25, 0.80]], dtype=np.float32)
        with patch("src.tracker.compute_iou_matrix", return_value=iou):
            matches, unmatched_dets, unmatched_trks = tracker._associate(
                [0, 1],
                [det_person, det_car],
                [0, 1],
                [(0, 0, 10, 10), (100, 0, 110, 10)],
            )

        self.assertEqual(set(matches), {(0, 0), (1, 1)})
        self.assertEqual(unmatched_dets, [])
        self.assertEqual(unmatched_trks, [])


class TestPipelineHardening(unittest.TestCase):
    def _detector(self, side_effect=None) -> YOLOv8OnnxDetector:
        out = np.zeros((1, 84, 1), dtype=np.float32)
        sess = _mock_session(outputs=[out])
        if side_effect is not None:
            sess.run.side_effect = side_effect
        return YOLOv8OnnxDetector("unused.onnx", session=sess)

    def test_invalid_sources_and_negative_max_frames(self) -> None:
        det = self._detector()
        trk = SortTracker()
        with self.assertRaises(ValueError):
            list(iter_tracked_frames(0, det, trk, max_frames=-1))
        with self.assertRaises(ValueError):
            list(iter_tracked_frames(-1, det, trk))
        with self.assertRaises(TypeError):
            list(iter_tracked_frames(True, det, trk))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            list(iter_tracked_frames(Path("."), det, trk))

    def test_unopened_capture_releases_and_raises(self) -> None:
        det = self._detector()
        trk = SortTracker()
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        with (
            patch("src.pipeline.cv2.VideoCapture", return_value=mock_cap),
            self.assertRaises(RuntimeError),
        ):
            list(iter_tracked_frames(0, det, trk))
        mock_cap.release.assert_called_once()

    def test_early_termination_and_exception_release_capture(self) -> None:
        fake_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, fake_frame)

        det = self._detector()
        trk = SortTracker()
        with patch("src.pipeline.cv2.VideoCapture", return_value=mock_cap):
            gen = iter_tracked_frames(0, det, trk, max_frames=10)
            next(gen)
            gen.close()
        mock_cap.release.assert_called_once()

        mock_cap2 = MagicMock()
        mock_cap2.isOpened.return_value = True
        mock_cap2.read.return_value = (True, fake_frame)
        failing_det = self._detector(side_effect=RuntimeError("inference boom"))
        with (
            patch("src.pipeline.cv2.VideoCapture", return_value=mock_cap2),
            self.assertRaises(RuntimeError),
        ):
            list(iter_tracked_frames(0, failing_det, SortTracker()))
        mock_cap2.release.assert_called_once()

    def test_cli_rejects_mutually_exclusive_and_negative_args(self) -> None:
        with (
            patch.object(sys, "argv", ["prog", "--source", "a.mp4", "--webcam"]),
            patch("sys.stderr", new_callable=io.StringIO),
            self.assertRaises(SystemExit) as ctx,
        ):
            pipeline_main()
        self.assertNotEqual(ctx.exception.code, 0)

        with (
            patch.object(sys, "argv", ["prog", "--webcam", "--max-frames", "-5"]),
            patch("sys.stderr", new_callable=io.StringIO),
            self.assertRaises(SystemExit) as ctx2,
        ):
            pipeline_main()
        self.assertNotEqual(ctx2.exception.code, 0)

    def test_worker_stop_interrupts_stream_and_deletes_upload(self) -> None:
        det = YOLOv8OnnxDetector(
            "unused.onnx",
            session=_mock_session(outputs=[np.zeros((1, 84, 1), dtype=np.float32)]),
        )
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (
            True,
            np.zeros((120, 160, 3), dtype=np.uint8),
        )

        created: list[Path] = []
        orig_ntf = tempfile.NamedTemporaryFile

        def tracking_ntf(*args, **kwargs):
            handle = orig_ntf(*args, **kwargs)
            created.append(Path(handle.name))
            return handle

        with (
            patch("src.app.tempfile.NamedTemporaryFile", side_effect=tracking_ntf),
            patch("src.pipeline.cv2.VideoCapture", return_value=mock_cap),
        ):
            worker = VideoProcessingWorker(
                None,
                det,
                SortTracker(),
                upload_bytes=b"dummy-video",
                upload_suffix=".mp4",
            )
            worker.start()
            worker.stop(timeout=5.0)

        self.assertTrue(worker.stop_event.is_set())
        self.assertTrue(worker.finished)
        self.assertTrue(all(not path.exists() for path in created))
        mock_cap.release.assert_called_once()

    def test_worker_constructor_and_lifecycle_validation(self) -> None:
        det = MagicMock()
        trk = SortTracker()

        for bad_queue_size in (0, -1, True):
            with self.assertRaises(ValueError):
                VideoProcessingWorker(0, det, trk, queue_size=bad_queue_size)

        worker = VideoProcessingWorker(0, det, trk)
        worker.stop(timeout=0.0)
        self.assertEqual(worker.state, "CREATED")

        with self.assertRaises(ValueError):
            worker.stop(timeout=-1.0)

    def test_repeated_stop_calls_are_stable(self) -> None:
        worker = VideoProcessingWorker(0, MagicMock(), SortTracker(), queue_size=1)
        mock_thread = MagicMock()
        mock_thread.is_alive.return_value = False
        worker._thread = mock_thread
        worker.state = "RUNNING"

        worker.stop(timeout=0.0)
        state_after_first = worker.state
        worker.stop(timeout=0.0)
        self.assertEqual(worker.state, state_after_first)


class TestStreamlitAppHelpers(unittest.TestCase):
    APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "app.py")

    def test_app_initializes_without_exception_or_webcam(self) -> None:
        from streamlit.testing.v1 import AppTest

        with patch("src.app.cv2.VideoCapture") as mock_cap:
            at = AppTest.from_file(self.APP_PATH).run(timeout=15)
        self.assertEqual(len(at.exception), 0)
        mock_cap.assert_not_called()

    def test_missing_model_shows_error_in_ui(self) -> None:
        from streamlit.testing.v1 import AppTest

        orig_is_file = Path.is_file

        def _no_onnx_is_file(path_self: Path) -> bool:
            if path_self.suffix == ".onnx":
                return False
            return orig_is_file(path_self)

        with (
            patch.object(Path, "glob", return_value=[]),
            patch.object(Path, "is_file", _no_onnx_is_file),
        ):
            at = AppTest.from_file(self.APP_PATH).run(timeout=15)
        self.assertEqual(len(at.exception), 0)
        self.assertGreaterEqual(len(at.error), 1)
        self.assertIn("Model weights not found", at.error[0].value)

    def test_model_discovery_and_input_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            (tmp_path / "b.onnx").write_bytes(b"fake")
            (tmp_path / "a.onnx").write_bytes(b"fake")
            with patch("src.app.MODELS_DIR", tmp_path):
                self.assertEqual(_available_models(), ["a.onnx", "b.onnx"])
                self.assertEqual(_resolve_model_path("a.onnx"), tmp_path / "a.onnx")
                self.assertIsNone(_resolve_model_path("nonexistent.onnx"))

        # Upload validation
        _, _, _, err = _validate_run_inputs("Upload video", None, "", 10)
        self.assertIsNotNone(err)
        empty_upload = MagicMock()
        empty_upload.getvalue.return_value = b""
        _, _, _, err = _validate_run_inputs("Upload video", empty_upload, "", 10)
        self.assertIsNotNone(err)

        # Local path validation
        _, _, _, err = _validate_run_inputs("Local file path", None, "/no/such/file.mp4", 10)
        self.assertIsNotNone(err)
        _, _, _, err = _validate_run_inputs("Webcam (index 0)", None, "", -1)
        self.assertIsNotNone(err)

    def test_worker_processes_frames_and_cleans_temp_file_on_completion_and_error(self) -> None:
        det = YOLOv8OnnxDetector(
            "unused.onnx", session=_mock_session(outputs=[np.zeros((1, 84, 1), dtype=np.float32)])
        )
        trk = SortTracker()
        fake_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, fake_frame)

        created_temps: list[Path] = []
        orig_ntf = tempfile.NamedTemporaryFile

        def tracking_ntf(*args, **kwargs):
            handle = orig_ntf(*args, **kwargs)
            created_temps.append(Path(handle.name))
            return handle

        with (
            patch("src.app.tempfile.NamedTemporaryFile", side_effect=tracking_ntf),
            patch("src.pipeline.cv2.VideoCapture", return_value=mock_cap),
        ):
            worker = VideoProcessingWorker(
                None,
                det,
                trk,
                max_frames=3,
                upload_bytes=b"dummy-video-bytes",
                upload_suffix=".mp4",
            )
            worker.start()
            worker._thread.join(timeout=5.0)  # type: ignore[union-attr]

        self.assertTrue(worker.finished)
        self.assertIsNone(worker.error)
        self.assertEqual(worker.frames_processed, 3)
        self.assertEqual(len(created_temps), 1)
        self.assertFalse(created_temps[0].exists())

        # Error path cleanup
        created_temps.clear()
        mock_cap_fail = MagicMock()
        mock_cap_fail.isOpened.return_value = False
        with (
            patch("src.app.tempfile.NamedTemporaryFile", side_effect=tracking_ntf),
            patch("src.pipeline.cv2.VideoCapture", return_value=mock_cap_fail),
        ):
            worker_err = VideoProcessingWorker(
                None,
                det,
                SortTracker(),
                max_frames=3,
                upload_bytes=b"dummy-video-bytes",
                upload_suffix=".mp4",
            )
            worker_err.start()
            worker_err._thread.join(timeout=5.0)  # type: ignore[union-attr]

        self.assertTrue(worker_err.finished)
        self.assertIsNotNone(worker_err.error)
        self.assertEqual(len(created_temps), 1)
        self.assertFalse(created_temps[0].exists())
