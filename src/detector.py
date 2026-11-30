import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from src.coco_labels import COCO_CLASSES


@dataclass(frozen=True)
class Detection:
    """Single object detection in original image coordinates."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    label: str


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_target_size(target_size: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(target_size, (tuple, list))
        or len(target_size) != 2
        or not _is_positive_int(target_size[0])
        or not _is_positive_int(target_size[1])
    ):
        raise ValueError(
            f"target_size must be a (width, height) pair of positive ints, got {target_size!r}."
        )
    return (int(target_size[0]), int(target_size[1]))


def letterbox_image(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize image with unchanged aspect ratio using padding.

    Returns ``(padded_image, scale, (left_pad, top_pad))`` where ``left_pad`` and
    ``top_pad`` match the exact integer border offsets applied by ``copyMakeBorder``.
    """
    if image is None or image.size == 0 or image.ndim < 2:
        raise ValueError("Input image cannot be empty.")

    orig_h, orig_w = image.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Input image dimensions must be positive, got {(orig_h, orig_w)}.")
    target_w, target_h = _validate_target_size(target_size)
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w, new_h = round(orig_w * scale), round(orig_h * scale)
    new_w = max(1, int(new_w))
    new_h = max(1, int(new_h))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0

    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, scale, (float(left), float(top))


def _unscale_and_clip_xyxy(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map letterbox xyxy coordinates back to clipped original image coordinates."""
    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError(f"Scale must be a positive finite number, got {scale}.")
    pad_w, pad_h = pad
    orig_h, orig_w = orig_shape
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"Original image dimensions must be positive, got {orig_shape}.")
    ox1 = np.clip((x1 - pad_w) / scale, 0.0, float(orig_w))
    oy1 = np.clip((y1 - pad_h) / scale, 0.0, float(orig_h))
    ox2 = np.clip((x2 - pad_w) / scale, 0.0, float(orig_w))
    oy2 = np.clip((y2 - pad_h) / scale, 0.0, float(orig_h))
    return ox1, oy1, ox2, oy2


def _label_for_class(class_id: int) -> str:
    return COCO_CLASSES[class_id] if 0 <= class_id < len(COCO_CLASSES) else f"class_{class_id}"


def get_static_input_size(session: Any) -> tuple[int, int] | None:
    """Validate the supported NCHW input contract and return static spatial size."""
    inputs = session.get_inputs()
    if not inputs:
        raise ValueError("ONNX model has no input tensors.")
    if len(inputs) != 1:
        raise ValueError(f"ONNX model must have exactly 1 input tensor, got {len(inputs)}.")

    input_meta = inputs[0]
    shape = getattr(input_meta, "shape", None)
    if not isinstance(shape, (list, tuple)):
        return None
    if len(shape) != 4:
        raise ValueError(f"ONNX input must be a 4D NCHW tensor, got shape {shape!r}.")

    batch, channels, height, width = shape
    if isinstance(batch, int) and not isinstance(batch, bool) and batch not in (1,):
        raise ValueError(f"ONNX input fixed batch size must be 1, got {batch!r}.")
    if isinstance(channels, int) and not isinstance(channels, bool) and channels != 3:
        raise ValueError(f"ONNX input channel count must be 3, got {channels!r}.")

    tensor_type = getattr(input_meta, "type", None)
    if isinstance(tensor_type, str) and tensor_type not in {"tensor(float)", "float", "FLOAT"}:
        raise ValueError(f"ONNX input dtype must be float32/tensor(float), got {tensor_type!r}.")

    for name, dimension in (("height", height), ("width", width)):
        if isinstance(dimension, int) and not isinstance(dimension, bool) and dimension <= 0:
            raise ValueError(f"ONNX input {name} dimension must be positive, got {dimension!r}.")

    if _is_positive_int(height) and _is_positive_int(width):
        return (int(width), int(height))
    return None


def _run_nms(
    boxes_xywh: np.ndarray,
    confidences: np.ndarray,
    class_ids: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    *,
    class_aware_nms: bool,
) -> list[int]:
    """Run OpenCV NMS globally or per-class without coordinate-offset assumptions."""
    if len(boxes_xywh) == 0:
        return []

    if not class_aware_nms:
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            confidences.tolist(),
            score_threshold=0.0,
            nms_threshold=iou_threshold,
        )
        return [int(i) for i in np.asarray(indices).flatten()] if len(indices) > 0 else []

    kept: list[int] = []
    for cls_id in np.unique(class_ids):
        cls_mask = np.flatnonzero(class_ids == cls_id)
        cls_indices = cv2.dnn.NMSBoxes(
            boxes_xywh[cls_mask].tolist(),
            confidences[cls_mask].tolist(),
            score_threshold=0.0,
            nms_threshold=iou_threshold,
        )
        if len(cls_indices) > 0:
            kept.extend(int(cls_mask[int(i)]) for i in np.asarray(cls_indices).flatten())

    kept.sort(key=lambda idx: float(confidences[idx]), reverse=True)
    return kept


def parse_yolov8_output(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    *,
    class_aware_nms: bool = True,
) -> list[Detection]:
    """Decode YOLOv8 ONNX output ``(1, 4+C, N)`` into filtered ``Detection`` objects."""
    if raw_output.ndim != 3 or raw_output.shape[0] != 1 or raw_output.shape[1] < 5:
        raise ValueError(f"Unexpected model output shape: {raw_output.shape}")
    if raw_output.shape[2] == 0:
        return []

    preds = raw_output[0].T  # (N, 4 + num_classes)
    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]

    # Replace non-finite class scores with -inf so argmax doesn't pick NaN silently.
    safe_scores = np.where(np.isfinite(class_scores), class_scores, -np.inf)
    class_ids = np.argmax(safe_scores, axis=1)
    confidences = class_scores[np.arange(len(preds)), class_ids]

    keep = (
        np.isfinite(boxes_xywh).all(axis=1)
        & (boxes_xywh[:, 2] > 0.0)
        & (boxes_xywh[:, 3] > 0.0)
        & np.isfinite(confidences)
        & (confidences >= conf_threshold)
        & (confidences <= 1.0)
    )
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    confidences = confidences[keep]
    class_ids = class_ids[keep]

    half_w = boxes_xywh[:, 2] / 2.0
    half_h = boxes_xywh[:, 3] / 2.0
    x1, y1, x2, y2 = _unscale_and_clip_xyxy(
        boxes_xywh[:, 0] - half_w,
        boxes_xywh[:, 1] - half_h,
        boxes_xywh[:, 0] + half_w,
        boxes_xywh[:, 1] + half_h,
        orig_shape=orig_shape,
        scale=scale,
        pad=pad,
    )

    w = x2 - x1
    h = y2 - y1
    valid = (w > 0.0) & (h > 0.0)
    if not np.any(valid):
        return []

    x1, y1, w, h = x1[valid], y1[valid], w[valid], h[valid]
    confidences = confidences[valid]
    class_ids = class_ids[valid]

    nms_boxes = np.column_stack([x1, y1, w, h])
    kept_indices = _run_nms(
        nms_boxes,
        confidences,
        class_ids,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        class_aware_nms=class_aware_nms,
    )

    detections: list[Detection] = []
    for idx in kept_indices:
        bx, by, bw, bh = float(x1[idx]), float(y1[idx]), float(w[idx]), float(h[idx])
        cls_id = int(class_ids[idx])
        detections.append(
            Detection(
                bbox=(bx, by, bx + bw, by + bh),
                confidence=float(confidences[idx]),
                class_id=cls_id,
                label=_label_for_class(cls_id),
            )
        )
    return detections


def parse_yolo26_output(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
    conf_threshold: float = 0.25,
) -> list[Detection]:
    """Decode end-to-end NMS-free YOLO26 ONNX output ``(1, N, 6)``."""
    if raw_output.ndim != 3 or raw_output.shape[0] != 1 or raw_output.shape[2] != 6:
        raise ValueError(f"Unexpected YOLO26 output shape: {raw_output.shape}")
    if raw_output.shape[1] == 0:
        return []

    preds = raw_output[0]
    confidences = preds[:, 4]
    cls_vals = preds[:, 5]
    keep = (
        np.isfinite(preds).all(axis=1)
        & (confidences >= conf_threshold)
        & (confidences <= 1.0)
        & (cls_vals >= 0.0)
        & (np.abs(cls_vals - np.round(cls_vals)) <= 1e-3)
    )
    if not np.any(keep):
        return []

    preds = preds[keep]
    x1, y1, x2, y2 = _unscale_and_clip_xyxy(
        preds[:, 0],
        preds[:, 1],
        preds[:, 2],
        preds[:, 3],
        orig_shape=orig_shape,
        scale=scale,
        pad=pad,
    )

    detections: list[Detection] = []
    for i in range(len(preds)):
        bx1, by1, bx2, by2 = float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])
        if bx2 <= bx1 or by2 <= by1:
            continue
        cls_id = round(float(preds[i, 5]))
        detections.append(
            Detection(
                bbox=(bx1, by1, bx2, by2),
                confidence=float(preds[i, 4]),
                class_id=cls_id,
                label=_label_for_class(cls_id),
            )
        )
    return detections


def parse_yolo_output(
    raw_output: np.ndarray,
    orig_shape: tuple[int, int],
    scale: float,
    pad: tuple[float, float],
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    *,
    class_aware_nms: bool = True,
) -> list[Detection]:
    """Dispatch ONNX output decoding based on supported tensor layouts."""
    if raw_output.ndim != 3 or raw_output.shape[0] != 1:
        raise ValueError(f"Unsupported model output shape: {raw_output.shape}")
    if raw_output.shape[2] == 6:
        return parse_yolo26_output(
            raw_output,
            orig_shape=orig_shape,
            scale=scale,
            pad=pad,
            conf_threshold=conf_threshold,
        )
    if raw_output.shape[1] >= 5:
        return parse_yolov8_output(
            raw_output,
            orig_shape=orig_shape,
            scale=scale,
            pad=pad,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            class_aware_nms=class_aware_nms,
        )
    raise ValueError(f"Unsupported model output shape: {raw_output.shape}")


class YOLOv8OnnxDetector:
    """CPU-compatible YOLO ONNX object detector (supports YOLOv8 and YOLO26 layouts)."""

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: tuple[int, int] = (640, 640),
        session: Any = None,
        *,
        class_aware_nms: bool = True,
        intra_op_num_threads: int | None = None,
    ) -> None:
        if not math.isfinite(conf_threshold) or not 0.0 < conf_threshold <= 1.0:
            raise ValueError("Confidence threshold must be in (0.0, 1.0].")
        if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
            raise ValueError("IoU threshold must be in (0.0, 1.0].")
        validated_size = _validate_target_size(input_size)
        if intra_op_num_threads is not None and not _is_positive_int(intra_op_num_threads):
            raise ValueError(
                "intra_op_num_threads must be a positive integer or None, "
                f"got {intra_op_num_threads!r}."
            )

        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = validated_size
        self.class_aware_nms = class_aware_nms

        if session is not None:
            self._session = session
        else:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"ONNX model not found at {self.model_path}. "
                    "See README.md for model download instructions."
                )
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if intra_op_num_threads is not None:
                sess_options.intra_op_num_threads = intra_op_num_threads
            try:
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                raise ValueError(
                    f"Failed to load ONNX model from {self.model_path}: {exc}"
                ) from exc

        inputs = self._session.get_inputs()
        if not inputs:
            raise ValueError(f"ONNX model {self.model_path.name} has no input tensors.")
        if len(inputs) != 1:
            raise ValueError(
                f"ONNX model {self.model_path.name} must have exactly 1 input tensor, "
                f"got {len(inputs)}."
            )
        self._input_name = inputs[0].name
        self.static_input_size = get_static_input_size(self._session)
        if self.static_input_size is not None and self.input_size != self.static_input_size:
            raise ValueError(
                f"Model {self.model_path.name} requires static input size "
                f"{self.static_input_size}, got {self.input_size}."
            )

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run object detection on a single BGR frame."""
        if frame is None or frame.size == 0 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Input frame must be a non-empty 3-channel BGR image.")

        padded, scale, pad = letterbox_image(frame, self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[np.newaxis, ...], dtype=np.float32)
        blob /= 255.0

        outputs = self._session.run(None, {self._input_name: blob})
        if not outputs:
            raise ValueError("ONNX model returned no output tensors.")
        if len(outputs) != 1:
            raise ValueError(
                "This detector supports exactly one ONNX output tensor; "
                f"the model returned {len(outputs)}."
            )
        if not isinstance(outputs[0], np.ndarray):
            raise ValueError("ONNX model output must be a NumPy array.")
        return parse_yolo_output(
            outputs[0],
            orig_shape=frame.shape[:2],
            scale=scale,
            pad=pad,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            class_aware_nms=self.class_aware_nms,
        )
