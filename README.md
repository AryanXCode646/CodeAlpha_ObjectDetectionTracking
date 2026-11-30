# Object Detection and Tracking

A CPU-compatible computer vision application that performs object detection with pretrained YOLO ONNX models and multi-frame object tracking using SORT.

## Problem Statement

Object detection identifies objects independently in every frame without knowing whether an object in frame *t* is the same one from frame *t−1*. This project combines pretrained YOLO detection with a SORT Kalman-filter tracker to assign persistent tracking IDs across video frames.

## Features Implemented

- **Multi-model detection:** YOLO26n (default), YOLOv8n (legacy), YOLOv8s (high accuracy) via `onnxruntime` (`CPUExecutionProvider`)
- **Correct preprocessing:** Letterbox resizing with integer pad offsets, BGR→RGB conversion, [0,1] normalization
- **Class-aware NMS:** Prevents overlapping objects of different classes from suppressing each other
- **Automatic output layout dispatch:** Supports YOLOv8-style `(1, 84, N)` and synthetic YOLO26 end-to-end `(1, N, 6)` layouts. The checked-in `yolo26n.onnx` is verified to expose `(batch, 84, anchors)` and uses the YOLOv8-style decoder path.
- **SORT multi-object tracking:** `filterpy` Kalman filters, **Hungarian (optimal) IoU assignment** via `scipy.optimize.linear_sum_assignment`, **class-aware matching** preventing cross-class ID mutations
- **Detection mode presets:** Balanced (~12 FPS), Accuracy (~9 FPS), High Accuracy (~3.5 FPS), Legacy
- **Annotated output:** Bounding boxes, class labels, confidence scores, tracking IDs, FPS/object-count overlay
- **Streamlit UI** (`src/app.py`) with model selector, threshold sliders, input-size control, and detection mode presets
- **OpenCV CLI** (`src/pipeline.py`) with configurable `--model`, `--conf`, `--iou`, `--input-size`
- Webcam capture is never auto-started; it requires explicit user action

## Model Selection and Evaluation

| Model | mAP@50 | FPS (i3-1115G4) | Size | Decision |
|:---|:---:|:---:|:---:|:---|
| YOLOv8n (baseline) | 0.404 | 8.9 | 12.24 MiB | Retained as legacy mode |
| **YOLO26n** (default) | **0.490** | **11.7** | **10.18 MiB** | **Selected: +21% mAP, +31% faster, smaller** |
| YOLOv8s | 0.664 | 3.6 | 42.79 MiB | High-accuracy mode |

All metrics were measured on the COCO128 test split (64 images, 506 annotated objects) using identical evaluation code. See `reports/accuracy_comparison.md` for threshold calibration, resolution experiments, and detailed results.

> **Note:** Confidence scores displayed in the application are the model's raw output scores and are **not** calibrated probabilities that a detection is correct.

## Technologies Used

- Python 3.12 (verified); 3.13+ is not currently claimed as supported
- OpenCV (`opencv-python`)
- ONNX Runtime (`onnxruntime`)
- `filterpy`, NumPy, SciPy
- Streamlit
- pytest & Ruff

## Project Structure

```text
ObjectDetectionTracking/
├── .github/
│   ├── dependabot.yml
│   └── workflows/
│       └── ci.yml
├── .gitignore
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── models/                  # Gitignored; place ONNX models here
│   ├── yolo26n.onnx         # Default model
│   ├── yolov8n.onnx         # Legacy baseline
│   └── yolov8s.onnx         # High-accuracy mode
├── reports/
│   ├── accuracy_baseline.md
│   ├── accuracy_comparison.md
│   ├── accuracy_verification.md
│   └── object_detection_verification.md
├── src/
│   ├── app.py
│   ├── coco_labels.py
│   ├── detector.py
│   ├── pipeline.py
│   └── tracker.py
└── tests/
    ├── test_detection_tracking.py
    └── test_hardening.py
```

## Installation & Model Download

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

mkdir -p models

# Default model (YOLO26n — recommended)
pip install ultralytics --quiet
yolo export model=yolo26n.pt format=onnx dynamic=True simplify=True
mv yolo26n.onnx models/yolo26n.onnx

# Legacy baseline (YOLOv8n)
curl -L -o models/yolov8n.onnx https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx

# Optional high-accuracy model (YOLOv8s)
yolo export model=yolov8s.pt format=onnx imgsz=640 simplify=True
mv yolov8s.onnx models/yolov8s.onnx
```
