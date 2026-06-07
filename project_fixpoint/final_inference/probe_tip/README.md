# Probe Tracker Demo

Two-stage surgical probe tip localization: **RF-DETR nano** (bounding box) → **EfficientNet-B0** (heatmap keypoint).

## Requirements

```bash
pip install opencv-python numpy torch onnxruntime
```

> GPU acceleration is used automatically if CUDA is available via `onnxruntime-gpu` instead of `onnxruntime`.

## Folder Structure

```
probe_tracker_demo/
├── probe_tracker.py          # Core tracker (no internal dependencies)
├── demo.py                   # Demo script
└── models/
    ├── rfdetr_nano.onnx         # Stage 1: probe detector
    ├── efficientnet_b0_heatmap.onnx      # Stage 2: tip localizer
    └── efficientnet_b0_heatmap.onnx.data
```

## Running the Demo

**On a video file:**
```bash
python demo.py --input path/to/video.mp4
```

**On a folder of images (jpg/png, sorted by name):**
```bash
python demo.py --input /home/student/pythonproject_sem2/project_fixpoint/data/video/pork_belly/frames
```

**With live preview window (press `q` to quit):**
```bash
python demo.py --input path/to/video.mp4 --live
```

**Adjust detection confidence threshold (default 0.5):**
```bash
python demo.py --input path/to/video.mp4 --threshold 0.4
```

**Disable CSV output:**
```bash
python demo.py --input path/to/video.mp4 --no-save
```

## Output

By default, a CSV results file is written next to the input:

| frame | tip_x | tip_y | detected |
|---|---|---|---|
| frame_000000 | 823.14 | 412.07 | True |
| frame_000001 | | | False |

## Using ProbeTracker Directly

```python
import cv2
from probe_tracker import ProbeTracker

tracker = ProbeTracker(
    det_engine_path=None,
    det_onnx_path="models/rfdetr_nano.onnx",
    kp_engine_path=None,
    kp_onnx_path="models/efficientnet_b0_heatmap.onnx",
    crop_padding=0.2,
)
tracker.warmup()

frame = cv2.imread("frame.jpg")
tip_x, tip_y = tracker.predict(frame, threshold=0.5)
# Returns (x, y) in pixels, or (None, None) if no probe detected.
```

## Pipeline

```
Full frame
    │
    ▼
┌──────────────────────────┐
│  RF-DETR nano (ONNX)     │  → bounding box
└──────────────────────────┘
    │  crop + pad + resize
    ▼
┌──────────────────────────┐
│  EfficientNet-B0 (ONNX)  │  → heatmap → (x, y) tip in full-frame pixels
└──────────────────────────┘
```

Sub-pixel decoding uses **DarkPose** (Hessian Newton step on log-space heatmap).
