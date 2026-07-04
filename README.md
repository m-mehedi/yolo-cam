# yolo_cam

**Explainability for Ultralytics YOLO detection models** — a from-scratch implementation of Class Activation Mapping (CAM) methods tailored for the YOLO26 end-to-end (one2one) detection head.

Generate heatmap overlays that show what parts of an image your YOLO model is "looking at" when detecting an object.

## Quick Start

```bash
# Download the folder and enter it
cd yolo_cam

# Install dependencies
pip install torch ultralytics opencv-python numpy

# Run on an image
python -m yolo_cam image.jpg --weights yolo26n.pt --class-id 16
```

## Methods

| Method | Type | Description |
|--------|------|-------------|
| **GradCAM** | Gradient | Element-wise Grad-CAM (default) |
| **GradCAM GAP** | Gradient | Original GAP-based Grad-CAM (Selvaraju et al. 2017) |
| **GradCAM++** | Gradient | Grad-CAM++ (Chattopadhay et al. 2018) |
| **LayerCAM** | Gradient | LayerCAM (Jiang et al. 2021) |
| **EigenCAM** | Gradient-free | Eigen-CAM via PCA (Muhammad & Yeasin 2020) |
| **RISE** | Perturbation | Randomized Input Sampling for Explanation (Petsiuk et al. 2018) |
| **LIME** | Perturbation | Local Interpretable Model-agnostic Explanations (Ribeiro et al. 2016) |

Gradient-based methods (and EigenCAM) share a single forward+backward pass when compared side-by-side for efficiency.

## Requirements

- **Python 3.14** (see `.python-version`)
- PyTorch, Ultralytics, OpenCV, NumPy
- scikit-image + scikit-learn (optional, for LIME)

## Install

```bash
# With uv (recommended)
uv sync

# Or with pip
pip install -e .
```

## CLI Usage

```bash
# Basic usage
python -m yolo_cam image.jpg --weights yolo26n.pt --class-id 16

# List available detections
python -m yolo_cam image.jpg --weights yolo26n.pt --class-id 16 --list

# Compare multiple methods side-by-side
python -m yolo_cam image.jpg --weights yolo26n.pt --class-id 16 \
    --compare gradcam gradcam_pp layercam --out comparison.jpg

# Grid output for all detections of a class
python -m yolo_cam image.jpg --weights yolo26n.pt --class-id 16 \
    --detection-index all --grid --out grid.jpg
```

### CLI Options

| Argument | Default | Description |
|----------|---------|-------------|
| `image` | (required) | Path to input image |
| `--weights` | `yolo26n.pt` | Model weights file |
| `--class-id` | (required) | Target COCO class ID |
| `--method` | `gradcam` | CAM method name |
| `--compare` | — | Space-separated methods for side-by-side comparison |
| `--detection-index` | `0` | Index or `all` |
| `--out` | `cam_result.jpg` | Output image path |
| `--alpha` | `0.5` | Heatmap blend factor |
| `--min-conf` | `0.05` | Minimum confidence threshold |
| `--target-layer` | — | Specific layer index |
| `--list` | — | List detections without generating CAM |
| `--grid` | — | Output grid layout for multiple detections |
| `--strict` | — | Enforce top-1 class match at target anchor |

## Python API

```python
from ultralytics import YOLO
from yolo_cam import CAM_GradCAM, CAM_GradCAMPlusPlus, compare

model = YOLO("yolo26n.pt")

# Single CAM
cam = CAM_GradCAM(model)
result = cam("image.jpg", class_id=16, detection_index=0)
result.overlay   # uint8 RGB overlay image
result.cam       # float32 CAM at original resolution
result.boxes     # detected bounding boxes

# Side-by-side comparison
img = compare(model, "image.jpg", class_id=16,
              methods=["gradcam", "eigencam", "layercam"])
```

### Available Methods

```python
from yolo_cam import (
    CAM_GradCAM,
    CAM_GradCAM_GAP,
    CAM_GradCAMPlusPlus,
    CAM_EigenCAM,
    CAM_LayerCAM,
    RISE,
    LIME,
)
```

## How It Works

The package hooks into YOLO26's backbone/neck feature levels (P3/stride-8, P4/stride-16, P5/stride-32) and reconstructs the one2one detection head forward pass on undetached features to maintain the gradient graph. This enables gradient-based CAM computation directly on the model's final detections.

Anchor indices from flat predictions are mapped back to `(level, row, col)` spatial positions, allowing per-detection CAM generation.

## Project Structure

```
yolo_cam/
├── __init__.py    # Public API
├── __main__.py    # CLI entry point
├── base.py        # CAMBase: hook infrastructure and shared logic
├── methods.py     # Gradient-based and EigenCAM implementations
├── model_free.py  # RISE and LIME implementations
├── compare.py     # Side-by-side comparison and method registry
├── types.py       # GradCAMResult dataclass
└── viz.py         # Visualization utilities
```

## Related

- `gc.py` — Backward-compatible re-export shim
- `gc_v2.py` — Alternative hookless implementation using `retain_grad()`
- `chinese_black_market.py` — Legacy wrapper around the `pytorch_grad_cam` library
