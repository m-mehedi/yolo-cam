from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class GradCAMResult:
    """Everything Grad-CAM computed for one explained detection."""

    overlay: np.ndarray          # uint8 RGB, original image resolution, heatmap blended in
    cam: np.ndarray              # float32 [0, 1], original image resolution, raw CAM
    cam_letterboxed: np.ndarray  # float32 [0, 1], network input resolution (imgsz x imgsz)
    class_id: int
    class_name: str
    confidence: float
    box_xyxy_letterboxed: np.ndarray   # (4,) box in the letterboxed/model input frame
    box_xyxy_original: np.ndarray      # (4,) box mapped back to the original image
    anchor_index: int            # index into the flat 8400-anchor dimension
    feature_level: int           # 0 -> P3/stride8, 1 -> P4/stride16, 2 -> P5/stride32
    grid_row: int
    grid_col: int
    target_layer: int
