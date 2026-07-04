from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np

from .base import CAMBase
from .methods import (
    CAM_GradCAM, CAM_GradCAM_GAP, CAM_GradCAMPlusPlus,
    CAM_EigenCAM, CAM_LayerCAM,
)
from .model_free import RISE, LIME
from .viz import normalize_cam, postprocess_cam, draw_box, letterbox_to_original


# Registry shared with __init__.py
CAM_METHODS: dict[str, type[CAMBase]] = {
    "gradcam": CAM_GradCAM,
    "gradcam_gap": CAM_GradCAM_GAP,
    "gradcam_pp": CAM_GradCAMPlusPlus,
    "eigencam": CAM_EigenCAM,
    "layercam": CAM_LayerCAM,
    "rise": RISE,
    "lime": LIME,
}

CAM_HELP = " | ".join(
    f"{k} ({'needs_grad' if v.needs_gradients else 'no_grad'})"
    for k, v in CAM_METHODS.items()
)


def compare(
    model,
    image: Any,
    class_id: int,
    detection_index: int = 0,
    methods: Sequence[str] | None = None,
    strict: bool = True,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.5,
    image_size: int = 640,
    show_box: bool = True,
) -> np.ndarray:
    """Run multiple CAM methods, producing a side-by-side image.

    Gradient-based methods (and EigenCAM) share a single forward+backward
    pass.  RISE and LIME each run independently since they override
    ``__call__`` entirely.

    Returns a uint8 RGB image with columns::

        [original | method1 | method2 | ...]

    Each column shows the original image with detection bounding box +
    class label + method name header.
    """
    if methods is None:
        methods = list(CAM_METHODS.keys())

    for m in methods:
        if m not in CAM_METHODS:
            raise ValueError(f"Unknown method {m!r}.  Choose from {list(CAM_METHODS)}")

    shared_methods = [m for m in methods if CAM_METHODS[m]._supports_shared_forward]
    independent_methods = [m for m in methods if not CAM_METHODS[m]._supports_shared_forward]

    columns: list[np.ndarray] = []
    labels: list[str] = []

    # ---- Shared forward+backward for gradient-based methods + EigenCAM ----
    if shared_methods:
        worker_cls = next(
            (CAM_METHODS[m] for m in shared_methods if CAM_METHODS[m].needs_gradients),
            CAM_GradCAM,
        )
        work = worker_cls(model, image_size=image_size)
        meta = work._forward_and_backward(image, class_id, detection_index, strict)

        activation = meta["activation"]
        gradient = meta["gradient"]
        orig_bgr = meta["orig_bgr"]
        lp = meta["letterbox_params"]
        box_orig = letterbox_to_original(meta["box_letterboxed"], lp)
        class_name = work.names.get(class_id, str(class_id))
        confidence = meta["confidence"]
    else:
        orig_bgr = None
        lp = None
        box_orig = None
        class_name = None
        confidence = None

    # ---- Build columns: original image always first ----
    if shared_methods:
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
        col_h, col_w = orig_rgb.shape[:2]
    else:
        dummy = CAM_GradCAM(model, image_size=image_size)
        _, orig_bgr, _ = dummy._preprocess(image)
        dummy.remove_hooks()
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
        col_h, col_w = orig_rgb.shape[:2]
    columns.append(orig_rgb.copy())
    labels.append("original")

    # --- Shared methods ----
    for name in shared_methods:
        cls = CAM_METHODS[name]
        raw_cam = cls._compute_raw_cam(None, activation, gradient)

        cam_lb = normalize_cam(raw_cam, image_size)
        ov_rgb, _ = postprocess_cam(cam_lb, lp, orig_bgr, image_size, colormap, alpha)

        if show_box:
            draw_box(ov_rgb, box_orig, f"{class_name} {confidence:.2f}")

        columns.append(ov_rgb)
        labels.append(name)

    # --- Independent methods (RISE, LIME) ----
    for name in independent_methods:
        cls = CAM_METHODS[name]
        inst = cls(model, image_size=image_size)
        result = inst(image, class_id, detection_index, strict, colormap, alpha)

        ov_rgb = result.overlay.copy()
        if show_box:
            draw_box(ov_rgb, result.box_xyxy_original,
                     f"{result.class_name} {result.confidence:.2f}")

        if col_h is not None and ov_rgb.shape[:2] != (col_h, col_w):
            ov_rgb = cv2.resize(ov_rgb, (col_w, col_h), interpolation=cv2.INTER_LINEAR)

        columns.append(ov_rgb)
        labels.append(name)

        if col_h is None:
            col_h, col_w = ov_rgb.shape[:2]

    # Concatenate side-by-side
    side = np.concatenate(columns, axis=1)

    # ---- Header labels ----
    y_offset = 30
    x_positions = []
    x = 0
    for col_img in columns:
        x_positions.append(x + col_img.shape[1] // 2)
        x += col_img.shape[1]

    for xc, lbl in zip(x_positions, labels):
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(side, lbl, (xc - tw // 2, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return side
