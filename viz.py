import cv2
import numpy as np
import torch


def normalize_cam(raw_cam: torch.Tensor, image_size: int) -> np.ndarray:
    """Convert [1,1,h,w] tensor -> [0,1] float32 at *image_size* square."""
    cam = raw_cam[0, 0].detach().cpu().numpy().astype(np.float32)
    mn, mx = cam.min(), cam.max()
    cam = (cam - mn) / (mx - mn + 1e-8)
    return cv2.resize(cam, (image_size, image_size), interpolation=cv2.INTER_LINEAR)


def postprocess_cam(
    cam_letterboxed: np.ndarray,
    letterbox_params: dict,
    orig_bgr: np.ndarray,
    image_size: int,
    colormap: int = cv2.COLORMAP_JET,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Map CAM from letterboxed -> original, apply colormap, blend with image.

    Returns (overlay_rgb, cam_original).
    """
    r_w, r_h = letterbox_params["ratio"]
    left, top = letterbox_params["left"], letterbox_params["top"]
    orig_h, orig_w = letterbox_params["orig_shape"]

    cam_no_pad = cam_letterboxed[
        top : image_size - letterbox_params["bottom"],
        left : image_size - letterbox_params["right"],
    ]
    cam_original = cv2.resize(cam_no_pad, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    heat_u8 = np.uint8(255 * cam_original)
    heat_color = cv2.applyColorMap(heat_u8, colormap)
    overlay_bgr = cv2.addWeighted(orig_bgr, 1 - alpha, heat_color, alpha, 0)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    return overlay_rgb, cam_original


def draw_box(image, box_xyxy, label, color=(0, 255, 0), thickness=2,
             font_scale=0.6, font=cv2.FONT_HERSHEY_SIMPLEX):
    """Draw a bounding box and label on a BGR or RGB image (in-place)."""
    x1, y1, x2, y2 = box_xyxy.astype(int)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
    cv2.rectangle(image, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(image, label, (x1 + 2, y1 - 4), font, font_scale, (0, 0, 0), thickness)
    return image


def letterbox_to_original(box_letterboxed: np.ndarray, params: dict) -> np.ndarray:
    """Convert box coordinates from letterboxed frame to original image frame."""
    r_w, r_h = params["ratio"]
    left, top = params["left"], params["top"]
    box = box_letterboxed.copy()
    box[[0, 2]] = (box[[0, 2]] - left) / r_w
    box[[1, 3]] = (box[[1, 3]] - top) / r_h
    return box
