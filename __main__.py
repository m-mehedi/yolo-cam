"""CLI entry point for yolo_cam_ai.

Usage:
    python -m yolo_cam_ai <image> --weights <model.pt> --class-id <id> [options]
"""

import argparse
import math

import cv2
import numpy as np
import torch

from . import CAM_METHODS, CAM_GradCAM
from .compare import compare
from .viz import draw_box


def main():
    parser = argparse.ArgumentParser(
        description="Grad-CAM for Ultralytics YOLO26 -- multiple CAM methods"
    )
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--weights", type=str, default="yolo26n.pt")
    parser.add_argument("--target-layer", type=int, default=None)
    parser.add_argument("--class-id", type=int, required=True)
    parser.add_argument("--method", type=str, default="gradcam",
                        help=f"CAM method.  {' | '.join(CAM_METHODS)}")
    parser.add_argument("--compare", type=str, nargs="*", default=None,
                        help="Compare all given methods (space-separated) and produce "
                             "a side-by-side image.  Example: --compare gradcam gradcam_pp layercam")
    parser.add_argument("--detection-index", type=str, default="0",
                        help="Comma-separated indices or 'all'")
    parser.add_argument("--out", type=str, default="cam_result.jpg")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min-conf", type=float, default=0.05)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO
    yolo_model = YOLO(args.weights)

    # ---- list mode ----
    if args.list:
        cam = CAM_GradCAM(yolo_model, target_layer=args.target_layer)
        cam.list_detections(args.image)
        return

    # ---- compare mode ----
    if args.compare is not None:
        method_list = list(CAM_METHODS) if (not args.compare or args.compare == ["all"]) else args.compare
        side = compare(yolo_model, args.image, args.class_id,
                       detection_index=0, methods=method_list,
                       strict=args.strict, alpha=args.alpha)
        cv2.imwrite(args.out, cv2.cvtColor(side, cv2.COLOR_RGB2BGR))
        print(f"Saved side-by-side comparison ({len(method_list)} methods) to {args.out}")
        return

    # ---- single-method mode ----
    if args.method not in CAM_METHODS:
        print(f"Unknown method {args.method!r}.  Choose from {list(CAM_METHODS)}")
        return

    CamCls = CAM_METHODS[args.method]
    cam = CamCls(yolo_model, target_layer=args.target_layer)

    if args.detection_index == "all":
        tensor, _, _ = cam._preprocess(args.image)
        cam.net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            y, _ = cam.net(tensor)
        y0 = y[0].detach().cpu().numpy()
        indices = [i for i in range(len(y0))
                   if int(y0[i][5]) == args.class_id and float(y0[i][4]) >= args.min_conf]
        if not indices:
            print(f"No detections of class_id={args.class_id} with conf>={args.min_conf} found")
            return
        print(f"Explaining {len(indices)} detections of class_id={args.class_id} (conf>={args.min_conf})")
    else:
        indices = [int(x.strip()) for x in args.detection_index.split(",")]

    results = []
    for idx in indices:
        try:
            r = cam(args.image, class_id=args.class_id, detection_index=idx,
                    strict=args.strict, alpha=args.alpha)
        except ValueError as e:
            print(f"  detection #{idx}: SKIPPED -- {e}")
            continue
        results.append(r)
        print(f"  detection #{idx}: class_id={r.class_id} ({r.class_name}) conf={r.confidence:.4f} "
              f"level={r.feature_level} grid=({r.grid_row},{r.grid_col})")

    if not results:
        print("No detections to overlay.")
        return

    # ---- build output image (grid or combined) ----
    if args.grid:
        n = len(results)
        cols = min(4, n)
        rows = math.ceil(n / cols)
        cell_h, cell_w = results[0].overlay.shape[:2]
        grid_img = np.zeros((cell_h * rows, cell_w * cols, 3), dtype=np.uint8)
        for i, r in enumerate(results):
            row_i, col_i = divmod(i, cols)
            grid_img[row_i * cell_h:(row_i + 1) * cell_h,
                     col_i * cell_w:(col_i + 1) * cell_w] = r.overlay
            x1, y1, x2, y2 = r.box_xyxy_original.astype(int)
            x1 += col_i * cell_w
            x2 += col_i * cell_w
            y1 += row_i * cell_h
            y2 += row_i * cell_h
            label = f"#{indices[i]} {r.class_name} {r.confidence:.2f}"
            draw_box(grid_img, np.array([x1, y1, x2, y2]), label)
        cv2.imwrite(args.out, cv2.cvtColor(grid_img, cv2.COLOR_RGB2BGR))
        print(f"Saved grid ({rows}x{cols}) to {args.out}")
    else:
        orig_bgr = cv2.imread(args.image)
        if orig_bgr is None:
            orig_bgr = cv2.cvtColor(results[0].overlay, cv2.COLOR_RGB2BGR)
        combined_cam = np.maximum.reduce([r.cam for r in results])
        heat_u8 = np.uint8(255 * combined_cam)
        heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        overlay_bgr = cv2.addWeighted(orig_bgr, 1 - args.alpha, heat_color, args.alpha, 0)
        for r in results:
            label = f"{r.class_name} {r.confidence:.2f}"
            draw_box(overlay_bgr, r.box_xyxy_original, label)
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        cv2.imwrite(args.out, cv2.cvtColor(overlay_rgb, cv2.COLOR_BGR2RGB))
        print(f"Saved combined overlay ({len(results)} detection(s)) to {args.out}")


if __name__ == "__main__":
    main()
