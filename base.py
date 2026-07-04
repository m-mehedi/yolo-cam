from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules.head import Detect

from .types import GradCAMResult
from .viz import normalize_cam, postprocess_cam, letterbox_to_original


class CAMBase:
    """Base class for CAM methods on Ultralytics YOLO26 detection models.

    Subclasses set ``needs_gradients`` (class bool) and implement
    ``_compute_raw_cam(self, activation, gradient)``.

    ``_supports_shared_forward`` controls whether ``compare()`` can reuse a
    single forward+backward pass across methods.  Gradient-based methods and
    EigenCAM can (True); RISE and LIME override ``__call__`` entirely (False).
    """

    needs_gradients: bool = True
    _supports_shared_forward: bool = True

    def __init__(self, model: YOLO, target_layer: int | None = None, image_size: int = 640):
        if not isinstance(model, YOLO):
            raise TypeError(f"`model` must be an ultralytics.YOLO instance, got {type(model)}")

        self.yolo = model
        self.net = model.model
        self.net.eval()
        self.device = next(self.net.parameters()).device
        self.image_size = image_size

        layers = self.net.model
        self.detect: Detect = layers[-1]
        if not isinstance(self.detect, Detect):
            raise TypeError(
                f"Last module of the model is {type(self.detect)}, expected a Detect head."
            )
        if not self.detect.end2end:
            raise ValueError(
                "This implementation relies on the one2one (end2one) Detect branch, but "
                "`detect.end2end` is False for this model/checkpoint."
            )

        self.num_layers = len(layers)
        self.feat_layer_indices: list[int] = list(self.detect.f)
        if len(self.feat_layer_indices) != 3:
            raise ValueError(
                f"Expected 3 feature levels feeding Detect, found {self.feat_layer_indices}"
            )

        if target_layer is not None:
            if not (0 <= target_layer < self.num_layers - 1):
                raise ValueError(
                    f"target_layer must be in [0, {self.num_layers - 2}] "
                    f"(layer {self.num_layers - 1} is the Detect head itself)."
                )
            self.target_layer_idx = target_layer
        else:
            self.target_layer_idx = None

        # -------------------------------------------------------------- #
        #  Hook infrastructure (capture backbone/neck activations)
        # -------------------------------------------------------------- #
        self._raw_activations: dict[int, torch.Tensor] = {}
        self._handles = []
        self._register_hooks()

        # Precompute feature spatial shapes for anchor-to-level mapping.
        # This avoids reading _raw_activations shapes at runtime (which
        # would require a forward pass to have happened first).
        self.feat_shapes: list[tuple[int, int]] = self._compute_feat_shapes()

        self._letterbox = LetterBox(
            new_shape=(self.image_size, self.image_size),
            auto=False,
            stride=int(self.net.stride.max()),
        )

        self.names: dict[int, str] = self.yolo.names if hasattr(self.yolo, "names") else {}
        self.last_result: GradCAMResult | None = None

    # ------------------------------------------------------------------ #
    #  Hook management
    # ------------------------------------------------------------------ #

    def _compute_feat_shapes(self) -> list[tuple[int, int]]:
        """Run a dummy forward to determine (h, w) of P3, P4, P5."""
        dummy = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
        with torch.no_grad():
            y, _ = self.net(dummy)
        return [tuple(self._raw_activations[i].shape[-2:]) for i in self.feat_layer_indices]

    def _register_hooks(self):
        hook_indices = set(self.feat_layer_indices)
        if self.target_layer_idx is not None:
            hook_indices.add(self.target_layer_idx)
        for idx in hook_indices:
            handle = self.net.model[idx].register_forward_hook(self._make_hook(idx))
            self._handles.append(handle)

    def _make_hook(self, idx: int):
        def hook(_module, _inp, out: torch.Tensor):
            if out.requires_grad:
                out.retain_grad()
            self._raw_activations[idx] = out
        return hook

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __del__(self):
        try:
            self.remove_hooks()
        except Exception:
            pass

    def _get_feats(self) -> list[torch.Tensor]:
        """Return the hook-captured feature maps [P3, P4, P5]."""
        return [self._raw_activations[i] for i in self.feat_layer_indices]

    # ------------------------------------------------------------------ #
    #  Preprocessing
    # ------------------------------------------------------------------ #

    def _load_image_bgr(self, image: Any) -> np.ndarray:
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                raise FileNotFoundError(f"Could not read image at {image}")
            return img
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Expected an HxWx3 image array, got shape {image.shape}")
            return image
        try:
            from PIL import Image as PILImage
            if isinstance(image, PILImage.Image):
                rgb = np.array(image.convert("RGB"))
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except ImportError:
            pass
        raise TypeError(f"Unsupported image type: {type(image)}")

    def _preprocess(self, image: Any) -> tuple[torch.Tensor, np.ndarray, dict]:
        img_bgr = self._load_image_bgr(image)
        params = self._letterbox.get_params({"img": img_bgr})
        letterboxed_bgr = self._letterbox(image=img_bgr)

        rgb = letterboxed_bgr[..., ::-1]
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        tensor = torch.from_numpy(chw).to(self.device).float() / 255.0
        tensor = tensor.unsqueeze(0)
        tensor.requires_grad_(True)
        return tensor, img_bgr, params

    # ------------------------------------------------------------------ #
    #  Core: recompute the one2one head on UNDETACHED features
    # ------------------------------------------------------------------ #

    def _reconstruct_one2one(
        self, feats: list[torch.Tensor], reference_y: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        one2one_out = self.detect.forward_head(feats, **self.detect.one2one)

        dbox = self.detect._get_decode_boxes({"boxes": one2one_out["boxes"], "feats": feats})
        scores_sigmoid = one2one_out["scores"].sigmoid()
        y = torch.cat((dbox, scores_sigmoid), 1)

        y_perm = y.permute(0, 2, 1)
        boxes_p, scores_p = y_perm.split([4, self.detect.nc], dim=-1)
        topk_scores, class_ids, anchor_idx = self.detect.get_topk_index(scores_p, self.detect.max_det)
        reconstructed = torch.cat(
            [boxes_p.gather(dim=1, index=anchor_idx.repeat(1, 1, 4)), topk_scores, class_ids], dim=-1
        )

        max_diff = (reconstructed.detach() - reference_y.detach()).abs().max().item()
        if max_diff > 1e-3:
            raise RuntimeError(
                "Reconstructed one2one output does not match the model's own inference "
                f"output (max abs diff={max_diff:.6f}). This usually means the installed "
                "Ultralytics version changed Detect's internals in a way this implementation "
                "does not yet account for; re-inspect ultralytics/nn/modules/head.py::Detect."
            )
        return one2one_out, topk_scores, class_ids, anchor_idx

    def _anchor_to_level(self, anchor_idx: int) -> tuple[int, int, int]:
        offset = 0
        for level, (h, w) in enumerate(self.feat_shapes):
            n = h * w
            if anchor_idx < offset + n:
                local = anchor_idx - offset
                return level, local // w, local % w
            offset += n
        raise ValueError(f"anchor_idx {anchor_idx} out of range for total anchors {offset}")

    # ------------------------------------------------------------------ #
    #  Strategy method — override in subclasses
    # ------------------------------------------------------------------ #

    def _compute_raw_cam(self, activation: torch.Tensor, gradient: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    #  Per-instance computation
    # ------------------------------------------------------------------ #

    def _forward_and_backward(
        self,
        image: Any,
        class_id: int,
        detection_index: int = 0,
        strict: bool = True,
    ) -> dict:
        """Run forward + backward (if needed), return a metadata dict.

        The dict contains keys needed by both ``__call__`` and ``compare()``::

            activation, gradient, orig_bgr, letterbox_params,
            box_letterboxed, confidence, class_id, anchor_idx,
            level, row, col, target_layer_idx, image_size
        """
        self._raw_activations.clear()
        tensor, orig_bgr, letterbox_params = self._preprocess(image)

        self.net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            y, _ = self.net(tensor)

        feats = self._get_feats()
        one2one_out, _, _, _ = self._reconstruct_one2one(feats, y)

        # Pick the detection_index-th best anchor for THIS class_id
        class_scores = one2one_out["scores"][0, class_id, :]  # (8400,)
        if detection_index < 0 or detection_index >= class_scores.shape[0]:
            raise ValueError(
                f"detection_index must be in [0, {class_scores.shape[0] - 1}], got {detection_index}"
            )
        sorted_indices = class_scores.argsort(descending=True)
        anchor_idx = int(sorted_indices[detection_index].item())

        # Decode the bounding box for this anchor
        dbox = self.detect._get_decode_boxes({"boxes": one2one_out["boxes"], "feats": feats})
        box_letterboxed = dbox[0, :, anchor_idx].detach().cpu().numpy()
        confidence = float(class_scores[anchor_idx].sigmoid().item())
        predicted_class = int(one2one_out["scores"][0, :, anchor_idx].argmax().item())

        if strict and predicted_class != class_id:
            pred_name = self.names.get(predicted_class, str(predicted_class))
            req_name = self.names.get(class_id, str(class_id))
            raise ValueError(
                f"detection_index={detection_index} (anchor {anchor_idx}) has "
                f"top-1 class_id={predicted_class} ({pred_name}), not "
                f"class_id={class_id} ({req_name}) as requested. Set strict=False "
                f"to force-explain class_id={class_id} at that anchor anyway."
            )

        level, row, col = self._anchor_to_level(anchor_idx)
        target_layer_idx = self.target_layer_idx
        if target_layer_idx is None:
            target_layer_idx = self.feat_layer_indices[level]
        elif target_layer_idx != self.feat_layer_indices[level]:
            warnings.warn(
                f"target_layer={target_layer_idx} is not the detection's direct feature "
                f"level (layer {self.feat_layer_indices[level]}). The CAM will still work "
                f"(gradients flow through the backbone) but may have coarser/different "
                f"spatial resolution. Pass target_layer=None for auto-selection, or "
                f"target_layer={self.feat_layer_indices[level]} to match exactly.",
                stacklevel=2,
            )

        if self.needs_gradients:
            target_score = one2one_out["scores"][0, class_id, anchor_idx]
            target_score.backward()

        activation = self._raw_activations.get(target_layer_idx)
        if activation is None:
            raise RuntimeError(
                f"No activation captured for layer {target_layer_idx}. "
                "Did the forward hook fire on this layer?"
            )

        gradient = activation.grad if self.needs_gradients else None
        if self.needs_gradients and gradient is None:
            raise RuntimeError(
                f"No gradient reached layer {target_layer_idx}. This should not "
                "happen given the reconstruction above succeeded; check that the "
                "target layer precedes the Detect head in the computation graph."
            )

        return {
            "activation": activation,
            "gradient": gradient,
            "orig_bgr": orig_bgr,
            "letterbox_params": letterbox_params,
            "box_letterboxed": box_letterboxed,
            "confidence": confidence,
            "class_id": class_id,
            "anchor_idx": anchor_idx,
            "level": level,
            "row": row,
            "col": col,
            "target_layer_idx": target_layer_idx,
            "image_size": self.image_size,
        }

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def list_detections(self, image: Any, top_k: int = 20) -> np.ndarray:
        tensor, _, _ = self._preprocess(image)
        self.net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            y, _ = self.net(tensor)
        y0 = y[0].detach().cpu().numpy()
        k = min(top_k, y0.shape[0])
        print(f"{'idx':>4} {'class_id':>9} {'class':>12} {'conf':>8}   xyxy (letterboxed)")
        for i in range(k):
            x1, y1, x2, y2, conf, cls = y0[i]
            name = self.names.get(int(cls), str(int(cls)))
            print(f"{i:>4} {int(cls):>9} {name:>12} {conf:>8.4f}   [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        return y0[:k]

    def __call__(
        self,
        image: Any,
        class_id: int,
        detection_index: int = 0,
        strict: bool = True,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.5,
    ) -> GradCAMResult:
        meta = self._forward_and_backward(image, class_id, detection_index, strict)

        activation = meta["activation"]
        gradient = meta["gradient"]
        raw_cam = self._compute_raw_cam(activation, gradient)

        cam_letterboxed = normalize_cam(raw_cam, self.image_size)
        overlay_rgb, cam_original = postprocess_cam(
            cam_letterboxed, meta["letterbox_params"], meta["orig_bgr"],
            self.image_size, colormap, alpha,
        )

        result = GradCAMResult(
            overlay=overlay_rgb,
            cam=cam_original,
            cam_letterboxed=cam_letterboxed,
            class_id=meta["class_id"],
            class_name=self.names.get(meta["class_id"], str(meta["class_id"])),
            confidence=meta["confidence"],
            box_xyxy_letterboxed=meta["box_letterboxed"],
            box_xyxy_original=letterbox_to_original(
                meta["box_letterboxed"], meta["letterbox_params"]
            ),
            anchor_index=meta["anchor_idx"],
            feature_level=meta["level"],
            grid_row=meta["row"],
            grid_col=meta["col"],
            target_layer=meta["target_layer_idx"],
        )
        self.last_result = result
        return result
