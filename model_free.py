from __future__ import annotations

import sys
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .base import CAMBase
from .types import GradCAMResult
from .viz import normalize_cam, postprocess_cam, letterbox_to_original


# --------------------------------------------------------------------------- #
#  RISE -- Randomized Input Sampling for Explanation
# --------------------------------------------------------------------------- #

class RISE(CAMBase):
    """Randomized Input Sampling for Explanation (Petsiuk et al. 2018).

    Generates *N* random binary masks at low resolution, upsamples each to
    the input size, runs a forward pass per mask, and accumulates the masks
    weighted by the target anchor's class logit.

    Results are equivalent to the original RISE paper: the final heatmap
    shows ``E[M(x) * s(M ⊙ I)]`` where *s* is the one2one class score at
    the same anchor that produced the detection being explained.
    """

    needs_gradients = False
    _supports_shared_forward = False

    def __init__(
        self,
        model,
        target_layer: int | None = None,
        image_size: int = 640,
        N: int = 8000,
        downscale: int = 4,
        mask_prob: float = 0.5,
    ):
        self.N = N
        self.downscale = downscale
        self.mask_prob = mask_prob
        super().__init__(model, target_layer, image_size)

        s = downscale
        h, w = max(1, image_size // s), max(1, image_size // s)
        device = self.device
        masks = torch.rand(N, 1, h, w, device=device)
        masks = (masks > (1 - mask_prob)).float()
        self.masks = masks

    def __call__(
        self,
        image: Any,
        class_id: int,
        detection_index: int = 0,
        strict: bool = True,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.5,
    ) -> GradCAMResult:
        self._raw_activations.clear()
        tensor, orig_bgr, letterbox_params = self._preprocess(image)

        self.net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            y, _ = self.net(tensor)

        if detection_index < 0 or detection_index >= y.shape[1]:
            raise ValueError(
                f"detection_index must be in [0, {y.shape[1] - 1}], got {detection_index}"
            )

        feats = self._get_feats()
        one2one_out, topk_scores, class_ids, anchor_indices = self._reconstruct_one2one(feats, y)

        predicted_class = int(class_ids[0, detection_index, 0].item())
        confidence = float(topk_scores[0, detection_index, 0].item())
        anchor_idx = int(anchor_indices[0, detection_index, 0].item())
        box_letterboxed = y[0, detection_index, :4].detach().cpu().numpy()

        if strict and predicted_class != class_id:
            pred_name = self.names.get(predicted_class, str(predicted_class))
            req_name = self.names.get(class_id, str(class_id))
            raise ValueError(
                f"detection_index={detection_index} is class_id={predicted_class} ({pred_name}, "
                f"confidence={confidence:.4f}) in the model's own output, not "
                f"class_id={class_id} ({req_name}) as requested."
            )

        level, row, col = self._anchor_to_level(anchor_idx)
        target_layer_idx = self.target_layer_idx or self.feat_layer_indices[level]

        H, W = tensor.shape[2:]
        saliency = torch.zeros(H, W, dtype=torch.float32, device=self.device)
        total_weight = 0.0

        for i in range(self.N):
            mask = self.masks[i]
            mask_up = F.interpolate(
                mask[None], (H, W), mode="bilinear", align_corners=False
            )

            masked_tensor = tensor * mask_up

            with torch.no_grad():
                self._raw_activations.clear()
                y_masked, _ = self.net(masked_tensor)
                feats_masked = self._get_feats()
                one2one_out = self.detect.forward_head(feats_masked, **self.detect.one2one)
                score = one2one_out["scores"][0, class_id, anchor_idx].item()

            if np.isfinite(score):
                saliency += mask_up[0, 0].detach() * score
                total_weight += score

            if (i + 1) % 100 == 0 or i == 0:
                print(f"\r  RISE: mask {i + 1}/{self.N}  (score={score:.4f})", end="", file=sys.stderr)

        print(file=sys.stderr)

        if total_weight > 0:
            saliency /= total_weight

        cam_np = saliency.cpu().numpy().astype(np.float32)
        mn, mx = cam_np.min(), cam_np.max()
        cam_np = (cam_np - mn) / (mx - mn + 1e-8)
        cam_letterboxed = cv2.resize(cam_np, (self.image_size, self.image_size))

        overlay_rgb, cam_original = postprocess_cam(
            cam_letterboxed, letterbox_params, orig_bgr,
            self.image_size, colormap, alpha,
        )
        box_original = letterbox_to_original(box_letterboxed, letterbox_params)

        result = GradCAMResult(
            overlay=overlay_rgb,
            cam=cam_original,
            cam_letterboxed=cam_letterboxed,
            class_id=class_id,
            class_name=self.names.get(class_id, str(class_id)),
            confidence=confidence,
            box_xyxy_letterboxed=box_letterboxed,
            box_xyxy_original=box_original,
            anchor_index=anchor_idx,
            feature_level=level,
            grid_row=row,
            grid_col=col,
            target_layer=target_layer_idx,
        )
        self.last_result = result
        return result


# --------------------------------------------------------------------------- #
#  LIME -- Local Interpretable Model-agnostic Explanations
# --------------------------------------------------------------------------- #

class LIME(CAMBase):
    """Local Interpretable Model-agnostic Explanations (Ribeiro et al. 2016).

    Segments the input into superpixels (via skimage), generates random
    subsets of superpixels, runs a forward pass per subset, and fits a
    sparse linear model (Ridge) to approximate the decision boundary.

    Requires ``scikit-image`` and ``scikit-learn``::

        pip install scikit-image scikit-learn

    The heatmap shows which superpixels most influence the target anchor's
    class logit.
    """

    needs_gradients = False
    _supports_shared_forward = False

    def __init__(
        self,
        model,
        target_layer: int | None = None,
        image_size: int = 640,
        n_superpixels: int = 50,
        n_perturbations: int = 500,
        kernel_width: float = 0.25,
    ):
        self.n_superpixels = n_superpixels
        self.n_perturbations = n_perturbations
        self.kernel_width = kernel_width
        super().__init__(model, target_layer, image_size)

    def __call__(
        self,
        image: Any,
        class_id: int,
        detection_index: int = 0,
        strict: bool = True,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.5,
    ) -> GradCAMResult:
        self._raw_activations.clear()
        tensor, orig_bgr, letterbox_params = self._preprocess(image)

        self.net.zero_grad(set_to_none=True)
        with torch.enable_grad():
            y, _ = self.net(tensor)

        if detection_index < 0 or detection_index >= y.shape[1]:
            raise ValueError(
                f"detection_index must be in [0, {y.shape[1] - 1}], got {detection_index}"
            )

        feats = self._get_feats()
        one2one_out, topk_scores, class_ids, anchor_indices = self._reconstruct_one2one(feats, y)

        predicted_class = int(class_ids[0, detection_index, 0].item())
        confidence = float(topk_scores[0, detection_index, 0].item())
        anchor_idx = int(anchor_indices[0, detection_index, 0].item())
        box_letterboxed = y[0, detection_index, :4].detach().cpu().numpy()

        if strict and predicted_class != class_id:
            pred_name = self.names.get(predicted_class, str(predicted_class))
            req_name = self.names.get(class_id, str(class_id))
            raise ValueError(
                f"detection_index={detection_index} is class_id={predicted_class} ({pred_name}, "
                f"confidence={confidence:.4f}) in the model's own output, not "
                f"class_id={class_id} ({req_name}) as requested."
            )

        level, row, col = self._anchor_to_level(anchor_idx)
        target_layer_idx = self.target_layer_idx or self.feat_layer_indices[level]

        H, W = tensor.shape[2:]

        # ---- Superpixel segmentation (on the letterboxed RGB image) ----
        try:
            from skimage.segmentation import quickshift
        except ImportError:
            raise ImportError(
                "LIME requires scikit-image.  Install: pip install scikit-image"
            )

        letterboxed_rgb = (tensor[0].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        segments = quickshift(letterboxed_rgb, kernel_size=4, max_dist=200, ratio=0.2)
        unique_labels = np.unique(segments)
        n_sp = len(unique_labels)
        sp_to_idx = {lab: j for j, lab in enumerate(unique_labels)}

        # ---- Generate perturbations ----
        rng = np.random.RandomState(0)
        perturbations = rng.binomial(1, 0.5, (self.n_perturbations, n_sp)).astype(np.float64)
        perturbations[0] = 1.0

        scores = np.empty(self.n_perturbations, dtype=np.float64)

        for i in range(self.n_perturbations):
            mask = np.zeros((H, W), dtype=np.float32)
            for j, lab in enumerate(unique_labels):
                if perturbations[i, j] > 0.5:
                    mask[segments == lab] = 1.0

            mask_t = torch.from_numpy(mask).to(self.device).float()
            masked_tensor = tensor * mask_t[None, None]

            with torch.no_grad():
                self._raw_activations.clear()
                y_masked, _ = self.net(masked_tensor)
                feats_masked = self._get_feats()
                one2one_out = self.detect.forward_head(feats_masked, **self.detect.one2one)
                scores[i] = one2one_out["scores"][0, class_id, anchor_idx].item()

            if (i + 1) % 50 == 0 or i == 0:
                print(f"\r  LIME: sample {i + 1}/{self.n_perturbations}", end="", file=sys.stderr)

        print(file=sys.stderr)

        # ---- Fit linear model ----
        try:
            from sklearn.linear_model import Ridge
        except ImportError:
            raise ImportError(
                "LIME requires scikit-learn.  Install: pip install scikit-learn"
            )

        distances = np.sqrt(
            ((perturbations - perturbations[0:1]) ** 2).sum(axis=1)
        ) / n_sp
        kernel_weights = np.sqrt(
            np.exp(-(distances ** 2) / (self.kernel_width ** 2))
        )

        model = Ridge(alpha=1.0, fit_intercept=True)
        model.fit(perturbations, scores, sample_weight=kernel_weights)

        heatmap = np.zeros((H, W), dtype=np.float32)
        coefs = model.coef_
        for j, lab in enumerate(unique_labels):
            heatmap[segments == lab] = coefs[j]

        heatmap = np.maximum(heatmap, 0)

        cam_letterboxed = cv2.resize(heatmap, (self.image_size, self.image_size))

        overlay_rgb, cam_original = postprocess_cam(
            cam_letterboxed, letterbox_params, orig_bgr,
            self.image_size, colormap, alpha,
        )
        box_original = letterbox_to_original(box_letterboxed, letterbox_params)

        result = GradCAMResult(
            overlay=overlay_rgb,
            cam=cam_original,
            cam_letterboxed=cam_letterboxed,
            class_id=class_id,
            class_name=self.names.get(class_id, str(class_id)),
            confidence=confidence,
            box_xyxy_letterboxed=box_letterboxed,
            box_xyxy_original=box_original,
            anchor_index=anchor_idx,
            feature_level=level,
            grid_row=row,
            grid_col=col,
            target_layer=target_layer_idx,
        )
        self.last_result = result
        return result
