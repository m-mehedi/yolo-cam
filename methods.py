from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import CAMBase


class CAM_GradCAM(CAMBase):
    """Element-wise Grad-CAM (default).  ``ReLU(sum_c grad_c * A_c)``."""

    def _compute_raw_cam(self, activation: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        return F.relu((gradient * activation).sum(dim=1, keepdim=True))


class CAM_GradCAM_GAP(CAMBase):
    """Original GAP-based Grad-CAM (Selvaraju et al. 2017)."""

    def _compute_raw_cam(self, activation: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        return F.relu((weights * activation).sum(dim=1, keepdim=True))


class CAM_GradCAMPlusPlus(CAMBase):
    """Grad-CAM++ (Chattopadhay et al. 2018) -- spatially weighted positive gradients."""

    def _compute_raw_cam(self, activation: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        grad_2 = gradient ** 2
        grad_3 = grad_2 * gradient
        sum_act = activation.sum(dim=(2, 3), keepdim=True)
        denom = 2 * grad_2 + sum_act * grad_3 + eps
        alpha = grad_2 / denom
        alpha = torch.where(gradient != 0, alpha, torch.tensor(0.0, device=gradient.device))
        weights = (F.relu(gradient) * alpha).sum(dim=(2, 3), keepdim=True)
        return F.relu((weights * activation).sum(dim=1, keepdim=True))


class CAM_EigenCAM(CAMBase):
    """Eigen-CAM (Muhammad & Yeasin 2020) -- PCA first component of activations."""

    needs_gradients = False

    def _compute_raw_cam(self, activation: torch.Tensor, gradient: None = None) -> torch.Tensor:
        B, C, H, W = activation.shape
        a = activation[0].reshape(C, H * W)
        a = a - a.mean(dim=1, keepdim=True)
        a_t = a.T
        _, _, Vh = torch.linalg.svd(a_t, full_matrices=False)
        cam = (a_t @ Vh[0]).reshape(1, 1, H, W)
        return F.relu(cam)


class CAM_LayerCAM(CAMBase):
    """LayerCAM (Jiang et al. 2021) -- ``ReLU(sum_c ReLU(grad_c) * ReLU(A_c))``."""

    def _compute_raw_cam(self, activation: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        return (F.relu(gradient) * F.relu(activation)).sum(dim=1, keepdim=True)
