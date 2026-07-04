from .types import GradCAMResult
from .base import CAMBase
from .methods import (
    CAM_GradCAM,
    CAM_GradCAM_GAP,
    CAM_GradCAMPlusPlus,
    CAM_EigenCAM,
    CAM_LayerCAM,
)
from .model_free import RISE, LIME
from .compare import compare, CAM_METHODS, CAM_HELP

# Backward-compatible alias
GradCAM = CAM_GradCAM

__all__ = [
    "GradCAMResult",
    "CAMBase",
    "CAM_GradCAM",
    "CAM_GradCAM_GAP",
    "CAM_GradCAMPlusPlus",
    "CAM_EigenCAM",
    "CAM_LayerCAM",
    "RISE",
    "LIME",
    "GradCAM",
    "compare",
    "CAM_METHODS",
    "CAM_HELP",
]
