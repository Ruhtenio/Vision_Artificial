"""
base_estimator.py
─────────────────
Abstract base class for all depth / proximity estimators.
Concrete implementations must be swappable without touching VisionSystem.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class DepthEstimator(ABC):
    """
    Contract for depth estimation backends.

    All implementations must accept a BGR frame and return a single-channel
    uint8 depth map of the same spatial dimensions.

    Convention
    ----------
    Pixel value 255  →  closest / most dangerous region.
    Pixel value 0    →  farthest / safest region.
    """

    @abstractmethod
    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        frame : np.ndarray
            BGR image, shape (H, W, 3), dtype uint8.

        Returns
        -------
        np.ndarray
            Single-channel depth map, shape (H, W), dtype uint8, values in [0, 255].
        """
        ...
