"""
obstacle_map.py
───────────────
Shared domain contract between the Perception and Brain layers.
Pure data – no logic, no imports of other project modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class ObstacleMap:
    """
    Simplified per-zone obstacle representation produced by VisionSystem
    and consumed by CollisionController.

    Attributes
    ----------
    left / center / right : float
        Danger score in [0.0, 1.0].
        0.0 = fully clear, 1.0 = critical obstacle.
    raw_depth : np.ndarray
        Single-channel (H×W) uint8 depth map for visualisation only.
        255 = closest / most dangerous, 0 = farthest / safe.
    """

    left:   float = 0.0
    center: float = 0.0
    right:  float = 0.0
    raw_depth: np.ndarray = field(
        default_factory=lambda: np.zeros((1, 1), dtype=np.uint8),
        repr=False,
        compare=False,
    )

    def max_danger(self) -> float:
        """Returns the highest danger score across all zones."""
        return max(self.left, self.center, self.right)

    def __str__(self) -> str:
        return (
            f"ObstacleMap(L={self.left:.2f} "
            f"C={self.center:.2f} "
            f"R={self.right:.2f})"
        )
