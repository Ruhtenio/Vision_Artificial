"""
contour_estimator.py
────────────────────
Lightweight depth estimator using OpenCV edge detection + contour analysis.
Zero external ML dependencies — runs on any machine.

Strategy
--------
1. Convert the frame to grayscale and apply a Gaussian blur.
2. Run Canny edge detection to find boundaries.
3. Dilate the edge map to create proximity halos around detected shapes.
4. Apply a mild vertical weight gradient (reduced range vs original to avoid
   biasing the floor — VisionSystem's ground mask handles floor exclusion).
5. Overlay large-area contours with an intensity proportional to their area.
6. Blend the two maps and return a uint8 depth image (bright = close).

False-positive mitigations applied here
----------------------------------------
* Vertical weight range reduced from [0.2, 1.0] → [0.35, 0.75].
  Less aggressive floor bias.  VisionSystem's ground_mask_pct handles the rest.
* min_contour_area raised to 600 px² (was 400) — filters more noise/texture.
* Canny high threshold raised to 150 — only strong edges trigger detection.
* Blend weights flattened to 50/50 — proximity halo and contour equally trusted.
"""
from __future__ import annotations

import cv2
import numpy as np

from perception.depth_estimators.base_estimator import DepthEstimator


class ContourEstimator(DepthEstimator):
    """
    OpenCV-based proximity estimator — no GPU or heavy models required.

    Parameters
    ----------
    canny_low / canny_high : int
        Hysteresis thresholds for Canny edge detection.
        Higher high-threshold = only strong, well-defined edges detected.
    min_contour_area : int
        Contours smaller than this (px²) are ignored as noise.
        Raised to 600 to filter fine texture and background pattern noise.
    blur_kernel : int
        Gaussian blur kernel size (must be odd).
        Larger = smoother, fewer spurious edges.
    dilate_iterations : int
        How many times to dilate the edge map (larger = wider proximity halos).
    y_weight_top / y_weight_bottom : float
        Vertical gradient range.  Reduced vs original to lower floor bias.
        VisionSystem.ground_mask_pct is the primary defence against floor FP.
    """

    def __init__(
        self,
        canny_low: int = 40,
        canny_high: int = 130,
        min_contour_area: int = 500,
        blur_kernel: int = 5,
        dilate_iterations: int = 2,
        y_weight_top: float = 0.0,
        y_weight_bottom: float = 0.70,
    ) -> None:
        self._canny_low = canny_low
        self._canny_high = canny_high
        self._min_contour_area = min_contour_area
        self._blur_kernel = blur_kernel
        self._dilate_iterations = dilate_iterations
        self._y_weight_top = y_weight_top
        self._y_weight_bottom = y_weight_bottom
        # Pre-build structuring element — large kernel = wide halo
        self._dilate_kernel = np.ones((17, 17), dtype=np.uint8)

    # ------------------------------------------------------------------
    def estimate(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]

        # ── 1. Edge detection ─────────────────────────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(
            gray, (self._blur_kernel, self._blur_kernel), 0
        )
        edges = cv2.Canny(blurred, self._canny_low, self._canny_high)

        # ── 2. Proximity halo from dilated edges ──────────────────────
        dilated = cv2.dilate(
            edges, self._dilate_kernel, iterations=self._dilate_iterations
        )
        proximity = dilated.astype(np.float32) / 255.0

        # ── 3. Vertical weight (mild gradient) ────────────────────────
        # y_weight_top=0.0 means rows at the TOP of the ROI contribute
        # nothing when there are no edges — eliminates the ~20% baseline
        # that appeared when the camera had ambient noise or vignetting.
        # The ground mask in VisionSystem already removes the floor rows,
        # so we don't need a large bottom weight here.
        y_weights = np.linspace(
            self._y_weight_top, self._y_weight_bottom,
            h, dtype=np.float32
        ).reshape(-1, 1)
        y_map = np.tile(y_weights, (1, w))

        # ── 4. Contour-based hazard layer ─────────────────────────────
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour_mask = np.zeros((h, w), dtype=np.float32)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self._min_contour_area:
                # Normalise area: 600 px² → 0.075;  8000 px² → 1.0
                intensity = float(np.clip(area / 8_000.0, 0.0, 1.0))
                cv2.drawContours(
                    contour_mask, [cnt], contourIdx=-1,
                    color=intensity, thickness=cv2.FILLED,
                )

        # ── 5. Blend: 50% halo·weight + 50% contour ──────────────────
        # Flatter blend (was 0.55 / 0.45) — neither channel dominates.
        combined = proximity * y_map * 0.50 + contour_mask * 0.50
        combined = np.clip(combined, 0.0, 1.0)
        return (combined * 255).astype(np.uint8)
