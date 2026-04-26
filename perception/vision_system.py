"""
vision_system.py
----------------
Perception layer: captures frames and converts them into ObstacleMaps.

Key design decisions
--------------------
* Uses a background thread (_ThreadedCapture) to continuously drain the
  camera buffer.  This is critical for virtual cameras (Camo, OBS Virtual
  Cam, DroidCam, etc.) that suffer from frame stacking when the consumer
  is slower than the producer.

* VisionSystem is decoupled from the depth backend via DepthEstimator DI.

* Anti-false-positive mechanisms (all configurable):
    1. Ground Mask   -- ignores the bottom N% of the frame (floor != obstacle).
    2. ROI Crop      -- ignores extreme horizontal edges (lens distortion).
    3. Fail-safe     -- depth=0 pixels treated as max danger (unknown = danger).
    4. ROI Weighting -- bottom half of ROI has 1.5x weight (closer to robot base).
    5. EMA Smoothing -- exponential moving average across frames (temporal noise).
    6. Relative Scoring -- subtracts scene baseline for MiDaS relative depth.
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from perception.depth_estimators.base_estimator import DepthEstimator
from perception.obstacle_map import ObstacleMap


# -- Threaded capture ----------------------------------------------------------

class _ThreadedCapture:
    """
    Reads frames from cv2.VideoCapture in a daemon thread so the main
    loop always sees the *latest* available frame instead of a buffered one.

    This eliminates the rubber-band / lag effect common with virtual cameras.
    """

    _STARTUP_TIMEOUT_S = 8.0

    def __init__(self, source: int | str) -> None:
        src = int(source) if str(source).isdigit() else source
        self._cap = cv2.VideoCapture(src)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source!r}")

        # Reduce the internal driver buffer to a single frame
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = True

        self._thread = threading.Thread(
            target=self._update,
            daemon=True,
            name="capture-thread",
        )
        self._thread.start()

        # Block until the first real frame arrives (or timeout)
        deadline = time.monotonic() + self._STARTUP_TIMEOUT_S
        while self._frame is None and time.monotonic() < deadline:
            time.sleep(0.02)

        if self._frame is None:
            self.release()
            raise RuntimeError(
                f"No frames received from source {source!r} "
                f"within {self._STARTUP_TIMEOUT_S}s."
            )

    def _update(self) -> None:
        """Background loop: grab + decode as fast as possible."""
        while self._running:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.005)

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self._cap.release()


# -- VisionSystem --------------------------------------------------------------

class VisionSystem:
    """
    Single responsibility: capture a frame and produce an ObstacleMap.

    Anti-false-positive parameters
    --------------------------------
    ground_mask_pct : float
        Fraction of the frame height to ignore from the BOTTOM.
        The floor is always "close" to the camera -- masking it avoids
        treating normal ground as an obstacle.
        Default: 0.40  (ignore bottom 40%).

    roi_h_margin_pct : float
        Fraction of the frame width to ignore from EACH SIDE.
        Extreme lens edges often have barrel distortion and bright artifacts.
        Default: 0.05  (ignore leftmost/rightmost 5% of width each side)

    ema_alpha : float
        Smoothing factor for Exponential Moving Average (EMA).
        alpha = 0.3 means 30% current frame, 70% history.
        Higher = more responsive but noisier.
        Lower  = smoother but slower to react.
        Default: 0.3

    percentile : float
        Percentile of depth pixels used as the raw zone score.
        Higher = less sensitive but misses real obstacles.
        Default: 90.0  -- balanced sensitivity and noise rejection.

    noise_floor_clip : float
        Scores below this value after smoothing are clamped to 0.0.
        Eliminates persistent low-level baseline noise.
        Default: 0.15

    bottom_weight : float
        Weight multiplier for pixels in the bottom half of the ROI.
        Bottom pixels are closer to the robot base and more dangerous.
        Default: 1.5  (50% extra weight for bottom half).

    relative_scoring : bool
        When True, subtracts the minimum zone score from all zones.
        Essential for MiDaS relative depth to avoid corridor false positives.
        Default: True.

    absolute_override_threshold : float
        Minimum zone score above which relative_scoring is bypassed and raw
        absolute scores are used (all-blocked safety override).
        Default: 0.78.
    """

    def __init__(
        self,
        estimator: DepthEstimator,
        source: int | str = 0,
        num_zones: int = 3,
        percentile: float = 90.0,
        ground_mask_pct: float = 0.40,
        roi_h_margin_pct: float = 0.05,
        ema_alpha: float = 0.3,
        noise_floor_clip: float = 0.15,
        bottom_weight: float = 1.5,
        relative_scoring: bool = True,
        absolute_override_threshold: float = 0.78,
    ) -> None:
        self._estimator = estimator
        self._capture = _ThreadedCapture(source)
        self._num_zones = num_zones
        self._percentile = percentile
        self._ground_mask_pct = ground_mask_pct
        self._roi_h_margin_pct = roi_h_margin_pct
        self._noise_floor = float(noise_floor_clip)
        self._relative_scoring = bool(relative_scoring)
        self._abs_override = float(absolute_override_threshold)
        self._bottom_weight = float(bottom_weight)

        # EMA state: one smoothed score per zone
        self._ema_alpha = float(ema_alpha)
        self._ema_scores: list[float] = [0.0] * num_zones

        # Debug frame counter
        self._frame_count = 0

    # ------------------------------------------------------------------
    def capture_frame(self) -> Optional[np.ndarray]:
        """Return the latest available frame, or None if not ready yet."""
        success, frame = self._capture.read()
        return frame if success else None

    # ------------------------------------------------------------------
    def compute_obstacle_map(self, frame: np.ndarray) -> ObstacleMap:
        """
        Run depth estimation and return a smoothed, masked ObstacleMap.

        Pipeline
        --------
        1. Estimate raw depth map  (full frame, uint8 [0-255]).
        2. Apply Ground Mask       (crop away bottom rows -- floor ignored).
        3. Apply ROI Horizontal    (crop away distorted edge columns).
        4. Fail-safe null data     (depth=0 pixels -> 255, unknown = danger).
        5. Build vertical weight   (bottom half of ROI gets 1.5x weight).
        6. Compute weighted per-zone score (percentile of weighted pixels).
        7. EMA smoothing           (temporal noise filter).
        8. Noise floor clip        (kill residual baseline noise).
        9. Relative scoring        (subtract scene baseline for MiDaS).

        Returns
        -------
        ObstacleMap
            Smoothed left / center / right scores in [0.0, 1.0].
            raw_depth carries the FULL (unmasked) depth map for HUD display.
        """
        # -- Step 1: Depth estimation ------------------------------------------
        depth_map = self._estimator.estimate(frame)
        h, w = depth_map.shape[:2]

        # -- Step 2: Ground Mask -- remove floor rows --------------------------
        roi_y_end = max(1, int(h * (1.0 - self._ground_mask_pct)))

        # -- Step 3: ROI horizontal crop -- remove distorted edges -------------
        roi_x_start = int(w * self._roi_h_margin_pct)
        roi_x_end   = w - roi_x_start
        roi_x_end   = max(roi_x_start + 1, roi_x_end)

        # Masked region used for scoring (does NOT affect raw_depth display)
        roi = depth_map[:roi_y_end, roi_x_start:roi_x_end].copy()
        roi_h, roi_w = roi.shape

        # -- Step 4: Fail-safe null data ---------------------------------------
        # MiDaS returns 0 for pixels where it can't estimate depth (dark
        # materials, reflections, out-of-range).  In a fail-safe system,
        # unknown = danger, so we map 0 -> 255 (maximum proximity).
        roi[roi == 0] = 255

        # -- Step 5: Build vertical weight map ---------------------------------
        # Bottom half of ROI is closer to robot base -> higher danger weight.
        # Top half = 1.0, bottom half = bottom_weight (default 1.5).
        vert_weights = np.ones(roi_h, dtype=np.float32)
        mid = roi_h // 2
        vert_weights[mid:] = self._bottom_weight
        # Reshape for broadcasting: (roi_h, 1) so it multiplies each row
        vert_weights = vert_weights.reshape(-1, 1)

        # Apply weights to ROI (produces float32 weighted depth)
        weighted_roi = roi.astype(np.float32) * vert_weights

        # -- Step 6: Per-zone weighted percentile score ------------------------
        zone_w = roi_w // self._num_zones
        raw_scores: list[float] = []

        for i in range(self._num_zones):
            x0 = i * zone_w
            x1 = roi_w if i == self._num_zones - 1 else (i + 1) * zone_w
            zone_pixels = weighted_roi[:, x0:x1]

            if zone_pixels.size == 0:
                raw_scores.append(0.0)
                continue

            # Percentile of weighted pixel values, normalised to [0, 1]
            # Max possible value = 255 * bottom_weight = 382.5 with default 1.5
            max_val = 255.0 * self._bottom_weight
            score = float(np.percentile(zone_pixels, self._percentile)) / max_val
            raw_scores.append(float(np.clip(score, 0.0, 1.0)))

        # -- Step 7: EMA smoothing (temporal filter) ---------------------------
        # new_ema = alpha * current + (1 - alpha) * previous_ema
        for i in range(self._num_zones):
            self._ema_scores[i] = (
                self._ema_alpha * raw_scores[i]
                + (1.0 - self._ema_alpha) * self._ema_scores[i]
            )

        smoothed = list(self._ema_scores)

        # -- Step 8: Noise floor clip ------------------------------------------
        smoothed = [
            0.0 if s < self._noise_floor else s
            for s in smoothed
        ]

        # -- Step 9: Relative scoring (MiDaS anti-false-positive) --------------
        if self._relative_scoring:
            min_zone = min(smoothed)
            if min_zone < self._abs_override:
                smoothed = [
                    float(np.clip(s - min_zone, 0.0, 1.0))
                    for s in smoothed
                ]
            # else: all-blocked scene, keep absolute scores for STOP/REVERSE

        # -- Debug print every 30 frames ---------------------------------------
        self._frame_count += 1
        if self._frame_count % 30 == 0:
            print(
                f"  [VISION] raw={[f'{s:.2f}' for s in raw_scores]}  "
                f"ema={[f'{e:.2f}' for e in self._ema_scores]}  "
                f"final={[f'{s:.2f}' for s in smoothed]}  "
                f"rel={'ON' if self._relative_scoring else 'OFF'}"
            )

        return ObstacleMap(
            left=smoothed[0],
            center=smoothed[1],
            right=smoothed[2],
            raw_depth=depth_map,
        )

    def release(self) -> None:
        self._capture.release()
