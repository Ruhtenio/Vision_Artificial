"""
midas_estimator.py
------------------
MiDaS-based monocular depth estimator (Intel ISL).
Requires: pip install torch torchvision timm

Usage
-----
    from perception.depth_estimators.midas_estimator import MiDaSEstimator
    estimator = MiDaSEstimator(model_type="MiDaS_small")

Supported model_type values
---------------------------
"MiDaS_small"  -- fast, ~80 MB, suitable for real-time on CPU.
"DPT_Hybrid"   -- better quality, ~300 MB, GPU recommended.
"DPT_Large"    -- highest quality, ~400 MB, GPU required for real-time.

WHY CLEAR CORRIDORS TRIGGER FALSE POSITIVES WITH MiDaS (and how we fix it)
---------------------------------------------------------------------------
MiDaS outputs RELATIVE depth: it always normalises the scene so that
the closest visible point = max and the farthest = min.

Problem in a clear hallway:
  - The floor at 0.5 m maps to 1.0  (255 -> DANGER)
  - The end of corridor at 10 m maps to 0.0  (0 -> safe)
  - Everything in between is stretched over [0, 255]
  - Result: system thinks the hallway IS blocked.

Two-stage fix applied in estimate():

  1. PERCENTILE NORMALIZATION (2nd-98th percentile as bounds)
     Prevents a single very-bright or very-dark pixel from collapsing scale.

  2. GAMMA CORRECTION (gamma > 1, default 1.8)
     Applies a non-linear curve:  output = input ^ gamma
     Compresses mid-range depth values toward 0 while keeping only
     truly close objects at high danger scores.

     Example with gamma = 1.8:
       raw 1.00  (closest)  ->  1.000  -> 255  (danger)
       raw 0.80  (near)     ->  0.655  -> 167
       raw 0.60  (mid)      ->  0.354  ->  90
       raw 0.40  (far-mid)  ->  0.190  ->  48
       raw 0.20  (far)      ->  0.072  ->  18  (safe)
"""
from __future__ import annotations

import numpy as np

from perception.depth_estimators.base_estimator import DepthEstimator


class MiDaSEstimator(DepthEstimator):
    """
    Monocular depth estimation using Intel's MiDaS model via torch.hub.

    Parameters
    ----------
    model_type : str
        One of "MiDaS_small", "DPT_Hybrid", "DPT_Large".
    depth_gamma : float
        Gamma exponent applied after normalisation + inversion.
        Values > 1.0 compress mid-range scores, requiring objects to be
        truly close to register as dangerous.
        Default: 1.8.  Moderate compression -- detects mid-range objects.
    norm_low_pct : float
        Lower scene percentile used as normalisation floor (default 2.0).
    norm_high_pct : float
        Upper scene percentile used as normalisation ceiling (default 98.0).
    input_size : int
        Frame is resized to (input_size x input_size) BEFORE being fed to
        the MiDaS transform + model.  Smaller = faster inference.
        Default: 256.  Native resolution of MiDaS_small (~10-12 FPS on CPU).
        Use 192 or 160 for more speed at the cost of depth quality.
    """

    SUPPORTED_MODELS = ("MiDaS_small", "DPT_Hybrid", "DPT_Large")

    def __init__(
        self,
        model_type: str = "MiDaS_small",
        depth_gamma: float = 1.8,
        norm_low_pct: float = 2.0,
        norm_high_pct: float = 98.0,
        input_size: int = 256,
    ) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "MiDaSEstimator requires PyTorch.\n"
                "Install with:  pip install torch torchvision timm\n"
                f"Original error: {exc}"
            ) from exc

        try:
            import timm  # noqa: F401 -- required by MiDaS backbone
        except ImportError as exc:
            raise ImportError(
                "MiDaSEstimator requires 'timm' (PyTorch Image Models).\n"
                "Install with:  pip install timm\n"
                f"Original error: {exc}"
            ) from exc

        import torchvision  # noqa: F401 -- validates torchvision is present

        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"model_type must be one of {self.SUPPORTED_MODELS}, "
                f"got {model_type!r}"
            )

        if not (1.0 <= depth_gamma <= 4.0):
            raise ValueError(
                f"depth_gamma must be in [1.0, 4.0], got {depth_gamma}"
            )

        self._torch = torch
        self._gamma = float(depth_gamma)
        self._norm_low = float(norm_low_pct)
        self._norm_high = float(norm_high_pct)
        self._input_size = int(input_size)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[MiDaS] Loading '{model_type}' on {self._device} ...")
        self._model = torch.hub.load(
            "intel-isl/MiDaS", model_type, trust_repo=True
        )
        self._model.to(self._device).eval()

        transforms = torch.hub.load(
            "intel-isl/MiDaS", "transforms", trust_repo=True
        )
        self._transform = (
            transforms.small_transform
            if model_type == "MiDaS_small"
            else transforms.dpt_transform
        )
        print(
            f"[MiDaS] Ready | gamma={self._gamma}  "
            f"input={self._input_size}px  "
            f"norm=[{self._norm_low}%-{self._norm_high}%]"
        )

    # ------------------------------------------------------------------
    def estimate(self, frame: np.ndarray) -> np.ndarray:
        """
        Run MiDaS inference and return a collision-safe depth map.

        Pipeline
        --------
        1. BGR -> RGB.
        2. Resize to input_size x input_size (FPS optimisation).
        3. MiDaS transform + neural network inference (no_grad).
        4. Bicubic upsample back to the ORIGINAL frame size.
        5. Percentile-clipped normalisation -> [0.0, 1.0].
        6. Invert:
           MiDaS convention: HIGH value = FAR from camera.
           Our convention:  HIGH value = CLOSE (danger).
           Therefore:  depth = 1.0 - depth
        7. Gamma correction -> compress mid-range, keep only truly
           close objects at dangerous scores.
        8. Cast to uint8 [0, 255].
        """
        import cv2

        h_orig, w_orig = frame.shape[:2]

        # Step 1: BGR -> RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Step 2: Resize to input_size for faster inference
        if self._input_size != max(h_orig, w_orig):
            small = cv2.resize(
                rgb,
                (self._input_size, self._input_size),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            small = rgb

        # Step 3: Transform + inference
        input_batch = self._transform(small).to(self._device)

        with self._torch.no_grad():
            prediction = self._model(input_batch)

        # Step 4: Upsample prediction back to original frame resolution
        # prediction shape from MiDaS: [B, H, W]  (e.g. [1, 256, 256])
        # interpolate expects [B, C, H, W], so we add the channel dim at pos 1
        prediction = self._torch.nn.functional.interpolate(
            prediction.unsqueeze(1),          # [1, 256, 256] -> [1, 1, 256, 256]
            size=(h_orig, w_orig),
            mode="bicubic",
            align_corners=False,
        ).squeeze()                           # -> [h_orig, w_orig]

        depth = prediction.cpu().numpy().astype(np.float32)

        # Step 5: Percentile-clipped normalisation
        # Scene percentiles prevent a single bright/dark pixel from
        # collapsing the entire depth scale (e.g. reflective floor).
        d_low  = float(np.percentile(depth, self._norm_low))
        d_high = float(np.percentile(depth, self._norm_high))

        span = d_high - d_low
        if span < 1e-6:
            return np.zeros((h_orig, w_orig), dtype=np.uint8)

        depth = np.clip((depth - d_low) / span, 0.0, 1.0)

        # Step 6: INVERT -- MiDaS HIGH=FAR, we need HIGH=CLOSE
        depth = 1.0 - depth

        # Step 7: Gamma correction
        # gamma=1.8: raw 0.80 -> 0.655, raw 0.60 -> 0.354, raw 0.40 -> 0.190
        depth = np.power(depth, self._gamma)

        # Step 8: uint8 output  [0=lejos/safe, 255=cerca/peligro]
        return (np.clip(depth, 0.0, 1.0) * 255).astype(np.uint8)
