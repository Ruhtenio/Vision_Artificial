"""
visualizer.py
─────────────
Pure rendering layer — composites a HUD on top of the camera frame.

Responsibilities (only!):
  • Draw translucent zone overlays (left / centre / right) colour-coded by danger.
  • Render a per-zone danger bar with a percentage label.
  • Show the current Action in a badge (top-right corner).
  • Display a colour-mapped depth minimap (bottom-left corner).
  • Show live FPS (top-left corner).
  • Draw a subtle title bar.

This class has ZERO knowledge of:
  • How frames are captured.
  • How the ObstacleMap was computed.
  • What robot will execute the action.
"""
from __future__ import annotations

import cv2
import numpy as np

from brain.actions import Action
from perception.obstacle_map import ObstacleMap


# ── Palette (BGR) ─────────────────────────────────────────────────────────────
_COL_SAFE     = (60,  200,  80)   # Green
_COL_CAUTION  = (20,  200, 220)   # Yellow
_COL_WARNING  = (20,  130, 255)   # Orange
_COL_DANGER   = (30,   30, 210)   # Red
_COL_WHITE    = (255, 255, 255)
_COL_BLACK    = ( 10,  10,  10)
_COL_ACCENT   = (220, 170,  30)   # Gold / amber
_COL_DARK_BG  = ( 18,  18,  28)   # Near-black panel background

# ── Action badge config ────────────────────────────────────────────────────────
_ACTION_CFG: dict[Action, dict] = {
    Action.FORWARD:    {"label": "▶  FORWARD",    "color": (50, 190, 70)},
    Action.STOP:       {"label": "■  STOP",        "color": (30,  30, 210)},
    Action.MOVE_LEFT:  {"label": "◀  TURN LEFT",  "color": (20, 190, 200)},
    Action.MOVE_RIGHT: {"label": "  TURN RIGHT ▶","color": (20, 190, 200)},
    Action.REVERSE:    {"label": "◀◀ REVERSE",    "color": (20, 150, 240)},
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _danger_color(score: float) -> tuple[int, int, int]:
    """Map a danger score [0, 1] to a BGR colour."""
    if score < 0.30:
        return _COL_SAFE
    if score < 0.50:
        return _COL_CAUTION
    if score < 0.68:
        return _COL_WARNING
    return _COL_DANGER


def _draw_zone(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    score: float,
    label: str,
) -> None:
    """Draw a translucent zone rectangle with a danger bar and label."""
    x1, y1, x2, y2 = rect
    color = _danger_color(score)

    # Translucent fill — opacity grows with danger
    alpha = 0.10 + score * 0.30
    overlay = canvas.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, cv2.FILLED)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

    # Zone border — thickness grows with danger
    border_thickness = max(1, int(score * 4))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, border_thickness)

    # Zone label (centred horizontally, upper third of zone)
    mid_x = x1 + (x2 - x1) // 2
    label_y = y1 + (y2 - y1) // 4
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(
        canvas, label,
        (mid_x - lw // 2, label_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, _COL_WHITE, 1, cv2.LINE_AA,
    )

    # Danger bar background + fill
    bar_margin = 16
    bar_h = 10
    bar_x0 = x1 + bar_margin
    bar_x1_max = x2 - bar_margin
    bar_y0 = label_y + lh + 8
    bar_y1 = bar_y0 + bar_h

    cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1_max, bar_y1),
                  (50, 50, 50), cv2.FILLED)
    fill_w = int((bar_x1_max - bar_x0) * score)
    if fill_w > 0:
        cv2.rectangle(canvas, (bar_x0, bar_y0),
                      (bar_x0 + fill_w, bar_y1), color, cv2.FILLED)

    # Percentage label below bar
    pct_text = f"{score * 100:.0f}%"
    (pw, _), _ = cv2.getTextSize(pct_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    cv2.putText(
        canvas, pct_text,
        (mid_x - pw // 2, bar_y1 + 14),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
    )


def _draw_action_badge(canvas: np.ndarray, action: Action) -> None:
    """Render the current action as a solid badge in the top-right corner."""
    cfg   = _ACTION_CFG.get(action, {"label": str(action), "color": _COL_WHITE})
    label = cfg["label"]
    color = cfg["color"]
    h, w  = canvas.shape[:2]

    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.65
    thickness  = 2
    pad        = 10

    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    bx2 = w - 12
    by1 = 12
    bx1 = bx2 - tw - pad * 2
    by2 = by1 + th + baseline + pad * 2

    # Drop shadow
    cv2.rectangle(canvas, (bx1 + 3, by1 + 3), (bx2 + 3, by2 + 3),
                  _COL_BLACK, cv2.FILLED)
    # Badge fill
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), color, cv2.FILLED)
    # Badge border
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), _COL_WHITE, 1)
    # Text
    cv2.putText(
        canvas, label,
        (bx1 + pad, by2 - pad - baseline),
        font, font_scale, _COL_BLACK, thickness, cv2.LINE_AA,
    )


def _draw_depth_minimap(canvas: np.ndarray, depth_map: np.ndarray) -> None:
    """Render a colour-mapped depth minimap in the bottom-left corner."""
    h, w = canvas.shape[:2]
    mini_w, mini_h = 200, 130
    margin = 12
    label_gap = 18

    # Colour-map to INFERNO (bright = close, dark = far)
    depth_colour = cv2.applyColorMap(depth_map, cv2.COLORMAP_INFERNO)
    mini = cv2.resize(depth_colour, (mini_w, mini_h), interpolation=cv2.INTER_AREA)

    x0 = margin
    y0 = h - mini_h - margin - label_gap
    x1 = x0 + mini_w
    y1 = y0 + mini_h

    # Dark background panel
    panel = canvas.copy()
    cv2.rectangle(panel, (x0 - 4, y0 - label_gap - 4), (x1 + 4, y1 + 4),
                  _COL_DARK_BG, cv2.FILLED)
    cv2.addWeighted(panel, 0.75, canvas, 0.25, 0, canvas)

    canvas[y0:y1, x0:x1] = mini
    cv2.rectangle(canvas, (x0, y0), (x1, y1), _COL_ACCENT, 1)

    cv2.putText(
        canvas, "DEPTH MAP",
        (x0, y0 - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, _COL_ACCENT, 1, cv2.LINE_AA,
    )


def _draw_title(canvas: np.ndarray) -> None:
    """Draw a centred title at the very top of the frame."""
    title = "COLLISION AVOIDANCE SYSTEM"
    h, w = canvas.shape[:2]
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    x = w // 2 - tw // 2
    y = th + 6
    # Subtle shadow
    cv2.putText(canvas, title, (x + 1, y + 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, _COL_BLACK, 2, cv2.LINE_AA)
    cv2.putText(canvas, title, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, _COL_ACCENT, 1, cv2.LINE_AA)


def _draw_fps(canvas: np.ndarray, fps: float) -> None:
    """Overlay a live FPS counter in the top-left corner."""
    label = f"FPS {fps:4.1f}"
    cv2.putText(canvas, label, (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, _COL_ACCENT, 1, cv2.LINE_AA)


def _draw_ground_mask_line(
    canvas: np.ndarray,
    ground_mask_pct: float,
    roi_h_margin_pct: float,
) -> None:
    """
    Draw a dashed line showing where the ground mask boundary is,
    and vertical markers for the ROI horizontal margins.
    Helps the operator understand exactly what area is being analysed.
    """
    h, w = canvas.shape[:2]
    mask_y   = int(h * (1.0 - ground_mask_pct))
    roi_x0   = int(w * roi_h_margin_pct)
    roi_x1   = w - roi_x0
    col_mask = (80, 80, 220)   # muted red — "ignored below this"
    col_roi  = (160, 160, 40)  # muted cyan — "ignored outside these"

    # Dashed horizontal ground-mask line
    dash_len, gap_len = 18, 10
    x = roi_x0
    while x < roi_x1:
        cv2.line(canvas, (x, mask_y), (min(x + dash_len, roi_x1), mask_y),
                 col_mask, 1, cv2.LINE_AA)
        x += dash_len + gap_len

    # Label
    cv2.putText(
        canvas, "GROUND MASK",
        (roi_x0 + 4, mask_y - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.33, col_mask, 1, cv2.LINE_AA,
    )

    # Vertical ROI margin lines
    for x_roi in (roi_x0, roi_x1):
        y = int(h * 0.25)
        while y < mask_y:
            cv2.line(canvas, (x_roi, y), (x_roi, min(y + dash_len, mask_y)),
                     col_roi, 1, cv2.LINE_AA)
            y += dash_len + gap_len


# ── Visualizer ────────────────────────────────────────────────────────────────

class Visualizer:
    """
    Composites all HUD elements onto a copy of the camera frame.

    Parameters
    ----------
    zone_row_start : float
        Fraction of frame height where zone boxes start (default 0.25).
    zone_row_end : float
        Fraction of frame height where zone boxes end (default 0.92).
    """

    def __init__(
        self,
        zone_row_start:   float = 0.25,
        zone_row_end:     float = 0.92,
        ground_mask_pct:  float = 0.25,
        roi_h_margin_pct: float = 0.05,
    ) -> None:
        self._zr_start        = zone_row_start
        self._zr_end          = zone_row_end
        self._ground_mask_pct = ground_mask_pct
        self._roi_h_margin    = roi_h_margin_pct

    # ------------------------------------------------------------------
    def render(
        self,
        frame:   np.ndarray,
        obs_map: ObstacleMap,
        action:  Action,
        fps:     float = 0.0,
    ) -> np.ndarray:
        """
        Build and return the annotated display frame.

        Parameters
        ----------
        frame   : Original BGR camera frame.
        obs_map : Current obstacle danger scores + raw depth map.
        action  : Current decision from CollisionController.
        fps     : Live frames-per-second value (0 to hide).

        Returns
        -------
        np.ndarray  Annotated BGR frame, same size as input.
        """
        canvas = frame.copy()
        h, w   = canvas.shape[:2]

        zone_w = w // 3
        y1 = int(h * self._zr_start)
        y2 = int(h * self._zr_end)

        zones = [
            ((0,         y1, zone_w,     y2), obs_map.left,   "LEFT"),
            ((zone_w,    y1, zone_w * 2, y2), obs_map.center, "CENTER"),
            ((zone_w*2,  y1, w,          y2), obs_map.right,  "RIGHT"),
        ]

        for rect, score, label in zones:
            _draw_zone(canvas, rect, score, label)

        _draw_ground_mask_line(canvas, self._ground_mask_pct, self._roi_h_margin)
        _draw_depth_minimap(canvas, obs_map.raw_depth)
        _draw_action_badge(canvas, action)
        _draw_title(canvas)

        if fps > 0.0:
            _draw_fps(canvas, fps)

        return canvas
