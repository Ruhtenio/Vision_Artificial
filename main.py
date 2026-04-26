#!/usr/bin/env python3
"""
main.py -- Collision Avoidance System
===============================================================================
Composition Root: the ONLY place in the codebase where concrete
implementations are instantiated and injected into the modules that depend on
their abstractions.

Changing the robot backend (simulation -> real) or the depth backend
(contour -> MiDaS) is a single-line swap HERE -- no other file changes.

Usage
-----
    python main.py                               # webcam 0, contour estimator
    python main.py --source 1                    # Camo / virtual camera
    python main.py --source path/to/video.mp4   # video file
    python main.py --estimator midas             # MiDaS (needs torch)
    python main.py --threshold-center 0.55       # more sensitive STOP
    python main.py --gamma 2.0                   # MiDaS gamma correction
    python main.py --ground-mask 0.35            # floor mask percentage
    python main.py --no-display                  # headless / console-only

Press 'q' inside the OpenCV window -- or Ctrl+C in terminal -- to exit.
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import cv2


# -- CLI -----------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="collision_avoidance",
        description="MVP -- Modular Collision Avoidance via Computer Vision",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--source", default="0",
        help=(
            "Video source: webcam index (0, 1, ...) or path to a video file. "
            "Tip: Camo usually appears as index 1 or higher."
        ),
    )
    p.add_argument(
        "--estimator", choices=["contour", "midas"], default="contour",
        help="Depth estimation backend.",
    )

    # -- Thresholds (synced with brain/controller.py Thresholds defaults) ------
    p.add_argument(
        "--threshold-center", type=float, default=0.55, dest="threshold_center",
        help="Danger score in [0-1] that triggers EMERGENCY_STOP (centre zone).",
    )
    p.add_argument(
        "--threshold-warning", type=float, default=0.35, dest="threshold_warning",
        help="Danger score in [0-1] that triggers MANEUVERING (centre zone).",
    )

    # -- Calibration flags (P7) ------------------------------------------------
    p.add_argument(
        "--gamma", type=float, default=1.8,
        help="MiDaS depth gamma correction. Higher = stricter (only very close = danger).",
    )
    p.add_argument(
        "--ground-mask", type=float, default=0.40, dest="ground_mask",
        help="Fraction of frame bottom to ignore as floor [0.0-0.6].",
    )
    p.add_argument(
        "--noise-floor", type=float, default=0.15, dest="noise_floor",
        help="Zone scores below this are clamped to 0 (background noise filter).",
    )
    p.add_argument(
        "--input-size", type=int, default=256, dest="input_size",
        help="MiDaS inference resolution. Lower = faster, less detail.",
    )

    p.add_argument(
        "--no-display", action="store_true",
        help="Run in headless mode -- no OpenCV window.",
    )
    return p


# -- Dependency factory --------------------------------------------------------

def _build_estimator(name: str, args: argparse.Namespace):
    """Instantiate the selected DepthEstimator implementation."""
    if name == "midas":
        from perception.depth_estimators.midas_estimator import MiDaSEstimator
        return MiDaSEstimator(
            depth_gamma=args.gamma,
            input_size=args.input_size,
        )
    from perception.depth_estimators.contour_estimator import ContourEstimator
    return ContourEstimator()


# -- Main ----------------------------------------------------------------------

def main() -> None:
    args = _build_parser().parse_args()

    # -- 1. Instantiate & wire all modules (Dependency Injection) --------------
    print("🔧  Initialising modules ...")

    estimator = _build_estimator(args.estimator, args)

    from perception.vision_system import VisionSystem
    try:
        vision = VisionSystem(
            estimator=estimator,
            source=args.source,
            ground_mask_pct=args.ground_mask,
            noise_floor_clip=args.noise_floor,
        )
    except RuntimeError as exc:
        print(f"\n❌  Could not open video source: {exc}")
        print("    Try: --source 0  (built-in cam)  or  --source 1  (Camo)")
        sys.exit(1)

    from brain.controller import CollisionController, Thresholds
    brain = CollisionController(
        Thresholds(
            critical=args.threshold_center,
            warning=args.threshold_warning,
        )
    )

    from actuators.simulation_robot import SimulationRobot
    robot = SimulationRobot()

    # P3 fix: pass real ground_mask/roi values to Visualizer so HUD matches
    from display.visualizer import Visualizer
    viz = Visualizer(
        ground_mask_pct=args.ground_mask,
        roi_h_margin_pct=vision._roi_h_margin_pct,
    )

    # -- 2. Main loop ----------------------------------------------------------
    print(
        f"✅  System ready -- estimator={args.estimator!r}  "
        f"source={args.source!r}\n"
        f"    thresholds: critical={args.threshold_center}  "
        f"warning={args.threshold_warning}\n"
        f"    ground_mask={args.ground_mask}  noise_floor={args.noise_floor}"
    )
    if args.estimator == "midas":
        print(
            f"    gamma={args.gamma}  input_size={args.input_size}px"
        )
    print(f"    Press 'q' in the display window (or Ctrl+C here) to quit.\n")

    fps_display: float = 0.0
    fps_count:   int   = 0
    t_fps:       float = time.monotonic()

    try:
        while True:
            # -- Capture -------------------------------------------------------
            frame = vision.capture_frame()
            if frame is None:
                time.sleep(0.01)   # brief wait -- source not ready yet
                continue

            # -- Perceive -> Decide -> Act -------------------------------------
            obs_map = vision.compute_obstacle_map(frame)
            action  = brain.decide(obs_map)
            robot.execute_action(action)

            # -- FPS counter (updated every 0.5 s) ----------------------------
            fps_count += 1
            now = time.monotonic()
            if now - t_fps >= 0.5:
                fps_display = fps_count / (now - t_fps)
                fps_count   = 0
                t_fps       = now

            # -- Render & display ----------------------------------------------
            if not args.no_display:
                display_frame = viz.render(frame, obs_map, action, fps=fps_display)
                cv2.imshow("Collision Avoidance System", display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n⚠️   Interrupted by user (Ctrl+C).")

    finally:
        print("🛑  Shutting down ...")
        vision.release()
        cv2.destroyAllWindows()
        print("✅  Done.")


if __name__ == "__main__":
    main()
