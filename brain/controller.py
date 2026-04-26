"""
controller.py
-------------
Decision layer: Finite State Machine (FSM) that maps ObstacleMap to Action.

CollisionController has ZERO knowledge of:
  - How the image was captured (camera, file, simulation ...)
  - What robot executes the action (real, simulated, ROS ...)
  - How the data is visualised

It only knows about ObstacleMap (input) and Action (output).

State Machine
-------------
    CRUISING        -- Path clear, robot moves forward.
    MANEUVERING     -- Obstacle ahead, robot is steering around it.
    EMERGENCY_STOP  -- Critical obstacle, robot halted.
    RECOVERING      -- All blocked, robot reverses for a minimum time.

Transition rules include HYSTERESIS (enter at threshold T, exit at T - margin)
to prevent oscillation at boundary values.

Deadzone
--------
If |left - right| < deadzone (default 15%), the controller does NOT switch
steering direction.  This prevents left-right jitter when both sides are
equally blocked.

Directional lock (MANEUVERING)
------------------------------
Once a steering direction is chosen in MANEUVERING, it is held until the
robot exits the state.  This prevents the robot from zig-zagging.

RECOVERING lock
---------------
The robot stays in REVERSE for a minimum of `recover_time_s` (default 1.5s)
before re-evaluating the environment.  This prevents the "tremble" effect
where the robot repeatedly enters/exits reverse.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from brain.actions import Action
from perception.obstacle_map import ObstacleMap


# -- Navigation States ---------------------------------------------------------

class NavState(Enum):
    """Robot navigation states."""
    CRUISING        = auto()
    MANEUVERING     = auto()
    EMERGENCY_STOP  = auto()
    RECOVERING      = auto()

    def __str__(self) -> str:
        return self.name


# -- Thresholds ----------------------------------------------------------------

@dataclass
class Thresholds:
    """
    Configurable danger thresholds used by CollisionController.

    Hysteresis margins
    ------------------
    To EXIT a danger state, the score must drop below the entry threshold
    minus the corresponding margin.  This prevents oscillation.

    Example with defaults:
        Enter EMERGENCY_STOP:  center >= 0.55
        Exit  EMERGENCY_STOP:  center <  0.55 - 0.10 = 0.45
    """
    # Entry thresholds
    critical:    float = 0.55   # center >= this -> EMERGENCY_STOP
    warning:     float = 0.35   # center >= this -> MANEUVERING
    all_blocked: float = 0.70   # all zones >= this -> RECOVERING

    # Hysteresis margins (subtracted from threshold to compute exit condition)
    critical_margin:  float = 0.10   # exit STOP when center < 0.45
    warning_margin:   float = 0.05   # exit MANEUVERING when center < 0.30

    # Lateral deadzone: don't switch steer direction if |L-R| < this
    deadzone: float = 0.15

    # Minimum time in RECOVERING before re-evaluation
    recover_time_s: float = 1.5


# -- Controller ----------------------------------------------------------------

class CollisionController:
    """
    FSM-based decision engine for collision avoidance.

    Parameters
    ----------
    thresholds : Thresholds | None
        Custom thresholds, or None for defaults.
    """

    def __init__(self, thresholds: Optional[Thresholds] = None) -> None:
        self._t = thresholds or Thresholds()

        # FSM state
        self._state: NavState = NavState.CRUISING
        self._prev_state: NavState = NavState.CRUISING
        self._state_enter_time: float = time.monotonic()

        # Directional lock for MANEUVERING
        self._locked_direction: Optional[Action] = None

        # Frame counter for debug/logging
        self._frame_count = 0

    # -- Public API ------------------------------------------------------------

    @property
    def state(self) -> NavState:
        """Current navigation state (read-only)."""
        return self._state

    def decide(self, obs: ObstacleMap) -> Action:
        """
        Evaluate the current ObstacleMap and return the next Action.

        The decision depends on:
        1. Current FSM state (with hysteresis for transitions)
        2. Zone scores (left, center, right)
        3. Deadzone (minimum difference to switch steering)
        4. Time-based locks (RECOVERING minimum duration)
        """
        self._frame_count += 1
        action = self._evaluate(obs)

        # Debug print every 30 frames
        if self._frame_count % 30 == 0:
            elapsed = time.monotonic() - self._state_enter_time
            print(
                f"  [FSM] state={self._state.name:<16s}  "
                f"L={obs.left:.2f} C={obs.center:.2f} R={obs.right:.2f}  "
                f"action={action.value:<12s} "
                f"t_in_state={elapsed:.1f}s"
            )

        return action

    # -- FSM evaluation --------------------------------------------------------

    def _transition(self, new_state: NavState) -> None:
        """Transition to a new state, resetting timers and locks."""
        if new_state != self._state:
            self._prev_state = self._state
            self._state = new_state
            self._state_enter_time = time.monotonic()
            # Reset directional lock when leaving MANEUVERING
            if new_state != NavState.MANEUVERING:
                self._locked_direction = None

    def _time_in_state(self) -> float:
        """Seconds since entering the current state."""
        return time.monotonic() - self._state_enter_time

    def _pick_steer_direction(self, obs: ObstacleMap) -> Action:
        """
        Choose MOVE_LEFT or MOVE_RIGHT based on which side is more clear.

        Deadzone: if |left - right| < deadzone, keep the current locked
        direction (or default to MOVE_RIGHT if none locked).
        """
        diff = abs(obs.left - obs.right)

        if diff < self._t.deadzone:
            # Difference too small -- keep current direction or pick default
            if self._locked_direction is not None:
                return self._locked_direction
            return Action.MOVE_RIGHT  # default when ambiguous

        # Steer toward the side with LESS danger
        return Action.MOVE_RIGHT if obs.left > obs.right else Action.MOVE_LEFT

    def _evaluate(self, obs: ObstacleMap) -> Action:
        """Core FSM logic with hysteresis transitions."""

        t = self._t
        all_blocked = (
            obs.left >= t.all_blocked
            and obs.center >= t.all_blocked
            and obs.right >= t.all_blocked
        )

        # ==============================================================
        # RECOVERING: robot is backing up -- hold for minimum duration
        # ==============================================================
        if self._state == NavState.RECOVERING:
            if self._time_in_state() < t.recover_time_s:
                # Locked in REVERSE -- do not re-evaluate
                return Action.REVERSE

            # Timer expired: check if we can exit
            if obs.center < (t.warning - t.warning_margin):
                self._transition(NavState.CRUISING)
                return Action.FORWARD
            elif obs.center < (t.critical - t.critical_margin):
                self._transition(NavState.MANEUVERING)
                direction = self._pick_steer_direction(obs)
                self._locked_direction = direction
                return direction
            else:
                # Still blocked -- stay in RECOVERING, reset timer
                self._state_enter_time = time.monotonic()
                return Action.REVERSE

        # ==============================================================
        # Check for RECOVERING entry (from any state)
        # ==============================================================
        if all_blocked:
            self._transition(NavState.RECOVERING)
            return Action.REVERSE

        # ==============================================================
        # EMERGENCY_STOP: critical obstacle in center
        # ==============================================================
        if self._state == NavState.EMERGENCY_STOP:
            # Exit condition: center drops below critical - margin (hysteresis)
            if obs.center < (t.critical - t.critical_margin):
                if obs.center < (t.warning - t.warning_margin):
                    self._transition(NavState.CRUISING)
                    return Action.FORWARD
                else:
                    self._transition(NavState.MANEUVERING)
                    direction = self._pick_steer_direction(obs)
                    self._locked_direction = direction
                    return direction
            # Still critical -- hold STOP
            return Action.STOP

        # Check for EMERGENCY_STOP entry (from CRUISING or MANEUVERING)
        if obs.center >= t.critical:
            self._transition(NavState.EMERGENCY_STOP)
            return Action.STOP

        # ==============================================================
        # MANEUVERING: steering around obstacle
        # ==============================================================
        if self._state == NavState.MANEUVERING:
            # Exit condition: center drops below warning - margin (hysteresis)
            if obs.center < (t.warning - t.warning_margin):
                self._transition(NavState.CRUISING)
                return Action.FORWARD

            # Stay in MANEUVERING -- use locked direction
            if self._locked_direction is None:
                self._locked_direction = self._pick_steer_direction(obs)
            return self._locked_direction

        # Check for MANEUVERING entry (from CRUISING)
        if obs.center >= t.warning:
            # Only enter MANEUVERING if there's a clear side to steer toward
            diff = abs(obs.left - obs.right)
            if diff >= t.deadzone:
                self._transition(NavState.MANEUVERING)
                direction = self._pick_steer_direction(obs)
                self._locked_direction = direction
                return direction
            else:
                # Both sides similar -- if center is very high, stop instead
                if obs.center >= t.critical:
                    self._transition(NavState.EMERGENCY_STOP)
                    return Action.STOP
                # Otherwise slow forward -- don't panic steer with no clear side
                return Action.FORWARD

        # ==============================================================
        # CRUISING: everything clear
        # ==============================================================
        # Also handle flank-only dangers
        if obs.left >= t.critical and obs.right < t.warning:
            return Action.MOVE_RIGHT
        if obs.right >= t.critical and obs.left < t.warning:
            return Action.MOVE_LEFT

        self._transition(NavState.CRUISING)
        return Action.FORWARD
