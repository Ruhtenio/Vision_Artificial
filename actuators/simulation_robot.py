"""
simulation_robot.py
───────────────────
Concrete implementation of RobotInterface for simulation / development.

Behaviour
---------
* Logs every command to the console with colour-coded output (colorama).
* Suppresses consecutive identical actions to keep the console readable.
* Timestamps every log line.
* Drop-in replacement for any real RobotInterface implementation — swap
  it out in main.py's composition root without touching any other module.
"""
from __future__ import annotations

import time

from colorama import Fore, Style, init as _colorama_init

from brain.actions import Action
from actuators.robot_interface import RobotInterface

# Initialise colorama (handles Windows ANSI support automatically)
_colorama_init(autoreset=True)

# ── Style map: Action → (colour, display label, icon) ────────────────────────
_ACTION_STYLE: dict[Action, tuple[str, str, str]] = {
    Action.FORWARD:    (Fore.GREEN,   "FORWARD",    "▶ ▶"),
    Action.STOP:       (Fore.RED,     "STOP",       "■ ■"),
    Action.MOVE_LEFT:  (Fore.CYAN,    "TURN LEFT",  "◀◀  "),
    Action.MOVE_RIGHT: (Fore.CYAN,    "TURN RIGHT", "  ▶▶"),
    Action.REVERSE:    (Fore.YELLOW,  "REVERSE",    "◀ ◀"),
}

# ── Separator widths ──────────────────────────────────────────────────────────
_SEP = "─" * 52


def _ts() -> str:
    """Current time as HH:MM:SS."""
    return time.strftime("%H:%M:%S")


class SimulationRobot(RobotInterface):
    """
    Simulated robot — all commands are printed to stdout with ANSI colours.

    Parameters
    ----------
    name : str
        Display name used in log lines.
    """

    def __init__(self, name: str = "SIM-BOT") -> None:
        self._name = name
        self._last_action: Action | None = None

        print(
            f"\n{Fore.MAGENTA}"
            f"  🤖  {self._name} — Simulation Mode — online at {_ts()}"
            f"{Style.RESET_ALL}\n"
        )

    # ── Primitive commands ────────────────────────────────────────────────────

    def move_forward(self, speed: float = 1.0) -> None:
        print(
            f"{Fore.GREEN}[{_ts()}] {self._name} ▶  MOVE FORWARD "
            f" speed={speed:.1f}{Style.RESET_ALL}"
        )

    def stop(self) -> None:
        print(
            f"{Fore.RED}[{_ts()}] {self._name} ■  STOP  ⛔{Style.RESET_ALL}"
        )

    def rotate(self, direction: str, angle: float = 45.0) -> None:
        arrow = "◀◀" if direction == "left" else "▶▶"
        col   = Fore.CYAN
        print(
            f"{col}[{_ts()}] {self._name} {arrow}  ROTATE {direction.upper()} "
            f" angle={angle:.0f}°{Style.RESET_ALL}"
        )

    def reverse(self, speed: float = 0.5) -> None:
        print(
            f"{Fore.YELLOW}[{_ts()}] {self._name} ◀◀  REVERSE "
            f" speed={speed:.1f}{Style.RESET_ALL}"
        )

    # ── High-level dispatcher ─────────────────────────────────────────────────

    def execute_action(self, action: Action) -> None:
        """
        Log an action-change banner and delegate to the primitive method.
        Repeated identical actions are suppressed to avoid console spam.
        """
        if action == self._last_action:
            return  # Suppress duplicate consecutive actions

        self._last_action = action
        col, label, icon = _ACTION_STYLE.get(
            action, (Fore.WHITE, str(action), "?")
        )

        # Print a prominent banner when the action changes
        print(
            f"\n{col}{_SEP}\n"
            f"  {icon}  ACTION CHANGED → {label}\n"
            f"{_SEP}{Style.RESET_ALL}"
        )

        # Delegate to the appropriate primitive
        super().execute_action(action)
