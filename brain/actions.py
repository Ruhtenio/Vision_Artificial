"""
actions.py
──────────
Enum of all possible robot actions.
Shared between the Brain (producer) and Actuators (consumer).
"""
from __future__ import annotations

from enum import Enum


class Action(Enum):
    """All possible movement commands the controller can emit."""

    FORWARD    = "FORWARD"
    STOP       = "STOP"
    MOVE_LEFT  = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    REVERSE    = "REVERSE"

    def __str__(self) -> str:  # pragma: no cover
        return self.value
