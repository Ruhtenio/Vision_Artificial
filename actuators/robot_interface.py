"""
robot_interface.py
──────────────────
Abstract interface (ABC) for robot actuators.

Any concrete robot — simulation, ROS node, serial-port controller,
REST API, etc. — must implement this interface.
CollisionController and main.py depend ONLY on this abstraction,
never on a concrete class (Dependency Inversion Principle).

Swapping SimulationRobot for RealRobot requires changing a single
line in main.py (the composition root).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from brain.actions import Action


class RobotInterface(ABC):
    """
    Interface that every robot actuator must satisfy.

    Methods
    -------
    move_forward(speed)
        Move the robot forward at the given normalised speed [0.0, 1.0].
    stop()
        Halt all movement immediately.
    rotate(direction, angle)
        Rotate in-place.  direction ∈ {"left", "right"}.
    reverse(speed)
        Move the robot backward at the given normalised speed.
    execute_action(action)
        High-level dispatcher: maps an Action enum to the correct primitives.
        Provides a default implementation but can be overridden.
    """

    @abstractmethod
    def move_forward(self, speed: float = 1.0) -> None:
        """Move forward.  speed ∈ [0.0, 1.0]."""
        ...

    @abstractmethod
    def stop(self) -> None:
        """Emergency stop."""
        ...

    @abstractmethod
    def rotate(self, direction: str, angle: float = 45.0) -> None:
        """
        Rotate in-place.

        Parameters
        ----------
        direction : str  "left" | "right"
        angle : float    Hint for real robots (degrees).  Ignored by simulation.
        """
        ...

    @abstractmethod
    def reverse(self, speed: float = 0.5) -> None:
        """Move backward.  speed ∈ [0.0, 1.0]."""
        ...

    # ------------------------------------------------------------------
    def execute_action(self, action: Action) -> None:
        """
        Dispatch an Action to the appropriate primitive(s).

        Override this method if your robot needs custom dispatch logic
        (e.g. smooth speed ramps, combined manoeuvres, etc.).
        """
        _dispatch = {
            Action.FORWARD:    lambda: self.move_forward(),
            Action.STOP:       lambda: self.stop(),
            Action.MOVE_LEFT:  lambda: self.rotate("left"),
            Action.MOVE_RIGHT: lambda: self.rotate("right"),
            Action.REVERSE:    lambda: self.reverse(),
        }
        handler = _dispatch.get(action)
        if handler:
            handler()
        else:
            raise NotImplementedError(f"No handler registered for Action {action!r}")
