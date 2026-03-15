"""
playback.py - SequencePlayer for hardcoded action sequences

Loads JSON sequence files and executes them step-by-step via tick().
Replaces OpenCV-based menu navigation and XP-chasing with deterministic
hardcoded sequences driven by the main FSM loop.

JSON schema:
    {
      "phases": {
        "<phase_name>": {
          "loop": bool,
          "actions": [
            {"type": "click",    "x": int,  "y": int},
            {"type": "drag",     "x1": int, "y1": int, "x2": int, "y2": int},
            {"type": "wait",     "duration": float},
            {"type": "joystick", "dx": int, "dy": int, "duration": float}
          ]
        }
      }
    }
"""

import json
import logging
import time

logger = logging.getLogger(__name__)

DEFAULT_JOYSTICK_X = 540
DEFAULT_JOYSTICK_Y = 1382  # 72% of 1920


class SequencePlayer:
    """Loads and executes hardcoded action sequences from a JSON file."""

    def __init__(
        self,
        sequence_path: str,
        joystick_x: int = DEFAULT_JOYSTICK_X,
        joystick_y: int = DEFAULT_JOYSTICK_Y,
    ):
        self.joystick_x = joystick_x
        self.joystick_y = joystick_y

        with open(sequence_path, "r") as f:
            data = json.load(f)

        self.phases: dict = data.get("phases", {})
        logger.info(
            "SequencePlayer loaded '%s' with phases: %s",
            sequence_path,
            list(self.phases.keys()),
        )

        # State
        self._current_phase: str = ""
        self._index: int = 0
        self._loop: bool = False
        self._action_start: float | None = None
        self._joystick_active: bool = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def current_phase(self) -> str:
        return self._current_phase

    @property
    def phase_complete(self) -> bool:
        """True when a non-looping phase has consumed all actions."""
        if self._loop:
            return False
        if not self._current_phase:
            return False
        actions = self.phases.get(self._current_phase, {}).get("actions", [])
        return self._index >= len(actions)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_phase(self, phase_name: str) -> None:
        """Switch to a named phase and reset playback state."""
        if phase_name not in self.phases:
            raise KeyError(f"Unknown phase: '{phase_name}'")
        self._current_phase = phase_name
        self._index = 0
        self._action_start = None
        self._loop = self.phases[phase_name].get("loop", False)
        logger.info(
            "SequencePlayer phase -> '%s' (loop=%s)", phase_name, self._loop
        )

    def tick(self, controller) -> bool:
        """
        Execute the current action step.

        Returns True if the phase just completed (non-looping phase only).
        Should be called once per main-loop tick.
        """
        if not self._current_phase:
            return False

        phase_def = self.phases.get(self._current_phase, {})
        actions = phase_def.get("actions", [])

        if not actions:
            return False

        # Already past the end for a non-looping phase
        if not self._loop and self._index >= len(actions):
            return True

        action = actions[self._index]
        action_type = action.get("type")
        now = time.monotonic()

        if action_type == "click":
            controller.click(action["x"], action["y"])
            self._index += 1

        elif action_type == "drag":
            controller.drag(action["x1"], action["y1"], action["x2"], action["y2"])
            self._index += 1

        elif action_type == "wait":
            if self._action_start is None:
                self._action_start = now
                return False
            elapsed = now - self._action_start
            if elapsed >= action["duration"]:
                self._action_start = None
                self._index += 1

        elif action_type == "joystick":
            if self._action_start is None:
                self._action_start = now
                controller.joystick_start(
                    action["dx"],
                    action["dy"],
                    self.joystick_x,
                    self.joystick_y,
                )
                self._joystick_active = True
                return False
            elapsed = now - self._action_start
            if elapsed >= action["duration"]:
                controller.joystick_stop()
                self._joystick_active = False
                self._action_start = None
                self._index += 1

        else:
            logger.warning("Unknown action type '%s', skipping", action_type)
            self._index += 1

        # Handle end-of-phase
        if self._index >= len(actions):
            if self._loop:
                self._index = 0
                return False
            else:
                return True

        return False

    def stop(self, controller) -> None:
        """Stop any active joystick movement and reset timer state."""
        if self._joystick_active:
            controller.joystick_stop()
            self._joystick_active = False
        self._action_start = None
