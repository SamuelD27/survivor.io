"""
tests/test_playback.py - Unit tests for SequencePlayer (playback.py)
"""

import json
import os
import tempfile
import time

import pytest

from playback import SequencePlayer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakeController:
    def __init__(self):
        self.calls = []

    def click(self, x, y):
        self.calls.append(("click", x, y))

    def drag(self, x1, y1, x2, y2):
        self.calls.append(("drag", x1, y1, x2, y2))

    def joystick_start(self, dx, dy, jx=None, jy=None):
        self.calls.append(("joystick_start", dx, dy))

    def joystick_stop(self):
        self.calls.append(("joystick_stop",))


def _make_sequence_file(phases: dict) -> str:
    """Write a JSON sequence file to a temp path and return the path."""
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump({"phases": phases}, f)
    f.flush()
    f.close()
    return f.name


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_load_sequence():
    """Player should load the file and expose phases by name."""
    path = _make_sequence_file(
        {"menu": {"loop": False, "actions": []}}
    )
    try:
        player = SequencePlayer(path)
        assert "menu" in player.phases
    finally:
        os.unlink(path)


def test_tick_click():
    """A single click action should invoke controller.click on tick."""
    path = _make_sequence_file(
        {
            "run": {
                "loop": False,
                "actions": [{"type": "click", "x": 100, "y": 200}],
            }
        }
    )
    try:
        player = SequencePlayer(path)
        ctrl = FakeController()
        player.set_phase("run")
        player.tick(ctrl)
        assert ("click", 100, 200) in ctrl.calls
    finally:
        os.unlink(path)


def test_wait_action_blocks_next():
    """First tick of a wait action should start the timer but make no controller calls."""
    path = _make_sequence_file(
        {
            "run": {
                "loop": False,
                "actions": [
                    {"type": "wait", "duration": 0.1},
                    {"type": "click", "x": 50, "y": 50},
                ],
            }
        }
    )
    try:
        player = SequencePlayer(path)
        ctrl = FakeController()
        player.set_phase("run")
        # First tick starts the wait; no controller calls expected
        player.tick(ctrl)
        assert ctrl.calls == []
    finally:
        os.unlink(path)


def test_phase_complete_non_loop():
    """After exhausting a non-looping phase, phase_complete should be True."""
    path = _make_sequence_file(
        {
            "run": {
                "loop": False,
                "actions": [{"type": "click", "x": 1, "y": 1}],
            }
        }
    )
    try:
        player = SequencePlayer(path)
        ctrl = FakeController()
        player.set_phase("run")
        result = player.tick(ctrl)
        assert result is True
        assert player.phase_complete is True
    finally:
        os.unlink(path)


def test_loop_phase_wraps():
    """A looping phase should wrap index and never report phase_complete."""
    path = _make_sequence_file(
        {
            "run": {
                "loop": True,
                "actions": [
                    {"type": "click", "x": 10, "y": 10},
                    {"type": "click", "x": 20, "y": 20},
                ],
            }
        }
    )
    try:
        player = SequencePlayer(path)
        ctrl = FakeController()
        player.set_phase("run")
        for _ in range(3):
            player.tick(ctrl)
        assert len(ctrl.calls) == 3
        assert player.phase_complete is False
    finally:
        os.unlink(path)


def test_joystick_action():
    """First tick of a joystick action should call joystick_start."""
    path = _make_sequence_file(
        {
            "run": {
                "loop": False,
                "actions": [
                    {"type": "joystick", "dx": 80, "dy": 0, "duration": 1.5}
                ],
            }
        }
    )
    try:
        player = SequencePlayer(path)
        ctrl = FakeController()
        player.set_phase("run")
        player.tick(ctrl)
        assert any(c[0] == "joystick_start" for c in ctrl.calls)
    finally:
        os.unlink(path)
