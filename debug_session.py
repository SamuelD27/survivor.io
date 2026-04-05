"""
Interactive debug session for testing vision + control.
Reads commands from /tmp/debug_cmd, writes results to /tmp/debug_out.

Usage:
    sudo venv/bin/python3 debug_session.py

Then write commands to /tmp/debug_cmd from another terminal/process.
Commands:
    grab              -- Save current frame to log/frames/
    click X Y         -- Click at frame coordinates (corner reset + move + click)
    gentlereset       -- Drive cursor to (0,0) with button held
    tap X Y           -- Move from current pos + click (no reset)
    rawclick          -- Click at current cursor position (no move, no reset)
    press             -- Press mouse button down (hold)
    release           -- Release mouse button
    move DX DY        -- Raw relative move (no conversion, no reset)
    pos               -- Show current software cursor position
    joystick DX DY DURATION -- Hold joystick
    screen            -- Detect screen type via CVBrain
    skills            -- Run skill matching
    cursor            -- Detect AssistiveTouch cursor via CV
    status            -- Show frame info
    quit              -- Exit
"""

import logging
import os
import sys
import time

import cv2

from controller import BluetoothMouseController
from cv_brain import CVBrain
from vision import FrameGrabber

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("debug")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRAME_DIR = os.path.join(BASE_DIR, "log", "frames")
CMD_FILE = "/tmp/debug_cmd"
OUT_FILE = "/tmp/debug_out"

os.makedirs(FRAME_DIR, exist_ok=True)


def write_output(msg):
    """Write result to output file and log it."""
    logger.info(msg)
    with open(OUT_FILE, "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def main():
    logger.info("=== Debug Session ===")

    # Clear command/output files
    for path in (CMD_FILE, OUT_FILE):
        with open(path, "w") as f:
            f.write("")

    # Start vision
    logger.info("Starting AirPlay frame grabber...")
    vision = FrameGrabber(mode="airplay")

    # Start controller
    controller = BluetoothMouseController()
    logger.info("Setting up Bluetooth...")
    controller.setup()
    logger.info("Waiting for iPhone BT connection...")
    logger.info("On iPhone: Settings > Bluetooth > tap 'gx10-380b'")
    controller.wait_for_connection()
    logger.info("Bluetooth connected!")

    # Wait for user to be ready
    input("\nPress ENTER when AirPlay is mirroring and game is visible...\n")

    # Grab first frame for calibration
    frame = vision.grab_frame()
    h, w = frame.shape[:2]
    controller.calibrate(w, h)
    controller.corner_reset()

    # Load CVBrain
    brain = CVBrain()

    write_output(f"READY. Frame: {w}x{h}. Polling {CMD_FILE} for commands...")

    try:
        while True:
            # Poll for commands
            time.sleep(0.2)

            try:
                with open(CMD_FILE, "r") as f:
                    line = f.read().strip()
            except FileNotFoundError:
                continue

            if not line:
                continue

            # Clear the command file
            with open(CMD_FILE, "w") as f:
                f.write("")

            parts = line.split()
            cmd = parts[0].lower()

            if cmd == "quit":
                write_output("Quitting...")
                break

            elif cmd == "grab":
                frame = vision.grab_frame()
                ts = int(time.time())
                path = os.path.join(FRAME_DIR, f"debug_{ts}.jpg")
                cv2.imwrite(path, frame)
                write_output(f"GRAB: {w}x{h} saved to {path}")

            elif cmd == "click" and len(parts) == 3:
                x, y = int(parts[1]), int(parts[2])
                controller.click(x, y)
                write_output(f"CLICK: ({x}, {y}) done")

            elif cmd == "gentlereset":
                # Use the patched corner_reset (holds button to prevent swipe)
                controller.corner_reset()
                write_output("GENTLERESET: cursor at (0, 0)")

            elif cmd == "tap" and len(parts) == 3:
                # Click WITHOUT corner reset -- move from current pos
                x, y = int(parts[1]), int(parts[2])
                cx, cy = controller._to_cursor_coords(x, y)
                controller._move_to(cx, cy)
                controller._send_report(0x01, 0, 0)
                time.sleep(0.05)
                controller._send_report(0x00, 0, 0)
                write_output(f"TAP: ({x}, {y}) cursor=({cx}, {cy}) done (no reset)")

            elif cmd == "rawclick":
                # Click at current cursor position using iOS idle-settle protocol
                controller._send_report(0x00, 0, 0)
                time.sleep(0.05)
                controller._send_report(0x00, 0, 0)
                time.sleep(0.1)
                controller._send_report(0x01, 0, 0)
                time.sleep(0.2)
                controller._send_report(0x00, 0, 0)
                write_output(f"RAWCLICK: at cursor ({controller.cursor_x}, {controller.cursor_y}) done")

            elif cmd == "press":
                # Press mouse button down (for drag/hold operations)
                controller._send_report(0x01, 0, 0)
                write_output(f"PRESS: button down at ({controller.cursor_x}, {controller.cursor_y})")

            elif cmd == "release":
                # Release mouse button
                controller._send_report(0x00, 0, 0)
                write_output(f"RELEASE: button up at ({controller.cursor_x}, {controller.cursor_y})")

            elif cmd == "pos":
                # Show current software cursor position
                write_output(f"POS: cursor=({controller.cursor_x}, {controller.cursor_y}) synced={controller._cursor_synced}")

            elif cmd == "move" and len(parts) == 3:
                # Raw relative move (no conversion, no reset)
                dx, dy = int(parts[1]), int(parts[2])
                controller._send_report(0x00, dx, dy)
                write_output(f"MOVE: delta ({dx}, {dy}), cursor now ({controller.cursor_x}, {controller.cursor_y})")

            elif cmd == "holdmove" and len(parts) == 3:
                # Raw relative move with button held (for joystick)
                dx, dy = int(parts[1]), int(parts[2])
                controller._send_report(0x01, dx, dy)
                write_output(f"HOLDMOVE: delta ({dx}, {dy}), cursor now ({controller.cursor_x}, {controller.cursor_y})")

            elif cmd == "circle" and len(parts) >= 2:
                # Circle movement via joystick.
                # Usage: circle LOOPS [RADIUS] [STEP_DELAY]
                import math
                loops = int(parts[1])
                radius = int(parts[2]) if len(parts) > 2 else 15
                step_delay = float(parts[3]) if len(parts) > 3 else 0.04
                steps_per_loop = 16

                # Move to joystick center: frame (~210, ~780)
                # Compensated HID from (0,0): (~57, ~266)
                controller.corner_reset()
                time.sleep(0.3)
                for _ in range(14):
                    controller._send_report(0x00, 4, 19)
                    time.sleep(0.01)
                time.sleep(0.1)

                # Press and hold at joystick center
                controller._send_report(0x01, 0, 0)
                time.sleep(0.05)

                # Trace circle using sin/cos
                for loop_i in range(loops):
                    for step in range(steps_per_loop):
                        angle = 2 * math.pi * step / steps_per_loop
                        dx = int(radius * math.cos(angle))
                        dy = int(radius * math.sin(angle))
                        controller._send_report(0x01, dx, dy)
                        time.sleep(step_delay)

                # Release joystick
                controller._send_report(0x00, 0, 0)
                write_output(f"CIRCLE: {loops} loops, radius={radius}, {steps_per_loop} steps/loop done")

            elif cmd == "joystick" and len(parts) == 4:
                dx, dy, dur = int(parts[1]), int(parts[2]), float(parts[3])
                jx, jy = w // 2, int(h * 0.72)
                controller.joystick_start(dx, dy, jx, jy)
                time.sleep(dur)
                controller.joystick_stop()
                write_output(f"JOYSTICK: ({dx}, {dy}) for {dur}s done")

            elif cmd == "screen":
                frame = vision.grab_frame()
                screen_type = brain.detect_screen_type(frame)
                ts = int(time.time())
                path = os.path.join(FRAME_DIR, f"{screen_type}_{ts}.jpg")
                cv2.imwrite(path, frame)
                write_output(f"SCREEN: {screen_type} (saved to {path})")

            elif cmd == "skills":
                frame = vision.grab_frame()
                screen_type = brain.detect_screen_type(frame)
                coords = brain.pick_best_skill(frame)
                ts = int(time.time())
                path = os.path.join(FRAME_DIR, f"skills_{ts}.jpg")
                cv2.imwrite(path, frame)
                if coords:
                    write_output(f"SKILLS: best match at ({coords[0]}, {coords[1]}), screen={screen_type} (saved to {path})")
                else:
                    # Log top match confidence for debugging
                    top_conf = 0.0
                    top_name = "none"
                    for name, template in brain._skills.items():
                        conf, _, _ = brain._match_template(frame, template)
                        if conf > top_conf:
                            top_conf = conf
                            top_name = name
                    write_output(f"SKILLS: no match (top: {top_name} at {top_conf:.3f}), screen={screen_type} (saved to {path})")

            elif cmd == "cursor":
                frame = vision.grab_frame()
                pos = brain.detect_cursor(frame)
                ts = int(time.time())
                path = os.path.join(FRAME_DIR, f"cursor_{ts}.jpg")
                if pos:
                    # Draw a green crosshair at detected position
                    annotated = frame.copy()
                    cv2.drawMarker(annotated, pos, (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
                    cv2.imwrite(path, annotated)
                    write_output(f"CURSOR: detected at ({pos[0]}, {pos[1]}) (saved to {path})")
                else:
                    cv2.imwrite(path, frame)
                    write_output(f"CURSOR: not found (saved to {path})")

            elif cmd == "status":
                try:
                    frame = vision.grab_frame()
                    write_output(f"STATUS: frame {frame.shape[1]}x{frame.shape[0]}, healthy={vision.check_health()}")
                except Exception as e:
                    write_output(f"STATUS: frame grab failed: {e}")

            else:
                write_output(f"UNKNOWN: {line}. Commands: grab|click X Y|gentlereset|tap X Y|rawclick|press|release|move DX DY|pos|joystick DX DY SEC|screen|skills|cursor|status|quit")

    finally:
        logger.info("Shutting down...")
        vision.release()
        controller.shutdown()
        write_output("Session ended.")


if __name__ == "__main__":
    main()
