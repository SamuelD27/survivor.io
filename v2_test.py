"""
v2_test.py - Survivor.io Bot v2 with XP-Seeking + Arena Exploration

Movement system:
    - XP detected: steer toward XP center-of-mass
    - No XP: patrol pattern through arena quadrants
    - Boss mode: tight movements near center (timed at 2:50, 4:50, 6:50)
    - Position tracking: estimates character location from cumulative movement

Usage:
    sudo venv/bin/python3 v2_test.py
"""

import argparse
import logging
import math
import os
import random
import signal
import sys
import time

import cv2
import numpy as np

from controller import BluetoothMouseController
from cv_brain import CVBrain
from frame_diff import FrameDiffDetector
from vision import FrameGrabber

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Game geometry
# ---------------------------------------------------------------------------
FRAME_W = 498
FRAME_H = 1080
JOYSTICK_X = 185
JOYSTICK_Y = 500

# Gameplay area (exclude UI bars, skill icons, joystick)
PLAY_TOP = 200       # Below timer, level bar, skill bar, left-side icons
PLAY_BOT = 700       # Above joystick area
PLAY_LEFT = 50       # Exclude left-side ability icons
PLAY_RIGHT = 460
PLAYER_X = FRAME_W // 2   # Player is horizontally centered
PLAYER_Y = 430             # Player is vertically centered in play area

# Timing
STATIC_COOLDOWN = 1.5
POST_CLICK_DELAY = 1.5

# Boss fight windows (seconds from game start)
BOSS_TIMES = [(170, 210), (290, 330), (410, 450)]

# XP detection HSV
XP_GREEN_LOW = (35, 60, 100)
XP_GREEN_HIGH = (85, 255, 255)
XP_BLUE_LOW = (85, 60, 100)
XP_BLUE_HIGH = (135, 255, 255)

# Movement
JOYSTICK_RADIUS = 20       # HID delta magnitude per report (bigger = faster character)
MOVE_DURATION = 0.5        # Seconds to hold joystick per move
MOVE_INTERVAL = 0.05       # Seconds between moves (less latency)
REPORT_INTERVAL = 0.03     # Seconds between HID reports during drag
BOSS_RADIUS = 10
BOSS_DURATION = 0.3


# ===========================================================================
# Arena Position Tracker
# ===========================================================================

class ArenaTracker:
    """
    Tracks estimated character position in the arena based on
    cumulative joystick movements. Position is relative to spawn
    (0, 0 = center of arena). Range roughly [-1, 1] on each axis.
    """

    # Patrol waypoints: systematic coverage of the arena
    PATROL = [
        (0.0, 0.0),     # center
        (-0.6, -0.6),   # top-left
        (0.0, -0.6),    # top-center
        (0.6, -0.6),    # top-right
        (0.6, 0.0),     # center-right
        (0.6, 0.6),     # bottom-right
        (0.0, 0.6),     # bottom-center
        (-0.6, 0.6),    # bottom-left
        (-0.6, 0.0),    # center-left
        (0.0, 0.0),     # back to center
    ]

    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self._patrol_idx = 0
        self._move_speed = 0.15  # position units per second of movement

    def reset(self):
        self.x = 0.0
        self.y = 0.0
        self._patrol_idx = 0

    def update_position(self, dir_x, dir_y, duration):
        """Update estimated position after a joystick movement."""
        self.x += dir_x * self._move_speed * duration
        self.y += dir_y * self._move_speed * duration
        # Clamp to arena bounds
        self.x = max(-1.0, min(1.0, self.x))
        self.y = max(-1.0, min(1.0, self.y))

    def get_patrol_direction(self):
        """
        Get direction toward current patrol waypoint.
        Advances to next waypoint when close enough.

        Returns: (dx, dy) normalized direction vector.
        """
        target_x, target_y = self.PATROL[self._patrol_idx]
        dx = target_x - self.x
        dy = target_y - self.y

        dist = math.sqrt(dx * dx + dy * dy)
        if dist < 0.15:
            # Close enough, advance to next waypoint
            self._patrol_idx = (self._patrol_idx + 1) % len(self.PATROL)
            target_x, target_y = self.PATROL[self._patrol_idx]
            dx = target_x - self.x
            dy = target_y - self.y
            dist = math.sqrt(dx * dx + dy * dy)
            logger.info("Patrol: advancing to waypoint %d (%.1f, %.1f), pos=(%.2f, %.2f)",
                        self._patrol_idx, target_x, target_y, self.x, self.y)

        if dist < 0.01:
            return (1.0, 0.0)  # fallback: move right

        return (dx / dist, dy / dist)


# ===========================================================================
# XP Detection
# ===========================================================================

def detect_xp_direction(frame):
    """
    Detect XP gems via HSV color and return direction to their center of mass.

    Filters out weapon effects (laser beams, explosions) using contour area:
    XP gems are small dots (3-80px area), weapon effects are large blobs (200+).

    Returns: (dx, dy) normalized direction [-1, 1], or None if no XP found.
    """
    play = frame[PLAY_TOP:PLAY_BOT, PLAY_LEFT:PLAY_RIGHT]
    hsv = cv2.cvtColor(play, cv2.COLOR_BGR2HSV)

    mask_g = cv2.inRange(hsv, XP_GREEN_LOW, XP_GREEN_HIGH)
    mask_b = cv2.inRange(hsv, XP_BLUE_LOW, XP_BLUE_HIGH)
    raw_mask = cv2.bitwise_or(mask_g, mask_b)

    # Filter by contour area: keep only small blobs (XP gems)
    # Removes laser beams (area 200+), explosions, and other weapon effects
    contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    xp_mask = np.zeros_like(raw_mask)
    for c in contours:
        area = cv2.contourArea(c)
        if 3 <= area <= 80:
            cv2.drawContours(xp_mask, [c], -1, 255, -1)

    pixel_count = cv2.countNonZero(xp_mask)
    if pixel_count < 30:
        return None

    moments = cv2.moments(xp_mask)
    if moments["m00"] == 0:
        return None

    xp_x = int(moments["m10"] / moments["m00"]) + PLAY_LEFT
    xp_y = int(moments["m01"] / moments["m00"]) + PLAY_TOP

    dx = xp_x - PLAYER_X
    dy = xp_y - PLAYER_Y

    mag = math.sqrt(dx * dx + dy * dy)
    if mag < 15:
        return None

    return (dx / mag, dy / mag)


def is_boss_time(elapsed):
    for start, end in BOSS_TIMES:
        if start <= elapsed <= end:
            return True
    return False


# ===========================================================================
# Movement
# ===========================================================================

def execute_move(controller, dir_x, dir_y, duration, radius):
    """
    Execute a joystick movement in direction (dir_x, dir_y) for duration seconds.

    Sends repeated drag reports to hold the joystick, producing sustained
    character movement rather than a single tiny push.
    """
    jx, jy = controller._to_cursor_coords(JOYSTICK_X, JOYSTICK_Y)
    dx = int(dir_x * radius)
    dy = int(dir_y * radius)

    # Clamp
    dx = max(-127, min(127, dx))
    dy = max(-127, min(127, dy))

    # Navigate to joystick center
    controller.corner_reset()
    controller._move_to(jx, jy)

    # Idle + settle
    time.sleep(0.03)
    controller._send_report(0x00, 0, 0)
    time.sleep(0.03)

    # Press at joystick center
    controller._send_report(0x01, 0, 0)
    time.sleep(0.02)

    # Hold direction with repeated reports for sustained movement
    num_reports = max(1, int(duration / REPORT_INTERVAL))
    for _ in range(num_reports):
        controller._send_report(0x01, dx, dy)
        time.sleep(REPORT_INTERVAL)

    # Release
    controller._send_report(0x00, 0, 0)
    time.sleep(0.02)


# ===========================================================================
# Initial Sequence (same as v1)
# ===========================================================================

def run_initial_sequence(controller, vision, diff_detector, cv_brain):
    logger.info("=== PHASE 0: Initial Cursor Reset ===")
    controller.corner_reset()
    time.sleep(0.5)

    logger.info("=== PHASE 1: Level Select ===")
    controller.click(330, 190)
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== PHASE 2: Level Popup -> Start ===")
    controller.click(185, 500)
    time.sleep(3.0)

    logger.info("=== PHASE 3: Tap to Start ===")
    controller._send_report(0x00, 0, 0)
    time.sleep(0.05)
    controller._send_report(0x00, 0, 0)
    time.sleep(0.1)
    controller._send_report(0x01, 0, 0)
    time.sleep(0.2)
    controller._send_report(0x00, 0, 0)
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== PHASE 4: Waiting for game stabilize ===")
    time.sleep(2.0)
    logger.info("=== Initial sequence complete ===")


# ===========================================================================
# Post-Victory Sequence (hardcoded clicks, no CV)
# ===========================================================================

CHEST_DELAY = 2.0
DISMISS_DELAY = 1.5
RESET_SETTLE = 0.5
TRANSITION_WAIT = 3.0  # Wait for screen transitions (e.g. victory -> chapter map)

def run_post_victory_sequence(controller):
    """
    Hardcoded sequence after Victory screen is detected:
    1. Click Confirm on victory popup
    2. Collect 3 chests (left, center, right) on chapter map
    3. Click back button to return to Path of Trials
    4. Click Main Challenge to re-enter
    5. Start new level (same as initial sequence phases 1-3)
    """
    logger.info("=== POST-VICTORY: Clicking Confirm ===")
    controller.corner_reset()
    time.sleep(RESET_SETTLE)
    controller.click(250, 675)
    time.sleep(TRANSITION_WAIT)  # Wait for chapter map to fully load

    # Collect 3 chests on chapter map
    for label, x, y in [("left", 80, 160), ("center", 250, 160), ("right", 360, 170)]:
        logger.info("=== POST-VICTORY: Collecting %s chest ===", label)
        controller.corner_reset()
        time.sleep(RESET_SETTLE)
        controller.click(x, y)
        time.sleep(CHEST_DELAY)
        controller.corner_reset()
        time.sleep(RESET_SETTLE)
        controller.click(250, 400)  # dismiss chest popup
        time.sleep(DISMISS_DELAY)

    # Back to Path of Trials
    logger.info("=== POST-VICTORY: Clicking Back ===")
    controller.corner_reset()
    time.sleep(RESET_SETTLE)
    controller.click(40, 600)
    time.sleep(CHEST_DELAY)

    # Re-enter Main Challenge
    logger.info("=== POST-VICTORY: Clicking Main Challenge ===")
    controller.corner_reset()
    time.sleep(RESET_SETTLE)
    controller.click(130, 310)
    time.sleep(CHEST_DELAY)

    # Start new level (same as initial sequence)
    logger.info("=== POST-VICTORY: Level Select ===")
    controller.corner_reset()
    time.sleep(RESET_SETTLE)
    controller.click(330, 190)
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== POST-VICTORY: Level Popup -> Start ===")
    controller.click(185, 500)
    time.sleep(3.0)

    logger.info("=== POST-VICTORY: Tap to Start ===")
    controller._send_report(0x00, 0, 0)
    time.sleep(0.05)
    controller._send_report(0x00, 0, 0)
    time.sleep(0.1)
    controller._send_report(0x01, 0, 0)
    time.sleep(0.2)
    controller._send_report(0x00, 0, 0)
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== POST-VICTORY: Waiting for game stabilize ===")
    time.sleep(2.0)
    logger.info("=== POST-VICTORY: New game started! ===")


# ===========================================================================
# Game Loop
# ===========================================================================

def game_loop(controller, vision, diff_detector, cv_brain, running):
    tick_count = 0
    last_static_action = 0.0
    last_move_time = 0.0
    confirmed_gameplay = False
    game_start_time = None
    tracker = ArenaTracker()
    pending_screen = None       # For multi-frame confirmation
    pending_screen_count = 0

    logger.info("=== GAMEPLAY LOOP STARTED ===")

    while running[0]:
        loop_start = time.monotonic()

        # Grab frame
        try:
            frame = vision.grab_frame()
        except RuntimeError as e:
            logger.error("Frame capture failed: %s", e)
            time.sleep(1.0)
            continue

        now = time.monotonic()

        # Frame diff first — cheap check to classify static vs dynamic
        screen_state = diff_detector.update(frame)

        if screen_state == "static" and (now - last_static_action) >= STATIC_COOLDOWN:
            # Screen is static — run heavy CV detection
            screen_type = cv_brain.detect_screen_type(frame)

            if screen_type != "unknown":
                if screen_type == pending_screen:
                    pending_screen_count += 1
                else:
                    pending_screen = screen_type
                    pending_screen_count = 1

                if pending_screen_count < 2:
                    logger.debug("Screen %s seen %d/2, awaiting confirmation",
                                 screen_type, pending_screen_count)
                elif screen_type == "victory":
                    logger.info("VICTORY confirmed (2 frames)! Running post-victory sequence...")
                    pending_screen = None
                    pending_screen_count = 0
                    run_post_victory_sequence(controller)
                    cv_brain.reset_session()
                    diff_detector.reset()
                    last_static_action = time.monotonic()
                    last_move_time = 0.0
                    confirmed_gameplay = False
                    game_start_time = None
                    tracker.reset()
                    tick_count = 0
                    logger.info("=== NEW GAME STARTED ===")
                    continue
                else:
                    logger.info("Popup confirmed (2 frames): %s", screen_type)
                    pending_screen = None
                    pending_screen_count = 0
                    cv_brain.handle_static_screen(frame, controller)
                    last_static_action = time.monotonic()
                    diff_detector.reset()
                    confirmed_gameplay = False
                    time.sleep(POST_CLICK_DELAY)
                    continue
            else:
                # Static but unknown — generic click
                pending_screen = None
                pending_screen_count = 0
                logger.info("Static unknown screen, tapping center")
                cv_brain.handle_static_screen(frame, controller)
                last_static_action = time.monotonic()
                diff_detector.reset()
                confirmed_gameplay = False
                time.sleep(POST_CLICK_DELAY)
        elif screen_state != "static":
            # Dynamic — but could be a popup with animations (skill choice
            # has particle effects). Quick banner check before assuming gameplay.
            popup_type = cv_brain.detect_screen_type(frame)
            if popup_type != "unknown":
                # It's a popup with animations -- treat as static detection
                logger.info("Animated popup detected: %s (forcing static path)", popup_type)
                diff_detector.reset()
                cv_brain.handle_static_screen(frame, controller)
                last_static_action = time.monotonic()
                confirmed_gameplay = False
                time.sleep(POST_CLICK_DELAY)
                continue

            pending_screen = None
            pending_screen_count = 0

            # Gameplay movement
            if not confirmed_gameplay:
                if tick_count > 10 and (now - last_static_action) > 3.0:
                    confirmed_gameplay = True
                    if game_start_time is None:
                        game_start_time = time.monotonic()
                        tracker.reset()
                    logger.info("Gameplay confirmed, movement enabled")
            elif (now - last_move_time) >= MOVE_INTERVAL:
                game_elapsed = now - game_start_time if game_start_time else 0
                boss_mode = is_boss_time(game_elapsed)

                if boss_mode:
                    # Boss: small random dodges near center
                    angle = random.uniform(0, 2 * math.pi)
                    dir_x = math.cos(angle)
                    dir_y = math.sin(angle)
                    execute_move(controller, dir_x, dir_y,
                                 BOSS_DURATION, BOSS_RADIUS)
                    tracker.update_position(dir_x, dir_y, BOSS_DURATION)
                else:
                    # Try XP detection first
                    xp_dir = detect_xp_direction(frame)

                    if xp_dir is not None:
                        dir_x, dir_y = xp_dir
                        logger.debug("XP detected, moving toward (%.2f, %.2f)",
                                     dir_x, dir_y)
                    else:
                        # No XP: patrol through arena
                        dir_x, dir_y = tracker.get_patrol_direction()
                        logger.debug("No XP, patrol toward (%.2f, %.2f), pos=(%.2f, %.2f)",
                                     dir_x, dir_y, tracker.x, tracker.y)

                    execute_move(controller, dir_x, dir_y,
                                 MOVE_DURATION, JOYSTICK_RADIUS)
                    tracker.update_position(dir_x, dir_y, MOVE_DURATION)

                last_move_time = time.monotonic()

        # Status log
        tick_count += 1
        if tick_count % 30 == 0:
            game_elapsed = (now - game_start_time) if game_start_time else 0
            boss = is_boss_time(game_elapsed)
            logger.info("Tick %d | elapsed=%.0fs | boss=%s | pos=(%.2f,%.2f) | patrol=%d | skills=%s",
                        tick_count, game_elapsed, boss,
                        tracker.x, tracker.y, tracker._patrol_idx,
                        list(cv_brain._selected_skills))

        # Tick rate
        elapsed = time.monotonic() - loop_start
        sleep_time = 0.1 - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Survivor.io Bot v2 - XP Seeking")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--no-bt", action="store_true")
    parser.add_argument("--capture-mode", choices=["airplay", "hdmi"], default="airplay")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--skip-menu", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("=== Survivor.io Bot v2 (XP Seeking + Patrol) ===")

    running = [True]
    def signal_handler(signum, _frame):
        logger.info("Signal %d received, shutting down...", signum)
        running[0] = False
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    cv_brain = CVBrain()
    capture_mode = "mock" if args.mock else args.capture_mode
    vision = FrameGrabber(mode=capture_mode)

    controller = BluetoothMouseController()
    if not args.mock and not args.no_bt:
        logger.info("Setting up Bluetooth HID controller...")
        controller.setup()
        logger.info("Waiting for iPhone BT connection...")
        logger.info("On iPhone: Settings > Bluetooth > tap 'gx10-380b'")
        controller.wait_for_connection()
        logger.info("Bluetooth connected!")
    else:
        logger.info("Bluetooth skipped")

    frame_path = "/tmp/latest_frame.jpg"
    if os.path.exists(frame_path):
        os.remove(frame_path)
        for _ in range(120):
            time.sleep(0.1)
            if os.path.exists(frame_path):
                break

    try:
        first_frame = vision.grab_frame()
        h, w = first_frame.shape[:2]
        logger.info("Frame: %dx%d", w, h)
        controller.calibrate(w, h)
    except RuntimeError as e:
        logger.warning("Calibration failed: %s", e)
        controller.calibrate(FRAME_W, FRAME_H)

    diff_detector = FrameDiffDetector(threshold=3.0, static_after=5)

    logger.info(">>> Level select screen ready? Press ENTER to start <<<")
    input("Press ENTER...")
    logger.info("Starting!")

    try:
        if not args.skip_menu:
            run_initial_sequence(controller, vision, diff_detector, cv_brain)
        game_loop(controller, vision, diff_detector, cv_brain, running)
    except KeyboardInterrupt:
        logger.info("Interrupted")
    finally:
        logger.info("Cleaning up...")
        controller.joystick_stop()
        vision.release()
        controller.shutdown()
        logger.info("Stopped.")


if __name__ == "__main__":
    main()
