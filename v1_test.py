"""
v1_test.py - Survivor.io Bot v1 Production Test

End-to-end automated gameplay with OpenCV vision and Bluetooth HID control.

Flow:
    1. Level Select: click first uncompleted level (right card)
    2. Level Popup: click Start button
    3. Tap to Start: dismiss intro overlay
    4. Initial skill choices: CVBrain picks skills (2 picks at start)
    5. Gameplay loop: circle movement + handle popups (skill choice, lucky train)

Usage:
    sudo venv/bin/python3 v1_test.py
    sudo venv/bin/python3 v1_test.py --mock       # No hardware
"""

import argparse
import logging
import math
import os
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
# Game geometry (iPhone 15 via AirPlay, 498x1080 portrait)
# ---------------------------------------------------------------------------
FRAME_W = 498
FRAME_H = 1080
JOYSTICK_X = 185          # Joystick center in calibrated frame coords
JOYSTICK_Y = 500          # Same calibration range as Start button

# Timing
STATIC_COOLDOWN = 1.5     # Min seconds between static screen actions
CIRCLE_DURATION = 3       # Loops per circle movement burst
POST_CLICK_DELAY = 1.5    # Wait after clicking a UI element
FRAME_WAIT = 0.3          # Wait between frame grabs during polling


def wait_for_static(vision, diff_detector, timeout=15):
    """Poll frames until screen becomes static or timeout."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            frame = vision.grab_frame()
        except RuntimeError:
            time.sleep(FRAME_WAIT)
            continue
        state = diff_detector.update(frame)
        if state == "static":
            return frame
        time.sleep(FRAME_WAIT)
    return None


def wait_for_dynamic(vision, diff_detector, timeout=15):
    """Poll frames until screen becomes dynamic (gameplay started)."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            frame = vision.grab_frame()
        except RuntimeError:
            time.sleep(FRAME_WAIT)
            continue
        state = diff_detector.update(frame)
        if state == "dynamic":
            return frame
        time.sleep(FRAME_WAIT)
    return None


def run_initial_sequence(controller, vision, diff_detector, cv_brain):
    """
    Navigate from level select to gameplay start.

    1. Click right level card
    2. Click Start on popup
    3. Tap to dismiss intro overlay
    4. Handle initial skill choices (usually 2)
    """
    logger.info("=== PHASE 0: Initial Cursor Reset ===")
    # AssistiveTouch cursor starts at middle-bottom of screen, not (0,0).
    # Do a corner reset first to establish known position before any clicks.
    controller.corner_reset()
    time.sleep(0.5)  # Let iOS settle after the reset

    logger.info("=== PHASE 1: Level Select ===")
    # Assume we're on the level selection page already
    # Click the right card of the first uncompleted level
    # Level 130 right card: frame ~(330, 190) -- verified coordinates
    controller.click(330, 190)
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== PHASE 2: Level Popup -> Start ===")
    # The popup is now open. We need to click Start.
    # Start button is below the card. From card position, the relative
    # movement is (-40, 110) in HID units. But with calibration, we can
    # calculate the absolute frame position.
    # Start button: approximately frame (200, 600) based on calibration data
    # Actually, from our tests: card at (330,190), Start at relative HID (-40,110)
    # With tracking factors baked in, absolute frame position for Start:
    # The Start button center is roughly at frame (200, 600)
    # But we can't corner_reset without dismissing the popup!
    # Solution: move from current cursor position to Start button.
    # After clicking the card, cursor is at _to_cursor_coords(330, 190).
    # Start button at frame (200, 600) -> cursor coords (200*0.273, 600*0.342) = (55, 205)
    # Current cursor at (330*0.273, 190*0.342) = (90, 65)
    # Delta: (55-90, 205-65) = (-35, 140)
    # But _move_to uses software-tracked cursor, which may drift.
    # Safer approach: use raw HID deltas that we verified work.
    # From card to Start: HID delta (-40, 110) verified in debug session.

    # Click Start button directly. Corner_reset no longer presses any button,
    # so it won't dismiss the popup. This uses the same calibrated movement
    # path as the level card click, keeping iOS acceleration consistent.
    controller.click(185, 500)
    time.sleep(3.0)  # Wait for game to load

    logger.info("=== PHASE 3: Tap to Start ===")
    # "Tap anywhere to close" -- idle + settle + click
    controller._send_report(0x00, 0, 0)
    time.sleep(0.05)
    controller._send_report(0x00, 0, 0)
    time.sleep(0.1)
    controller._send_report(0x01, 0, 0)
    time.sleep(0.2)
    controller._send_report(0x00, 0, 0)
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== PHASE 4: Initial Skill Choices ===")
    # Wait for AirPlay frames to stabilize after game load
    time.sleep(2.0)

    # Game gives 2 skill choices at the start.
    # Don't use the initial sequence approach -- just let game_loop handle them.
    # The game_loop's static detection + CVBrain will pick up the skill screens.
    logger.info("=== Initial sequence complete, entering gameplay ===")


def game_loop(controller, vision, diff_detector, cv_brain, running):
    """
    Main gameplay loop.

    Alternates between:
    - Dynamic frames: circle movement via joystick
    - Static frames: CVBrain handles skill choice / lucky train / unknown
    """
    tick_count = 0
    last_static_action = 0.0
    last_circle_time = 0.0
    confirmed_gameplay = False  # Don't circle until we've seen gameplay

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

        # Always check for popups via banner detection (fast ~5ms).
        # The skill choice screen has confetti animations that fool
        # FrameDiffDetector into thinking it's "dynamic", so we can't
        # rely on static detection alone.
        if (now - last_static_action) >= STATIC_COOLDOWN:
            screen_type = cv_brain.detect_screen_type(frame)
            if screen_type in ("skill_choice", "lucky_train"):
                logger.info("Popup detected via banner: %s", screen_type)
                cv_brain.handle_static_screen(frame, controller)
                last_static_action = time.monotonic()
                diff_detector.reset()
                confirmed_gameplay = False
                time.sleep(POST_CLICK_DELAY)
                continue

        # Classify via frame diff for gameplay vs other static screens
        screen_state = diff_detector.update(frame)

        if screen_state == "static":
            if (now - last_static_action) >= STATIC_COOLDOWN:
                logger.info("Static screen detected, running CVBrain")
                cv_brain.handle_static_screen(frame, controller)
                last_static_action = time.monotonic()
                diff_detector.reset()
                confirmed_gameplay = False
                time.sleep(POST_CLICK_DELAY)
        else:
            if not confirmed_gameplay:
                if tick_count > 10 and (now - last_static_action) > 3.0:
                    confirmed_gameplay = True
                    logger.info("Gameplay confirmed, enabling circle movement")
            else:
                if (now - last_circle_time) >= CIRCLE_DURATION * 0.7:
                    controller.circle_move(
                        JOYSTICK_X, JOYSTICK_Y,
                        loops=CIRCLE_DURATION,
                        radius=12,
                    )
                    last_circle_time = time.monotonic()

        # Status log every ~5 seconds
        tick_count += 1
        if tick_count % 50 == 0:
            logger.info("Tick %d | screen=%s | skills_picked=%s",
                        tick_count, screen_state,
                        list(cv_brain._selected_skills))

        # Maintain ~10 ticks/sec
        elapsed = time.monotonic() - loop_start
        sleep_time = 0.1 - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)


def main():
    parser = argparse.ArgumentParser(description="Survivor.io Bot v1 Test")
    parser.add_argument("--mock", action="store_true", help="Mock mode, no hardware")
    parser.add_argument("--no-bt", action="store_true", help="Skip Bluetooth setup")
    parser.add_argument("--capture-mode", choices=["airplay", "hdmi"], default="airplay")
    parser.add_argument("--log-level", default="DEBUG",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--skip-menu", action="store_true",
                        help="Skip level selection (already in game)")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("=== Survivor.io Bot v1 Test ===")

    # Graceful shutdown
    running = [True]

    def signal_handler(signum, _frame):
        logger.info("Signal %d received, shutting down...", signum)
        running[0] = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Initialize CVBrain
    cv_brain = CVBrain()

    # Initialize Vision
    capture_mode = "mock" if args.mock else args.capture_mode
    logger.info("Capture mode: %s", capture_mode)
    vision = FrameGrabber(mode=capture_mode)

    # Initialize Controller
    controller = BluetoothMouseController()
    if not args.mock and not args.no_bt:
        logger.info("Setting up Bluetooth HID controller...")
        controller.setup()
        logger.info("Waiting for iPhone to connect via Bluetooth...")
        logger.info("On iPhone: Settings > Bluetooth > tap 'gx10-380b'")
        controller.wait_for_connection()
        logger.info("Bluetooth connected!")
    else:
        logger.info("Bluetooth skipped (mock=%s, no_bt=%s)", args.mock, args.no_bt)

    # Wait for fresh frame and calibrate
    frame_path = "/tmp/latest_frame.jpg"
    if os.path.exists(frame_path):
        os.remove(frame_path)
        logger.info("Waiting for fresh AirPlay frame...")
        for _ in range(120):
            time.sleep(0.1)
            if os.path.exists(frame_path):
                break

    try:
        first_frame = vision.grab_frame()
        actual_h, actual_w = first_frame.shape[:2]
        logger.info("Frame dimensions: %dx%d", actual_w, actual_h)
        controller.calibrate(actual_w, actual_h)
    except RuntimeError as e:
        logger.warning("Could not grab calibration frame: %s", e)
        controller.calibrate(FRAME_W, FRAME_H)

    # Initialize frame-diff detector
    diff_detector = FrameDiffDetector(threshold=3.0, static_after=5)

    logger.info("")
    logger.info(">>> Make sure the game is on the level select screen. <<<")
    logger.info(">>> Press ENTER to start the bot. <<<")
    logger.info("")
    input("Press ENTER to start...")
    logger.info("Starting bot NOW!")

    try:
        # Phase 1-4: Navigate menu and start game
        if not args.skip_menu:
            run_initial_sequence(controller, vision, diff_detector, cv_brain)

        # Phase 5: Gameplay loop
        game_loop(controller, vision, diff_detector, cv_brain, running)

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        logger.info("Cleaning up...")
        controller.joystick_stop()
        vision.release()
        controller.shutdown()
        logger.info("Bot stopped.")


if __name__ == "__main__":
    main()
