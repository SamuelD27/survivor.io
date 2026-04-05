"""
v3_test.py - Survivor.io Bot v3 with Qwen3-VL-8B Vision Brain

Uses Qwen3-VL-8B-Instruct as the primary decision-making brain instead
of OpenCV template matching. The model reads the screen and decides:
    - What screen type is showing (gameplay, skill choice, lucky train, etc.)
    - Which skill to pick (understands the two-phase priority system)
    - Where XP clusters are during gameplay
    - Boss detection and movement strategy

A math translation layer converts Qwen's pixel coordinate decisions into
calibrated HID mouse movements accounting for iOS tracking factors.

Usage:
    sudo venv/bin/python3 v3_test.py
    sudo venv/bin/python3 v3_test.py --skip-menu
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
from frame_diff import FrameDiffDetector
from vision import FrameGrabber

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

# ---------------------------------------------------------------------------
# Game geometry & calibration
# ---------------------------------------------------------------------------
FRAME_W = 498
FRAME_H = 1080
JOYSTICK_X = 185
JOYSTICK_Y = 500

# Pre-calibrated click targets (same as v1/v2)
CARD_COORDS = {
    "left":    (50, 330),
    "center":  (200, 330),
    "right":   (300, 330),
    "refresh": (200, 555),
}

# Timing
STATIC_COOLDOWN = 1.5
POST_CLICK_DELAY = 1.5
MOVE_DURATION = 0.5
MOVE_INTERVAL = 0.05
REPORT_INTERVAL = 0.03
JOYSTICK_RADIUS = 20
BOSS_RADIUS = 10

# Boss fight windows
BOSS_TIMES = [(170, 210), (290, 330), (410, 450)]

# Player position in frame
PLAYER_X = FRAME_W // 2
PLAYER_Y = 430

# Default starting skills
DEFAULT_SKILLS = {"Havoc", "Starforge", "Funnel Gun"}


# ===========================================================================
# Qwen Vision Brain
# ===========================================================================

class QwenBrain:
    """
    Uses Qwen3-VL-8B-Instruct to understand game screens and make decisions.

    The model is prompted with structured instructions and returns JSON-like
    responses that are parsed into actions.
    """

    def __init__(self, model_id=MODEL_ID):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.owned_skills = set(DEFAULT_SKILLS)
        self.refreshes_left = 2
        self.both_drones = False

    def load(self):
        """Load model and processor into GPU memory."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        logger.info("Loading Qwen3-VL-8B from %s...", self.model_id)
        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        logger.info("Qwen3-VL-8B loaded successfully")

    def reset_session(self):
        self.owned_skills = set(DEFAULT_SKILLS)
        self.refreshes_left = 2
        self.both_drones = False

    def _ask(self, frame_bgr, prompt, max_tokens=200):
        """Send frame + prompt to Qwen, return text response."""
        import torch
        from PIL import Image

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        messages = [{"role": "user", "content": [
            {"type": "image", "image": pil_image},
            {"type": "text", "text": prompt},
        ]}]

        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[text_input], images=[pil_image],
            padding=True, return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1]
        response = self.processor.batch_decode(
            output_ids[:, input_len:], skip_special_tokens=True,
        )[0].strip()

        logger.debug("Qwen response: %s", response)
        return response

    # ------------------------------------------------------------------
    # Screen Classification
    # ------------------------------------------------------------------

    def classify_screen(self, frame):
        """
        Ask Qwen what type of screen is showing.

        Returns: "skill_choice", "lucky_train", "gameplay", "loading", "unknown"
        """
        prompt = (
            "What type of game screen is this? Answer with EXACTLY one of these words:\n"
            "- skill_choice (if showing 3 skill cards to choose from)\n"
            "- lucky_train (if showing a Lucky Train reward popup)\n"
            "- gameplay (if showing active gameplay with enemies)\n"
            "- loading (if showing a loading or transition screen)\n"
            "- tap_to_close (if showing 'Tap anywhere to close')\n"
            "- unknown (if none of the above)\n"
            "Answer with just the word, nothing else."
        )
        response = self._ask(frame, prompt, max_tokens=20).lower().strip()

        # Parse response - find the first matching keyword
        for screen_type in ["skill_choice", "lucky_train", "gameplay",
                            "loading", "tap_to_close", "unknown"]:
            if screen_type in response:
                return screen_type
        return "unknown"

    # ------------------------------------------------------------------
    # Skill Selection
    # ------------------------------------------------------------------

    def pick_skill(self, frame):
        """
        Ask Qwen to evaluate the 3 skill cards and pick the best one.

        Returns: "left", "center", "right", or "refresh"
        """
        phase = "Phase 2 (Classic)" if self.both_drones else "Phase 1 (Drone Seeking)"

        inventory_str = ", ".join(sorted(self.owned_skills)) if self.owned_skills else "none"

        prompt = f"""You are a Survivor.io game bot. A skill choice screen is showing 3 cards.

CURRENT STATE:
- Phase: {phase}
- Owned skills: {inventory_str}
- Refreshes left: {self.refreshes_left}
- Both drones owned: {self.both_drones}

{"PHASE 1 RULES (Drone Seeking):" if not self.both_drones else "PHASE 2 RULES (Classic):"}
{self._get_phase_rules()}

Read the 3 skill cards on screen (left, center, right).
For each card, identify: the skill name and whether it's NEW or an UPGRADE.

Then pick the best option following the rules strictly.

Answer in this EXACT format:
LEFT: [skill name] [NEW/UPGRADE]
CENTER: [skill name] [NEW/UPGRADE]
RIGHT: [skill name] [NEW/UPGRADE]
PICK: [left/center/right/refresh]
REASON: [one sentence]"""

        response = self._ask(frame, prompt, max_tokens=150)
        return self._parse_skill_response(response)

    def _get_phase_rules(self):
        if not self.both_drones:
            return """Priority order (pick first match):
1. ALWAYS pick Type-A Drone or Type-B Drone if available
2. Upgrade owned skills: Havoc > Starforge > owned Drone > Funnel Gun > others
3. New top passives: Ammo Thruster, Supercharger/Battery, Fuel, Energy Drink
4. Thunder or Drill ONLY if weapon slots allow (don't lock out drone slots)
5. Refresh if nothing above matches
NEVER pick: Molotov, Boomerang, Brick, Energy Shield, Guardian, Modular Mine"""
        else:
            return """Priority order (pick first match):
1. If Drill owned and Ammo Thruster/Bullet Accelerator offered: PICK IT
2. Missing top passives: Ammo, Supercharger/Battery, Fuel, Energy Drink
3. Upgrade existing weapons (weapons before passives)
4. New weapons by value: Drill, Thunder, Soccer, Laser, RPG, Durian
5. Save refreshes if possible
NEVER pick: Molotov, Boomerang, Brick, Energy Shield, Guardian, Modular Mine"""

    def _parse_skill_response(self, response):
        """Parse Qwen's response to extract the PICK decision."""
        response_lower = response.lower()

        # Look for PICK: line
        for line in response_lower.split("\n"):
            if "pick:" in line:
                pick = line.split("pick:")[-1].strip()
                for choice in ["left", "center", "right", "refresh"]:
                    if choice in pick:
                        logger.info("Qwen pick: %s", choice)
                        return choice

        # Fallback: look for any mention of position
        for choice in ["refresh", "left", "center", "right"]:
            if choice in response_lower:
                logger.warning("Qwen fallback parse: %s", choice)
                return choice

        logger.warning("Qwen response unparseable: %s", response)
        return "left"  # Safe fallback

    # ------------------------------------------------------------------
    # XP Direction Detection
    # ------------------------------------------------------------------

    def detect_xp_direction(self, frame):
        """
        Ask Qwen where the largest cluster of XP gems is.

        Falls back to HSV detection for speed (Qwen is slow for this).
        Uses HSV color detection instead of model inference.
        """
        # HSV detection is much faster than model inference for XP
        return self._hsv_xp_direction(frame)

    def _hsv_xp_direction(self, frame):
        """Fast HSV-based XP detection (no model needed)."""
        play = frame[200:700, 50:460]
        hsv = cv2.cvtColor(play, cv2.COLOR_BGR2HSV)

        mask_g = cv2.inRange(hsv, (35, 60, 100), (85, 255, 255))
        mask_b = cv2.inRange(hsv, (85, 60, 100), (135, 255, 255))
        raw_mask = cv2.bitwise_or(mask_g, mask_b)

        # Filter laser beams by contour area
        contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        xp_mask = np.zeros_like(raw_mask)
        for c in contours:
            area = cv2.contourArea(c)
            if 3 <= area <= 80:
                cv2.drawContours(xp_mask, [c], -1, 255, -1)

        if cv2.countNonZero(xp_mask) < 30:
            return None

        moments = cv2.moments(xp_mask)
        if moments["m00"] == 0:
            return None

        xp_x = int(moments["m10"] / moments["m00"]) + 50
        xp_y = int(moments["m01"] / moments["m00"]) + 200

        dx = xp_x - PLAYER_X
        dy = xp_y - PLAYER_Y
        mag = math.sqrt(dx * dx + dy * dy)
        if mag < 15:
            return None
        return (dx / mag, dy / mag)


# ===========================================================================
# HID Coordinate Translation
# ===========================================================================

class HIDTranslator:
    """
    Translates pixel coordinates and directions from Qwen's decisions
    into calibrated HID mouse movements.

    Accounts for:
    - Frame pixel → iOS point scaling
    - iOS tracking speed multiplier (non-linear)
    - Pre-calibrated positions for known UI elements
    """

    def __init__(self, controller):
        self.controller = controller

    def click_card(self, card_pos):
        """Click a pre-calibrated card position."""
        if card_pos in CARD_COORDS:
            x, y = CARD_COORDS[card_pos]
            logger.info("HID click: %s at (%d, %d)", card_pos, x, y)
            self.controller.click(x, y)
        else:
            logger.warning("Unknown card position: %s", card_pos)

    def click_pixel(self, frame_x, frame_y):
        """Click at a specific frame pixel (uses calibrated scaling)."""
        self.controller.click(frame_x, frame_y)

    def move_joystick(self, dir_x, dir_y, duration=MOVE_DURATION,
                      radius=JOYSTICK_RADIUS):
        """
        Push the virtual joystick in a direction.

        Args:
            dir_x, dir_y: Normalized direction [-1, 1]
            duration: How long to hold
            radius: HID delta magnitude
        """
        jx, jy = self.controller._to_cursor_coords(JOYSTICK_X, JOYSTICK_Y)
        dx = int(dir_x * radius)
        dy = int(dir_y * radius)
        dx = max(-127, min(127, dx))
        dy = max(-127, min(127, dy))

        self.controller.corner_reset()
        self.controller._move_to(jx, jy)

        time.sleep(0.03)
        self.controller._send_report(0x00, 0, 0)
        time.sleep(0.03)

        self.controller._send_report(0x01, 0, 0)
        time.sleep(0.02)

        num_reports = max(1, int(duration / REPORT_INTERVAL))
        for _ in range(num_reports):
            self.controller._send_report(0x01, dx, dy)
            time.sleep(REPORT_INTERVAL)

        self.controller._send_report(0x00, 0, 0)
        time.sleep(0.02)

    def click_lucky_train_next(self):
        """Click Next on Lucky Train popup."""
        self.controller.click(185, 500)

    def tap_anywhere(self):
        """Tap at current cursor position to dismiss overlays."""
        self.controller._send_report(0x00, 0, 0)
        time.sleep(0.05)
        self.controller._send_report(0x00, 0, 0)
        time.sleep(0.1)
        self.controller._send_report(0x01, 0, 0)
        time.sleep(0.2)
        self.controller._send_report(0x00, 0, 0)


# ===========================================================================
# Arena Tracker (same as v2)
# ===========================================================================

class ArenaTracker:
    PATROL = [
        (0.0, 0.0), (-0.6, -0.6), (0.0, -0.6), (0.6, -0.6),
        (0.6, 0.0), (0.6, 0.6), (0.0, 0.6), (-0.6, 0.6),
        (-0.6, 0.0), (0.0, 0.0),
    ]

    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self._patrol_idx = 0
        self._move_speed = 0.15

    def reset(self):
        self.x = self.y = 0.0
        self._patrol_idx = 0

    def update_position(self, dir_x, dir_y, duration):
        self.x += dir_x * self._move_speed * duration
        self.y += dir_y * self._move_speed * duration
        self.x = max(-1.0, min(1.0, self.x))
        self.y = max(-1.0, min(1.0, self.y))

    def get_patrol_direction(self):
        tx, ty = self.PATROL[self._patrol_idx]
        dx, dy = tx - self.x, ty - self.y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < 0.15:
            self._patrol_idx = (self._patrol_idx + 1) % len(self.PATROL)
            tx, ty = self.PATROL[self._patrol_idx]
            dx, dy = tx - self.x, ty - self.y
            dist = math.sqrt(dx * dx + dy * dy)
        if dist < 0.01:
            return (1.0, 0.0)
        return (dx / dist, dy / dist)


def is_boss_time(elapsed):
    for start, end in BOSS_TIMES:
        if start <= elapsed <= end:
            return True
    return False


# ===========================================================================
# Initial Sequence
# ===========================================================================

def run_initial_sequence(controller, vision, diff_detector):
    logger.info("=== PHASE 0: Cursor Reset ===")
    controller.corner_reset()
    time.sleep(0.5)

    logger.info("=== PHASE 1: Level Select ===")
    controller.click(330, 190)
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== PHASE 2: Start Button ===")
    controller.click(185, 500)
    time.sleep(3.0)

    logger.info("=== PHASE 3: Tap to Start ===")
    translator = HIDTranslator(controller)
    translator.tap_anywhere()
    time.sleep(POST_CLICK_DELAY)

    logger.info("=== PHASE 4: Stabilize ===")
    time.sleep(2.0)
    logger.info("=== Initial sequence complete ===")


# ===========================================================================
# Game Loop
# ===========================================================================

def game_loop(controller, vision, diff_detector, brain, translator, running):
    tick_count = 0
    last_static = 0.0
    last_move = 0.0
    confirmed_gameplay = False
    game_start = None
    tracker = ArenaTracker()
    last_qwen_check = 0.0
    QWEN_INTERVAL = 2.0  # Don't call Qwen more than every 2s (inference is slow)

    logger.info("=== GAMEPLAY LOOP (Qwen Brain) ===")

    while running[0]:
        loop_start = time.monotonic()

        try:
            frame = vision.grab_frame()
        except RuntimeError as e:
            logger.error("Frame capture failed: %s", e)
            time.sleep(1.0)
            continue

        now = time.monotonic()

        # --- Screen classification (periodic Qwen check) ---
        if (now - last_static) >= STATIC_COOLDOWN and (now - last_qwen_check) >= QWEN_INTERVAL:
            last_qwen_check = now
            screen_type = brain.classify_screen(frame)
            logger.info("Qwen screen: %s", screen_type)

            if screen_type == "skill_choice":
                controller.corner_reset()
                time.sleep(0.3)

                pick = brain.pick_skill(frame)
                if pick == "refresh" and brain.refreshes_left > 0:
                    brain.refreshes_left -= 1
                    logger.info("Qwen skill: refresh (%d left)", brain.refreshes_left)
                    translator.click_card("refresh")
                elif pick in ("left", "center", "right"):
                    logger.info("Qwen skill: %s", pick)
                    translator.click_card(pick)
                    brain.refreshes_left = 2  # Reset for next screen
                else:
                    # Refresh requested but none left
                    translator.click_card("left")
                    brain.refreshes_left = 2

                last_static = time.monotonic()
                diff_detector.reset()
                confirmed_gameplay = False
                time.sleep(POST_CLICK_DELAY)
                continue

            elif screen_type == "lucky_train":
                controller.corner_reset()
                time.sleep(0.3)
                translator.click_lucky_train_next()
                last_static = time.monotonic()
                diff_detector.reset()
                confirmed_gameplay = False
                time.sleep(POST_CLICK_DELAY)
                continue

            elif screen_type == "tap_to_close":
                translator.tap_anywhere()
                last_static = time.monotonic()
                confirmed_gameplay = False
                time.sleep(POST_CLICK_DELAY)
                continue

        # --- Frame diff fallback for unclassified static screens ---
        screen_state = diff_detector.update(frame)
        if screen_state == "static" and (now - last_static) >= STATIC_COOLDOWN:
            # Quick Qwen check for static screens missed above
            if (now - last_qwen_check) >= 1.0:
                screen_type = brain.classify_screen(frame)
                last_qwen_check = now
                if screen_type in ("skill_choice", "lucky_train", "tap_to_close"):
                    continue  # Will be handled on next tick

        # --- Gameplay movement ---
        if screen_state != "static":
            if not confirmed_gameplay:
                if tick_count > 10 and (now - last_static) > 3.0:
                    confirmed_gameplay = True
                    if game_start is None:
                        game_start = time.monotonic()
                        tracker.reset()
                    logger.info("Gameplay confirmed")
            elif (now - last_move) >= MOVE_INTERVAL:
                game_elapsed = now - game_start if game_start else 0
                boss_mode = is_boss_time(game_elapsed)

                if boss_mode:
                    angle = random.uniform(0, 2 * math.pi)
                    dir_x, dir_y = math.cos(angle), math.sin(angle)
                    translator.move_joystick(dir_x, dir_y, 0.3, BOSS_RADIUS)
                    tracker.update_position(dir_x, dir_y, 0.3)
                else:
                    xp_dir = brain.detect_xp_direction(frame)
                    if xp_dir:
                        dir_x, dir_y = xp_dir
                    else:
                        dir_x, dir_y = tracker.get_patrol_direction()

                    translator.move_joystick(dir_x, dir_y, MOVE_DURATION, JOYSTICK_RADIUS)
                    tracker.update_position(dir_x, dir_y, MOVE_DURATION)

                last_move = time.monotonic()

        tick_count += 1
        if tick_count % 30 == 0:
            elapsed = (now - game_start) if game_start else 0
            logger.info("Tick %d | elapsed=%.0fs | boss=%s | pos=(%.1f,%.1f) | skills=%s",
                        tick_count, elapsed, is_boss_time(elapsed),
                        tracker.x, tracker.y, brain.owned_skills)

        sleep_time = 0.1 - (time.monotonic() - loop_start)
        if sleep_time > 0:
            time.sleep(sleep_time)


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Survivor.io Bot v3 - Qwen Brain")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--no-bt", action="store_true")
    parser.add_argument("--capture-mode", choices=["airplay", "hdmi"], default="airplay")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--skip-menu", action="store_true")
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("=== Survivor.io Bot v3 (Qwen3-VL-8B Brain) ===")

    running = [True]
    def signal_handler(signum, _frame):
        logger.info("Signal %d received, shutting down...", signum)
        running[0] = False
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Load Qwen model
    brain = QwenBrain(model_id=args.model)
    brain.load()

    # Vision
    capture_mode = "mock" if args.mock else args.capture_mode
    vision = FrameGrabber(mode=capture_mode)

    # Controller
    controller = BluetoothMouseController()
    if not args.mock and not args.no_bt:
        logger.info("Setting up Bluetooth HID...")
        controller.setup()
        logger.info("Waiting for iPhone BT connection...")
        controller.wait_for_connection()
        logger.info("Bluetooth connected!")
    else:
        logger.info("Bluetooth skipped")

    # Calibrate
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

    translator = HIDTranslator(controller)
    diff_detector = FrameDiffDetector(threshold=3.0, static_after=5)

    logger.info(">>> Level select screen ready? Press ENTER <<<")
    input("Press ENTER...")
    logger.info("Starting!")

    try:
        if not args.skip_menu:
            run_initial_sequence(controller, vision, diff_detector)
        game_loop(controller, vision, diff_detector, brain, translator, running)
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
