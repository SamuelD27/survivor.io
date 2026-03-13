"""
main.py - Hybrid Vision-Language + OpenCV Brain for Survivor.io Bot

Architecture:
    Frontal Lobe (Qwen3-VL) -- UI understanding, OCR, skill selection
    Cerebellum   (OpenCV)   -- Real-time XP vacuum via HSV color detection

Three-state finite state machine:
    STATE 1: UI_MENU        -- Qwen3-VL reads menus, clicks Start/Next/Confirm
    STATE 2: SKILL_SELECT   -- Qwen3-VL picks best skill from priority list
    STATE 3: GAMEPLAY       -- OpenCV HSV filtering + center-of-mass joystick

Vision (AirPlay) and Control (Bluetooth HID) are untouched from the legacy bot.

Usage:
    sudo python3 main.py                          # AirPlay + Qwen3-VL
    sudo python3 main.py --mock                   # Mock mode, no hardware
    sudo python3 main.py --mock --tick-rate 5     # Slow ticks for debugging
"""

import argparse
import logging
import os
import re
import signal
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

from vision import FrameGrabber
from controller import BluetoothMouseController

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "ref_images")

# ---------------------------------------------------------------------------
# >>>>>>>>>> MODEL CONFIGURATION -- SET YOUR MODEL PATH HERE <<<<<<<<<<
# ---------------------------------------------------------------------------
# Point this to your local Qwen3-VL (or Qwen2.5-VL) weights directory.
# Examples:
#   HF cache symlink:  /home/samsam/models/Qwen3-VL
#   Direct HF hub ID:  "Qwen/Qwen2.5-VL-72B-Instruct"  (auto-downloads)
#
# For 128GB unified VRAM on GX10:
#   - Qwen2.5-VL-72B-Instruct  fits comfortably in ~40-50GB at bf16
#   - Qwen2.5-VL-7B-Instruct   fits in ~15GB, good for testing
#
# To download weights:
#   hf download Qwen/Qwen2.5-VL-72B-Instruct --max-workers 32
#
# Then set the path to the HF cache directory or a symlink:
QWEN_MODEL_PATH = "Qwen/Qwen2.5-VL-72B-Instruct"
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Screen geometry (iPhone 15 via AirPlay at 1080x1920 portrait)
# ---------------------------------------------------------------------------
FRAME_W = 1080
FRAME_H = 1920
PLAYER_CX = FRAME_W // 2
PLAYER_CY = FRAME_H // 2
JOYSTICK_X = FRAME_W // 2
JOYSTICK_Y = int(FRAME_H * 0.72)

# ---------------------------------------------------------------------------
# HSV ranges for XP gem detection (OpenCV gameplay state)
# ---------------------------------------------------------------------------
XP_HSV_RANGES = [
    {"name": "green", "lower": np.array([35, 80, 80]), "upper": np.array([85, 255, 255])},
    {"name": "blue", "lower": np.array([90, 80, 80]), "upper": np.array([130, 255, 255])},
    {"name": "gold", "lower": np.array([15, 100, 150]), "upper": np.array([35, 255, 255])},
]
XP_MIN_PIXELS = 50
JOYSTICK_MAGNITUDE = 80

# ---------------------------------------------------------------------------
# Skill Choice HSV detection (still OpenCV -- fast gate before calling Qwen)
# ---------------------------------------------------------------------------
SKILL_CHOICE_YELLOW_LOWER = np.array([20, 150, 200])
SKILL_CHOICE_YELLOW_UPPER = np.array([35, 255, 255])
BANNER_Y_START = 0.12
BANNER_Y_END = 0.25

# How long to wait between Qwen calls to avoid hammering the model (seconds)
QWEN_COOLDOWN = 1.0

# ---------------------------------------------------------------------------
# Skill priority list for the Qwen prompt
# ---------------------------------------------------------------------------
SKILL_PRIORITY_TEXT = """\
1. Twinborn Type-A Drone  OR  Twinborn Type-B Drone  (HIGHEST PRIORITY - always pick if visible)
2. Energy Cube  OR  HE Fuel  OR  Ammo Thruster  OR  Hi-Power Bullet  (passive buffs)
3. Funnel Gun  OR  Lightning Emitter  OR  Drill Shot  OR  Soccer Ball  (secondary weapons)"""


# ===========================================================================
# Frontal Lobe: Qwen3-VL Model
# ===========================================================================

class QwenVisionBrain:
    """
    Loads Qwen2.5-VL (or Qwen3-VL) and provides a simple interface for
    passing game frames and extracting pixel coordinates from the response.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.model = None
        self.processor = None
        self.model_path = model_path

    def load(self):
        """
        Load the model and processor into GPU memory.

        On GX10 with 128GB unified VRAM, the 72B model fits at bf16.
        Adjust torch_dtype or quantization as needed for your setup.
        """
        logger.info("Loading Qwen VL model from: %s", self.model_path)
        logger.info("This may take a few minutes for large models...")

        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            # --------------------------------------------------------
            # QUANTIZATION OPTIONS (uncomment ONE if needed):
            #
            # For bf16 (default, uses ~40-50GB for 72B):
            #   (no extra args needed, torch_dtype=torch.bfloat16 above)
            #
            # For NF4 quantization (~20GB for 72B):
            #   load_in_4bit=True,
            #   bnb_4bit_compute_dtype=torch.bfloat16,
            #   bnb_4bit_quant_type="nf4",
            #
            # For 8-bit quantization (~35GB for 72B):
            #   load_in_8bit=True,
            # --------------------------------------------------------
        )

        logger.info("Qwen VL model loaded successfully on device: %s", self.device)

    def ask_for_coordinates(self, frame_bgr: np.ndarray, prompt: str) -> tuple:
        """
        Pass a BGR frame and a text prompt to Qwen VL.
        Parse the response for (X, Y) pixel coordinates.

        Args:
            frame_bgr: OpenCV BGR frame (numpy array).
            prompt: Instruction text for the model.

        Returns:
            (x, y) pixel coordinates, or None if parsing fails.
        """
        if self.model is None:
            logger.error("Model not loaded -- call .load() first")
            return None

        # Convert BGR (OpenCV) -> RGB (PIL)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        # Build the chat message with image + text
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Apply chat template and process inputs
        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text_input],
            images=[pil_image],
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        # Generate response
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )

        # Decode only the new tokens (skip the input prompt tokens)
        input_len = inputs["input_ids"].shape[1]
        response_text = self.processor.batch_decode(
            output_ids[:, input_len:],
            skip_special_tokens=True,
        )[0].strip()

        logger.debug("Qwen response: %s", response_text)

        # Parse coordinates from the response
        return self._parse_coordinates(response_text)

    @staticmethod
    def _parse_coordinates(text: str) -> tuple:
        """
        Extract (X, Y) from Qwen's text output.

        Handles formats like:
            (540, 960)
            x=540, y=960
            540, 960
            The coordinates are (540, 960).
        """
        # Pattern 1: explicit (X, Y) tuple
        match = re.search(r'\(?\s*(\d+)\s*,\s*(\d+)\s*\)?', text)
        if match:
            x = int(match.group(1))
            y = int(match.group(2))
            return (x, y)

        # Pattern 2: x=N, y=N or X: N, Y: N
        match_xy = re.search(r'[xX]\s*[=:]\s*(\d+).*?[yY]\s*[=:]\s*(\d+)', text)
        if match_xy:
            x = int(match_xy.group(1))
            y = int(match_xy.group(2))
            return (x, y)

        logger.warning("Could not parse coordinates from: %s", text)
        return None


# ===========================================================================
# State Detection (lightweight OpenCV gate -- avoids calling Qwen every tick)
# ===========================================================================

def detect_skill_choice_banner(frame: np.ndarray) -> bool:
    """
    Fast HSV check for the yellow 'Skill Choice' banner.
    Returns True if the level-up overlay is visible.
    """
    h, w = frame.shape[:2]
    y1 = int(h * BANNER_Y_START)
    y2 = int(h * BANNER_Y_END)
    roi = frame[y1:y2, :]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, SKILL_CHOICE_YELLOW_LOWER, SKILL_CHOICE_YELLOW_UPPER)

    yellow_pixels = cv2.countNonZero(mask)
    roi_area = mask.shape[0] * mask.shape[1]
    return (yellow_pixels / max(roi_area, 1)) > 0.15


def detect_dark_overlay(frame: np.ndarray) -> bool:
    """
    Check if the frame has a dark semi-transparent overlay (menu/popup).
    This triggers the UI_MENU state for Qwen to handle.
    """
    h, w = frame.shape[:2]
    center_roi = frame[h // 3: 2 * h // 3, w // 4: 3 * w // 4]
    return center_roi.mean() < 80


def detect_state(frame: np.ndarray) -> str:
    """
    Lightweight state detection using OpenCV only.

    Returns:
        "SKILL_SELECT" -- Level-up card overlay visible
        "UI_MENU"      -- Dark overlay / menu detected (needs Qwen)
        "GAMEPLAY"     -- No UI overlays, active gameplay
    """
    if detect_skill_choice_banner(frame):
        return "SKILL_SELECT"

    if detect_dark_overlay(frame):
        return "UI_MENU"

    return "GAMEPLAY"


# ===========================================================================
# State 1: UI Menu (Qwen handles Start/Next/Confirm buttons)
# ===========================================================================

UI_MENU_PROMPT = """\
You are a game automation agent for the mobile game Survivor.io.
The screenshot shows a menu, popup, or lobby screen.

Your task:
1. Look for any clickable button: "Start", "Next", "Confirm", "OK", "Tap to Continue", "Claim", or any similar action button.
2. If you find such a button, return ONLY its center pixel coordinates as (X, Y).
3. If no button is visible, return (540, 960) to tap the center of the screen.

The frame resolution is {w}x{h} pixels. Return ONLY the coordinates in format (X, Y). No explanation."""


def handle_ui_menu(frame: np.ndarray, controller, brain: QwenVisionBrain):
    """
    STATE 1: UI_MENU -- Qwen reads the menu and clicks the action button.
    """
    h, w = frame.shape[:2]
    prompt = UI_MENU_PROMPT.format(w=w, h=h)

    coords = brain.ask_for_coordinates(frame, prompt)
    if coords is not None:
        x, y = coords
        # Clamp to frame bounds
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        logger.info("UI_MENU: Qwen says click (%d, %d)", x, y)
        controller.click(x, y)
    else:
        # Fallback: tap center to dismiss
        logger.info("UI_MENU: Qwen parse failed, tapping center")
        controller.click(w // 2, h // 2)

    time.sleep(0.5)


# ===========================================================================
# State 2: Skill Selection (Qwen picks from priority list)
# ===========================================================================

SKILL_SELECT_PROMPT = """\
You are a game automation agent for the mobile game Survivor.io.
The screenshot shows a "Skill Choice" overlay with skill cards to choose from.

SKILL PRIORITY (pick the HIGHEST priority skill you can see):
{priority}

INSTRUCTIONS:
1. Read the skill names on each card in the screenshot.
2. Pick the highest-priority skill from the list above.
3. If NONE of the priority skills are visible, look for a "Refresh" or "Reroll" button.
4. If neither priority skills nor Refresh/Reroll are visible, pick the leftmost card.
5. Return ONLY the center pixel coordinates of the card or button to click as (X, Y).

The frame resolution is {w}x{h} pixels. Return ONLY coordinates in format (X, Y). No explanation."""


def handle_skill_select(frame: np.ndarray, controller, brain: QwenVisionBrain):
    """
    STATE 2: SKILL_SELECT -- Qwen reads skill cards and picks the best one.
    """
    h, w = frame.shape[:2]
    prompt = SKILL_SELECT_PROMPT.format(
        priority=SKILL_PRIORITY_TEXT,
        w=w, h=h,
    )

    coords = brain.ask_for_coordinates(frame, prompt)
    if coords is not None:
        x, y = coords
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        logger.info("SKILL_SELECT: Qwen says click (%d, %d)", x, y)
        controller.click(x, y)
    else:
        # Fallback: pick leftmost card
        fallback_x = w // 6
        fallback_y = int(h * 0.44)
        logger.info("SKILL_SELECT: Qwen parse failed, clicking leftmost card (%d, %d)",
                     fallback_x, fallback_y)
        controller.click(fallback_x, fallback_y)

    time.sleep(0.3)
    # Double-tap for confirmation dialogs
    time.sleep(0.2)
    if coords is not None:
        controller.click(coords[0], coords[1])
    else:
        controller.click(w // 6, int(h * 0.44))
    time.sleep(0.3)


# ===========================================================================
# State 3: Gameplay (Pure OpenCV -- identical to legacy bot)
# ===========================================================================

def handle_gameplay(frame: np.ndarray, controller):
    """
    STATE 3: GAMEPLAY (XP Vacuum)

    No UI overlays present -- the game is actively running.
    Strategy: move the player toward the densest cluster of XP gems.

    Steps:
        1. Convert frame to HSV
        2. Create masks for green, blue, and gold XP gems
        3. Combine masks and find the center of mass (CoM) of XP pixels
        4. Calculate the vector from player center to XP CoM
        5. Normalize and send as joystick input

    If no XP is visible, hold still (the character auto-attacks anyway).
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Build combined XP gem mask
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for xp_range in XP_HSV_RANGES:
        mask = cv2.inRange(hsv, xp_range["lower"], xp_range["upper"])
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

    # Calculate center of mass of XP pixels
    xp_pixels = cv2.countNonZero(combined_mask)
    if xp_pixels < XP_MIN_PIXELS:
        logger.debug("GAMEPLAY: No significant XP detected (%d px), holding", xp_pixels)
        controller.joystick_stop()
        return

    moments = cv2.moments(combined_mask)
    if moments["m00"] == 0:
        controller.joystick_stop()
        return

    xp_cx = int(moments["m10"] / moments["m00"])
    xp_cy = int(moments["m01"] / moments["m00"])

    # Direction vector from player to XP center of mass
    player_cx = w // 2
    player_cy = h // 2
    dx = xp_cx - player_cx
    dy = xp_cy - player_cy
    dist = max((dx ** 2 + dy ** 2) ** 0.5, 1.0)

    # Normalize to joystick magnitude
    norm_dx = int((dx / dist) * JOYSTICK_MAGNITUDE)
    norm_dy = int((dy / dist) * JOYSTICK_MAGNITUDE)

    logger.debug(
        "GAMEPLAY: XP CoM=(%d, %d), player=(%d, %d), joystick=(%d, %d), %d px",
        xp_cx, xp_cy, player_cx, player_cy, norm_dx, norm_dy, xp_pixels,
    )

    controller.joystick_start(norm_dx, norm_dy, JOYSTICK_X, JOYSTICK_Y)


# ===========================================================================
# Main Loop
# ===========================================================================

def main():
    """Entry point: parse args, load model, run the hybrid FSM loop."""
    parser = argparse.ArgumentParser(
        description="Survivor.io Bot - Hybrid Qwen3-VL + OpenCV Brain",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  sudo python3 main.py                        # AirPlay + Qwen (default)\n"
            "  sudo python3 main.py --model-path /path     # Custom model weights\n"
            "  python3 main.py --mock                       # Test without hardware\n"
            "  python3 main.py --mock --no-model            # OpenCV only, no Qwen\n"
        ),
    )
    parser.add_argument(
        "--capture-mode", choices=["airplay", "hdmi"], default="airplay",
        help="Frame capture source (default: airplay).",
    )
    parser.add_argument(
        "--mock", action="store_true",
        help="Mock mode: static image, no Bluetooth. Overrides --capture-mode.",
    )
    parser.add_argument(
        "--tick-rate", type=float, default=10.0,
        help="Main loop ticks per second (default: 10).",
    )
    parser.add_argument(
        "--device", type=int, default=0,
        help="Video device index for HDMI mode (default: 0).",
    )
    parser.add_argument(
        "--mock-image", type=str, default=None,
        help="Path to mock frame image.",
    )
    parser.add_argument(
        "--no-bt", action="store_true",
        help="Skip Bluetooth setup.",
    )
    parser.add_argument(
        "--no-model", action="store_true",
        help="Skip Qwen model loading. UI states will use fallback taps.",
    )
    parser.add_argument(
        "--model-path", type=str, default=QWEN_MODEL_PATH,
        help=f"Path or HF hub ID for the Qwen VL model (default: {QWEN_MODEL_PATH}).",
    )
    args = parser.parse_args()

    # --- Logging ---
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    capture_mode = "mock" if args.mock else args.capture_mode
    mock_image = args.mock_image or os.path.join(REF_DIR, "ui", "skill_choice.jpg")

    logger.info("=== Survivor.io Bot (Hybrid Qwen + OpenCV) ===")
    logger.info("Capture mode: %s", capture_mode)
    logger.info("Model path: %s", args.model_path)

    # --- Graceful shutdown ---
    running = True

    def signal_handler(signum, _frame):
        nonlocal running
        logger.info("Signal %d received, shutting down...", signum)
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # --- Initialize Qwen VL Brain ---
    brain = QwenVisionBrain(model_path=args.model_path)
    if not args.no_model:
        brain.load()
    else:
        logger.info("Qwen model skipped (--no-model). UI states will use fallback taps.")

    # --- Initialize Controller ---
    controller = BluetoothMouseController()
    if not args.mock and not args.no_bt:
        logger.info("Setting up Bluetooth HID controller...")
        controller.setup()
        logger.info("Waiting for iPhone to connect via Bluetooth...")
        logger.info("On iPhone: Settings > Bluetooth > tap 'gx10-380b'")
        controller.wait_for_connection()
        logger.info("Bluetooth connected! Now start AirPlay mirroring.")
    else:
        logger.info("Bluetooth skipped (mock=%s, no_bt=%s)", args.mock, args.no_bt)

    # --- Initialize Vision ---
    logger.info("Initializing frame grabber (mode=%s)", capture_mode)
    vision = FrameGrabber(
        mode=capture_mode,
        device=args.device,
        mock_image=mock_image,
    )

    # --- Calibrate from first frame ---
    try:
        first_frame = vision.grab_frame()
        actual_h, actual_w = first_frame.shape[:2]
        logger.info("Frame dimensions: %dx%d", actual_w, actual_h)

        global FRAME_W, FRAME_H, PLAYER_CX, PLAYER_CY, JOYSTICK_X, JOYSTICK_Y
        if actual_w != FRAME_W or actual_h != FRAME_H:
            logger.info("Adjusting geometry: assumed %dx%d, actual %dx%d",
                        FRAME_W, FRAME_H, actual_w, actual_h)
            FRAME_W = actual_w
            FRAME_H = actual_h
            PLAYER_CX = FRAME_W // 2
            PLAYER_CY = FRAME_H // 2
            JOYSTICK_X = FRAME_W // 2
            JOYSTICK_Y = int(FRAME_H * 0.72)

        controller.calibrate(actual_w, actual_h)
        controller.corner_reset()
    except RuntimeError as e:
        logger.warning("Could not grab calibration frame: %s", e)

    # --- Main FSM Loop ---
    tick_interval = 1.0 / args.tick_rate
    tick_count = 0
    last_state = None
    joystick_active = False
    last_qwen_call = 0.0  # Throttle Qwen calls

    logger.info("Starting hybrid FSM loop at %.1f ticks/sec", args.tick_rate)

    try:
        while running:
            loop_start = time.monotonic()

            # 1. Capture frame
            try:
                frame = vision.grab_frame()
            except RuntimeError as e:
                logger.error("Frame capture failed: %s", e)
                time.sleep(1.0)
                continue

            # 2. Lightweight state detection (OpenCV only -- fast)
            state = detect_state(frame)

            # Log state transitions
            if state != last_state:
                logger.info("State transition: %s -> %s", last_state, state)
                if last_state == "GAMEPLAY" and joystick_active:
                    controller.joystick_stop()
                    joystick_active = False
                last_state = state

            # 3. Dispatch to state handler
            now = time.monotonic()

            if state == "SKILL_SELECT":
                # Qwen handles skill card reading with cooldown
                if brain.model is not None and (now - last_qwen_call) >= QWEN_COOLDOWN:
                    handle_skill_select(frame, controller, brain)
                    last_qwen_call = time.monotonic()
                elif brain.model is None:
                    # Fallback without model: click leftmost card
                    h, w = frame.shape[:2]
                    logger.info("SKILL_SELECT: No model, clicking leftmost card")
                    controller.click(w // 6, int(h * 0.44))
                    time.sleep(0.5)

            elif state == "UI_MENU":
                # Qwen handles menu/popup button detection with cooldown
                if brain.model is not None and (now - last_qwen_call) >= QWEN_COOLDOWN:
                    handle_ui_menu(frame, controller, brain)
                    last_qwen_call = time.monotonic()
                elif brain.model is None:
                    # Fallback: tap center
                    h, w = frame.shape[:2]
                    logger.info("UI_MENU: No model, tapping center")
                    controller.click(w // 2, h // 2)
                    time.sleep(0.5)

            elif state == "GAMEPLAY":
                # Pure OpenCV -- runs every tick, no Qwen needed
                handle_gameplay(frame, controller)
                joystick_active = True

            # 4. Periodic status
            tick_count += 1
            if tick_count % max(int(args.tick_rate * 5), 1) == 0:
                logger.info("Tick %d | state=%s | frame=%dx%d",
                            tick_count, state, frame.shape[1], frame.shape[0])

            # 5. Health check (~30s)
            if tick_count % max(int(args.tick_rate * 30), 1) == 0:
                if not vision.check_health():
                    logger.warning("Capture source health check failed")

            # 6. Maintain tick rate
            elapsed = time.monotonic() - loop_start
            sleep_time = tick_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    finally:
        logger.info("Cleaning up...")
        if joystick_active:
            controller.joystick_stop()
        vision.release()
        controller.shutdown()
        logger.info("Bot stopped.")


if __name__ == "__main__":
    main()
