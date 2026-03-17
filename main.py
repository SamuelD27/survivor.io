"""
main.py - Frame-Diff + Playback Brain for Survivor.io Bot

Architecture:
    FrameDiffDetector  -- Classifies screen as 'static' or 'dynamic'
    SequencePlayer     -- Plays hardcoded action sequences (menu nav, gameplay)
    CVBrain            -- OpenCV template matching for static screens (default)
    QwenVisionBrain    -- Qwen VL model for static screens (opt-in via --use-qwen)

Two-mode loop:
    DYNAMIC  -- SequencePlayer drives joystick / menu clicks
    STATIC   -- CVBrain (or Qwen) reads the screen and clicks the best action

Vision (AirPlay) and Control (Bluetooth HID) are untouched from the legacy bot.

Usage:
    sudo python3 main.py                          # AirPlay + OpenCV (default)
    sudo python3 main.py --use-qwen               # Use Qwen VL instead of OpenCV
    sudo python3 main.py --mock                   # Mock mode, no hardware
    sudo python3 main.py --mock --tick-rate 5      # Slow ticks for debugging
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

from controller import BluetoothMouseController
from frame_diff import FrameDiffDetector
from playback import SequencePlayer
from cv_brain import CVBrain
from vision import FrameGrabber

# Qwen VL dependencies -- optional, only needed with --use-qwen
try:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    _HAS_MODEL_DEPS = True
except ImportError:
    _HAS_MODEL_DEPS = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "ref_images")
DEFAULT_SEQUENCE = os.path.join(BASE_DIR, "sequences", "default.json")

# ---------------------------------------------------------------------------
# >>>>>>>>>> MODEL CONFIGURATION <<<<<<<<<<
# ---------------------------------------------------------------------------
# ig1/Qwen3-VL-30B-A3B-Instruct-NVFP4 -- MoE VL model, NVFP4-quantized.
# 30B total params, 3B active. ~19GB on disk, ~10GB in VRAM.
# Leverages Grace Blackwell hardware FP4 support on the GX10.
QWEN_MODEL_PATH = "ig1/Qwen3-VL-30B-A3B-Instruct-NVFP4"
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Screen geometry (iPhone 15 via AirPlay at 1080x1920 portrait)
# ---------------------------------------------------------------------------
FRAME_W = 1080
FRAME_H = 1920
JOYSTICK_X = FRAME_W // 2
JOYSTICK_Y = int(FRAME_H * 0.72)

# How long to wait between static screen actions (seconds)
STATIC_COOLDOWN = 1.5

# ---------------------------------------------------------------------------
# Unified Qwen prompt for ALL static screens
# ---------------------------------------------------------------------------
STATIC_SCREEN_PROMPT = """\
You are a game automation agent for the mobile game Survivor.io.
The screenshot shows a STATIC game screen -- it could be a menu, popup, \
skill choice overlay, chest reward, or any other non-gameplay UI.

If this is a SKILL CHOICE screen (level-up card selection), use this priority:
1. Twinborn Type-A Drone  OR  Twinborn Type-B Drone  (HIGHEST PRIORITY)
2. Energy Cube  OR  HE Fuel  OR  Ammo Thruster  OR  Hi-Power Bullet  (passive buffs)
3. Funnel Gun  OR  Lightning Emitter  OR  Drill Shot  OR  Soccer Ball  (secondary weapons)
Pick the highest-priority skill visible. If none are visible, pick the leftmost card.

For ANY other screen (menu, popup, chest, reward, etc.):
Look for any clickable button: "Start", "Next", "Confirm", "OK", "Tap to Continue", \
"Claim", "Collect", or any similar action button.

INSTRUCTIONS:
1. Identify the screen type.
2. Determine the best element to click.
3. Return ONLY the center pixel coordinates of that element as (X, Y).
4. If unsure, return ({cx}, {cy}) to tap the center of the screen.

The frame resolution is {w}x{h} pixels. Return ONLY coordinates in format (X, Y). \
No explanation."""


# ===========================================================================
# Frontal Lobe: Qwen3-VL Model
# ===========================================================================

class QwenVisionBrain:
    """
    Loads nvidia/Qwen3.5-397B-A17B-NVFP4 (or any Qwen VL variant) and
    provides a simple interface for passing game frames and extracting
    pixel coordinates from the response.

    The NVFP4 model ships pre-quantized -- weights are already in FP4
    format. No additional quantization config is needed at load time;
    the quantization parameters are embedded in hf_quant_config.json.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        self.device = device
        self.model = None
        self.processor = None
        self.model_path = model_path

    def load(self):
        """
        Load the NVFP4 model and processor into GPU memory.

        nvidia/Qwen3.5-397B-A17B-NVFP4 is pre-quantized to FP4.
        On GX10 Grace Blackwell with 128GB unified memory and hardware
        FP4 support, this loads directly without further quantization.
        """
        logger.info("Loading Qwen VL model from: %s", self.model_path)
        logger.info("This may take a minute for the 30B MoE model...")

        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )

        # AutoModelForImageTextToText auto-detects the correct model class
        # from the config. NVFP4 quantization config is embedded in the
        # model's hf_quant_config.json -- no manual quant args needed.
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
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
# Static Screen Handler (Qwen reads and clicks)
# ===========================================================================

def handle_static_screen(frame: np.ndarray, controller, brain: QwenVisionBrain):
    """
    Handle a static screen by asking Qwen VL for the best click target.

    Falls back to tapping center if coordinate parsing fails.
    """
    h, w = frame.shape[:2]
    prompt = STATIC_SCREEN_PROMPT.format(w=w, h=h, cx=w // 2, cy=h // 2)

    coords = brain.ask_for_coordinates(frame, prompt)
    if coords is not None:
        x, y = coords
        # Clamp to frame bounds
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))
        logger.info("STATIC: Qwen says click (%d, %d)", x, y)
        controller.click(x, y)
    else:
        # Fallback: tap center to dismiss
        logger.info("STATIC: Qwen parse failed, tapping center")
        controller.click(w // 2, h // 2)

    time.sleep(0.5)


# ===========================================================================
# Main Loop
# ===========================================================================

def main():
    """Entry point: parse args, load model, run the frame-diff + playback loop."""
    parser = argparse.ArgumentParser(
        description="Survivor.io Bot - Frame-Diff + Playback Brain",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  sudo python3 main.py                        # AirPlay + OpenCV (default)\n"
            "  sudo python3 main.py --use-qwen             # Use Qwen VL instead of OpenCV\n"
            "  python3 main.py --mock                       # Test without hardware\n"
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
        "--use-qwen", action="store_true",
        help="Use Qwen VL model for static screens instead of OpenCV.",
    )
    parser.add_argument(
        "--model-path", type=str, default=QWEN_MODEL_PATH,
        help=f"Path or HF hub ID for the Qwen VL model (default: {QWEN_MODEL_PATH}).",
    )
    parser.add_argument(
        "--sequence", type=str, default=DEFAULT_SEQUENCE,
        help=f"Path to sequence JSON file (default: {DEFAULT_SEQUENCE}).",
    )
    parser.add_argument(
        "--start-phase", type=str, default="menu",
        help="Initial playback phase (default: menu).",
    )
    parser.add_argument(
        "--gameplay-phase", type=str, default="gameplay",
        help="Phase to switch to after start phase completes (default: gameplay).",
    )
    parser.add_argument(
        "--diff-threshold", type=float, default=3.0,
        help="FrameDiffDetector threshold for static detection (default: 3.0).",
    )
    parser.add_argument(
        "--static-after", type=int, default=5,
        help="Consecutive matching frames before declaring static (default: 5).",
    )
    parser.add_argument(
        "--log-level", type=str, default="DEBUG",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: DEBUG).",
    )
    args = parser.parse_args()

    # --- Logging ---
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    capture_mode = "mock" if args.mock else args.capture_mode
    mock_image = args.mock_image or os.path.join(REF_DIR, "ui", "skill_choice.jpg")

    logger.info("=== Survivor.io Bot (Frame-Diff + Playback) ===")
    logger.info("Capture mode: %s", capture_mode)
    logger.info("Model path: %s", args.model_path)
    logger.info("Sequence: %s", args.sequence)

    # --- Graceful shutdown ---
    running = True

    def signal_handler(signum, _frame):
        nonlocal running
        logger.info("Signal %d received, shutting down...", signum)
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # --- Initialize Brain (OpenCV default, Qwen opt-in) ---
    cv_brain = CVBrain()
    qwen_brain = None
    if args.use_qwen:
        if not _HAS_MODEL_DEPS:
            logger.error("torch/transformers/PIL not installed. Cannot use --use-qwen.")
            sys.exit(1)
        qwen_brain = QwenVisionBrain(model_path=args.model_path)
        qwen_brain.load()
        logger.info("Using Qwen VL model for static screens.")
    else:
        logger.info("Using OpenCV template matching for static screens.")

    # --- Initialize Vision FIRST (starts UxPlay so AirPlay is available) ---
    logger.info("Initializing frame grabber (mode=%s)", capture_mode)
    vision = FrameGrabber(
        mode=capture_mode,
        device=args.device,
        mock_image=mock_image,
    )

    # --- Initialize Controller ---
    controller = BluetoothMouseController()
    if not args.mock and not args.no_bt:
        logger.info("Setting up Bluetooth HID controller...")
        controller.setup()
        logger.info("Waiting for iPhone to connect via Bluetooth...")
        logger.info("On iPhone: Settings > Bluetooth > tap 'gx10-380b'")
        controller.wait_for_connection()
        logger.info("Bluetooth connected!")
        logger.info("Now open the game and start AirPlay mirroring.")
        logger.info("You have 30 seconds before the bot starts...")
        for i in range(30, 0, -1):
            logger.info("  Starting in %d seconds... (Ctrl+C to abort)", i)
            time.sleep(1)
        logger.info("Starting bot NOW!")
    else:
        logger.info("Bluetooth skipped (mock=%s, no_bt=%s)", args.mock, args.no_bt)

    # --- Delete stale frame and calibrate from fresh one ---
    frame_path = "/tmp/latest_frame.jpg"
    if os.path.exists(frame_path):
        os.remove(frame_path)
        logger.info("Removed stale frame, waiting for fresh AirPlay frame...")
        for _ in range(120):  # wait up to 12s for a new frame
            time.sleep(0.1)
            if os.path.exists(frame_path):
                break
        else:
            logger.warning("No fresh frame arrived within timeout")

    frame_w = FRAME_W
    frame_h = FRAME_H
    joystick_x = JOYSTICK_X
    joystick_y = JOYSTICK_Y

    try:
        first_frame = vision.grab_frame()
        actual_h, actual_w = first_frame.shape[:2]
        logger.info("Frame dimensions: %dx%d", actual_w, actual_h)

        if actual_w != frame_w or actual_h != frame_h:
            logger.info("Adjusting geometry: assumed %dx%d, actual %dx%d",
                        frame_w, frame_h, actual_w, actual_h)
            frame_w = actual_w
            frame_h = actual_h
            joystick_x = frame_w // 2
            joystick_y = int(frame_h * 0.72)

        controller.calibrate(actual_w, actual_h)
        controller.corner_reset()
    except RuntimeError as e:
        logger.warning("Could not grab calibration frame: %s", e)

    # --- Initialize FrameDiffDetector ---
    diff_detector = FrameDiffDetector(
        threshold=args.diff_threshold,
        static_after=args.static_after,
    )

    # --- Initialize SequencePlayer ---
    player = SequencePlayer(
        sequence_path=args.sequence,
        joystick_x=joystick_x,
        joystick_y=joystick_y,
    )
    player.set_phase(args.start_phase)

    # --- Main Loop ---
    tick_interval = 1.0 / args.tick_rate
    tick_count = 0
    last_static_call = 0.0

    logger.info("Starting frame-diff + playback loop at %.1f ticks/sec", args.tick_rate)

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

            # 2. Classify screen via frame diff
            screen_state = diff_detector.update(frame)

            # 3. Dispatch
            now = time.monotonic()

            if screen_state == "static":
                if (now - last_static_call) >= STATIC_COOLDOWN:
                    player.stop(controller)
                    if args.use_qwen and qwen_brain is not None and qwen_brain.model is not None:
                        handle_static_screen(frame, controller, qwen_brain)
                    else:
                        cv_brain.handle_static_screen(frame, controller)
                    last_static_call = time.monotonic()
                    diff_detector.reset()
            else:
                # Run playback sequence
                phase_done = player.tick(controller)

                # Auto-advance from start phase to gameplay phase
                if phase_done and player.current_phase == args.start_phase:
                    logger.info("Start phase '%s' complete, switching to '%s'",
                                args.start_phase, args.gameplay_phase)
                    player.set_phase(args.gameplay_phase)

            # 4. Periodic status
            tick_count += 1
            if tick_count % max(int(args.tick_rate * 5), 1) == 0:
                logger.info("Tick %d | screen=%s | phase=%s | frame=%dx%d",
                            tick_count, screen_state, player.current_phase,
                            frame.shape[1], frame.shape[0])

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
        player.stop(controller)
        vision.release()
        controller.shutdown()
        logger.info("Bot stopped.")


if __name__ == "__main__":
    main()
