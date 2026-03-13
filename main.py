"""
main.py - FSM Decision Engine for Survivor.io Bot

Three-state finite state machine:
  STATE 1: PATH_OF_TRIALS_START - Detect and click Start/Next/Confirm buttons
  STATE 2: LEVEL_UP_UI          - Pick skills from the 3-card choice menu
  STATE 3: GAMEPLAY              - XP vacuum (move toward XP gem clusters)

The bot captures frames via AirPlay (UxPlay) and sends Bluetooth HID mouse
reports to the iPhone to control the game.

Usage:
    sudo python3 main.py                          # AirPlay (default)
    sudo python3 main.py --capture-mode hdmi      # HDMI capture card
    python3 main.py --mock                        # Mock mode, no hardware
    python3 main.py --mock --tick-rate 10         # Slow ticks for debugging
"""

import argparse
import logging
import os
import signal
import sys
import time

import cv2
import numpy as np

from vision import FrameGrabber
from controller import BluetoothMouseController
from navigator import Navigator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths -- all reference images live under ref_images/
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "ref_images")
SKILL_DIR = os.path.join(REF_DIR, "skills")
UI_DIR = os.path.join(REF_DIR, "ui")
GAMEPLAY_DIR = os.path.join(REF_DIR, "gameplay")

# ---------------------------------------------------------------------------
# Skill Priority Hierarchy
# ---------------------------------------------------------------------------
# Each entry: (filename_in_skills_dir, human_label)
# Tier 1 -- Drones (best scaling weapons, always pick first)
TIER_1 = [
    ("wep_drone_a.jpg", "Twinborn Type-A Drone"),
    ("wep_drone_b.jpg", "Twinborn Type-B Drone"),
]

# Tier 2 -- Passive supplies that buff all weapons
TIER_2 = [
    ("pass_battery.jpg", "Energy Cube (CD -8%)"),
    ("pass_fuel.jpg", "HE Fuel (range +10%)"),
    ("pass_ammo_thruster.jpg", "Ammo Thruster (bullet speed +10%)"),
    ("pass_atk.jpg", "Hi-Power Bullet (ATK +10%)"),
]

# Tier 3 -- Secondary weapons (Twin Lance assumed active/native)
TIER_3 = [
    ("wep_funnel_gun.jpg", "Funnel Gun"),
    ("wep_lightning.jpg", "Lightning Emitter"),
    ("wep_drill.jpg", "Drill Shot"),
    ("wep_soccer.jpg", "Soccer Ball"),
]

# Combined list in priority order for iteration
SKILL_PRIORITY = TIER_1 + TIER_2 + TIER_3

# ---------------------------------------------------------------------------
# Screen geometry (iPhone 15 via AirPlay at 1920x1080 landscape)
# ---------------------------------------------------------------------------
# The AirPlay stream is 1920x1080. The game runs in portrait on the phone,
# but UxPlay captures the mirrored output which keeps the phone's aspect.
# Actual frame dimensions are determined at runtime from the first frame.
FRAME_W = 1080  # portrait width (UxPlay mirrors phone orientation)
FRAME_H = 1920  # portrait height

# The player character sits roughly at screen center during gameplay.
# The virtual joystick activates wherever you touch in the lower half.
PLAYER_CX = FRAME_W // 2   # ~540
PLAYER_CY = FRAME_H // 2   # ~960

# Joystick touch origin -- lower-center of screen where the stick appears
JOYSTICK_X = FRAME_W // 2
JOYSTICK_Y = int(FRAME_H * 0.72)  # ~1382

# Skill choice card positions (3 cards side by side during level-up).
# These are approximate center-of-card coordinates (portrait orientation).
# Measured from the skill_choice.jpg reference image.
CARD_POSITIONS = [
    (FRAME_W * 1 // 6, int(FRAME_H * 0.44)),   # Left card
    (FRAME_W * 3 // 6, int(FRAME_H * 0.44)),   # Center card
    (FRAME_W * 5 // 6, int(FRAME_H * 0.44)),   # Right card
]

# Regions of interest for each skill card's icon area (for template matching).
# (x_start, y_start, x_end, y_end) -- relative to the full frame.
# Each card occupies roughly 1/3 of the screen width.
CARD_ROIS = [
    (0, int(FRAME_H * 0.30), FRAME_W // 3, int(FRAME_H * 0.52)),
    (FRAME_W // 3, int(FRAME_H * 0.30), 2 * FRAME_W // 3, int(FRAME_H * 0.52)),
    (2 * FRAME_W // 3, int(FRAME_H * 0.30), FRAME_W, int(FRAME_H * 0.52)),
]

# ---------------------------------------------------------------------------
# HSV ranges for XP gem detection
# ---------------------------------------------------------------------------
# XP gems in Survivor.io come in three colors:
#   - Green (common): small green diamonds
#   - Blue (rare): blue diamonds (worth more XP)
#   - Gold (epic): gold/yellow diamonds
# These HSV ranges are starting placeholders -- tune from actual gameplay.

XP_HSV_RANGES = [
    # Green gems: H=35-85, S=80-255, V=80-255
    {"name": "green", "lower": np.array([35, 80, 80]), "upper": np.array([85, 255, 255])},
    # Blue gems: H=90-130, S=80-255, V=80-255
    {"name": "blue", "lower": np.array([90, 80, 80]), "upper": np.array([130, 255, 255])},
    # Gold gems: H=15-35, S=100-255, V=150-255
    {"name": "gold", "lower": np.array([15, 100, 150]), "upper": np.array([35, 255, 255])},
]

# Minimum pixel count for XP mask to be considered valid (filters noise)
XP_MIN_PIXELS = 50

# Maximum joystick displacement per report (controls movement speed)
JOYSTICK_MAGNITUDE = 80


# ===========================================================================
# Template Matching Utilities
# ===========================================================================

def load_template(path, scale=None):
    """
    Load a reference image for template matching.

    Args:
        path: Absolute or relative path to the template image.
        scale: Optional (width, height) to resize the template.

    Returns:
        numpy.ndarray (grayscale) or None if load fails.
    """
    img = cv2.imread(path)
    if img is None:
        logger.warning("Failed to load template: %s", path)
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if scale is not None:
        gray = cv2.resize(gray, scale, interpolation=cv2.INTER_AREA)
    return gray


def template_match(frame_gray, template, threshold=0.7):
    """
    Run cv2.matchTemplate and return the best match location + score.

    Args:
        frame_gray: Grayscale frame (or ROI) to search in.
        template: Grayscale template image.
        threshold: Minimum match score to consider a valid detection.

    Returns:
        (max_val, (cx, cy)) -- confidence score and center of best match,
        or (0.0, None) if below threshold.
    """
    if template is None:
        return 0.0, None
    # Ensure template fits inside the frame
    if (template.shape[0] > frame_gray.shape[0] or
            template.shape[1] > frame_gray.shape[1]):
        return 0.0, None

    result = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    if max_val >= threshold:
        # max_loc is top-left corner; convert to center
        th, tw = template.shape[:2]
        cx = max_loc[0] + tw // 2
        cy = max_loc[1] + th // 2
        return max_val, (cx, cy)

    return 0.0, None


def multi_scale_match(frame_gray, template, threshold=0.65,
                      scales=(0.5, 0.75, 1.0, 1.25, 1.5)):
    """
    Template match at multiple scales to handle resolution differences.

    The ref_images were cropped from specific screenshots and may not match
    the live frame's scale exactly. This tries several resize factors.

    Returns:
        (best_score, (cx, cy)) or (0.0, None).
    """
    if template is None:
        return 0.0, None

    best_score = 0.0
    best_loc = None

    for s in scales:
        th = int(template.shape[0] * s)
        tw = int(template.shape[1] * s)
        if th < 10 or tw < 10:
            continue
        if th > frame_gray.shape[0] or tw > frame_gray.shape[1]:
            continue

        scaled = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        score, loc = template_match(frame_gray, scaled, threshold)
        if score > best_score:
            best_score = score
            best_loc = loc

    return best_score, best_loc


# ===========================================================================
# Template Cache -- loaded once at startup
# ===========================================================================

class TemplateCache:
    """
    Pre-loads all reference images into memory as grayscale templates.

    Attributes:
        skills: dict mapping filename -> grayscale numpy array
        ui: dict mapping filename -> grayscale numpy array
    """

    def __init__(self):
        self.skills = {}
        self.ui = {}
        self._load_all()

    def _load_all(self):
        """Load skill and UI templates from ref_images/."""
        # --- Skill templates (used for card matching during level-up) ---
        for filename, label in SKILL_PRIORITY:
            path = os.path.join(SKILL_DIR, filename)
            tmpl = load_template(path)
            if tmpl is not None:
                self.skills[filename] = tmpl
                logger.debug("Loaded skill template: %s (%s)", filename, label)
            else:
                logger.warning("Missing skill template: %s", path)

        # --- UI templates (buttons, menus) ---
        ui_files = [
            "start.jpg",           # Yellow "Start" button
            "next.jpg",            # Yellow "Next" button
            "button.jpg",          # "Refresh" button in skill choice
            "skill_choice.jpg",    # Full skill choice screen (for state detection)
            "lucky_train.jpg",     # Lucky Train popup
            "main_challenge.jpg",  # Main Challenge card (trials menu detection)
            "path_of_trials.jpg",  # Path of Trials header
            "reroll.jpg",          # Reroll button (select skill detection)
        ]
        for filename in ui_files:
            path = os.path.join(UI_DIR, filename)
            tmpl = load_template(path)
            if tmpl is not None:
                self.ui[filename] = tmpl
                logger.debug("Loaded UI template: %s", filename)
            else:
                logger.warning("Missing UI template: %s", path)

        logger.info(
            "TemplateCache: loaded %d skill templates, %d UI templates",
            len(self.skills), len(self.ui),
        )


# ===========================================================================
# State Detection
# ===========================================================================

class StateDetector:
    """
    Determines the current game state from a captured frame.

    States:
        "PATH_OF_TRIALS_START" -- Menu/lobby screens with Start/Next buttons
        "LEVEL_UP_UI"          -- The 3-card skill choice overlay is visible
        "LUCKY_TRAIN"          -- Lucky Train reward popup (just click Next)
        "GAMEPLAY"             -- Active gameplay, no UI overlays
    """

    # The "Skill Choice" banner has a distinctive yellow color.
    # We detect it by looking for a horizontal yellow band in the upper portion.
    SKILL_CHOICE_YELLOW_LOWER = np.array([20, 150, 200])  # HSV
    SKILL_CHOICE_YELLOW_UPPER = np.array([35, 255, 255])

    # Region to scan for the "Skill Choice" yellow banner (top 25% of frame)
    BANNER_Y_START = 0.12
    BANNER_Y_END = 0.25

    # "Start" / "Next" buttons appear in the lower portion of the screen
    BUTTON_Y_START = 0.75
    BUTTON_Y_END = 1.0

    def __init__(self, cache):
        self.cache = cache

    def detect(self, frame):
        """
        Analyze a frame and return the detected state string.

        Args:
            frame: BGR numpy array.

        Returns:
            str: One of "LEVEL_UP_UI", "LUCKY_TRAIN",
                 "PATH_OF_TRIALS_START", "GAMEPLAY".
        """
        # --- Check for Skill Choice UI (level-up overlay) ---
        if self._detect_skill_choice_banner(frame):
            return "LEVEL_UP_UI"

        # --- Check for Lucky Train popup ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if "lucky_train.jpg" in self.cache.ui:
            score, _ = multi_scale_match(gray, self.cache.ui["lucky_train.jpg"],
                                         threshold=0.5, scales=(0.3, 0.5, 0.7))
            if score > 0.5:
                return "LUCKY_TRAIN"

        # --- Check for Start/Next buttons (lobby/menu state) ---
        h, w = frame.shape[:2]
        button_roi = gray[int(h * self.BUTTON_Y_START):, :]

        for btn_name in ("start.jpg", "next.jpg"):
            if btn_name in self.cache.ui:
                score, _ = multi_scale_match(button_roi, self.cache.ui[btn_name],
                                             threshold=0.6)
                if score > 0.6:
                    return "PATH_OF_TRIALS_START"

        # --- Default: active gameplay ---
        return "GAMEPLAY"

    def _detect_skill_choice_banner(self, frame):
        """
        Detect the 'Skill Choice' yellow banner in the upper portion of the frame.

        The banner is a wide yellow horizontal strip. We look for a large
        contiguous yellow region in HSV space within the expected Y range.
        """
        h, w = frame.shape[:2]
        y1 = int(h * self.BANNER_Y_START)
        y2 = int(h * self.BANNER_Y_END)
        roi = frame[y1:y2, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.SKILL_CHOICE_YELLOW_LOWER,
                           self.SKILL_CHOICE_YELLOW_UPPER)

        # The banner should cover a significant horizontal span
        yellow_pixels = cv2.countNonZero(mask)
        roi_area = mask.shape[0] * mask.shape[1]

        # If >15% of the banner region is yellow, the skill choice menu is up
        return (yellow_pixels / max(roi_area, 1)) > 0.15


# ===========================================================================
# State Handlers
# ===========================================================================

def handle_path_of_trials_start(frame, controller, cache):
    """
    STATE 1: PATH_OF_TRIALS_START

    The game is in a lobby or menu screen. Scan for Start/Next/Confirm
    buttons and click them to launch into a game.

    The user handles rerolls manually, so we only need to find and tap
    the primary action buttons.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Scan the lower portion of the screen for action buttons
    button_roi_y = int(h * 0.65)
    button_roi = gray[button_roi_y:, :]

    for btn_name in ("start.jpg", "next.jpg", "button.jpg"):
        if btn_name not in cache.ui:
            continue

        score, loc = multi_scale_match(button_roi, cache.ui[btn_name],
                                       threshold=0.55)
        if loc is not None:
            # Convert ROI-relative coords back to full-frame coords
            click_x = loc[0]
            click_y = loc[1] + button_roi_y
            logger.info(
                "STATE1: Found '%s' (score=%.2f) at (%d, %d) -- clicking",
                btn_name, score, click_x, click_y,
            )
            controller.click(click_x, click_y)
            time.sleep(0.5)  # Wait for UI transition
            return

    # Also check for "tap anywhere to close" screens (starting_info overlay).
    # These have a dark semi-transparent overlay. Detect by checking if the
    # frame is abnormally dark in the center region.
    center_roi = frame[h // 3: 2 * h // 3, w // 4: 3 * w // 4]
    mean_val = center_roi.mean()
    if mean_val < 60:
        # Dark overlay detected -- tap center to dismiss
        logger.info("STATE1: Dark overlay detected (mean=%.1f), tapping center", mean_val)
        controller.click(w // 2, h // 2)
        time.sleep(0.3)
        return

    logger.debug("STATE1: No actionable button found, waiting...")


def handle_lucky_train(frame, controller, cache):
    """
    Handle the Lucky Train reward popup.

    Just need to find and click the "Next" button to dismiss it.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # The Next button is at the bottom of the Lucky Train popup
    button_roi_y = int(h * 0.60)
    button_roi = gray[button_roi_y:, :]

    if "next.jpg" in cache.ui:
        score, loc = multi_scale_match(button_roi, cache.ui["next.jpg"],
                                       threshold=0.55)
        if loc is not None:
            click_x = loc[0]
            click_y = loc[1] + button_roi_y
            logger.info("LUCKY_TRAIN: Clicking Next at (%d, %d)", click_x, click_y)
            controller.click(click_x, click_y)
            time.sleep(0.5)
            return

    # Fallback: tap bottom-center where Next usually is
    logger.info("LUCKY_TRAIN: Fallback tap at bottom-center")
    controller.click(w // 2, int(h * 0.82))
    time.sleep(0.5)


def handle_level_up_ui(frame, controller, cache):
    """
    STATE 2: LEVEL_UP_UI

    The 3-card skill choice overlay is visible. Scan each card's icon
    region against the skill priority list and pick the best available.

    Priority order (see SKILL_PRIORITY):
        Tier 1: Drone A, Drone B
        Tier 2: Battery, Fuel, Ammo Thruster, ATK
        Tier 3: Funnel Gun, Lightning, Drill, Soccer

    If nothing matches, pick the leftmost card to clear the menu.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Extract each card's icon ROI ---
    card_rois = []
    for i, (x1, y1, x2, y2) in enumerate(CARD_ROIS):
        # Clamp to frame bounds
        x1c = max(0, min(x1, w))
        y1c = max(0, min(y1, h))
        x2c = max(0, min(x2, w))
        y2c = max(0, min(y2, h))
        roi = gray[y1c:y2c, x1c:x2c]
        card_rois.append(roi)
        logger.debug("Card %d ROI: [%d:%d, %d:%d] shape=%s", i, y1c, y2c, x1c, x2c, roi.shape)

    # --- Match each skill template against each card, pick best priority ---
    best_card_idx = None
    best_priority = len(SKILL_PRIORITY)  # Lower index = higher priority
    best_skill_name = None
    best_score = 0.0

    for priority_idx, (filename, label) in enumerate(SKILL_PRIORITY):
        if filename not in cache.skills:
            continue

        template = cache.skills[filename]

        for card_idx, roi in enumerate(card_rois):
            if roi.size == 0:
                continue

            score, loc = multi_scale_match(
                roi, template,
                threshold=0.45,
                scales=(0.3, 0.4, 0.5, 0.6, 0.75, 1.0),
            )

            if score > 0.45 and priority_idx < best_priority:
                best_priority = priority_idx
                best_card_idx = card_idx
                best_skill_name = label
                best_score = score
                logger.debug(
                    "  Match: %s in card %d (score=%.3f, priority=%d)",
                    label, card_idx, score, priority_idx,
                )

    # --- Click the chosen card ---
    if best_card_idx is not None:
        cx, cy = CARD_POSITIONS[best_card_idx]
        logger.info(
            "STATE2: Picking '%s' (card %d, score=%.2f, tier=%s) at (%d, %d)",
            best_skill_name, best_card_idx, best_score,
            "T1" if best_priority < len(TIER_1)
            else "T2" if best_priority < len(TIER_1) + len(TIER_2)
            else "T3",
            cx, cy,
        )
    else:
        # No recognized skill -- pick leftmost card to clear the menu
        best_card_idx = 0
        cx, cy = CARD_POSITIONS[0]
        logger.info("STATE2: No priority skill found, picking leftmost card at (%d, %d)", cx, cy)

    controller.click(cx, cy)
    time.sleep(0.3)

    # After picking a skill, the menu might show a "Confirm" or auto-close.
    # Some level-ups show a second confirmation. Tap the same spot again
    # as a safety measure.
    time.sleep(0.2)
    controller.click(cx, cy)
    time.sleep(0.3)


def handle_gameplay(frame, controller):
    """
    STATE 3: GAMEPLAY (XP Vacuum)

    No UI overlays are present -- the game is actively running.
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

    # --- Build combined XP gem mask ---
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for xp_range in XP_HSV_RANGES:
        mask = cv2.inRange(hsv, xp_range["lower"], xp_range["upper"])
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    # --- Morphological cleanup: remove noise, connect nearby gems ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

    # --- Calculate center of mass of XP pixels ---
    xp_pixels = cv2.countNonZero(combined_mask)

    if xp_pixels < XP_MIN_PIXELS:
        # Not enough XP visible -- hold position (character auto-attacks)
        logger.debug("STATE3: No significant XP detected (%d px), holding", xp_pixels)
        controller.joystick_stop()
        return

    # Use image moments to find the centroid
    moments = cv2.moments(combined_mask)
    if moments["m00"] == 0:
        controller.joystick_stop()
        return

    xp_cx = int(moments["m10"] / moments["m00"])
    xp_cy = int(moments["m01"] / moments["m00"])

    # --- Calculate direction vector from player to XP center of mass ---
    # The player is assumed to be at the center of the frame
    player_cx = w // 2
    player_cy = h // 2

    dx = xp_cx - player_cx
    dy = xp_cy - player_cy

    # Distance from player to XP CoM
    dist = max((dx ** 2 + dy ** 2) ** 0.5, 1.0)

    # Normalize to joystick magnitude
    norm_dx = int((dx / dist) * JOYSTICK_MAGNITUDE)
    norm_dy = int((dy / dist) * JOYSTICK_MAGNITUDE)

    logger.debug(
        "STATE3: XP CoM=(%d, %d), player=(%d, %d), delta=(%d, %d), "
        "joystick=(%d, %d), %d px",
        xp_cx, xp_cy, player_cx, player_cy, dx, dy, norm_dx, norm_dy, xp_pixels,
    )

    # --- Send joystick command ---
    # Use joystick_start on first movement, joystick_update on subsequent
    controller.joystick_start(norm_dx, norm_dy, JOYSTICK_X, JOYSTICK_Y)


# ===========================================================================
# Main Loop
# ===========================================================================

def main():
    """Entry point: parse args, load templates, run the FSM loop."""
    parser = argparse.ArgumentParser(
        description="Survivor.io Bot - FSM Decision Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  sudo python3 main.py                        # AirPlay (default)\n"
            "  sudo python3 main.py --capture-mode hdmi     # HDMI capture card\n"
            "  python3 main.py --mock                       # Test without hardware\n"
            "  python3 main.py --mock --tick-rate 10         # Slow tick for debugging\n"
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
        help="Main loop ticks per second (default: 10). "
             "Lower values reduce CPU load; 10 is plenty for this game.",
    )
    parser.add_argument(
        "--device", type=int, default=0,
        help="Video device index for HDMI mode (default: 0).",
    )
    parser.add_argument(
        "--mock-image", type=str, default=None,
        help="Path to mock frame image. Defaults to ref_images/ui/skill_choice.jpg.",
    )
    parser.add_argument(
        "--no-navigate", action="store_true",
        help="Skip menu navigation, start directly in gameplay FSM.",
    )
    parser.add_argument(
        "--no-bt", action="store_true",
        help="Skip Bluetooth setup. Vision + navigation run but clicks are logged only.",
    )
    args = parser.parse_args()

    # --- Logging ---
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # --- Determine capture mode ---
    capture_mode = "mock" if args.mock else args.capture_mode
    mock_image = args.mock_image or os.path.join(UI_DIR, "skill_choice.jpg")

    logger.info("=== Survivor.io Bot ===")
    logger.info("Capture mode: %s", capture_mode)

    # --- Graceful shutdown ---
    running = True

    def signal_handler(signum, _frame):
        nonlocal running
        logger.info("Signal %d received, shutting down...", signum)
        running = False

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # --- Load template cache ---
    logger.info("Loading reference templates...")
    cache = TemplateCache()

    # --- Initialize Controller (BT first, before AirPlay) ---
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

    # --- Initialize Vision (AirPlay after BT is connected) ---
    logger.info("Initializing frame grabber (mode=%s)", capture_mode)
    vision = FrameGrabber(
        mode=capture_mode,
        device=args.device,
        mock_image=mock_image,
    )

    # --- Initialize state detector ---
    detector = StateDetector(cache)

    # --- Calibrate frame dimensions from first frame ---
    try:
        first_frame = vision.grab_frame()
        actual_h, actual_w = first_frame.shape[:2]
        logger.info("Frame dimensions: %dx%d", actual_w, actual_h)

        # Update globals if the actual frame differs from assumed dimensions
        global FRAME_W, FRAME_H, PLAYER_CX, PLAYER_CY, JOYSTICK_X, JOYSTICK_Y
        global CARD_POSITIONS, CARD_ROIS
        if actual_w != FRAME_W or actual_h != FRAME_H:
            logger.info(
                "Adjusting geometry: assumed %dx%d, actual %dx%d",
                FRAME_W, FRAME_H, actual_w, actual_h,
            )
            FRAME_W = actual_w
            FRAME_H = actual_h
            PLAYER_CX = FRAME_W // 2
            PLAYER_CY = FRAME_H // 2
            JOYSTICK_X = FRAME_W // 2
            JOYSTICK_Y = int(FRAME_H * 0.72)
            CARD_POSITIONS = [
                (FRAME_W * 1 // 6, int(FRAME_H * 0.44)),
                (FRAME_W * 3 // 6, int(FRAME_H * 0.44)),
                (FRAME_W * 5 // 6, int(FRAME_H * 0.44)),
            ]
            CARD_ROIS = [
                (0, int(FRAME_H * 0.30), FRAME_W // 3, int(FRAME_H * 0.52)),
                (FRAME_W // 3, int(FRAME_H * 0.30), 2 * FRAME_W // 3, int(FRAME_H * 0.52)),
                (2 * FRAME_W // 3, int(FRAME_H * 0.30), FRAME_W, int(FRAME_H * 0.52)),
            ]
        # Calibrate coordinate scaling and sync cursor position
        controller.calibrate(actual_w, actual_h)
        controller.corner_reset()

    except RuntimeError as e:
        logger.warning("Could not grab calibration frame: %s", e)

    # --- Navigator (menu -> gameplay) ---
    navigator = None
    if not args.no_navigate:
        navigator = Navigator(controller, cache)
        logger.info("Navigation enabled: will pick hardest uncompleted challenge")
    else:
        logger.info("Navigation disabled, starting in gameplay FSM directly")

    # --- Main FSM Loop ---
    tick_interval = 1.0 / args.tick_rate
    tick_count = 0
    last_state = None
    joystick_active = False

    logger.info("Starting FSM loop at %.1f ticks/sec -- press Ctrl+C to stop", args.tick_rate)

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

            # 1b. Menu navigation (runs until gameplay starts)
            if navigator and not navigator.complete:
                navigator.tick(frame)
                elapsed = time.monotonic() - loop_start
                sleep_time = tick_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                tick_count += 1
                if tick_count % max(int(args.tick_rate * 5), 1) == 0:
                    logger.info("Tick %d | nav_phase=%s", tick_count, navigator.phase)
                continue

            # 2. Detect current state
            state = detector.detect(frame)

            # Log state transitions
            if state != last_state:
                logger.info("State transition: %s -> %s", last_state, state)
                # If we were in GAMEPLAY and now we're not, release joystick
                if last_state == "GAMEPLAY" and joystick_active:
                    controller.joystick_stop()
                    joystick_active = False
                last_state = state

            # 3. Dispatch to state handler
            if state == "PATH_OF_TRIALS_START":
                handle_path_of_trials_start(frame, controller, cache)

            elif state == "LEVEL_UP_UI":
                handle_level_up_ui(frame, controller, cache)

            elif state == "LUCKY_TRAIN":
                handle_lucky_train(frame, controller, cache)

            elif state == "GAMEPLAY":
                handle_gameplay(frame, controller)
                joystick_active = True

            # 4. Periodic status
            tick_count += 1
            if tick_count % max(int(args.tick_rate * 5), 1) == 0:
                logger.info(
                    "Tick %d | state=%s | frame=%dx%d",
                    tick_count, state, frame.shape[1], frame.shape[0],
                )

            # 5. Periodic health check (every ~30 seconds)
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
