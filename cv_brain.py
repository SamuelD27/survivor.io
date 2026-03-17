"""
OpenCV-based static screen handler for Survivor.io bot.

Replaces Qwen VL for skill selection and Lucky Train detection.
Uses cv2.matchTemplate with TM_CCOEFF_NORMED for template matching.
"""

import logging
import os
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "ref_images")
BANNER_DIR = os.path.join(REF_DIR, "banners")
SKILLS_DIR = os.path.join(REF_DIR, "skills")

# Minimum confidence for template matching
BANNER_THRESHOLD = 0.85
SKILL_THRESHOLD = 0.80

# Skill priority tiers (lower number = higher priority)
SKILL_TIERS = {
    "wep_drone_a": 1,
    "wep_drone_b": 1,
    "pass_armor": 2,
    "pass_atk": 2,
    "pass_battery": 2,
    "pass_energy_drink": 2,
    "pass_fuel": 2,
    "pass_ammo_thruster": 2,
    "pass_shoes": 2,
    "wep_drill": 3,
    "wep_durian": 3,
    "wep_funnel_gun": 3,
    "wep_havoc": 3,
    "wep_lightning": 3,
    "wep_soccer": 3,
}


class CVBrain:
    """OpenCV template-matching brain for static screen handling."""

    def __init__(self):
        self._banners = {}   # name -> numpy array
        self._skills = {}    # name -> numpy array
        self._load_templates()

    def _load_templates(self):
        """Load all banner and skill templates from disk."""
        # Load banner templates
        for name in ("skill_choice_banner", "lucky_train_banner"):
            path = os.path.join(BANNER_DIR, f"{name}.jpg")
            img = cv2.imread(path)
            if img is None:
                logger.warning("Banner template not found: %s", path)
            else:
                self._banners[name] = img
                logger.debug("Loaded banner: %s (%dx%d)", name, img.shape[1], img.shape[0])

        # Load skill card templates (wep_* and pass_* only)
        for fname in sorted(os.listdir(SKILLS_DIR)):
            if not fname.endswith(".jpg"):
                continue
            stem = fname[:-4]  # remove .jpg
            if stem not in SKILL_TIERS:
                continue
            path = os.path.join(SKILLS_DIR, fname)
            img = cv2.imread(path)
            if img is None:
                logger.warning("Skill template not found: %s", path)
            else:
                self._skills[stem] = img
                logger.debug("Loaded skill: %s (%dx%d)", stem, img.shape[1], img.shape[0])

        logger.info("CVBrain loaded %d banners, %d skill templates",
                     len(self._banners), len(self._skills))

    def _match_template(self, frame, template):
        """Run matchTemplate and return (max_confidence, top_left_x, top_left_y)."""
        result = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        return max_val, max_loc[0], max_loc[1]

    def detect_screen_type(self, frame):
        """
        Detect whether this frame is a skill choice, lucky train, or unknown screen.

        Returns: "skill_choice", "lucky_train", or "unknown"
        """
        best_type = "unknown"
        best_conf = 0.0

        banner_map = {
            "skill_choice_banner": "skill_choice",
            "lucky_train_banner": "lucky_train",
        }

        for banner_name, screen_type in banner_map.items():
            template = self._banners.get(banner_name)
            if template is None:
                continue
            conf, _, _ = self._match_template(frame, template)
            logger.debug("Banner match %s: %.3f", banner_name, conf)
            if conf > BANNER_THRESHOLD and conf > best_conf:
                best_conf = conf
                best_type = screen_type

        return best_type

    def pick_best_skill(self, frame):
        """
        Match all skill templates against the frame and return click coordinates
        for the highest-priority match.

        Returns: (x, y) center of the best skill card, or None if no match.
        """
        best_tier = 999
        best_conf = 0.0
        best_center = None
        best_name = None

        for name, template in self._skills.items():
            th, tw = template.shape[:2]
            conf, tx, ty = self._match_template(frame, template)

            if conf < SKILL_THRESHOLD:
                continue

            tier = SKILL_TIERS[name]
            # Pick by tier first (lower=better), then by confidence within same tier
            if tier < best_tier or (tier == best_tier and conf > best_conf):
                best_tier = tier
                best_conf = conf
                best_center = (tx + tw // 2, ty + th // 2)
                best_name = name

        if best_name is not None:
            logger.info("Skill match: %s (tier %d, conf %.3f) -> click %s",
                        best_name, best_tier, best_conf, best_center)

        return best_center

    def handle_static_screen(self, frame, controller):
        """
        Handle a static screen using OpenCV template matching.

        1. Skill choice -> pick best skill by priority
        2. Lucky Train -> click Next
        3. Unknown -> tap center to dismiss
        """
        h, w = frame.shape[:2]
        screen_type = self.detect_screen_type(frame)

        if screen_type == "skill_choice":
            coords = self.pick_best_skill(frame)
            if coords is not None:
                x, y = coords
                logger.info("STATIC [skill_choice]: clicking %s (%d, %d)", "skill", x, y)
                controller.click(x, y)
            else:
                # Fallback: click leftmost card center
                fallback_x = w // 6  # ~83 for 498px wide
                fallback_y = h // 2
                logger.info("STATIC [skill_choice]: no match, clicking leftmost (%d, %d)",
                            fallback_x, fallback_y)
                controller.click(fallback_x, fallback_y)

        elif screen_type == "lucky_train":
            # Click the "Next" button (centered, ~79% down the frame)
            next_x = w // 2
            next_y = int(h * 0.787)  # ~850 in 1080px height
            logger.info("STATIC [lucky_train]: clicking Next (%d, %d)", next_x, next_y)
            controller.click(next_x, next_y)

        else:
            # Unknown static screen: tap center to dismiss
            logger.info("STATIC [unknown]: tapping center (%d, %d)", w // 2, h // 2)
            controller.click(w // 2, h // 2)

        time.sleep(0.5)
