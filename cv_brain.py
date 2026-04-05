"""
OpenCV-based static screen handler for Survivor.io bot.

Uses cv2.matchTemplate with TM_CCOEFF_NORMED for template matching.

Two-Phase Skill Selection:
    Phase 1 (Drone Seeking): until both drones acquired
        1. Secure Drones
        2. Upgrade existing (Havoc > Starforge > owned Drone > Funnel Gun > any)
        3. Top Passives (Ammo, Supercharger, Fuel, Energy Drink)
        4. Conditional Weapons (Thunder > Drill, only if slot available for drones)
        5. Refresh (burn all refreshes OK)

    Phase 2 (Classic): both drones secured
        1. Drill Synergy (Drill owned + Bullet Accelerator offered)
        2. Missing top passives
        3. General upgrades
        4. Fallback (save refreshes)
"""

import logging
import os
import random
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "ref_images")
BANNER_DIR = os.path.join(REF_DIR, "banners")
SKILLS_DIR = os.path.join(REF_DIR, "skills")
UI_DIR = os.path.join(REF_DIR, "ui")

# Template matching thresholds
BANNER_THRESHOLD = 0.85
SKILL_THRESHOLD = 0.80
DRONE_FIRST_THRESHOLD = 0.90

# All known skills (for template loading)
SKILL_TIERS = {
    "wep_drone_a": 1, "wep_drone_b": 1,
    "wep_drill": 2, "wep_lightning": 2,
    "pass_battery": 3, "pass_ammo_thruster": 3,
    "pass_energy_drink": 3, "pass_fuel": 3,
    "wep_soccer": 2, "wep_laser": 2, "wep_rpg": 2, "wep_durian": 2,
    "wep_havoc": 4, "wep_starforge": 4, "wep_funnel_gun": 4,
    "pass_armor": 5, "pass_atk": 5, "pass_shoes": 5,
    "wep_brick": 7, "wep_energy_shield": 7,
    "wep_molotov": 7, "wep_boomerang": 7,
    "wep_guardian": 7, "wep_modular_mine": 7,
}

# --- Skill categories ---
DRONES = {"wep_drone_a", "wep_drone_b"}
DEFAULT_SKILLS = {"wep_havoc", "wep_starforge", "wep_funnel_gun"}
TOP_PASSIVES = {"pass_battery", "pass_ammo_thruster", "pass_energy_drink", "pass_fuel"}
CONDITIONAL_WEAPONS = {"wep_lightning", "wep_drill"}  # Thunder > Drill
TOTAL_WEAPON_SLOTS = 6

# Skills that should NEVER be picked regardless of confidence.
# Filtered out at detection level to prevent false positives from
# templates matching similar-looking unwanted skills.
# Always blacklisted (never pick regardless of phase)
BLACKLIST = {
    "wep_molotov", "wep_boomerang", "wep_brick", "wep_energy_shield",
    "wep_guardian", "wep_modular_mine",
}

# Blacklisted only during Phase 1, become second priority in Phase 2
PHASE1_ONLY_BLACKLIST = {
    "wep_soccer", "wep_laser", "wep_rpg", "wep_durian",
}

# Phase 1 upgrade sub-priority (lower index = higher priority)
UPGRADE_PRIORITY = [
    "wep_havoc", "wep_starforge",
    "wep_drone_a", "wep_drone_b",  # owned drone gets boosted
    "wep_funnel_gun",
    # everything else falls after
]

# Pre-calibrated click coordinates
CARD_COORDS = {
    "left":    (50, 330),
    "center":  (200, 330),
    "right":   (300, 330),
    "refresh": (200, 555),
}

# 2-card layout (when only 2 skills remain)
CARD_COORDS_2 = {
    "left":   (130, 330),
    "right":  (340, 330),
}

# Card position boundaries
CARD_X_LEFT_MAX = 166
CARD_X_CENTER_MAX = 332


def _classify_card_position(match_x):
    if match_x < CARD_X_LEFT_MAX:
        return "left"
    elif match_x < CARD_X_CENTER_MAX:
        return "center"
    else:
        return "right"


class CVBrain:
    """OpenCV template-matching brain for static screen handling."""

    def __init__(self):
        self._banners = {}
        self._skills = {}   # template_key -> (base_name, image)
        self._ui = {}
        self._selected_skills = set(DEFAULT_SKILLS)
        self._refreshes_left = 2  # Refreshes available per skill choice screen
        self._load_templates()
        logger.info("Starting skills: %s", DEFAULT_SKILLS)

    def reset_session(self):
        self._selected_skills = set(DEFAULT_SKILLS)
        self._refreshes_left = 2
        logger.info("Session reset: skills=%s", DEFAULT_SKILLS)

    def reset_refreshes(self):
        """Call when a new skill choice screen appears."""
        self._refreshes_left = 2

    # ------------------------------------------------------------------
    # Inventory helpers
    # ------------------------------------------------------------------

    def _both_drones_acquired(self):
        return DRONES.issubset(self._selected_skills)

    def _owned_weapons(self):
        """Count of weapon-type skills (wep_*) in inventory."""
        return {s for s in self._selected_skills if s.startswith("wep_")}

    def _empty_weapon_slots(self):
        return TOTAL_WEAPON_SLOTS - len(self._owned_weapons())

    def _missing_drones(self):
        return len(DRONES - self._selected_skills)

    def _missing_top_passives(self):
        return TOP_PASSIVES - self._selected_skills

    # ------------------------------------------------------------------
    # Template loading
    # ------------------------------------------------------------------

    def _load_templates(self):
        for name in ("skill_choice_banner", "lucky_train_banner", "victory_banner"):
            path = os.path.join(BANNER_DIR, f"{name}.jpg")
            img = cv2.imread(path)
            if img is not None:
                self._banners[name] = img

        for fname in sorted(os.listdir(SKILLS_DIR)):
            if not fname.endswith(".jpg"):
                continue
            stem = fname[:-4]
            base = stem.split("_v")[0] if "_v" in stem and stem.split("_v")[-1].isdigit() else stem
            if base not in SKILL_TIERS:
                continue
            path = os.path.join(SKILLS_DIR, fname)
            img = cv2.imread(path)
            if img is not None:
                self._skills[stem] = (base, img)

        for name in ("refresh_button",):
            path = os.path.join(UI_DIR, f"{name}.jpg")
            img = cv2.imread(path)
            if img is not None:
                self._ui[name] = img

        base_skills = set(b for _, (b, _) in self._skills.items())
        logger.info("Loaded %d banners, %d templates (%d skills), %d UI",
                     len(self._banners), len(self._skills), len(base_skills), len(self._ui))

    def _match_template(self, frame, template):
        result = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        return max_val, max_loc[0], max_loc[1]

    def _match_template_multi(self, frame, template):
        """
        Multi-method template matching for higher accuracy.
        Uses TM_CCOEFF_NORMED (color + grayscale) which subtracts the mean
        for structural similarity. TM_CCORR_NORMED was removed because it
        gives inflated scores on bright/similar-colored regions, causing
        false positives (e.g. drone matching lightning/soccer cards at 0.90).
        """
        best_conf, best_x, best_y = 0.0, 0, 0

        # Color pass
        result = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val > best_conf:
            best_conf = max_val
            best_x, best_y = max_loc[0], max_loc[1]

        # Grayscale pass (handles lighting/color shifts)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_tmpl = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        result = cv2.matchTemplate(gray_frame, gray_tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val > best_conf:
            best_conf = max_val
            best_x, best_y = max_loc[0], max_loc[1]

        return best_conf, best_x, best_y

    # ------------------------------------------------------------------
    # Screen detection
    # ------------------------------------------------------------------

    def detect_screen_type(self, frame):
        """
        Detect screen type by matching banner templates against the top
        portion of the frame only (ROI crop reduces false positives).
        Uses multi-method matching for robustness.
        """
        h, w = frame.shape[:2]
        # Banners always appear in the top 40% of the screen
        top_roi = frame[0:int(h * 0.4), :]

        best_type = "unknown"
        best_conf = 0.0
        for banner_name, screen_type in [("skill_choice_banner", "skill_choice"),
                                          ("lucky_train_banner", "lucky_train"),
                                          ("victory_banner", "victory")]:
            template = self._banners.get(banner_name)
            if template is None:
                continue
            conf, _, _ = self._match_template_multi(top_roi, template)
            logger.debug("Banner %s: conf=%.3f", banner_name, conf)
            if conf > BANNER_THRESHOLD and conf > best_conf:
                best_conf = conf
                best_type = screen_type

        if best_type != "unknown":
            logger.info("Screen detected: %s (conf=%.3f)", best_type, best_conf)
        return best_type

    # ------------------------------------------------------------------
    # Skill detection
    # ------------------------------------------------------------------

    def _detect_all_skills(self, frame, strict=False):
        """
        Match all templates against the card region of the frame.
        Uses multi-method matching and multi-scale (95%, 100%, 105%)
        for robustness against slight size variations.
        Returns list of (base_name, confidence, card_pos).
        Best match per base skill only.
        """
        h, w = frame.shape[:2]
        # Crop to card region only (skip timer/HP bar at top, joystick at bottom)
        card_roi = frame[int(h * 0.1):int(h * 0.55), :]

        best_per_skill = {}
        for template_key, (base_name, template) in self._skills.items():
            th, tw = template.shape[:2]

            # Multi-scale matching: try 95%, 100%, 105% of template size
            best_conf, best_tx, best_ty = 0.0, 0, 0
            for scale in (0.95, 1.0, 1.05):
                if scale != 1.0:
                    scaled = cv2.resize(template, None, fx=scale, fy=scale,
                                        interpolation=cv2.INTER_LINEAR)
                else:
                    scaled = template
                sh, sw = scaled.shape[:2]
                if sh > card_roi.shape[0] or sw > card_roi.shape[1]:
                    continue
                conf, tx, ty = self._match_template_multi(card_roi, scaled)
                if conf > best_conf:
                    best_conf = conf
                    # Convert ROI coords back to frame coords
                    best_tx = tx
                    best_ty = ty

            conf = best_conf
            tx, ty = best_tx, best_ty

            if base_name in DRONES or base_name in self._selected_skills:
                threshold = SKILL_THRESHOLD
            elif strict:
                threshold = DRONE_FIRST_THRESHOLD
            else:
                threshold = SKILL_THRESHOLD

            if conf >= threshold:
                # Hard reject blacklisted skills
                if base_name in BLACKLIST:
                    logger.debug("BLACKLISTED: %s (%s) conf=%.3f (rejected)",
                                 template_key, base_name, conf)
                    continue
                # Phase 1 only blacklist
                if strict and base_name in PHASE1_ONLY_BLACKLIST:
                    logger.debug("P1 BLACKLISTED: %s (%s) conf=%.3f (rejected, OK in P2)",
                                 template_key, base_name, conf)
                    continue

                # tx is left edge of match; estimate center using original template width
                card_pos = _classify_card_position(tx + tw // 2)
                if base_name not in best_per_skill or conf > best_per_skill[base_name][0]:
                    best_per_skill[base_name] = (conf, card_pos)
                logger.debug("Detected: %s (%s) conf=%.3f -> %s",
                             template_key, base_name, conf, card_pos)

        return [(name, conf, pos) for name, (conf, pos) in best_per_skill.items()]

    # ------------------------------------------------------------------
    # Phase 1: Drone Seeking
    # ------------------------------------------------------------------

    def _pick_phase1(self, matches):
        """
        Drone Seeking Phase. Strict priority:
        1. Secure Drones
        2. Upgrade existing (sub-priority order)
        3. Top Passives (new)
        4. Conditional Weapons (Thunder > Drill, if slots allow)
        5. None -> Refresh
        """
        detected = {name: (conf, pos) for name, conf, pos in matches}

        # --- Step 1: Secure Drones ---
        for drone in ["wep_drone_a", "wep_drone_b"]:
            if drone in detected:
                conf, pos = detected[drone]
                self._selected_skills.add(drone)
                logger.info("P1 [DRONE]: %s (conf %.3f) -> %s", drone, conf, pos)
                return pos

        # --- Step 2: Upgrade existing skills (sub-priority order) ---
        upgradeable = [(n, c, p) for n, c, p in matches
                       if n in self._selected_skills]
        if upgradeable:
            def upgrade_key(item):
                name = item[0]
                try:
                    idx = UPGRADE_PRIORITY.index(name)
                except ValueError:
                    idx = 999
                return (idx, -item[1])
            upgradeable.sort(key=upgrade_key)
            pick = upgradeable[0]
            logger.info("P1 [UPGRADE]: %s (conf %.3f) -> %s", pick[0], pick[1], pick[2])
            return pick[2]

        # --- Step 3: Top Passives (new) ---
        new_top_passives = [(n, c, p) for n, c, p in matches
                            if n in TOP_PASSIVES and n not in self._selected_skills]
        if new_top_passives:
            pick = max(new_top_passives, key=lambda x: x[1])
            self._selected_skills.add(pick[0])
            logger.info("P1 [TOP PASSIVE]: %s (conf %.3f) -> %s", pick[0], pick[1], pick[2])
            return pick[2]

        # --- Step 4: Conditional Weapons (Thunder > Drill) ---
        # CRITICAL CHECK: only pick if empty slots > missing drones
        empty_slots = self._empty_weapon_slots()
        missing_drones = self._missing_drones()

        if empty_slots > missing_drones:
            # Thunder first, then Drill
            for wep in ["wep_lightning", "wep_drill"]:
                if wep in detected and wep not in self._selected_skills:
                    conf, pos = detected[wep]
                    self._selected_skills.add(wep)
                    logger.info("P1 [CONDITIONAL WEP]: %s (conf %.3f, slots=%d, missing_drones=%d) -> %s",
                                wep, conf, empty_slots, missing_drones, pos)
                    return pos
            logger.debug("P1: conditional weapons available but not detected on screen")
        else:
            logger.debug("P1: skipping weapons (empty_slots=%d <= missing_drones=%d)",
                         empty_slots, missing_drones)

        # --- Step 5: Reject everything else explicitly ---
        # Log what was detected but rejected (helps debug false positives)
        rejected = [n for n, _, _ in matches
                    if n not in DRONES
                    and n not in self._selected_skills
                    and n not in TOP_PASSIVES
                    and n not in CONDITIONAL_WEAPONS]
        if rejected:
            logger.info("P1 [REJECTED]: %s (not in any allowed category)", rejected)

        logger.info("P1 [REFRESH]: nothing viable (owned=%s, empty_slots=%d)",
                    self._selected_skills, empty_slots)
        return None

    # ------------------------------------------------------------------
    # Phase 2: Classic Phase (both drones secured)
    # ------------------------------------------------------------------

    def _pick_phase2(self, matches):
        """
        Classic Phase. Priority:
        1. Drill Synergy (Drill owned + Ammo Thruster offered)
        2. Missing top passives
        3. General upgrades (weapons first, then passives)
        4. New skills by tier
        5. None -> Fallback
        """
        detected = {name: (conf, pos) for name, conf, pos in matches}

        # --- Step 1: Drill Synergy ---
        if "wep_drill" in self._selected_skills and "pass_ammo_thruster" in detected:
            if "pass_ammo_thruster" not in self._selected_skills:
                conf, pos = detected["pass_ammo_thruster"]
                self._selected_skills.add("pass_ammo_thruster")
                logger.info("P2 [DRILL SYNERGY]: pass_ammo_thruster (conf %.3f) -> %s", conf, pos)
                return pos

        # --- Step 2: Missing top passives ---
        missing = self._missing_top_passives()
        available_missing = [(n, c, p) for n, c, p in matches
                             if n in missing]
        if available_missing:
            pick = max(available_missing, key=lambda x: x[1])
            self._selected_skills.add(pick[0])
            logger.info("P2 [MISSING PASSIVE]: %s (conf %.3f) -> %s", pick[0], pick[1], pick[2])
            return pick[2]

        # --- Step 3: General upgrades (weapons > passives by tier) ---
        upgrades = [(n, c, p) for n, c, p in matches if n in self._selected_skills]
        if upgrades:
            weapon_ups = [(n, c, p) for n, c, p in upgrades if n.startswith("wep_")]
            passive_ups = [(n, c, p) for n, c, p in upgrades if n.startswith("pass_")]
            weapon_ups.sort(key=lambda x: (SKILL_TIERS.get(x[0], 999), -x[1]))
            passive_ups.sort(key=lambda x: (SKILL_TIERS.get(x[0], 999), -x[1]))
            ordered = weapon_ups + passive_ups
            if ordered:
                pick = ordered[0]
                logger.info("P2 [UPGRADE]: %s (tier %d, conf %.3f) -> %s",
                            pick[0], SKILL_TIERS.get(pick[0], 99), pick[1], pick[2])
                return pick[2]

        # --- Step 4: New skills by tier ---
        new_skills = [(n, c, p) for n, c, p in matches if n not in self._selected_skills]
        if new_skills:
            new_skills.sort(key=lambda x: (SKILL_TIERS.get(x[0], 999), -x[1]))
            pick = new_skills[0]
            self._selected_skills.add(pick[0])
            logger.info("P2 [NEW]: %s (tier %d, conf %.3f) -> %s",
                        pick[0], SKILL_TIERS.get(pick[0], 99), pick[1], pick[2])
            return pick[2]

        # --- Step 5: Fallback (save refreshes in Phase 2) ---
        logger.info("P2 [FALLBACK]: nothing useful, picking leftmost")
        return "left"

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def pick_best_skill(self, frame):
        """
        Two-phase skill selection.
        Returns: "left"/"center"/"right" card position, or None to Refresh.
        """
        strict = not self._both_drones_acquired()
        matches = self._detect_all_skills(frame, strict=strict)

        if not matches:
            logger.info("pick_best_skill: no skills detected (strict=%s)", strict)
            return None

        logger.info("pick_best_skill: %d matches, phase=%s, owned=%s, slots=%d/%d",
                    len(matches),
                    "1-DRONE" if strict else "2-CLASSIC",
                    self._selected_skills,
                    len(self._owned_weapons()), TOTAL_WEAPON_SLOTS)

        if not self._both_drones_acquired():
            return self._pick_phase1(matches)
        else:
            return self._pick_phase2(matches)

    # ------------------------------------------------------------------
    # UI detection
    # ------------------------------------------------------------------

    def has_refresh_button(self, frame):
        template = self._ui.get("refresh_button")
        if template is None:
            return False
        conf, _, _ = self._match_template(frame, template)
        logger.debug("Refresh button conf=%.3f (threshold=0.70)", conf)
        # Lower threshold than banners -- refresh button can be partially
        # obscured by confetti/particles on skill choice screen
        return conf >= 0.70

    def detect_cursor(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.5)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
            param1=80, param2=30, minRadius=10, maxRadius=28,
        )
        if circles is None:
            return None
        best, best_score = None, -1
        for circle in circles[0]:
            cx, cy, r = int(circle[0]), int(circle[1]), int(circle[2])
            if cx < 5 or cx > w - 5 or cy < 5 or cy > h - 5:
                continue
            inner_r = max(2, int(r * 0.4))
            mask_inner = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_inner, (cx, cy), inner_r, 255, -1)
            center_b = cv2.mean(gray, mask=mask_inner)[0]
            mask_ring = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_ring, (cx, cy), int(r * 1.1), 255, -1)
            mask_ri = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask_ri, (cx, cy), int(r * 0.7), 255, -1)
            ring_b = cv2.mean(gray, mask=mask_ring - mask_ri)[0]
            contrast = center_b - ring_b
            if center_b > 160 and contrast > 15 and contrast > best_score:
                best_score = contrast
                best = (cx, cy)
        return best

    # ------------------------------------------------------------------
    # Static screen handler
    # ------------------------------------------------------------------

    def handle_static_screen(self, frame, controller):
        """
        Handle static screen:
        1. Reset cursor
        2. Skill choice -> two-phase decision tree
        3. Lucky Train -> click Next
        4. Unknown -> tap center
        """
        h, w = frame.shape[:2]
        controller.corner_reset()
        time.sleep(0.3)

        screen_type = self.detect_screen_type(frame)

        # Debug save
        debug_dir = os.path.join(BASE_DIR, "log", "frames")
        os.makedirs(debug_dir, exist_ok=True)
        debug_path = os.path.join(debug_dir, f"{screen_type}_{int(time.time())}.jpg")
        cv2.imwrite(debug_path, frame)

        if screen_type == "skill_choice":
            has_refresh = self.has_refresh_button(frame)
            card_pos = self.pick_best_skill(frame)

            # Determine layout: 3-card (refresh visible), 2-card, or 1-card (food)
            if card_pos is not None and not has_refresh and card_pos in CARD_COORDS_2:
                # 2-card layout: use shifted coordinates
                x, y = CARD_COORDS_2[card_pos]
                logger.info("STATIC [skill_choice 2-card]: clicking %s at (%d, %d)", card_pos, x, y)
                controller.click(x, y)
            elif card_pos is not None:
                x, y = CARD_COORDS[card_pos]
                logger.info("STATIC [skill_choice]: clicking %s at (%d, %d)", card_pos, x, y)
                controller.click(x, y)
                self.reset_refreshes()  # New screen will have fresh refreshes
            elif not has_refresh:
                # No skills matched AND no refresh button = food/heal screen
                # (single center card when all skills are maxed)
                x, y = CARD_COORDS["center"]
                logger.info("STATIC [food]: single card, clicking center (%d, %d)", x, y)
                controller.click(x, y)
            elif self._refreshes_left > 0:
                # Try refresh
                rx, ry = CARD_COORDS["refresh"]
                self._refreshes_left -= 1
                logger.info("STATIC [skill_choice]: refreshing (%d left) at (%d, %d)",
                            self._refreshes_left, rx, ry)
                controller.click(rx, ry)
            elif not self._both_drones_acquired():
                # Phase 1, out of refreshes: pick leftmost (least bad option)
                fx, fy = CARD_COORDS["left"]
                logger.warning("STATIC [skill_choice]: P1 out of refreshes, forced left (%d, %d)", fx, fy)
                controller.click(fx, fy)
                self.reset_refreshes()
            else:
                # Phase 2, out of refreshes: pick leftmost
                fx, fy = CARD_COORDS["left"]
                logger.info("STATIC [skill_choice]: P2 fallback left (%d, %d)", fx, fy)
                controller.click(fx, fy)
                self.reset_refreshes()

        elif screen_type == "lucky_train":
            next_x, next_y = 185, 500
            logger.info("STATIC [lucky_train]: clicking Next (%d, %d)", next_x, next_y)
            controller.click(next_x, next_y)

        else:
            logger.info("STATIC [unknown]: tapping center (%d, %d)", w // 2, h // 2)
            controller.click(w // 2, h // 2)

        time.sleep(0.5)
