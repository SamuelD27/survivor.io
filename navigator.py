"""
navigator.py - Menu Navigation for Survivor.io Bot

Navigates from the Main Challenge list to gameplay:
  Challenge List → pick hardest uncompleted → Chapter Info → Start → Gameplay

Uses template matching and HSV color detection to identify screens
and click the appropriate UI elements.
"""

import logging
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _multi_scale_match(frame_gray, template, threshold=0.65,
                       scales=(0.5, 0.75, 1.0, 1.25, 1.5)):
    """Template match at multiple scales. Returns (best_score, (cx, cy)) or (0.0, None)."""
    if template is None:
        return 0.0, None
    best_score = 0.0
    best_loc = None
    for s in scales:
        th = int(template.shape[0] * s)
        tw = int(template.shape[1] * s)
        if th < 10 or tw < 10 or th > frame_gray.shape[0] or tw > frame_gray.shape[1]:
            continue
        scaled = cv2.resize(template, (tw, th), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(frame_gray, scaled, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val >= threshold and max_val > best_score:
            best_score = max_val
            best_loc = (max_loc[0] + tw // 2, max_loc[1] + th // 2)
    return best_score, best_loc


class Navigator:
    """
    Navigate from the Main Challenge list to gameplay.

    Phases:
        CHALLENGES   - Find first uncompleted level, click hardest difficulty
        CHAPTER_INFO - Click Start in the chapter info popup
        PRE_GAME     - Handle Select Skill / Starting Info overlays
        COMPLETE     - Gameplay has started, hand off to FSM
    """

    # Phases
    CHALLENGES = "CHALLENGES"
    CHAPTER_INFO = "CHAPTER_INFO"
    PRE_GAME = "PRE_GAME"
    COMPLETE = "COMPLETE"

    # HSV color ranges
    GREEN_LO = np.array([35, 80, 80])
    GREEN_HI = np.array([85, 255, 255])
    YELLOW_LO = np.array([15, 120, 180])
    YELLOW_HI = np.array([35, 255, 255])
    SKILL_YELLOW_LO = np.array([20, 150, 200])
    SKILL_YELLOW_HI = np.array([35, 255, 255])

    # Timing
    COOLDOWN = 0.5  # Seconds between actions

    def __init__(self, controller, cache):
        self.controller = controller
        self.cache = cache
        self.phase = self.CHALLENGES
        self._last_act = 0
        self._phase_t0 = time.monotonic()

    @property
    def complete(self):
        return self.phase == self.COMPLETE

    def _go(self, phase):
        logger.info("NAV: %s -> %s", self.phase, phase)
        self.phase = phase
        self._phase_t0 = time.monotonic()

    def _elapsed(self):
        return time.monotonic() - self._phase_t0

    def _ready(self):
        return time.monotonic() - self._last_act >= self.COOLDOWN

    def _acted(self):
        self._last_act = time.monotonic()

    def tick(self, frame):
        """Process one frame. Returns True when navigation is complete."""
        if self.complete or not self._ready():
            return self.complete

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Check for gameplay start (Skill Choice banner = player leveled up)
        if self.phase in (self.CHAPTER_INFO, self.PRE_GAME):
            if self._is_skill_choice(hsv, h):
                logger.info("NAV: Skill Choice detected, gameplay started")
                self._go(self.COMPLETE)
                return True

        # Dispatch to current phase handler
        handler = {
            self.CHALLENGES: self._do_challenges,
            self.CHAPTER_INFO: self._do_chapter_info,
            self.PRE_GAME: self._do_pre_game,
        }.get(self.phase)

        if handler:
            handler(frame, gray, hsv, h, w)

        return self.complete

    # ---------------------------------------------------------------
    # Phase handlers
    # ---------------------------------------------------------------

    def _do_challenges(self, frame, gray, hsv, h, w):
        """On challenge list: find first uncompleted, click hardest difficulty."""
        # Already on chapter info popup?
        if self._is_chapter_info(gray, h, w):
            self._go(self.CHAPTER_INFO)
            return

        if self._count_yellow_banners(hsv, h, w) >= 2:
            if self._click_hardest_uncompleted(hsv, h, w):
                self._acted()
                self._go(self.CHAPTER_INFO)
            else:
                # All visible levels completed, scroll down
                logger.info("NAV: All visible levels completed, scrolling down")
                self.controller.drag(w // 2, int(h * 0.7), w // 2, int(h * 0.3))
                self._acted()
        elif self._elapsed() > 15:
            # Maybe not on challenge list -- tap center as fallback
            logger.warning("NAV: Challenge list not detected after %.0fs, tapping center",
                           self._elapsed())
            self.controller.click(w // 2, h // 2)
            self._acted()
            self._phase_t0 = time.monotonic()

    def _do_chapter_info(self, frame, gray, hsv, h, w):
        """On chapter info popup: click Start."""
        # Already past chapter info?
        if self._is_select_skill(hsv, h, w):
            self._go(self.PRE_GAME)
            return
        if self._is_dark_overlay(gray, h, w):
            self._go(self.PRE_GAME)
            return

        if self._is_chapter_info(gray, h, w):
            # Find Start button via template match in lower half
            roi = gray[int(h * 0.55):, :]
            if "start.jpg" in self.cache.ui:
                score, loc = _multi_scale_match(
                    roi, self.cache.ui["start.jpg"],
                    threshold=0.5, scales=(0.4, 0.6, 0.8, 1.0, 1.3))
                if loc:
                    cx, cy = loc[0], loc[1] + int(h * 0.55)
                    logger.info("NAV: Clicking Start in chapter info at (%d, %d) score=%.2f",
                                cx, cy, score)
                    self.controller.click(cx, cy)
                    self._acted()
                    self._go(self.PRE_GAME)
                    return

            # Fallback: estimated Start position
            logger.info("NAV: Clicking estimated Start position")
            self.controller.click(int(w * 0.37), int(h * 0.78))
            self._acted()
            self._go(self.PRE_GAME)

        elif self._elapsed() > 4:
            logger.warning("NAV: Chapter info timeout, assuming gameplay")
            self._go(self.COMPLETE)

    def _do_pre_game(self, frame, gray, hsv, h, w):
        """Handle pre-game screens: Select Skill, Starting Info, etc."""
        # Select Skill screen: click Confirm (right button at ~72% x, ~91% y)
        if self._is_select_skill(hsv, h, w):
            cx = int(w * 0.72)
            cy = int(h * 0.91)
            logger.info("NAV: Select Skill detected, clicking Confirm at (%d, %d)", cx, cy)
            self.controller.click(cx, cy)
            self._acted()
            return

        # Dark overlay (Starting Info): tap center to dismiss
        if self._is_dark_overlay(gray, h, w):
            logger.info("NAV: Tapping to dismiss dark overlay")
            self.controller.click(w // 2, h // 2)
            self._acted()
            return

        # Try finding Start/Next buttons (transition screens)
        for name in ("start.jpg", "next.jpg"):
            if name in self.cache.ui:
                roi = gray[int(h * 0.5):, :]
                score, loc = _multi_scale_match(roi, self.cache.ui[name], threshold=0.55)
                if loc:
                    cx, cy = loc[0], loc[1] + int(h * 0.5)
                    logger.info("NAV: Clicking %s at (%d, %d)", name, cx, cy)
                    self.controller.click(cx, cy)
                    self._acted()
                    return

        # Timeout: assume gameplay has started
        if self._elapsed() > 5:
            logger.info("NAV: Pre-game timeout, assuming gameplay started")
            self._go(self.COMPLETE)

    # ---------------------------------------------------------------
    # Screen detectors
    # ---------------------------------------------------------------

    def _count_yellow_banners(self, hsv, h, w):
        return len(self._find_yellow_banners(hsv, h, w))

    def _is_chapter_info(self, gray, h, w):
        """Grey popup with dark overlay behind it."""
        center = gray[int(h * 0.25):int(h * 0.75), int(w * 0.1):int(w * 0.9)]
        mean = center.mean()
        if not (110 < mean < 210):
            return False
        # Edges should be darker (overlay behind popup)
        left = gray[int(h * 0.3):int(h * 0.7), :int(w * 0.08)]
        right = gray[int(h * 0.3):int(h * 0.7), int(w * 0.92):]
        edge_mean = (left.mean() + right.mean()) / 2
        return mean - edge_mean > 40

    def _is_select_skill(self, hsv, h, w):
        """Detect Select Skill screen by green Reroll button color."""
        # The Reroll button is yellow-green in the left portion at ~76-83% height
        roi = hsv[int(h * 0.76):int(h * 0.83), :int(w * 0.40)]
        green = cv2.inRange(roi, np.array([25, 50, 50]), np.array([55, 255, 255]))
        pct = cv2.countNonZero(green) / max(roi.shape[0] * roi.shape[1], 1)
        return pct > 0.20

    def _is_dark_overlay(self, gray, h, w):
        """Dark semi-transparent overlay (Starting Info, etc.)."""
        center = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
        return center.mean() < 70 and center.std() > 20

    def _is_skill_choice(self, hsv, h):
        """Detect Skill Choice yellow banner (gameplay level-up)."""
        roi = hsv[int(h * 0.12):int(h * 0.25), :]
        yellow = cv2.inRange(roi, self.SKILL_YELLOW_LO, self.SKILL_YELLOW_HI)
        return cv2.countNonZero(yellow) / max(roi.shape[0] * roi.shape[1], 1) > 0.15

    # ---------------------------------------------------------------
    # Challenge list helpers
    # ---------------------------------------------------------------

    def _find_yellow_banners(self, hsv, h, w):
        """Find (y_start, y_end) of yellow horizontal bands (level name banners)."""
        yellow = cv2.inRange(hsv, self.YELLOW_LO, self.YELLOW_HI)
        row_sums = np.sum(yellow > 0, axis=1).astype(float)
        thresh = w * 0.30

        banners = []
        in_band = False
        start = 0
        for y in range(h):
            if row_sums[y] > thresh and not in_band:
                in_band = True
                start = y
            elif row_sums[y] <= thresh and in_band:
                in_band = False
                if 20 < y - start < 120:
                    banners.append((start, y))
        return banners

    def _click_hardest_uncompleted(self, hsv, h, w):
        """
        Find highest uncompleted level row, click rightmost unclaimed card.
        Higher levels are further down the list (scroll down = higher levels).
        On screen, the topmost banner is the lowest level, so iterate
        top-to-bottom and keep the LAST uncompleted row found.
        Returns True if clicked, False if all visible are completed.
        """
        banners = self._find_yellow_banners(hsv, h, w)
        card_w = w // 3
        card_h = int(h * 0.15)

        # Find all uncompleted rows, pick the last one (highest level on screen)
        best_click = None

        for b_start, b_end in banners:
            top = b_end + 5
            bot = min(top + card_h, h - 50)

            if bot >= h * 0.88 or bot <= top + 30:
                continue

            # Check each of the 3 cards for green "Claimed" overlay
            claimed = []
            for col in range(3):
                x1 = col * card_w + 10
                x2 = (col + 1) * card_w - 10
                roi = hsv[top:bot, max(0, x1):min(w, x2)]

                if roi.size == 0:
                    claimed.append(False)
                    continue

                green = cv2.inRange(roi, self.GREEN_LO, self.GREEN_HI)
                pct = cv2.countNonZero(green) / max(roi.shape[0] * roi.shape[1], 1)
                claimed.append(pct > 0.03)

            logger.debug("NAV: Banner y=%d-%d claimed=%s", b_start, b_end, claimed)

            if not all(claimed):
                # Pick rightmost unclaimed card (hardest difficulty)
                for col in reversed(range(3)):
                    if not claimed[col]:
                        cx = col * card_w + card_w // 2
                        cy = (top + bot) // 2
                        best_click = (col, cx, cy, claimed[:])
                        break

        if best_click:
            col, cx, cy, claimed = best_click
            logger.info("NAV: Clicking card %d at (%d, %d) [claimed=%s]",
                        col, cx, cy, claimed)
            self.controller.click(cx, cy)
            return True

        return False
