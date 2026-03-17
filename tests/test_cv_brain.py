import cv2
import pytest
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCVBrainDetectScreen:
    """Test screen type detection from full-frame screenshots."""

    def setup_method(self):
        from cv_brain import CVBrain
        self.brain = CVBrain()

    def test_detects_skill_choice_screen(self):
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/skill_choice.jpg"))
        assert frame is not None
        result = self.brain.detect_screen_type(frame)
        assert result == "skill_choice"

    def test_detects_lucky_train_screen(self):
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/lucky_train.jpg"))
        assert frame is not None
        result = self.brain.detect_screen_type(frame)
        assert result == "lucky_train"

    def test_unknown_screen(self):
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/home_screen.jpg"))
        assert frame is not None
        result = self.brain.detect_screen_type(frame)
        assert result == "unknown"


class TestCVBrainSkillMatching:
    """Test skill card template matching and priority selection."""

    def setup_method(self):
        from cv_brain import CVBrain
        self.brain = CVBrain()

    def test_matches_known_skill_on_skill_choice_frame(self):
        """The skill_choice.jpg contains Havoc and Funnel Gun -- both tier 3."""
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/skill_choice.jpg"))
        coords = self.brain.pick_best_skill(frame)
        assert coords is not None
        x, y = coords
        # Should click somewhere in the card area (x: 0-498, y: 300-700)
        assert 0 < x < 498
        assert 300 < y < 700

    def test_returns_none_on_non_skill_frame(self):
        """Lucky train frame should not match any skill templates."""
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/lucky_train.jpg"))
        coords = self.brain.pick_best_skill(frame)
        assert coords is None

    def test_skill_tiers_are_complete(self):
        """Every loaded skill template must have a tier assigned."""
        from cv_brain import SKILL_TIERS
        for name in self.brain._skills:
            assert name in SKILL_TIERS, f"{name} missing from SKILL_TIERS"


class MockController:
    """Records click calls for testing."""
    def __init__(self):
        self.clicks = []

    def click(self, x, y):
        self.clicks.append((x, y))


class TestCVBrainHandleStaticScreen:
    """Test the full handle_static_screen dispatch."""

    def setup_method(self):
        from cv_brain import CVBrain
        self.brain = CVBrain()
        self.ctrl = MockController()

    def test_skill_choice_clicks_a_card(self):
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/skill_choice.jpg"))
        self.brain.handle_static_screen(frame, self.ctrl)
        assert len(self.ctrl.clicks) == 1
        x, y = self.ctrl.clicks[0]
        assert 0 < x < 498
        assert 300 < y < 700

    def test_lucky_train_clicks_next(self):
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/lucky_train.jpg"))
        self.brain.handle_static_screen(frame, self.ctrl)
        assert len(self.ctrl.clicks) == 1
        x, y = self.ctrl.clicks[0]
        # Next button is centered, ~79% down
        assert 200 < x < 300
        assert 800 < y < 900

    def test_unknown_screen_taps_center(self):
        frame = cv2.imread(os.path.join(BASE_DIR, "ref_images/ui/home_screen.jpg"))
        self.brain.handle_static_screen(frame, self.ctrl)
        assert len(self.ctrl.clicks) == 1
        x, y = self.ctrl.clicks[0]
        assert x == 249  # 498 // 2
        assert y == 540  # 1080 // 2
