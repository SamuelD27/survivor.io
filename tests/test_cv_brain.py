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
