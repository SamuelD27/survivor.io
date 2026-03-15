"""
frame_diff.py - Static/dynamic screen classifier using consecutive frame comparison.

Compares adjacent video frames via mean absolute difference to decide if the game
screen is static (menu/popup awaiting Qwen VL decision) or dynamic (gameplay/transition).
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameDiffDetector:
    """Classify game screen as 'static' or 'dynamic' based on frame-to-frame diff.

    Args:
        threshold: Max mean absolute difference per pixel to consider frames matching.
            Default 3.0 accommodates JPEG compression artifacts from AirPlay.
        static_after: Number of consecutive matching frames required before declaring
            the screen static.
    """

    def __init__(self, threshold: float = 3.0, static_after: int = 5) -> None:
        self.threshold = threshold
        self.static_after = static_after
        self._prev_frame: np.ndarray | None = None
        self._match_count: int = 0

    def update(self, frame: np.ndarray) -> str:
        """Feed a BGR frame and return the current screen classification.

        Args:
            frame: BGR uint8 array of shape (H, W, 3).

        Returns:
            'static' if static_after consecutive matching frames have been observed,
            'dynamic' otherwise.
        """
        if self._prev_frame is None:
            logger.debug("FrameDiffDetector: first frame, returning dynamic")
            self._prev_frame = frame.copy()
            return "dynamic"

        diff = cv2.absdiff(frame, self._prev_frame)
        mean_diff = float(diff.mean())
        logger.debug("FrameDiffDetector: mean_diff=%.4f threshold=%.4f", mean_diff, self.threshold)

        if mean_diff < self.threshold:
            self._match_count += 1
        else:
            self._match_count = 0

        self._prev_frame = frame.copy()

        if self._match_count >= self.static_after:
            logger.debug(
                "FrameDiffDetector: static (match_count=%d)", self._match_count
            )
            return "static"

        logger.debug(
            "FrameDiffDetector: dynamic (match_count=%d)", self._match_count
        )
        return "dynamic"

    def reset(self) -> None:
        """Clear state after acting on a static screen.

        Call this after Qwen VL has read and acted on a static screen so the detector
        waits for the resulting screen change before declaring static again.
        """
        logger.debug("FrameDiffDetector: reset")
        self._prev_frame = None
        self._match_count = 0
