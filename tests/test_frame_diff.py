"""Tests for FrameDiffDetector."""

import numpy as np
import pytest

from frame_diff import FrameDiffDetector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_frame(value: int = 128, shape: tuple = (1920, 1080, 3)) -> np.ndarray:
    """Create a uniform BGR frame filled with *value*."""
    return np.full(shape, value, dtype=np.uint8)


def _add_noise(frame: np.ndarray, amount: int = 1, seed: int | None = None) -> np.ndarray:
    """Return a copy of *frame* with random noise in [-amount, amount+1).

    Args:
        frame: Input BGR uint8 array.
        amount: Half-range of uniform noise.
        seed: Optional RNG seed for reproducibility. None means unseeded (different
            each call), which is needed when testing that consecutive noisy frames
            have high inter-frame diff.
    """
    rng = np.random.default_rng(seed=seed)
    noise = rng.integers(-amount, amount + 1, size=frame.shape, dtype=np.int16)
    noisy = frame.astype(np.int16) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_first_frame_returns_dynamic():
    """First frame has no previous to compare against — must return dynamic."""
    det = FrameDiffDetector()
    frame = _make_frame(128)
    assert det.update(frame) == "dynamic"


def test_identical_frames_become_static():
    """Feeding the same frame static_after times should eventually return static."""
    static_after = 5
    det = FrameDiffDetector(threshold=3.0, static_after=static_after)
    frame = _make_frame(128)

    # First call: dynamic (no previous frame to compare)
    result = det.update(frame)
    assert result == "dynamic"

    # Feed static_after more identical frames.
    # match_count increments on each call; becomes static when match_count >= static_after.
    for i in range(static_after):
        result = det.update(frame)
        if i == static_after - 1:
            # match_count has now reached static_after
            assert result == "static", f"Expected static on iteration {i}"
        else:
            assert result == "dynamic", f"Expected dynamic on iteration {i}"


def test_jpeg_noise_still_static():
    """Small per-pixel noise (amount=2) below threshold=5 should still classify as static.

    Each noisy frame is compared against the *previous* noisy frame, not the base.
    The expected inter-frame diff for uniform noise of ±2 is ~2 intensity units on
    average, well below threshold=5.
    """
    static_after = 3
    det = FrameDiffDetector(threshold=5.0, static_after=static_after)
    base = _make_frame(128)

    # First frame (base)
    det.update(base)

    # Feed noisy variants with distinct seeds so frames differ slightly from each other
    for seed in range(static_after):
        noisy = _add_noise(base, amount=2, seed=seed)
        result = det.update(noisy)

    assert result == "static"


def test_changing_frames_stay_dynamic():
    """Significantly different frames should keep match_count at 0 → always dynamic."""
    det = FrameDiffDetector(threshold=3.0, static_after=5)

    values = [0, 128, 255, 64, 200, 10, 180]
    prev_result = det.update(_make_frame(values[0]))
    assert prev_result == "dynamic"

    for val in values[1:]:
        result = det.update(_make_frame(val))
        assert result == "dynamic", f"Expected dynamic for frame value={val}"


def test_static_resets_on_change():
    """Once static, a large frame change should reset match_count back to dynamic."""
    static_after = 3
    det = FrameDiffDetector(threshold=3.0, static_after=static_after)
    frame_a = _make_frame(50)

    # Drive to static
    det.update(frame_a)  # first → dynamic
    for _ in range(static_after):
        result = det.update(frame_a)
    assert result == "static"

    # Now feed a drastically different frame
    frame_b = _make_frame(200)
    result = det.update(frame_b)
    assert result == "dynamic"


def test_custom_threshold():
    """Noise above threshold should count as different frames (stay dynamic).

    With threshold=1.0 and amount=20, the mean absolute difference between
    consecutive randomly-noised frames will be well above 1.0, so the detector
    should keep resetting match_count and remain dynamic.
    """
    det = FrameDiffDetector(threshold=1.0, static_after=3)
    base = _make_frame(128)

    det.update(base)  # first frame

    # Use large noise (amount=20) and distinct seeds so each consecutive pair of
    # frames has a high inter-frame diff, far above threshold=1.0.
    for seed in range(5):
        noisy = _add_noise(base, amount=20, seed=seed)
        result = det.update(noisy)

    assert result == "dynamic"
