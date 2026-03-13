"""
vision.py - Frame Capture Module for Survivor.io Bot

Captures frames from one of three sources:
  - AirPlay: UxPlay mirrors iPhone screen, writes JPEG frames to disk
  - HDMI: Capture card via cv2.VideoCapture (currently broken on GX10 kernel)
  - Mock: Static image for testing without any hardware

The FrameGrabber class abstracts the capture source so the rest of the bot
only calls grab_frame() regardless of how frames are obtained.

Usage:
    # AirPlay mode (default) -- starts UxPlay, waits for iPhone to connect
    grabber = FrameGrabber(mode="airplay")

    # HDMI capture card (when kernel issue is fixed)
    grabber = FrameGrabber(mode="hdmi", device=0)

    # Mock mode for testing without hardware
    grabber = FrameGrabber(mode="mock", mock_image="test_frame.jpg")

    frame = grabber.grab_frame()  # Returns numpy array (H, W, 3) BGR uint8
    grabber.release()
"""

import logging
import os
import subprocess
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# UxPlay configuration
UXPLAY_BIN = "/usr/local/bin/uxplay"
AIRPLAY_FRAME_PATH = "/tmp/latest_frame.jpg"
UXPLAY_CMD = [
    UXPLAY_BIN,
    "-vsync", "no",
    "-as", "0",
    "-avdec",
    "-vd", "avdec_h264",
    "-vc", "videoconvert",
    "-vs", f"jpegenc ! multifilesink location={AIRPLAY_FRAME_PATH} max-files=1",
]


class FrameGrabber:
    """
    Captures frames from AirPlay, HDMI capture card, or a mock source.

    Modes:
        airplay: Reads /tmp/latest_frame.jpg written by UxPlay (AirPlay mirroring).
                 Manages the UxPlay subprocess lifecycle automatically.
        hdmi:    Opens /dev/videoX via cv2.VideoCapture (V4L2).
        mock:    Loads a static image from disk for testing.
    """

    def __init__(self, mode="airplay", device=0, mock_image="mock_frame.jpg"):
        """
        Args:
            mode: Capture mode -- "airplay", "hdmi", or "mock".
            device: Video device index for HDMI mode (default: 0 = /dev/video0).
            mock_image: Path to static image for mock mode.
        """
        self.mode = mode
        self.device = device
        self.mock_image = mock_image

        self._capture = None
        self._mock_frame = None
        self._uxplay_proc = None
        self._uxplay_owned = False  # True if we started UxPlay ourselves

        if mode == "airplay":
            self._init_airplay()
        elif mode == "hdmi":
            self._init_hdmi()
        elif mode == "mock":
            self._init_mock()
        else:
            raise ValueError(
                f"Unknown capture mode: {mode!r}. Use 'airplay', 'hdmi', or 'mock'."
            )

    # ------------------------------------------------------------------
    # AirPlay mode
    # ------------------------------------------------------------------

    def _init_airplay(self):
        """Start UxPlay (if not already running) and wait for frames."""
        logger.info("FrameGrabber: airplay mode, frame path=%s", AIRPLAY_FRAME_PATH)
        self._start_uxplay()
        self._wait_for_first_frame()

    def _start_uxplay(self):
        """Launch UxPlay as a subprocess, or reuse an existing instance."""
        # Check if UxPlay is already running
        try:
            result = subprocess.run(
                ["pgrep", "-x", "uxplay"],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                pid = result.stdout.strip().split("\n")[0]
                logger.info(
                    "FrameGrabber: UxPlay already running (PID %s), reusing", pid
                )
                return
        except FileNotFoundError:
            pass

        if not os.path.isfile(UXPLAY_BIN):
            raise RuntimeError(
                f"UxPlay not found at {UXPLAY_BIN}. "
                "Build from source: https://github.com/FDH2/UxPlay"
            )

        logger.info("FrameGrabber: starting UxPlay: %s", " ".join(UXPLAY_CMD))
        self._uxplay_proc = subprocess.Popen(
            UXPLAY_CMD,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._uxplay_owned = True
        logger.info("FrameGrabber: UxPlay started (PID %d)", self._uxplay_proc.pid)

    def _wait_for_first_frame(self, timeout=120):
        """
        Block until the first valid frame appears at AIRPLAY_FRAME_PATH.

        The iPhone must connect via AirPlay screen mirroring for frames to
        start flowing. This typically takes 5-15 seconds after mirroring
        is initiated on the phone.

        Args:
            timeout: Max seconds to wait (default: 120).

        Raises:
            RuntimeError: If UxPlay dies or no frame appears within timeout.
        """
        logger.info(
            "FrameGrabber: waiting for AirPlay connection (timeout=%ds)...", timeout
        )
        logger.info(
            "FrameGrabber: on iPhone, open Control Center and mirror to this device"
        )

        start = time.monotonic()
        while time.monotonic() - start < timeout:
            # Check if the frame file exists and is readable
            if os.path.isfile(AIRPLAY_FRAME_PATH):
                try:
                    frame = cv2.imread(AIRPLAY_FRAME_PATH)
                    if frame is not None:
                        logger.info(
                            "FrameGrabber: first frame received, shape=%s",
                            frame.shape,
                        )
                        return
                except Exception:
                    pass

            # Check UxPlay health
            if self._uxplay_proc and self._uxplay_proc.poll() is not None:
                raise RuntimeError(
                    f"UxPlay exited unexpectedly (code {self._uxplay_proc.returncode}). "
                    "Check that GStreamer plugins are installed."
                )

            time.sleep(0.5)

        raise RuntimeError(
            f"No AirPlay frame received within {timeout}s. "
            "Ensure iPhone and GX10 are on the same WiFi network, "
            "then mirror screen to this device."
        )

    def _grab_airplay(self):
        """Read the latest frame written by UxPlay."""
        frame = cv2.imread(AIRPLAY_FRAME_PATH)
        if frame is None:
            raise RuntimeError(
                f"Failed to read frame from {AIRPLAY_FRAME_PATH}. "
                "AirPlay connection may have dropped."
            )
        return frame

    # ------------------------------------------------------------------
    # HDMI capture card mode
    # ------------------------------------------------------------------

    def _init_hdmi(self):
        """Open the video capture device via V4L2."""
        logger.info("FrameGrabber: hdmi mode, device=%s", self.device)

        self._capture = cv2.VideoCapture(self.device)

        if not self._capture.isOpened():
            raise RuntimeError(
                f"Failed to open capture device '{self.device}'. "
                "Check that the HDMI capture card is connected (ls /dev/video*)."
            )

        width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        logger.info(
            "FrameGrabber: capture opened, %dx%d @ %.1f fps", width, height, fps
        )

    def _grab_hdmi(self):
        """Read a frame from the HDMI capture device."""
        ret, frame = self._capture.read()
        if not ret or frame is None:
            raise RuntimeError(
                "Failed to read frame from capture device. "
                "The HDMI signal may have been lost."
            )
        return frame

    # ------------------------------------------------------------------
    # Mock mode
    # ------------------------------------------------------------------

    def _init_mock(self):
        """Load a static image for testing."""
        logger.info("FrameGrabber: mock mode, image=%s", self.mock_image)

        self._mock_frame = cv2.imread(self.mock_image)

        if self._mock_frame is None:
            logger.warning(
                "Could not load '%s', generating placeholder frame", self.mock_image
            )
            self._mock_frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)
            cv2.putText(
                self._mock_frame,
                "MOCK MODE - No capture source",
                (500, 540),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.0,
                (0, 255, 0),
                3,
            )

        logger.info(
            "FrameGrabber: mock frame ready, shape=%s", self._mock_frame.shape
        )

    def _grab_mock(self):
        """Return a copy of the cached mock frame."""
        return self._mock_frame.copy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def grab_frame(self):
        """
        Capture a single frame from the configured source.

        Returns:
            numpy.ndarray: BGR image of shape (H, W, 3), dtype uint8.

        Raises:
            RuntimeError: If frame capture fails.
        """
        if self.mode == "airplay":
            return self._grab_airplay()
        elif self.mode == "hdmi":
            return self._grab_hdmi()
        else:
            return self._grab_mock()

    def check_health(self):
        """
        Check if the capture source is healthy.

        Returns:
            bool: True if the source appears to be working.
        """
        if self.mode == "airplay":
            if self._uxplay_proc and self._uxplay_proc.poll() is not None:
                logger.error(
                    "UxPlay process died (code %d)", self._uxplay_proc.returncode
                )
                return False
            try:
                age = time.time() - os.path.getmtime(AIRPLAY_FRAME_PATH)
                if age > 5.0:
                    logger.warning("AirPlay frame is %.1fs stale", age)
                    return False
            except FileNotFoundError:
                return False
            return True
        elif self.mode == "hdmi":
            return self._capture is not None and self._capture.isOpened()
        else:
            return self._mock_frame is not None

    def release(self):
        """Release all resources. Stops UxPlay if we started it."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            logger.info("FrameGrabber: capture device released")

        self._stop_uxplay()
        self._mock_frame = None

    def _stop_uxplay(self):
        """Stop the UxPlay subprocess if we own it."""
        if self._uxplay_proc is not None and self._uxplay_owned:
            logger.info(
                "FrameGrabber: stopping UxPlay (PID %d)", self._uxplay_proc.pid
            )
            self._uxplay_proc.terminate()
            try:
                self._uxplay_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning("UxPlay did not terminate gracefully, sending SIGKILL")
                self._uxplay_proc.kill()
                self._uxplay_proc.wait()
            self._uxplay_proc = None
            logger.info("FrameGrabber: UxPlay stopped")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False


# Backward compatibility alias
Vision = FrameGrabber


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Test the FrameGrabber")
    parser.add_argument(
        "--mode", choices=["airplay", "hdmi", "mock"], default="mock",
        help="Capture mode to test (default: mock)",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mock-image", type=str, default="test_frame.jpg")
    test_args = parser.parse_args()

    logger.info("--- Testing FrameGrabber (mode=%s) ---", test_args.mode)

    with FrameGrabber(
        mode=test_args.mode,
        device=test_args.device,
        mock_image=test_args.mock_image,
    ) as grabber:
        frame = grabber.grab_frame()
        logger.info("Got frame: shape=%s, dtype=%s", frame.shape, frame.dtype)
        logger.info("Health check: %s", grabber.check_health())

        # Save a test output
        out_path = "/tmp/framegrabber_test.jpg"
        cv2.imwrite(out_path, frame)
        logger.info("Saved test frame to %s", out_path)

    logger.info("--- Test complete ---")
