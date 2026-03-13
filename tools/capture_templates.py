"""
tools/capture_templates.py - Template Capture Tool for Survivor.io Bot

Reads live UxPlay frames from /tmp/latest_frame.jpg and saves full-resolution
snapshots on demand. Designed for headless SSH usage -- no GUI.

Usage (over SSH):
    python3 tools/capture_templates.py

Controls:
    Enter  -- capture and save a snapshot
    q      -- quit
"""

import os
import sys
import time
import cv2

FRAME_PATH = "/tmp/latest_frame.jpg"
REVIEW_DIR = os.path.join(os.path.dirname(__file__), "..", "review")
REVIEW_DIR = os.path.abspath(REVIEW_DIR)


def read_frame():
    """Read the latest AirPlay frame from disk."""
    frame = cv2.imread(FRAME_PATH)
    if frame is None:
        return None
    return frame


def main():
    os.makedirs(REVIEW_DIR, exist_ok=True)

    print("=== Survivor.io Template Capture Tool ===")
    print(f"Reading frames from: {FRAME_PATH}")
    print(f"Saving snapshots to: {REVIEW_DIR}")
    print()
    print("Controls:")
    print("  Enter  -- capture snapshot")
    print("  q      -- quit")
    print()

    # Verify frames are flowing
    frame = read_frame()
    if frame is None:
        print(f"ERROR: Cannot read {FRAME_PATH}")
        print("Make sure UxPlay is running and iPhone is mirroring.")
        sys.exit(1)

    print(f"Frame OK: shape={frame.shape}, dtype={frame.dtype}")
    print(f"File size: {os.path.getsize(FRAME_PATH)} bytes")
    print(f"File mtime: {time.ctime(os.path.getmtime(FRAME_PATH))}")
    print()

    capture_count = 0

    while True:
        try:
            user_input = input("[Enter=capture, q=quit] > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input == "q":
            print("Exiting.")
            break

        # Capture the current frame
        frame = read_frame()
        if frame is None:
            print("WARNING: Failed to read frame. Is UxPlay still running?")
            continue

        capture_count += 1
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"capture_{timestamp}_{capture_count:03d}.jpg"
        filepath = os.path.join(REVIEW_DIR, filename)

        cv2.imwrite(filepath, frame)
        file_size = os.path.getsize(filepath)
        h, w = frame.shape[:2]

        print(f"  Saved: {filename}")
        print(f"  Shape: {w}x{h}, Size: {file_size} bytes")
        print(f"  Mtime: {time.ctime(os.path.getmtime(FRAME_PATH))}")
        print()
        print(f"  scp samsam@192.168.1.17:~/survivor.io/review/{filename} ~/Desktop/")
        print()


if __name__ == "__main__":
    main()
