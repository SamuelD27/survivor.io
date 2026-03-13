"""Continuous frame capture from UxPlay. Saves a JPEG every ~0.5s to review/."""

import os
import sys
import time
import cv2

FRAME_PATH = "/tmp/latest_frame.jpg"
REVIEW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "review"))

os.makedirs(REVIEW_DIR, exist_ok=True)

print(f"Continuous capture started. Saving to {REVIEW_DIR}")
print("Waiting for /tmp/latest_frame.jpg to appear...")

count = 0
last_mtime = 0

while True:
    try:
        if not os.path.isfile(FRAME_PATH):
            time.sleep(0.5)
            continue

        mtime = os.path.getmtime(FRAME_PATH)
        if mtime == last_mtime:
            time.sleep(0.1)
            continue

        frame = cv2.imread(FRAME_PATH)
        if frame is None:
            time.sleep(0.1)
            continue

        last_mtime = mtime
        count += 1
        filename = f"frame_{count:04d}.jpg"
        filepath = os.path.join(REVIEW_DIR, filename)
        cv2.imwrite(filepath, frame)

        h, w = frame.shape[:2]
        print(f"[{count:4d}] {filename} | {w}x{h} | {time.strftime('%H:%M:%S')}")
        sys.stdout.flush()

        time.sleep(0.5)

    except KeyboardInterrupt:
        print(f"\nStopped. {count} frames captured.")
        break
