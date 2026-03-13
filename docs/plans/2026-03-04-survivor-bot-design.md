# Survivor.io Automation Bot - Design Document

**Date:** 2026-03-04
**Status:** Approved

## Overview

Hardware-in-the-loop automation bot for Survivor.io (iOS). The GX10 captures
gameplay frames via AirPlay screen mirroring (UxPlay), processes them with
OpenCV, and injects actions back to the iPhone as Bluetooth HID mouse events
via AssistiveTouch.

## Hardware Pipeline

```
iPhone 15 (Survivor.io) --AirPlay (WiFi)--> GX10 (UxPlay -> /tmp/latest_frame.jpg)
GX10 --Bluetooth HID Mouse--> iPhone 15 (AssistiveTouch)
```

**Note:** The original HDMI capture card pipeline (UGREEN MS2109 via
`/dev/video0`) does not work on the GX10 due to a DGX/NVIDIA kernel issue.
The HDMI code path is preserved in vision.py (`--capture-mode hdmi`) for when
the kernel issue is fixed.

## Architecture Decisions

**Vision:** AirPlay via UxPlay was selected over HDMI capture due to the GX10
kernel issue. UxPlay writes JPEG frames to `/tmp/latest_frame.jpg` which the
bot reads via `cv2.imread()`. ~1 frame of latency is acceptable for this game.

**Control:** Raw L2CAP Sockets + D-Bus was selected over the BlueZ Profile1
API. Rationale: better documented for HID, full control over report timing,
stdlib socket (no extra BT library).

## Components

### Vision (vision.py)
- `FrameGrabber` class with pluggable capture modes: `airplay`, `hdmi`, `mock`
- AirPlay mode (default): reads `/tmp/latest_frame.jpg` written by UxPlay
- HDMI mode: OpenCV VideoCapture from `/dev/videoX` (inactive, kernel issue)
- Mock mode: load static image for testing without hardware
- UxPlay subprocess management (start, health monitor, graceful shutdown)
- Frame preprocessing and game state detection (future)

### Controller (controller.py)
- BlueZ adapter config via D-Bus (discoverable, device class 0x002580, pairing agent)
- SDP record for HID mouse service
- L2CAP server on PSM 17 (control) and PSM 19 (interrupt)
- 3-byte HID reports: `[buttons, dx, dy]` (signed int8)
- Software cursor position tracker with delta calculation
- Methods: click(x,y), drag(x1,y1,x2,y2), joystick_start(dx,dy), joystick_stop()
- Large movements chunked into int8-sized steps (-127 to +127)

### Main Loop (main.py)
- Imports Vision and Controller
- While loop: capture frame -> process -> decide action -> send HID command
- Configurable tick rate

## Input Model

AssistiveTouch mouse mode. All inputs are relative (dx, dy) HID reports.

- **Discrete taps:** Calculate delta from tracked cursor position to target, send relative movements, click.
- **Joystick:** Move cursor to joystick center, button down, continuous relative deltas for direction, button up to stop.

## Dependencies

Python (pip): opencv-python, numpy, dbus-python
System (apt): bluez, bluez-tools, python3-dbus, libdbus-1-dev, libglib2.0-dev
