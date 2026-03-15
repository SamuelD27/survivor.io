# Survivor.io Automation Bot - Architecture

## System Overview

A hardware-in-the-loop bot that plays Survivor.io on an iPhone by capturing
gameplay video and injecting actions via Bluetooth HID mouse emulation.

### Vision Pipeline

The bot supports two capture methods, selectable via `--capture-mode`:

**AirPlay (default, working):** The iPhone mirrors its screen to the GX10 over
WiFi using AirPlay. UxPlay receives the stream and writes JPEG frames to disk.
The bot reads `/tmp/latest_frame.jpg` in a loop via `cv2.imread()`.

**HDMI (broken on GX10):** The UGREEN MS2109 capture card is connected via the
Dell dock. The USB side enumerates but the HDMI receiver never activates due to
a DGX/NVIDIA kernel issue. This mode is preserved for when the kernel issue is
fixed. All hardware is confirmed working on macOS.

```
AirPlay Pipeline (active):

+---------------------+      AirPlay (WiFi)     +------------------------+
|   iPhone 15         | -----------------------> |   GX10 (Ubuntu ARM64)  |
|   (Survivor.io)     |    screen mirroring      |                        |
|                     |                          |   UxPlay (uxplay)      |
|   AssistiveTouch ON |                          |     -> GStreamer decode |
+---------------------+                          |     -> jpegenc         |
        ^                                        |     -> /tmp/latest_    |
        |              Bluetooth HID             |        frame.jpg       |
        +--------------------------------------- |                        |
                     (mouse reports)              |   main.py              |
                                                  |     |                  |
                                                  |     v                  |
                                                  |   vision.py            |
                                                  |     FrameGrabber       |
                                                  |     cv2.imread()       |
                                                  |     |                  |
                                                  |     v                  |
                                                  |   controller.py        |
                                                  |     BlueZ / L2CAP HID  |
                                                  +------------------------+

HDMI Pipeline (inactive, kernel issue):

+---------------------+       HDMI               +------------------------+
|   iPhone 15         | ---Dell Dock---> Capture  |   GX10                 |
|   (Survivor.io)     |                 Card      |   /dev/video0          |
|                     |                 (USB)---> |   cv2.VideoCapture     |
+---------------------+                          +------------------------+
```

## Component 1: Vision (`vision.py`)

The `FrameGrabber` class abstracts the capture source behind a unified API.

### Modes

| Mode | Source | Config flag |
|------|--------|-------------|
| `airplay` | UxPlay JPEG on disk | `--capture-mode airplay` (default) |
| `hdmi` | `/dev/videoX` via V4L2 | `--capture-mode hdmi` |
| `mock` | Static image file | `--mock` |

### AirPlay Mode Details
- UxPlay 1.72 (built from source at `/usr/local/bin/uxplay`)
- Receives H.264 AirPlay stream, decodes via GStreamer `avdec_h264`
- Encodes each frame as JPEG and writes to `/tmp/latest_frame.jpg`
- ~30fps, ~107KB per frame, 1920x1080
- ~1 frame of latency (acceptable for this game)
- FrameGrabber starts UxPlay automatically if not already running
- Health monitoring: checks process liveness and frame freshness

### Public API
- `grab_frame()` -> numpy.ndarray (H, W, 3) BGR uint8
- `check_health()` -> bool
- `release()` -- stops UxPlay (if we started it), frees resources

## Component 2: Controller (`controller.py`)

Emulates a Bluetooth HID mouse that the iPhone pairs with via AssistiveTouch.

### Bluetooth Stack
- **Adapter config (D-Bus):** Set discoverable, device class `0x002580`
  (peripheral/mouse), register NoInputNoOutput pairing agent
- **SDP record:** HID service descriptor for a 3-button relative mouse
- **L2CAP channels:** PSM 17 (HID Control) and PSM 19 (HID Interrupt)
- **HID report format:** 3 bytes -- `[buttons, dx, dy]`
  - `buttons`: bit 0 = left, bit 1 = right, bit 2 = middle
  - `dx`, `dy`: signed int8 (-127 to +127), relative movement

### Cursor Position Tracker
The controller maintains a software-tracked cursor position `(cx, cy)` because
HID mouse reports are relative-only. Every delta sent updates the tracker.

To move the cursor to an absolute position `(tx, ty)`:
1. Compute `(dx, dy) = (tx - cx, ty - cy)`
2. Chunk into int8-sized steps (max 127 per report)
3. Send each step as a HID report, updating `(cx, cy)` after each

### Input Methods
- `click(x, y)` -- Move cursor to (x, y) via deltas, send button down + up
- `drag(x1, y1, x2, y2)` -- Move to start, button down, move to end, button up
- `joystick_start(dx, dy)` -- Move to joystick center, button down, send
  continuous relative deltas in the desired direction
- `joystick_stop()` -- Release button (button up)

### Pairing Flow
1. Run `controller.py` setup (adapter discoverable, agent registered)
2. On iPhone: Settings > Bluetooth > pair with GX10
3. iPhone sees GX10 as a mouse; AssistiveTouch cursor appears
4. L2CAP channels established; bot can now send HID reports

## Component 3: Brain (`main.py`, `frame_diff.py`, `playback.py`)

The decision engine uses two modes based on frame comparison:

### State Detection (`frame_diff.py`)
- Compares consecutive frames using mean absolute pixel difference
- If frames match (diff < threshold) for N consecutive ticks -> **static**
- If frames differ -> **dynamic**
- Threshold of ~3.0 handles JPEG compression artifacts from AirPlay

### Static Screen Handler (Qwen3-VL)
- Activated when screen is static (overlays, popups, skill choice, chests)
- Qwen VL reads the screen, identifies buttons/cards, returns click coordinates
- Single unified prompt handles all static screen types
- Cooldown between calls to avoid hammering the model

### Dynamic Screen Handler (`playback.py`)
- Activated when screen is changing (menus transitioning, gameplay)
- Executes hardcoded action sequences from JSON files (`sequences/`)
- Two phases: `menu` (navigate to gameplay) and `gameplay` (joystick pattern)
- Gameplay phase loops a circular movement pattern indefinitely
- Pauses automatically when a static screen is detected (Qwen takes over)
- Resumes when screen becomes dynamic again

### Sequence Format (`sequences/*.json`)
- Actions: `click(x,y)`, `drag(x1,y1,x2,y2)`, `joystick(dx,dy,duration)`, `wait(duration)`
- Phases can be looping (gameplay) or one-shot (menu navigation)
- Coordinates are in frame pixels (1080x1920 portrait)

### Loop Structure
```
while running:
    frame = vision.grab_frame()
    screen_state = diff_detector.update(frame)   # "static" or "dynamic"

    if screen_state == "static":
        player.stop(controller)                    # pause playback
        handle_static_screen(frame, controller, brain)  # Qwen decides
        diff_detector.reset()                      # expect change after click
    else:
        player.tick(controller)                    # run next playback action
```

### Features
- Configurable tick rate (default: 10 ticks/sec)
- Periodic health checks on capture source
- Graceful shutdown (Ctrl+C) -- kills UxPlay, closes BT sockets
- `--mock` mode for testing without any hardware
- `--no-model` mode for playback-only (no Qwen, taps center on static screens)

## System Dependencies

### Python (pip, inside venv)
- `opencv-python` -- image processing and frame reading
- `numpy` -- array operations
- `dbus-python` -- D-Bus interaction with BlueZ

### System (apt)
- `bluez` -- Bluetooth protocol stack
- `bluez-tools` -- CLI utilities (sdptool, bluetoothctl)
- `libdbus-1-dev` -- D-Bus C library (build dep for dbus-python)
- `libglib2.0-dev` -- GLib (build dep for dbus-python)
- `gstreamer1.0-plugins-base`, `gstreamer1.0-plugins-good`,
  `gstreamer1.0-libav` -- GStreamer plugins for UxPlay
- UxPlay 1.72+ (built from source)

### No additional Bluetooth library needed
Python's stdlib `socket` module supports `AF_BLUETOOTH` and `BTPROTO_L2CAP`
natively on Linux. No `pybluez` or `PyGObject` required.
