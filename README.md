# Survivor.io Automation Bot

Hardware-in-the-loop bot that plays [Survivor.io](https://www.survivorio.com/)
on an iPhone 15, controlled by an ASUS GX10 (DGX Spark) running Ubuntu ARM64.

**Three pillars:**
- **Vision** -- Captures gameplay frames via AirPlay screen mirroring
- **Control** -- Injects input via Bluetooth HID mouse emulation
- **Brain** -- FSM with OpenCV for game state detection and decision making

## Quick Start

```bash
# 1. Install system dependencies
sudo apt install bluez bluez-tools libdbus-1-dev libglib2.0-dev \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav

# 2. Set up Python environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Run in mock mode (no hardware needed)
python3 main.py --mock

# 4. Run for real (requires AirPlay + Bluetooth)
sudo python3 main.py
```

## AirPlay Setup (Vision Pipeline)

The bot captures iPhone gameplay via AirPlay screen mirroring using
[UxPlay](https://github.com/FDH2/UxPlay). UxPlay receives the AirPlay stream
and writes decoded frames as JPEG files to `/tmp/latest_frame.jpg`.

### Why AirPlay instead of HDMI?

The original plan used a UGREEN MS2109 HDMI capture card via `/dev/video0`.
This does not work on the GX10 due to a DGX/NVIDIA kernel issue -- the USB
side enumerates but the HDMI receiver chip never activates. All hardware is
confirmed working on macOS. The HDMI capture path is preserved in the code
(`--capture-mode hdmi`) for when the kernel issue is fixed.

### Prerequisites

1. **UxPlay 1.72+** built from source (the system package is too old):
   ```bash
   sudo apt install cmake libssl-dev libplist-dev libavahi-compat-libdnssd-dev \
       libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
   git clone https://github.com/FDH2/UxPlay.git
   cd UxPlay && mkdir build && cd build
   cmake .. && make -j$(nproc)
   sudo make install
   # Verify: /usr/local/bin/uxplay --help
   ```

2. **GStreamer plugins** for decoding and encoding:
   ```bash
   sudo apt install gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
       gstreamer1.0-plugins-bad gstreamer1.0-libav
   ```

3. **Avahi daemon** running (for mDNS/Bonjour discovery):
   ```bash
   sudo systemctl enable --now avahi-daemon
   ```

4. **Same WiFi network** for both iPhone and GX10.

### How It Works

1. The bot starts UxPlay automatically when run with `--capture-mode airplay`
   (the default).
2. UxPlay advertises itself as an AirPlay receiver on the local network.
3. On the iPhone, open Control Center and tap Screen Mirroring, then select
   the GX10.
4. UxPlay receives the H.264 AirPlay stream, decodes it with GStreamer, and
   writes each frame as a JPEG to `/tmp/latest_frame.jpg`.
5. The bot reads this file in a loop via `cv2.imread()` at ~30fps.

### Manual UxPlay Test

To test UxPlay independently:
```bash
/usr/local/bin/uxplay -vsync no -as 0 -avdec -vd avdec_h264 \
    -vc videoconvert \
    -vs "jpegenc ! multifilesink location=/tmp/latest_frame.jpg max-files=1"
```

Then mirror from iPhone. Verify frames are being written:
```bash
watch -n 0.5 'ls -la /tmp/latest_frame.jpg && identify /tmp/latest_frame.jpg'
```

### Troubleshooting

| Problem | Solution |
|---------|----------|
| iPhone doesn't see GX10 | Check both are on the same WiFi. Restart avahi: `sudo systemctl restart avahi-daemon` |
| UxPlay crashes on start | Install GStreamer plugins: `sudo apt install gstreamer1.0-libav gstreamer1.0-plugins-good` |
| Frames not updating | Check UxPlay is running: `pgrep -a uxplay`. Check iPhone is still mirroring. |
| High latency | Expected ~1 frame (~33ms). If worse, check WiFi signal strength. |
| Permission denied | UxPlay needs network access. Run the bot with `sudo` for Bluetooth. |

## Bluetooth Setup (Control Pipeline)

The GX10 emulates a Bluetooth HID mouse that pairs with the iPhone via
AssistiveTouch.

### Pairing Flow

1. Enable AssistiveTouch on iPhone:
   Settings > Accessibility > Touch > AssistiveTouch > ON
2. Run the bot (or `sudo python3 controller.py` for testing)
3. On iPhone: Settings > Bluetooth > pair with "GX10"
4. A mouse cursor appears on the iPhone screen
5. The bot can now send click, drag, and joystick commands

### Requirements

- `bluez` and `bluez-tools` installed
- Run as root (or with `CAP_NET_ADMIN` + `CAP_NET_RAW`)
- iPhone and GX10 must be within Bluetooth range

## Usage

```bash
# Default: AirPlay capture + Bluetooth control
sudo python3 main.py

# HDMI capture card (when kernel issue is fixed)
sudo python3 main.py --capture-mode hdmi

# Mock mode: no hardware needed, tests the full pipeline
python3 main.py --mock

# Custom tick rate (default: 30 fps)
python3 main.py --mock --tick-rate 10

# Test vision module standalone
python3 vision.py --mode airplay
python3 vision.py --mode mock --mock-image test_frame.jpg
```

## Project Structure

```
survivor.io/
    main.py              # Decision engine and main loop
    vision.py            # FrameGrabber: AirPlay / HDMI / mock capture
    controller.py        # Bluetooth HID mouse emulation via BlueZ
    requirements.txt     # Python dependencies
    ARCHITECTURE.md      # Detailed architecture documentation
    README.md            # This file
    docs/plans/          # Design documents
    test_*.jpg/png       # Test frames for development
```

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed component documentation.
