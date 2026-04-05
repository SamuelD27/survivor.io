# Survivor.io Automation Bot

Hardware-in-the-loop bot that plays [Survivor.io](https://www.survivorio.com/)
on an iPhone 15, controlled by an NVIDIA DGX Spark (GX10) running Ubuntu ARM64.

The bot captures the iPhone screen via AirPlay, analyzes frames with OpenCV
template matching, and injects input through Bluetooth HID mouse emulation --
no jailbreak, no app modification, pure external control.

## How It Works

```
+---------------------+      AirPlay (WiFi)      +---------------------------+
|   iPhone 15         | ----------------------->  |   GX10 (DGX Spark)        |
|   Survivor.io       |    screen mirroring       |                           |
|   AssistiveTouch ON |                           |   UxPlay -> JPEG frames   |
+---------------------+                           |        |                  |
        ^                                          |   FrameGrabber (vision)   |
        |              Bluetooth HID               |        |                  |
        +----------------------------------------- |   FrameDiff -> CVBrain    |
                     (mouse reports)                |        |                  |
                                                    |   BluetoothMouseCtrl     |
                                                    +---------------------------+
```

**Three pillars:**
- **Vision** -- AirPlay screen mirroring via UxPlay, decoded to JPEG frames at ~30fps
- **Brain** -- Frame differencing (static/dynamic classification) + OpenCV template matching (screen detection, skill selection)
- **Control** -- Bluetooth HID mouse emulation over raw L2CAP sockets

## Game Loop

The bot runs a tight loop (~10 ticks/sec) with two branches:

1. **Static screen detected** (menus, popups, skill choice): CVBrain identifies
   the screen type via banner template matching, then executes the appropriate
   action (pick a skill, dismiss a popup, click Next).

2. **Dynamic screen** (gameplay): The bot steers toward XP gems using HSV color
   detection. When no XP is visible, it patrols the arena through predefined
   waypoints. Boss phases trigger tight dodging near center.

```
Frame captured
    |
    v
FrameDiffDetector -- "static" or "dynamic"?
    |                        |
    v                        v
[STATIC]                 [DYNAMIC]
  CVBrain.detect_screen()   Quick banner check (animated popups)
    |                        |
    +-- skill_choice ---+    +-- popup found --> handle it
    +-- lucky_train  ---+    +-- no popup -----> gameplay movement
    +-- victory      ---+                          |
    +-- unknown (tap) --+                     XP detected? --> steer toward XP
                                              No XP? -------> patrol waypoints
                                              Boss time? ----> tight dodges
```

## Skill Selection Strategy

The bot uses a two-phase priority system for choosing skills:

### Phase 1: Drone Seeking (until both drones acquired)

| Priority | Action | Details |
|----------|--------|---------|
| 1 | Secure Drones | Type-A and Type-B drones are the highest priority |
| 2 | Upgrade Owned | Havoc > Starforge > Drone > Funnel Gun |
| 3 | Top Passives | Ammo Thruster, Battery, Fuel, Energy Drink (new only) |
| 4 | Conditional Weapons | Lightning > Drill (only if weapon slots allow) |
| 5 | Refresh | Burn all refreshes looking for drones |

### Phase 2: Classic (both drones secured)

| Priority | Action | Details |
|----------|--------|---------|
| 1 | Drill Synergy | If Drill owned, take Ammo Thruster |
| 2 | Missing Passives | Fill gaps in top passives |
| 3 | Upgrades | Weapons first, then passives, sorted by tier |
| 4 | New Skills | Best available by tier |
| 5 | Fallback | Leftmost card (conserve refreshes) |

### Blacklists

- **Always blacklisted**: Molotov, Boomerang, Brick, Durian, RPG, Laser, Whistling Arrow
- **Phase 1 only blacklisted** (OK in Phase 2): Soccer, Laser, RPG, Whistling Arrow

### Default Starting Skills

The bot assumes these 3 weapon slots are pre-filled (equipped before the run):
Havoc, Starforge, Funnel Gun (3/6 weapon slots used).

## Template Matching

CVBrain uses OpenCV `TM_CCOEFF_NORMED` for structural similarity matching:

- **Color pass**: BGR template matching on the card region
- **Grayscale pass**: Handles lighting/color shifts from AirPlay compression
- **Multi-scale**: 95%, 100%, 105% of template size for robustness
- **Multiple variants**: Each skill can have multiple template images (e.g. `wep_drill.jpg`, `wep_drill_v3.jpg`) captured under different conditions

**Thresholds:**
| Context | Threshold |
|---------|-----------|
| Skill cards | 0.80 |
| Drone detection (Phase 1) | 0.90 (stricter to avoid false matches) |
| Screen banners | 0.85 |
| Refresh button | 0.70 (can be obscured by particles) |

## XP Vacuum System

During gameplay, the bot detects XP gems via HSV color segmentation:

- **Green XP**: H 35-85, S 60-255, V 100-255
- **Blue XP**: H 85-135, S 60-255, V 100-255
- **Filtering**: Contour area 3-80px (rejects weapon effects like laser beams at 200+px)
- **Steering**: Computes center-of-mass of XP mask, calculates direction vector from player position

When no XP is detected, the `ArenaTracker` guides the character through 10 patrol
waypoints covering the full arena (center, corners, edges, back to center).

## Bluetooth HID Controller

The bot emulates a standard Bluetooth mouse via BlueZ + raw L2CAP sockets.

### Protocol

- **Device class**: `0x002580` (peripheral/mouse)
- **Channels**: PSM 17 (HID Control) + PSM 19 (HID Interrupt)
- **Report format**: 3 bytes `[buttons, dx, dy]` -- signed int8 relative deltas
- **Pairing**: NoInputNoOutput agent (auto-accept)

### Click Protocol (iOS-specific)

iOS AssistiveTouch requires idle reports before a button press to register a tap:

```
corner_reset()              # Drive cursor to known (0,0) position
move_to(target_x, target_y) # Chunked int8 deltas to target
send_report(0x00, 0, 0)     # Idle report (no buttons, no movement)
send_report(0x00, 0, 0)     # Second idle report
sleep(0.1)                  # Settle time
send_report(0x01, 0, 0)     # Left button down (no movement!)
sleep(0.2)                  # Hold duration
send_report(0x00, 0, 0)     # Release
```

### Coordinate System

HID mouse reports are relative-only, so the controller maintains a software cursor
tracker. To click at absolute frame coordinates:

1. **Corner reset**: Send large negative deltas to pin cursor at (0, 0)
2. **Scale**: Frame pixels -> iOS screen points -> HID cursor units
   - Tracking factors: X=2.89, Y=2.31 (empirically measured at below-medium AssistiveTouch speed)
3. **Move**: Chunked deltas (max 127 per report) to reach target
4. **Click**: Idle-settle-press-hold-release sequence

## Vision Pipeline

### AirPlay Mode (default, active)

1. Bot starts UxPlay subprocess automatically
2. iPhone mirrors screen via AirPlay over WiFi
3. UxPlay decodes H.264 stream via GStreamer (`avdec_h264`)
4. Each frame written as JPEG to `/tmp/latest_frame.jpg` (overwritten continuously)
5. `FrameGrabber.grab_frame()` reads via `cv2.imread()` -> BGR numpy array (1080x1920)

### HDMI Mode (broken on GX10)

UGREEN MS2109 capture card via USB -- HDMI receiver never activates due to
DGX/NVIDIA kernel issue. Code path preserved (`--capture-mode hdmi`) for when
the kernel is fixed.

### Mock Mode

Reads a static image file for testing without hardware. No sudo required.

## Project Structure

```
survivor.io/
|
|-- main.py                  # Production entry point: FSM + CV/Qwen brain
|-- v1_test.py               # v1: basic circle movement + CV skill selection
|-- v2_test.py               # v2: XP seeking + arena patrol + post-victory loop
|-- v3_test.py               # v3: Qwen3-VL vision brain experiment
|
|-- vision.py                # FrameGrabber: AirPlay / HDMI / mock capture
|-- controller.py            # BluetoothMouseController: HID mouse via BlueZ
|-- cv_brain.py              # CVBrain: OpenCV template matching + skill selection
|-- frame_diff.py            # FrameDiffDetector: static/dynamic classification
|-- playback.py              # SequencePlayer: JSON-driven action sequences
|-- debug_session.py         # Interactive debug REPL for live testing
|
|-- ref_images/
|   |-- banners/             # Screen type detection templates
|   |   |-- skill_choice_banner.jpg
|   |   |-- lucky_train_banner.jpg
|   |   +-- victory_banner.jpg
|   |
|   |-- skills/              # Skill card templates (~34 images, 16 skills)
|   |   |-- wep_drone_a.jpg          # Twinborn Type-A Drone (black)
|   |   |-- wep_drone_a_v3.jpg       # Variant capture
|   |   |-- wep_drone_b.jpg          # Twinborn Type-B Drone (white/red)
|   |   |-- wep_drone_b_v2/v3/v4.jpg # Multiple variants
|   |   |-- wep_havoc.jpg            # Havoc weapon
|   |   |-- wep_lightning.jpg         # Lightning weapon
|   |   |-- wep_drill.jpg            # Drill weapon
|   |   |-- wep_soccer.jpg           # Soccer Ball
|   |   |-- wep_funnel_gun.jpg       # Funnel Gun
|   |   |-- wep_starforge.jpg        # Starforge
|   |   |-- wep_durian.jpg           # Durian (blacklisted)
|   |   |-- pass_battery.jpg         # Battery passive
|   |   |-- pass_fuel.jpg            # Fuel passive
|   |   |-- pass_ammo_thruster.jpg   # Ammo Thruster passive
|   |   |-- pass_energy_drink.jpg    # Energy Drink passive
|   |   |-- pass_armor.jpg           # Armor passive
|   |   |-- pass_atk.jpg             # ATK passive
|   |   |-- pass_shoes.jpg           # Shoes passive
|   |   +-- *_v3.jpg                 # High-quality v3 variants for all skills
|   |
|   |-- ui/                  # UI element templates
|   |   +-- refresh_button.jpg
|   |
|   +-- gameplay/            # Gameplay element refs (future use)
|
|-- sequences/               # JSON action sequences for playback.py
|   +-- default.json         # Menu navigation + gameplay joystick patterns
|
|-- docs/
|   |-- debug-calibration-notes.md   # Tracking factor measurement sessions
|   +-- plans/                       # Design documents
|
|-- ARCHITECTURE.md          # Detailed component architecture
|-- requirements.txt         # Python dependencies
+-- .gitignore
```

### Template Naming Convention

Skill templates follow the pattern `{type}_{name}[_v{N}].jpg`:

- `wep_*` -- Weapon skills (occupy weapon slots, max 6)
- `pass_*` -- Passive skills (no slot limit)
- `_v2`, `_v3`, `_v4` -- Variant captures under different lighting/game states
- All variants of a skill map to the same base name for matching

## Prerequisites

### System Dependencies

```bash
sudo apt install bluez bluez-tools libdbus-1-dev libglib2.0-dev \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad gstreamer1.0-libav
```

### UxPlay (from source)

```bash
sudo apt install cmake libssl-dev libplist-dev libavahi-compat-libdnssd-dev \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev
git clone https://github.com/FDH2/UxPlay.git
cd UxPlay && mkdir build && cd build
cmake .. && make -j$(nproc)
sudo make install
```

### Python Environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### iPhone Setup

1. **AssistiveTouch**: Settings > Accessibility > Touch > AssistiveTouch > ON
2. **Tracking speed**: Set to below-medium (calibrated for X=2.89, Y=2.31 factors)
3. **Same WiFi** as GX10 for AirPlay

## Usage

```bash
# Full run: AirPlay + Bluetooth (requires sudo for L2CAP sockets)
sudo venv/bin/python v2_test.py

# Production entry point (supports --use-qwen for LLM-based vision)
sudo python3 main.py

# Mock mode: no hardware, tests the full decision pipeline
python3 main.py --mock

# Skip menu navigation (game already in progress)
sudo venv/bin/python v2_test.py --skip-menu

# Debug logging
sudo venv/bin/python v2_test.py --log-level DEBUG
```

### Startup Sequence

1. Bot starts UxPlay and waits for AirPlay connection (mirror from iPhone)
2. Bot sets up Bluetooth HID and waits for iPhone to pair
3. Press ENTER when the level select screen is visible
4. Bot navigates menus, starts the level, and enters the gameplay loop

## Hardware

- **Host**: NVIDIA DGX Spark (GX10), ASUS chassis, GB10 Grace Blackwell SoC
- **CPU**: 20-core ARM64, 128 GB unified LPDDR5x
- **Target**: iPhone 15 running Survivor.io
- **Connection**: WiFi (AirPlay) + Bluetooth (HID)
- **No display**: GX10 runs headless -- all output is terminal logs

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed component documentation
including the full AirPlay/HDMI pipeline diagrams, HID report format, and
FSM state machine specification.
