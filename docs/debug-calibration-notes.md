# Debug Calibration Notes - 2026-03-18

## Setup
- iPhone 15, AirPlay via UxPlay to GX10
- Frame resolution: 498x1080 (portrait)
- Controller calibration: frame 498x1080 -> screen 393x852 points, scale=(0.789, 0.789)
- Controller uses corner_reset to (0,0) then _move_to via relative HID deltas (step_size=15)

## Findings

### Clicks DO work
- Bluetooth HID mouse reports are received by iOS
- AssistiveTouch cursor is visible and moves
- Clicks register and open level cards

### Y axis: correct at LOW tracking speed
- `click 249 540` (center of frame) → hit level 130 row (frame y≈280)
- `click 350 1040` (targeting "Back to top" at bottom) → hit level 132 middle (frame y≈870)
- Y is undershooting: sent y=540, actual hit y≈280 (ratio ~0.52)
- With low iOS tracking speed, the cursor moves about half the expected distance vertically

### X axis: undershooting at LOW tracking speed
- `click 249 540` → hit LEFT card of level 130 (frame x≈90)
- `click 350 540` → also hit LEFT card (same area)
- `click 450 540` → nothing (overshot right edge? or dead zone)
- `click 50 540` → nothing (too far left)
- X is severely undershooting: sent x=249, actual hit x≈90 (ratio ~0.36)

### Root cause: iOS Pointer Tracking Speed
- User's iPhone had tracking speed set LOW
- Each HID delta of 15 was moving cursor much less than 15 points
- X affected more than Y (ratio 0.36 vs 0.52), possibly due to iOS acceleration curve

### After increasing tracking speed to HIGH
- All clicks stopped landing (nothing hit)
- Likely overshooting: cursor flies past the screen on every movement
- AssistiveTouch cursor still visible but clicks not landing on targets

## Next Steps
1. Find the sweet spot for iOS tracking speed (medium?)
2. OR: adjust controller step_size to compensate for tracking speed
   - Low tracking speed + larger step_size (send more steps to cover distance)
   - High tracking speed + smaller step_size (send fewer steps)
3. OR: add a tracking_factor parameter to the controller calibration
   - `actual_movement = delta * tracking_factor`
   - Empirically determine tracking_factor for a given iOS setting
4. Consider reducing step_size from 15 to something smaller (e.g., 5-8)
   to stay in iOS's linear (no acceleration) zone, then compensate by
   scaling the target coordinates up

## Session 2 - 2026-03-21 (Below-Medium Tracking Speed)

### Setup
- iOS tracking speed: below medium (decreased from medium after notification center trigger)
- Frame resolution: 498x1080 (portrait)
- Using `gentlereset` (corner_reset with button held) + raw `move` commands

### Measurement: Screen traversal from (0,0)
- X axis: 210 HID units (7 * delta=30) → right edge of screen (393 iOS points)
  - Tracking factor X: 393 / 210 ≈ 1.87 (at delta=30 per step)
- Y axis: 105 HID units (7 * delta=15) → level 131 area (~316 iOS points)
  - Tracking factor Y: 316 / 105 ≈ 3.01 (at delta=15 per step)
- Note: tracking factor varies with delta magnitude (iOS acceleration curve)

### Level 130 right card: CLICKED SUCCESSFULLY
- From (0,0): 5 moves of (18, 13) = total HID delta (90, 65)
- Then `rawclick` (button press 50ms + release)
- Confirmed: card opened Chapter 130 popup

### Iterations to find the right X:
- (28, 13)*5 = X=140 → too far right (past card edge)
- (25, 13)*5 = X=125 → still too far right
- (21, 13)*5 = X=105 → right spot but edge of card
- (18, 13)*5 = X=90  → center of right card (WORKING)

### Click registration issues
- Cursor landed on card and color changed (highlight) but card didn't open
- Fixed by adjusting AssistiveTouch dwell/delay setting on iPhone
- The tap delay setting filters out clicks that are too short or too long

### Corner reset issues
- At medium tracking speed: corner_reset (-127 * 20 reports) caused notification center to open
- At below-medium: corner_reset works without triggering scroll
- The button-held approach prevents swipe gestures at this speed

### Start button: CLICKED SUCCESSFULLY
- From level 130 right card position (after rawclick):
  - 8 moves of (-5, 10) then 2 moves of (0, 15)
  - Total delta from card: X=-40, Y=110
- NO gentlereset between card click and Start click (reset dismisses popup)
- Key insight: corner_reset releases button at (0,0) which acts as a tap,
  dismissing any open popup

### Full sequence: level page → Start game
1. gentlereset (cursor to 0,0)
2. 5 moves of (18, 13) → level 130 right card (total HID: X=90, Y=65)
3. rawclick → opens Chapter 130 popup
4. 8 moves of (-5, 10) + 2 moves of (0, 15) → Start button (delta: X=-40, Y=110)
5. rawclick → starts game

### Tracking factor compensation: VERIFIED
- CVBrain returned frame coords (245, 515) for Funnel Gun (center card)
- Controller `click(245, 515)` sent 193 HID X + 406 HID Y → cursor flew off screen
- Compensated: (193/2.89, 406/2.31) = HID (67, 176)
- Used 12 moves of (6, 15) = HID (72, 180) → landed right in the middle of the card
- **Tracking factors confirmed: X=2.89, Y=2.31**
- Controller needs to divide _move_to targets by these factors

### CVBrain skill detection: WORKING
- Correctly detected "skill_choice" screen via banner template
- First choice: matched Funnel Gun (wep_funnel_gun, tier 3) at (245, 515) → clicked successfully
- Second choice: RPG, Twinborn Molotov, Boomerang → no match (top: wep_durian at 0.791, below 0.80 threshold)
- Missing templates: RPG, Twinborn Molotov, Boomerang not in SKILL_TIERS
- Fallback behavior: clicks leftmost card when no match

### Lucky Train Next button: CLICKED SUCCESSFULLY
- From (0,0): 16 moves of (4, 14) = HID (64, 224)
- Next button at approximately frame (249, 850)
- After clicking Next, "Tap anywhere to skip" appears -- rawclick to dismiss

### Tracking factor summary (all verified positions from 0,0)
| Target                  | Frame approx | HID total  | Notes              |
|------------------------|-------------|------------|---------------------|
| Level 130 right card   | (330, 190)  | (90, 65)   | 5 moves of (18,13) |
| Start button (from card)| delta (-130, +640) | delta (-40, 110) | 8*(-5,10)+2*(0,15) |
| Skill card center      | (245, 515)  | (72, 180)  | 12 moves of (6,15) |
| Skill card right       | (415, 517)  | (108, 180) | 12 moves of (9,15) |
| Skill card left        | (83, 515)   | (24, 180)  | 12 moves of (2,15) |
| Start button (popup)   | (185, 500)  | via click()| controller.click()  |
| Lucky Train Next       | (249, 850)  | (64, 224)  | 16 moves of (4,14) |

### Working iOS AssistiveTouch settings (2026-03-21)
- Tracking speed: below medium
- Dwell/delay: adjusted during session (was preventing clicks from registering)

## Key Observations
- The controller's _move_to assumes 1:1 between HID delta and cursor point movement
- iOS does NOT have 1:1 mapping -- it applies a tracking speed multiplier
- This multiplier depends on the Tracking Speed slider in AssistiveTouch settings
- For reliable clicks, we need either:
  a) A known tracking speed setting + matching compensation in code
  b) A calibration routine that measures actual cursor movement vs expected
