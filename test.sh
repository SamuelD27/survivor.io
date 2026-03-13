#!/bin/bash
# test.sh - Survivor.io Bot Launcher
#
# Order: BT pairing first, then UxPlay/AirPlay, then gameplay.
# All output is logged to log/ with timestamps for post-run review.
#
# Usage:
#   ./test.sh              # Normal run (Bluetooth, needs sudo)
#   ./test.sh --no-bt      # Vision-only mode (clicks logged, not sent)
#   ./test.sh --tick-rate 3  # Pass extra args to the bot

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FRAME_PATH="/tmp/latest_frame.jpg"
UXPLAY_BIN="/usr/local/bin/uxplay"
PYTHON="$SCRIPT_DIR/venv/bin/python"
UXPLAY_PID=""

# --- Log directory setup ---
LOG_DIR="$SCRIPT_DIR/log"
mkdir -p "$LOG_DIR"
RUN_TS="$(date '+%Y%m%d_%H%M%S')"
UXPLAY_LOG="$LOG_DIR/${RUN_TS}_uxplay.log"
BOT_LOG="$LOG_DIR/${RUN_TS}_bot.log"
SESSION_LOG="$LOG_DIR/${RUN_TS}_session.log"

# Log everything from this script to the session log (and still show on terminal)
exec > >(tee -a "$SESSION_LOG") 2>&1

# --- Cleanup on exit ---
cleanup() {
    local exit_code=$?
    echo ""
    echo "[$(date '+%H:%M:%S')] Cleaning up..."
    if [ -n "$UXPLAY_PID" ] && kill -0 "$UXPLAY_PID" 2>/dev/null; then
        kill "$UXPLAY_PID" 2>/dev/null || true
        wait "$UXPLAY_PID" 2>/dev/null || true
        echo "[$(date '+%H:%M:%S')] UxPlay stopped."
    fi
    echo "[$(date '+%H:%M:%S')] Session ended (exit code: $exit_code)"
    echo ""
    echo "Logs saved:"
    echo "  Session : $SESSION_LOG"
    echo "  UxPlay  : $UXPLAY_LOG"
    echo "  Bot     : $BOT_LOG"
    # Symlink latest run for convenience
    ln -sf "${RUN_TS}_session.log" "$LOG_DIR/latest_session.log"
    ln -sf "${RUN_TS}_uxplay.log" "$LOG_DIR/latest_uxplay.log"
    ln -sf "${RUN_TS}_bot.log" "$LOG_DIR/latest_bot.log"
}
trap cleanup EXIT

echo "=== Survivor.io Bot ==="
echo "Run: $RUN_TS"
echo "Logs: $LOG_DIR/${RUN_TS}_*.log"
echo ""

# --- System info header (written to session log) ---
echo "--- System Info ---"
echo "Date     : $(date)"
echo "Hostname : $(hostname)"
echo "Kernel   : $(uname -r)"
echo "Python   : $PYTHON"
echo "UxPlay   : $UXPLAY_BIN"
echo "Args     : $*"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null \
    && echo "" || echo "GPU      : (nvidia-smi unavailable)"
echo "-------------------"
echo ""

# --- Check Python ---
if [ ! -f "$PYTHON" ]; then
    echo "WARNING: venv not found at $PYTHON, falling back to system python3"
    PYTHON="python3"
fi

# --- Kill existing UxPlay ---
if pgrep -x uxplay > /dev/null 2>&1; then
    echo "Stopping existing UxPlay..."
    pkill -x uxplay || true
    sleep 1
fi

# Remove stale frame
rm -f "$FRAME_PATH"

# --- Start UxPlay (in background, full stderr/stdout captured) ---
echo "Starting UxPlay..."
"$UXPLAY_BIN" \
    -vsync no \
    -as 0 \
    -avdec \
    -vd avdec_h264 \
    -vc videoconvert \
    -vs "jpegenc ! multifilesink location=$FRAME_PATH max-files=1" \
    >"$UXPLAY_LOG" 2>&1 &
UXPLAY_PID=$!
echo "UxPlay running (PID $UXPLAY_PID), logging to $UXPLAY_LOG"
echo ""

# --- Launch bot ---
# Bot handles the order internally:
#   1. BT setup + wait for iPhone pairing
#   2. AirPlay frame capture (waits for mirroring)
#   3. Navigate menus + play
cd "$SCRIPT_DIR"

# Bluetooth mode by default (actually plays the game, needs sudo).
# To disable Bluetooth control, run with: ./test.sh --no-bt
if echo "$@" | grep -q -- "--no-bt"; then
    # Strip --no-bt from args and run without sudo
    ARGS=$(echo "$@" | sed 's/--no-bt//')
    echo "(Vision-only mode -- clicks logged, not sent)"
    "$PYTHON" main.py --tick-rate 5 --no-bt $ARGS 2>&1 | tee -a "$BOT_LOG"
else
    echo "(Bluetooth mode -- sudo required)"
    sudo "$PYTHON" main.py --tick-rate 5 "$@" 2>&1 | tee -a "$BOT_LOG"
fi
