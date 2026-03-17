#!/bin/bash
# test.sh - Survivor.io Bot Launcher
#
# Starts the bot with clean INFO-level console output.
# Full DEBUG logs saved to log/ for post-run review.
#
# Usage:
#   ./test.sh                  # Full bot (AirPlay + OpenCV + Bluetooth)
#   ./test.sh --mock           # Mock mode, no hardware
#   ./test.sh --use-qwen       # Use Qwen VL model instead of OpenCV
#   ./test.sh --no-bt          # Skip Bluetooth (vision only)
#   ./test.sh --tick-rate 3    # Pass any extra args to main.py

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$SCRIPT_DIR/venv/bin/python3"

# --- Log setup ---
LOG_DIR="$SCRIPT_DIR/log"
mkdir -p "$LOG_DIR"
RUN_TS="$(date '+%Y%m%d_%H%M%S')"
DEBUG_LOG="$LOG_DIR/${RUN_TS}_debug.log"

# --- Cleanup ---
cleanup() {
    echo ""
    echo "----------------------------------------------"
    echo "  Bot stopped."
    echo "  Debug log: $DEBUG_LOG"
    echo "----------------------------------------------"
    ln -sf "${RUN_TS}_debug.log" "$LOG_DIR/latest.log"
}
trap cleanup EXIT

# --- Pre-flight checks ---
echo "============================================"
echo "  Survivor.io Bot"
echo "============================================"

if [ ! -f "$PYTHON" ]; then
    echo "ERROR: venv not found at $PYTHON"
    echo "Run: python3 -m venv venv && uv pip install -r requirements.txt"
    exit 1
fi

# GPU status (one line)
GPU_INFO=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "unavailable")
echo "  GPU:  $GPU_INFO"
echo "  Args: ${*:-<defaults>}"
echo "  Log:  $DEBUG_LOG"
echo "============================================"
echo ""

# Kill stale UxPlay if running
if pgrep -x uxplay > /dev/null 2>&1; then
    echo "Killing stale UxPlay..."
    pkill -x uxplay || true
    sleep 1
fi

# Remove stale frame (may be owned by root from previous sudo run)
sudo rm -f /tmp/latest_frame.jpg

# --- Launch ---
# Console: INFO level (clean, readable)
# File:    DEBUG level (full detail for debugging)
#
# main.py handles UxPlay and Bluetooth internally.
cd "$SCRIPT_DIR"

NEEDS_SUDO=true
for arg in "$@"; do
    if [ "$arg" = "--mock" ] || [ "$arg" = "--no-bt" ]; then
        NEEDS_SUDO=false
    fi
done

if $NEEDS_SUDO; then
    sudo "$PYTHON" main.py --log-level INFO "$@" 2>&1 | tee "$DEBUG_LOG"
else
    "$PYTHON" main.py --log-level INFO "$@" 2>&1 | tee "$DEBUG_LOG"
fi
