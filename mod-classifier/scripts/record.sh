#!/bin/bash
# Leave the HackRF recording unattended (overnight, during class). Receive only.
#
#   mod-classifier/scripts/record.sh                  # label "room", save every 5th pass
#   mod-classifier/scripts/record.sh classroom        # another label
#   mod-classifier/scripts/record.sh classroom 3      # save every 3rd pass (more data, more disk)
#
# Waits until the HackRF is plugged in, keeps the laptop awake, and restarts the
# recording if the radio drops out. Saves to mod-classifier/captures/<date>-<label>/
# (SigMF files, bursts.jsonl, record.log). Saving stops by itself under 5 GB free.
# Ctrl+C (or closing the terminal) stops it.

set -euo pipefail
LABEL="${1:-room}"
EVERY="${2:-5}"
case "$LABEL" in *[!A-Za-z0-9._-]*) echo "Label: letters, digits, . _ - only (got '$LABEL')"; exit 1 ;; esac
case "$EVERY" in '' | *[!0-9]*) echo "Every: a whole number of passes (got '$EVERY')"; exit 1 ;; esac

cd "$(dirname "$0")/.." || exit 1 # mod-classifier/
PYTHON=../.venv/bin/python
OUT="captures/$(date +%Y-%m-%d)-$LABEL"
LOG="$OUT/record.log"

command -v hackrf_info >/dev/null || { echo "hackrf_info is missing: sudo apt install hackrf"; exit 1; }
[ -x "$PYTHON" ] || { echo "No $PYTHON: create the repo's .venv first (see README.md)"; exit 1; }
mkdir -p "$OUT"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

# Stopping: remember it, and pass it on to the recording (SIGTERM ends it like Ctrl+C).
STOP=0
CHILD=""
stop() {
    STOP=1
    if [ -n "$CHILD" ]; then kill -TERM "$CHILD" 2>/dev/null || true; fi
}
trap stop INT TERM HUP

# Keep the laptop awake (also with the lid closed) for as long as this script runs.
systemd-inhibit --what=sleep:idle:handle-lid-switch --who=argus --why="HackRF recording" sleep infinity &
INHIBIT=$!
trap 'kill "$INHIBIT" 2>/dev/null' EXIT

# `sleep` in the background, so a stop signal is handled at once.
pause() { sleep "$1" & wait $! || true; }

[ -f captures/spurs.json ] || log "note: no captures/spurs.json yet; the radio's own spurs will show (see --find-spurs)"
log "recording to $OUT, label '$LABEL', every $EVERY passes. Ctrl+C to stop."
while [ "$STOP" -eq 0 ]; do
    # grep reads everything (no -q), so hackrf_info never gets SIGPIPE under pipefail.
    until [ "$STOP" -eq 1 ] || hackrf_info 2>/dev/null | grep "Serial number" >/dev/null; do
        log "waiting for the HackRF (plug it in)..."
        pause 10
    done
    if [ "$STOP" -eq 1 ]; then break; fi

    "$PYTHON" -m ui.live_cli --save "$OUT" --label "$LABEL" --save-every "$EVERY" --json "$OUT/bursts.jsonl" &
    CHILD=$!
    code=0
    wait "$CHILD" || code=$?
    while kill -0 "$CHILD" 2>/dev/null; do # a trapped signal interrupts `wait`: wait for the real exit
        wait "$CHILD" || code=$?
    done
    CHILD=""

    if [ "$STOP" -eq 1 ]; then break; fi
    log "recording ended (code $code); restarting in 10 s"
    pause 10
done
log "stopped"
