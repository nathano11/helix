#!/usr/bin/env bash
# HELIX TTS adapter: text on stdin -> WAV on stdout (Piper).
# HELIX_TTS_VOICE selects a voice name (amy, lessac, or an absolute model path)
# HELIX_TTS_RATE selects words-per-minute-ish rate (50..300, default 170).
set -euo pipefail
VOICE="${HELIX_TTS_VOICE:-amy}"
RATE="${HELIX_TTS_RATE:-170}"
ROOT="${HELIX_VOICE_DIR:-/home/nollspark/voices}"
case "$VOICE" in
  amy|lessac) MODEL="$ROOT/en_US-$VOICE-low.onnx" ;;
  */*) MODEL="$VOICE" ;;
  *) MODEL="$ROOT/$VOICE.onnx" ;;
esac
[ -f "$MODEL" ] || MODEL="$ROOT/en_US-amy-low.onnx"
LENGTH=$(python3 - "$RATE" <<'PY'
import sys
try:
    rate = max(50.0, min(300.0, float(sys.argv[1])))
except ValueError:
    rate = 170.0
print(round(max(0.55, min(3.4, 170.0 / rate)), 4))
PY
)
exec /home/nollspark/helix/.venv/bin/piper -m "$MODEL" -f - --length-scale "$LENGTH"
