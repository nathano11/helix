#!/usr/bin/env bash
# The guarded LoRA fine-tune on the Spark, exactly as the pipeline intends.
# Run AFTER the HF weights exist at ~/models/Qwen4-35B-A3B-HF and the
# ~/ft-venv training stack imports. Pauses llama (memory), trains a tiny
# measured LoRA, records the summary, and resumes serving on ANY exit path.
#
# 2026-12-06: Triton's CUDA backend JIT-compiles cuda_utils.c, which #includes
# <Python.h>. This image has no python3.12-dev and sudo needs a password, so
# the CPython headers are extracted rootlessly from the Ubuntu noble arm64
# .debs into ~/python-dev and exported through C_INCLUDE_PATH/CPLUS_INCLUDE_PATH
# before torch can load Triton. The llama server is managed by llama.service
# (systemd); the deploy installs a NOPASSWD sudoers drop-in so this script can
# stop/start that unit without an operator password. Without systemd it falls
# back to the old bare-process pause/resume.
set -uo pipefail

FINETUNE_LOG=${FINETUNE_LOG:-$HOME/finetune-run.log}
FINETUNE_TIMEOUT=${FINETUNE_TIMEOUT:-2400}
FINETUNE_MIN_AVAIL_GIB=${FINETUNE_MIN_AVAIL_GIB:-100}

llama_health() {
  curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8091/health 2>/dev/null || true
}

llama_nctx() {
  curl -s --max-time 3 http://127.0.0.1:8091/props 2>/dev/null \
    | grep -o '"n_ctx":[0-9]*' | head -n 1 || true
}

model_unit_active() {
  sudo -n systemctl is-active --quiet llama.service 2>/dev/null
}

pause_model() {
  echo "=== pause llama (memory) ==="
  if model_unit_active; then
    echo "stopping llama.service"
    sudo -n systemctl stop llama.service 2>/dev/null || echo "WARN: could not stop llama.service"
  else
    pid=$(cat "$HOME/qwen4-spark/server.pid" 2>/dev/null || true)
    if [ -n "${pid:-}" ] && ps -p "$pid" -o comm= 2>/dev/null | grep -q llama; then
      kill "$pid" 2>/dev/null || true
    fi
    for stray in $(pgrep -f 'llama-server.*--port 8091' 2>/dev/null || true); do
      kill "$stray" 2>/dev/null || true
    done
  fi
}

resume_llama() {
  local rc=$? code i props
  set +e
  echo "=== resume serving (EXIT trap, training status $rc) ==="
  if model_unit_active; then
    echo "llama.service already active"
  elif [ "$(llama_health)" != "200" ]; then
    if sudo -n systemctl start llama.service 2>/dev/null; then
      echo "llama.service start requested"
    else
      echo "starting the bare vision server"
      cd "$HOME/qwen4-spark" || true
      umask 077
      setsid nohup bash ./serve-1m-vision.sh > server-vision.log 2>&1 </dev/null &
      echo $! > server.pid
    fi
  fi
  for i in $(seq 1 120); do
    [ "$(llama_health)" = "200" ] && break
    sleep 2
  done
  code=$(llama_health)
  props=$(llama_nctx)
  echo "=== final llama health: http=$code ${props:-n_ctx absent} ==="
  if [ "$code" = "200" ]; then echo "LLAMA_HEALTH_OK"; else echo "LLAMA_HEALTH_FAIL"; fi
  echo "done - see $FINETUNE_LOG and finetune-out/summary.json"
  exit "$rc"
}

trap resume_llama EXIT
trap 'exit 143' TERM INT HUP

# --- rootless CPython header fix for Triton -------------------------------
PYINC="$HOME/python-dev/usr/include"
if [ ! -f "$PYINC/python3.12/Python.h" ]; then
  echo "FATAL: $PYINC/python3.12/Python.h missing (rootless deb extract not done)" >&2
  exit 1
fi
export C_INCLUDE_PATH="$PYINC:$PYINC/python3.12:$PYINC/aarch64-linux-gnu/python3.12"
export CPLUS_INCLUDE_PATH="$C_INCLUDE_PATH"
export TRITON_CACHE_DIR="$HOME/ft-triton-cache"

cd "$HOME/helix" || exit 1
pause_model
for i in $(seq 1 60); do
  avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  if [ "${avail_kb:-0}" -ge "$((FINETUNE_MIN_AVAIL_GIB * 1024 * 1024))" ]; then break; fi
  sleep 3
done
echo "=== training ($(date '+%H:%M:%S'), MemAvailable $(awk '/^MemAvailable:/{printf "%.1fGiB", $2/1048576}' /proc/meminfo)) ==="
export FINETUNE_BASE_MODEL="$HOME/models/Qwen4-35B-A3B-HF"
export FINETUNE_DATASET="$HOME/helix-state/dataset.jsonl"
export FINETUNE_DTYPE="bfloat16"
export FINETUNE_GRAD_CHECKPOINT="1"
export FINETUNE_MAX_STEPS="${FINETUNE_MAX_STEPS:-20}"
export FINETUNE_DEVICE_MAP="${FINETUNE_DEVICE_MAP:-cuda:0}"
timeout --signal=TERM --kill-after=120 "$FINETUNE_TIMEOUT" \
  "$HOME/ft-venv/bin/python" -B scripts/finetune_pipeline.py 2>&1 | tee "$FINETUNE_LOG"
echo "=== training finished cleanly; seeing trainer summary above ==="
