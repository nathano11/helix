#!/usr/bin/env bash
# The guarded LoRA fine-tune on the Spark, exactly as the pipeline intends.
# Run AFTER the HF weights exist at ~/models/Qwen4-35B-A3B-HF and the
# ~/ft-venv training stack imports. Pauses llama + the autonomy loop (memory),
# trains a tiny measured LoRA, records the summary, and restores BOTH services
# on ANY exit path.
#
# 2026-12-06: Triton's CUDA backend JIT-compiles cuda_utils.c, which #includes
# <Python.h>. This image has no python3.12-dev and sudo needs a password, so
# the CPython headers are extracted rootlessly from the Ubuntu noble arm64
# .debs into ~/python-dev and exported through C_INCLUDE_PATH/CPLUS_INCLUDE_PATH
# before torch can load Triton. The llama server is managed by llama.service and
# the background model loop by helix-autonomy.service (systemd); the deploy
# installs a NOPASSWD sudoers drop-in so this script can stop/start those units
# without an operator password. Without systemd it falls back to the old
# bare-process pause/resume for llama.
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

helix_health() {
  curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8094/health 2>/dev/null || true
}

unit_active() {
  # No --quiet: the sudoers drop-in matches the exact argument list
  # ("systemctl is-active <unit>"); "--quiet" would make sudo prompt and
  # silently report the unit as inactive, which previously killed the live
  # model process out from under systemd (which then auto-restarted it during
  # training).
  case "$(sudo -n systemctl is-active "$1" 2>/dev/null)" in
    active) return 0 ;;
  esac
  return 1
}

unit_state() {
  sudo -n systemctl is-active "$1" 2>/dev/null || true
}

pause_model() {
  echo "=== pause helix-autonomy + llama (memory) ==="
  if unit_active helix-autonomy.service; then
    echo "stopping helix-autonomy.service"
    sudo -n systemctl stop helix-autonomy.service 2>/dev/null || echo "WARN: could not stop helix-autonomy.service"
  fi
  if unit_active llama.service; then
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

resume_services() {
  local rc=$? code i props hcode nctx_ok
  set +e
  echo "=== resume serving (EXIT trap, training status $rc) ==="
  if ! unit_active llama.service; then
    if sudo -n systemctl start llama.service 2>/dev/null; then
      echo "llama.service start requested"
    else
      echo "WARN: could not start llama.service (NOPASSWD systemd rule missing?)"
    fi
  fi
  if ! unit_active helix-autonomy.service; then
    if sudo -n systemctl start helix-autonomy.service 2>/dev/null; then
      echo "helix-autonomy.service start requested"
    else
      echo "WARN: could not start helix-autonomy.service"
    fi
  fi
  for i in $(seq 1 180); do
    [ "$(llama_health)" = "200" ] && break
    sleep 2
  done
  code=$(llama_health)
  props=$(llama_nctx)
  nctx_ok=no
  nctx_val=$(printf '%s' "$props" | grep -o '[0-9]*' | head -n 1 || true)
  if [ -n "${nctx_val:-}" ] && [ "$nctx_val" -ge 786432 ]; then nctx_ok=yes; fi
  for i in $(seq 1 60); do
    [ "$(helix_health)" = "200" ] && break
    sleep 2
  done
  hcode=$(helix_health)
  echo "=== final llama health: http=$code ${props:-n_ctx absent} (${nctx_ok}); HELIX 8094 health: http=$hcode ==="
  echo "=== units: llama=$(unit_state llama.service) helix-autonomy=$(unit_state helix-autonomy.service) ==="
  if [ "$code" = "200" ] && [ "$hcode" = "200" ]; then
    echo "SERVICES_RESTORED_OK"
  else
    echo "SERVICES_RESTORE_FAIL llama=$code helix=$hcode"
  fi
  echo "done - see $FINETUNE_LOG and finetune-out/summary.json"
  exit "$rc"
}

trap resume_services EXIT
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
export FINETUNE_BASE_MODEL="${FINETUNE_BASE_MODEL:-$HOME/models/Qwen4-35B-A3B-HF}"
# FINETUNE_DATASET / FINETUNE_OUT_DIR let an operator train on a specific
# verified dataset (e.g. state/dataset-responses.jsonl) without overwriting the
# routing dataset adapter in finetune-out/. Defaults preserve the old behaviour.
export FINETUNE_DATASET="${FINETUNE_DATASET:-$HOME/helix-state/dataset.jsonl}"
export FINETUNE_OUT_DIR="${FINETUNE_OUT_DIR:-finetune-out}"
echo "dataset: $FINETUNE_DATASET"
if [ -f "$FINETUNE_DATASET" ]; then
  echo "dataset_sha256: $(sha256sum "$FINETUNE_DATASET" | awk '{print $1}')"
fi
echo "output_dir: $FINETUNE_OUT_DIR"
export FINETUNE_DTYPE="bfloat16"
export FINETUNE_GRAD_CHECKPOINT="1"
export FINETUNE_MAX_STEPS="${FINETUNE_MAX_STEPS:-20}"
export FINETUNE_DEVICE_MAP="${FINETUNE_DEVICE_MAP:-cuda:0}"
export FINETUNE_SAFETENSORS_BACKEND="${FINETUNE_SAFETENSORS_BACKEND:-pread}"
timeout --signal=TERM --kill-after=120 "$FINETUNE_TIMEOUT" \
  "$HOME/ft-venv/bin/python" -B scripts/finetune_pipeline.py 2>&1 | tee "$FINETUNE_LOG"
echo "=== training finished cleanly; seeing trainer summary above ==="
