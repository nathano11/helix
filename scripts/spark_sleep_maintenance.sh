#!/usr/bin/env bash
# Maintenance-gated sleep consolidation runner for DGX Spark.
#
# Never fights the live Qwen4-35B llama-server for unified RAM:
#   1. Acquires the qwen_learning.foreground lease (unique token).
#   2. Stops helix-autonomy.service, any active helix-worker@*.service units,
#      and llama.service via NOPASSWD sudo -n systemctl.
#   3. Waits for MemAvailable >= SLEEP_MIN_AVAIL_GIB (default 90 GiB) and
#      verifies llama-server is no longer listening on port 8091; aborts
#      without training if memory fails to free up.
#   4. Runs scripts/run_sleep_cycle.py with --stage-adapter so any gate-passing
#      GGUF adapter is staged safely at scale 0.0 via scripts/adapter_lifecycle.sh.
#   5. On ANY exit path (EXIT/TERM/INT/HUP), restarts llama.service (waits for
#      /health=200), restores helix-autonomy.service + stopped workers, and
#      releases the exact foreground lease token.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)

SLEEP_STATE_DIR=${SLEEP_STATE_DIR:-${HELIX_STATE_DIR:-$HOME/helix-state}}
SLEEP_PYTHON=${SLEEP_PYTHON:-$HOME/ft-venv/bin/python}
SLEEP_MAX_ITEMS=${SLEEP_MAX_ITEMS:-256}
SLEEP_MIN_AVAIL_GIB=${SLEEP_MIN_AVAIL_GIB:-90}
SLEEP_LEASE_TTL=${SLEEP_LEASE_TTL:-4200}
SLEEP_TIMEOUT=${SLEEP_TIMEOUT:-3300}
SLEEP_LLAMA_PORT=${SLEEP_LLAMA_PORT:-8091}
SLEEP_SERVICE_PORT=${SLEEP_SERVICE_PORT:-8094}
SLEEP_LOG=${SLEEP_LOG:-$HOME/helix-sleep-maintenance.log}

LEASE_TOKEN=""
STOPPED_WORKERS=()
LLAMA_WAS_ACTIVE=0
AUTONOMY_WAS_ACTIVE=0

llama_health() {
  curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${SLEEP_LLAMA_PORT}/health" 2>/dev/null || true
}

helix_health() {
  curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${SLEEP_SERVICE_PORT}/health" 2>/dev/null || true
}

unit_active() {
  # Exact argument list matching deploy/helix-sudoers (NO --quiet).
  case "$(sudo -n systemctl is-active "$1" 2>/dev/null)" in
    active) return 0 ;;
  esac
  return 1
}

resolve_python() {
  local py_bin="$SLEEP_PYTHON"
  [ -x "$py_bin" ] || py_bin="$ROOT/.venv/bin/python"
  [ -x "$py_bin" ] || py_bin=$(command -v python3 || command -v python || true)
  if [ -z "$py_bin" ] || [ ! -x "$py_bin" ]; then
    echo "FATAL: no executable Python found (checked $SLEEP_PYTHON and $ROOT/.venv/bin/python)" >&2
    return 1
  fi
  printf '%s\n' "$py_bin"
}

acquire_lease() {
  local py_bin
  py_bin=$(resolve_python) || exit 1
  LEASE_TOKEN=$("$py_bin" -B -c '
import sys
from qwen_learning import foreground
p = foreground.activate(sys.argv[1], source="helix-sleep-maintenance", ttl=float(sys.argv[2]))
print(p.get("token", ""))
' "$SLEEP_STATE_DIR" "$SLEEP_LEASE_TTL" 2>/dev/null || true)
  if [ -z "$LEASE_TOKEN" ]; then
    echo "FATAL: failed to acquire foreground lease under $SLEEP_STATE_DIR" >&2
    exit 1
  fi
  echo "=== foreground lease acquired (source=helix-sleep-maintenance, ttl=${SLEEP_LEASE_TTL}s) ==="
}

release_lease() {
  [ -n "$LEASE_TOKEN" ] || return 0
  local py_bin
  py_bin=$(resolve_python) || { LEASE_TOKEN=""; return 0; }
  "$py_bin" -B -c '
import sys
from qwen_learning import foreground
foreground.release(sys.argv[1], token=sys.argv[2])
' "$SLEEP_STATE_DIR" "$LEASE_TOKEN" >/dev/null 2>&1 || true
  LEASE_TOKEN=""
}

pause_services() {
  echo "=== maintenance gate: pausing autonomy, workers, and llama ==="
  if unit_active helix-autonomy.service; then
    AUTONOMY_WAS_ACTIVE=1
    sudo -n systemctl stop helix-autonomy.service 2>/dev/null || {
      echo "FATAL: could not stop helix-autonomy.service (NOPASSWD sudoers rule missing?)" >&2
      exit 1
    }
  fi
  for wunit in $(systemctl list-units --type=service --state=active --no-legend 'helix-worker@*.service' 2>/dev/null | awk '{print $1}'); do
    if sudo -n systemctl stop "$wunit" 2>/dev/null; then
      STOPPED_WORKERS+=("$wunit")
    fi
  done
  if unit_active llama.service; then
    LLAMA_WAS_ACTIVE=1
    sudo -n systemctl stop llama.service 2>/dev/null || {
      echo "FATAL: could not stop llama.service (NOPASSWD sudoers rule missing?)" >&2
      exit 1
    }
  fi
}

resume_services() {
  local rc=$? i code hcode wunit
  set +e
  echo "=== maintenance gate EXIT trap (rc=$rc): restoring serving ==="
  if [ "$LLAMA_WAS_ACTIVE" = 1 ]; then
    if ! unit_active llama.service; then
      sudo -n systemctl start llama.service 2>/dev/null || echo "WARN: could not start llama.service" >&2
    fi
    for i in $(seq 1 180); do
      [ "$(llama_health)" = "200" ] && break
      sleep 2
    done
  fi
  if [ "$AUTONOMY_WAS_ACTIVE" = 1 ] && ! unit_active helix-autonomy.service; then
    sudo -n systemctl start helix-autonomy.service 2>/dev/null || echo "WARN: could not start helix-autonomy.service" >&2
  fi
  for wunit in "${STOPPED_WORKERS[@]}"; do
    sudo -n systemctl start "$wunit" 2>/dev/null || echo "WARN: could not start $wunit" >&2
  done
  release_lease
  code=$(llama_health)
  hcode=$(helix_health)
  echo "=== restored: llama_http=$code helix_http=$hcode ==="
  if [ "$LLAMA_WAS_ACTIVE" = 0 ] || [ "$code" = "200" ]; then
    echo "SLEEP_MAINTENANCE_RESTORED_OK"
  else
    echo "SLEEP_MAINTENANCE_RESTORE_FAIL llama=$code helix=$hcode" >&2
  fi
  exit "$rc"
}

trap resume_services EXIT
trap 'exit 143' TERM INT HUP

acquire_lease
pause_services

# Wait until llama-server is fully down and unified RAM headroom is actually free.
mem_ok=0
for _ in $(seq 1 60); do
  if [ "$(llama_health)" != "200" ]; then
    avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "${avail_kb:-0}" -ge "$((SLEEP_MIN_AVAIL_GIB * 1024 * 1024))" ]; then
      mem_ok=1
      break
    fi
  fi
  sleep 2
done
if [ "$mem_ok" != 1 ]; then
  echo "FATAL: maintenance gate aborted; MemAvailable did not reach ${SLEEP_MIN_AVAIL_GIB}GiB or llama still active" >&2
  exit 1
fi

# Rootless CPython headers for Triton on Spark (if extracted).
PYINC="$HOME/python-dev/usr/include"
if [ -f "$PYINC/python3.12/Python.h" ]; then
  export C_INCLUDE_PATH="$PYINC:$PYINC/python3.12:$PYINC/aarch64-linux-gnu/python3.12"
  export CPLUS_INCLUDE_PATH="$C_INCLUDE_PATH"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/ft-triton-cache}"
fi

export SLEEP_MAINTENANCE_GATE_ACTIVE=1
export FINETUNE_BASE_MODEL="${FINETUNE_BASE_MODEL:-$HOME/models/Qwen4-35B-A3B-HF}"
export LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/qwen4-spark/llama.cpp-b12994}"

RUN_PYTHON=$(resolve_python) || exit 1
echo "=== running gated sleep cycle (MemAvailable $(awk '/^MemAvailable:/{printf "%.1fGiB", $2/1048576}' /proc/meminfo 2>/dev/null || echo unknown)) ==="
timeout --signal=TERM --kill-after=120 "$SLEEP_TIMEOUT" \
  "$RUN_PYTHON" -B "$ROOT/scripts/run_sleep_cycle.py" \
  --state-dir "$SLEEP_STATE_DIR" \
  --max-items "$SLEEP_MAX_ITEMS" \
  --stage-adapter \
  "$@" 2>&1 | tee -a "$SLEEP_LOG"
exit "${PIPESTATUS[0]}"
