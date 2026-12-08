#!/usr/bin/env bash
# Maintenance-gated Node A -> Node B QLoRA/NVFP4 training runner for DGX Spark.
#
# Acquires the foreground lease, pauses helix-autonomy, helix-worker@*, and
# llama.service, verifies MemAvailable >= NODE_B_MIN_AVAIL_GIB before loading
# Qwen4-35B-A3B-HF, runs scripts/node_b_scheduled_train.py, and guarantees
# service restore + lease release on ANY exit path.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)

NODE_B_STATE_DIR=${NODE_B_STATE_DIR:-${HELIX_STATE_DIR:-$HOME/helix-state}}
NODE_B_PYTHON=${NODE_B_PYTHON:-$HOME/ft-venv/bin/python}
NODE_B_MIN_AVAIL_GIB=${NODE_B_MIN_AVAIL_GIB:-90}
NODE_B_LEASE_TTL=${NODE_B_LEASE_TTL:-7500}
NODE_B_TIMEOUT=${NODE_B_TIMEOUT:-6900}
NODE_B_LLAMA_PORT=${NODE_B_LLAMA_PORT:-8091}
NODE_B_LOG=${NODE_B_LOG:-$HOME/helix-node-b-maintenance.log}

LEASE_TOKEN=""
STOPPED_WORKERS=()
LLAMA_WAS_ACTIVE=0
AUTONOMY_WAS_ACTIVE=0

llama_health() {
  curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:${NODE_B_LLAMA_PORT}/health" 2>/dev/null || true
}

unit_active() {
  case "$(sudo -n systemctl is-active "$1" 2>/dev/null)" in
    active) return 0 ;;
  esac
  return 1
}

resolve_python() {
  local py_bin="$NODE_B_PYTHON"
  [ -x "$py_bin" ] || py_bin="$ROOT/.venv/bin/python"
  [ -x "$py_bin" ] || py_bin=$(command -v python3 || command -v python || true)
  if [ -z "$py_bin" ] || [ ! -x "$py_bin" ]; then
    echo "FATAL: no executable Python found (checked $NODE_B_PYTHON and $ROOT/.venv/bin/python)" >&2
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
p = foreground.activate(sys.argv[1], source="helix-node-b-maintenance", ttl=float(sys.argv[2]))
print(p.get("token", ""))
' "$NODE_B_STATE_DIR" "$NODE_B_LEASE_TTL" 2>/dev/null || true)
  [ -n "$LEASE_TOKEN" ] || { echo "FATAL: failed to acquire foreground lease" >&2; exit 1; }
}

release_lease() {
  [ -n "$LEASE_TOKEN" ] || return 0
  local py_bin
  py_bin=$(resolve_python) || { LEASE_TOKEN=""; return 0; }
  "$py_bin" -B -c '
import sys
from qwen_learning import foreground
foreground.release(sys.argv[1], token=sys.argv[2])
' "$NODE_B_STATE_DIR" "$LEASE_TOKEN" >/dev/null 2>&1 || true
  LEASE_TOKEN=""
}

resume_services() {
  local rc=$? i wunit
  set +e
  if [ "$LLAMA_WAS_ACTIVE" = 1 ]; then
    if ! unit_active llama.service; then
      sudo -n systemctl start llama.service 2>/dev/null || true
    fi
    for i in $(seq 1 180); do
      [ "$(llama_health)" = "200" ] && break
      sleep 2
    done
  fi
  if [ "$AUTONOMY_WAS_ACTIVE" = 1 ] && ! unit_active helix-autonomy.service; then
    sudo -n systemctl start helix-autonomy.service 2>/dev/null || true
  fi
  for wunit in "${STOPPED_WORKERS[@]}"; do
    sudo -n systemctl start "$wunit" 2>/dev/null || true
  done
  release_lease
  exit "$rc"
}

trap resume_services EXIT
trap 'exit 143' TERM INT HUP

acquire_lease
if unit_active helix-autonomy.service; then
  AUTONOMY_WAS_ACTIVE=1
  sudo -n systemctl stop helix-autonomy.service 2>/dev/null || exit 1
fi
for wunit in $(systemctl list-units --type=service --state=active --no-legend 'helix-worker@*.service' 2>/dev/null | awk '{print $1}'); do
  if sudo -n systemctl stop "$wunit" 2>/dev/null; then
    STOPPED_WORKERS+=("$wunit")
  fi
done
if unit_active llama.service; then
  LLAMA_WAS_ACTIVE=1
  sudo -n systemctl stop llama.service 2>/dev/null || exit 1
fi

mem_ok=0
for _ in $(seq 1 60); do
  if [ "$(llama_health)" != "200" ]; then
    avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "${avail_kb:-0}" -ge "$((NODE_B_MIN_AVAIL_GIB * 1024 * 1024))" ]; then
      mem_ok=1
      break
    fi
  fi
  sleep 2
done
[ "$mem_ok" = 1 ] || { echo "FATAL: MemAvailable below ${NODE_B_MIN_AVAIL_GIB}GiB; aborting Node B training" >&2; exit 1; }

PYINC="$HOME/python-dev/usr/include"
if [ -f "$PYINC/python3.12/Python.h" ]; then
  export C_INCLUDE_PATH="$PYINC:$PYINC/python3.12:$PYINC/aarch64-linux-gnu/python3.12"
  export CPLUS_INCLUDE_PATH="$C_INCLUDE_PATH"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/ft-triton-cache}"
fi

export FINETUNE_BASE_MODEL="${FINETUNE_BASE_MODEL:-$HOME/models/Qwen4-35B-A3B-HF}"
export LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/qwen4-spark/llama.cpp-b12994}"

RUN_PYTHON=$(resolve_python) || exit 1
timeout --signal=TERM --kill-after=120 "$NODE_B_TIMEOUT" \
  "$RUN_PYTHON" -B "$ROOT/scripts/node_b_scheduled_train.py" \
  --state-dir "$NODE_B_STATE_DIR" \
  --params-b 35.0 \
  --weight-dtype nf4 \
  --available-gib "$NODE_B_MIN_AVAIL_GIB" \
  "$@" 2>&1 | tee -a "$NODE_B_LOG"
exit "${PIPESTATUS[0]}"
