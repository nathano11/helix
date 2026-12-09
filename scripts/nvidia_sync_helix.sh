#!/usr/bin/env bash
# NVIDIA Sync Custom Application entrypoint for HELIX on DGX Spark.
#
# Ensures HELIX UI is running on port 8094 (preferring systemd helix.service,
# falling back to ~/helix/.venv/bin/python -m qwen_learning serve), waits for
# http://127.0.0.1:8094/health, and stays attached so NVIDIA Sync keeps the
# forwarded port open.
#
# Usage:
#   bash ~/helix/scripts/nvidia_sync_helix.sh
#   bash ~/helix/scripts/nvidia_sync_helix.sh --port 8094
#   bash ~/helix/scripts/nvidia_sync_helix.sh --ensure-only --port 8094
#   bash ~/helix/scripts/nvidia_sync_helix.sh --dry-run
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

UI_HOST="0.0.0.0"
UI_PORT="8094"
LLAMA_PORT="8091"
MODEL_ALIAS="qwen4-35b-a3b"
STATE_DIR="${HOME}/helix-state"
WAIT_TIMEOUT="30"
ENSURE_ONLY="0"
DRY_RUN="0"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --host)
      UI_HOST="$2"
      shift 2
      ;;
    --port)
      UI_PORT="$2"
      shift 2
      ;;
    --llama-port)
      LLAMA_PORT="$2"
      shift 2
      ;;
    --model)
      MODEL_ALIAS="$2"
      shift 2
      ;;
    --state)
      STATE_DIR="$2"
      shift 2
      ;;
    --wait)
      WAIT_TIMEOUT="$2"
      shift 2
      ;;
    --ensure-only)
      ENSURE_ONLY="1"
      shift
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    -h|--help)
      sed -n '2,13p' "$0"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

HEALTH_URL="http://127.0.0.1:${UI_PORT}/health"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="python3"
fi

if [ "${DRY_RUN}" = "1" ]; then
  cat <<EOF
{
  "mode": "dry_run",
  "launcher": "nvidia_sync_helix",
  "repo_dir": "${REPO_DIR}",
  "python_bin": "${PYTHON_BIN}",
  "ui_host": "${UI_HOST}",
  "ui_port": ${UI_PORT},
  "llama_port": ${LLAMA_PORT},
  "model_alias": "${MODEL_ALIAS}",
  "state_dir": "${STATE_DIR}",
  "health_url": "${HEALTH_URL}",
  "ensure_only": ${ENSURE_ONLY},
  "wait_timeout": ${WAIT_TIMEOUT}
}
EOF
  exit 0
fi

health_ok() {
  curl -fsS --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1
}

wait_for_health() {
  local elapsed=0
  while [ "${elapsed}" -lt "${WAIT_TIMEOUT}" ]; do
    if health_ok; then
      return 0
    fi
    sleep 1
    elapsed=$((elapsed + 1))
  done
  return 1
}

CHILD_PID=""
cleanup() {
  if [ -n "${CHILD_PID}" ] && kill -0 "${CHILD_PID}" 2>/dev/null; then
    kill "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM EXIT

if ! health_ok; then
  if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files helix.service >/dev/null 2>&1; then
    echo "[helix-sync] Starting systemd helix.service ..."
    sudo -n systemctl start helix.service >/dev/null 2>&1 || true
  fi
fi

if ! health_ok; then
  echo "[helix-sync] Launching HELIX UI via ${PYTHON_BIN} on ${UI_HOST}:${UI_PORT} ..."
  mkdir -p "${STATE_DIR}"
  "${PYTHON_BIN}" -m qwen_learning \
    --state "${STATE_DIR}" \
    --base-url "http://127.0.0.1:${LLAMA_PORT}" \
    --model "${MODEL_ALIAS}" \
    serve --host "${UI_HOST}" --port "${UI_PORT}" &
  CHILD_PID=$!
fi

if ! wait_for_health; then
  echo "[helix-sync] ERROR: HELIX did not become healthy at ${HEALTH_URL} within ${WAIT_TIMEOUT}s" >&2
  exit 1
fi

echo "[helix-sync] ready: http://127.0.0.1:${UI_PORT}/"

if [ "${ENSURE_ONLY}" = "1" ]; then
  if [ -n "${CHILD_PID}" ]; then
    # Detach child if we spawned a fallback process in --ensure-only mode.
    trap - INT TERM EXIT
  fi
  exit 0
fi

# Foreground keep-alive for NVIDIA Sync Custom Application lifecycle.
if [ -n "${CHILD_PID}" ]; then
  wait "${CHILD_PID}"
else
  trap 'exit 0' INT TERM
  while health_ok; do
    sleep 5
  done
fi
