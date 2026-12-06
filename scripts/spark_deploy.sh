#!/usr/bin/env bash
# One-command Spark update for HELIX.
#
#   bash scripts/spark_deploy.sh            # pull + systemd restart + verify
#   bash scripts/spark_deploy.sh --model    # ... and restart the model server
#   bash scripts/spark_deploy.sh --no-pull  # deploy the current checkout
#
# sudo password: set HELIX_SUDO_PASS (never stored in the repo) or let sudo
# prompt once. The service file is installed from helix.service when it
# differs, so a unit change ships with the code.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
PULL=1
MODEL=0
for arg in "$@"; do
  case "$arg" in
    --no-pull) PULL=0 ;;
    --model) MODEL=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg"; exit 2 ;;
  esac
done

echo "== HELIX deploy $(date '+%Y-%m-%d %H:%M:%S') =="
if [ "$PULL" = 1 ]; then
  git fetch --quiet origin || { echo "FATAL: git fetch failed"; exit 1; }
  git pull --ff-only || { echo "FATAL: not a clean fast-forward"; exit 1; }
fi
echo "HEAD: $(git log --oneline -1)"

PW=${HELIX_SUDO_PASS:-}
sudo_run() {
  if [ -n "$PW" ]; then printf '%s\n' "$PW" | sudo -S -p '' "$@"; else sudo "$@"; fi
}
if ! sudo_run true >/dev/null 2>&1; then
  echo "FATAL: sudo unavailable (set HELIX_SUDO_PASS or run from a sudo-capable account)"
  exit 1
fi

# --- HELIX service -------------------------------------------------------
if ! sudo_run cmp -s "$ROOT/helix.service" /etc/systemd/system/helix.service; then
  echo "installing new systemd unit"
  sudo_run cp "$ROOT/helix.service" /etc/systemd/system/helix.service
  sudo_run systemctl daemon-reload
fi
sudo_run systemctl enable helix.service >/dev/null 2>&1
# A manual process (e.g. left by a previous fallback) must not hold the port.
pkill -f 'qwen_learning.*--port 8094' 2>/dev/null || true
sleep 1
if systemctl is-active --quiet helix.service; then
  sudo_run systemctl restart helix.service
else
  sudo_run systemctl start helix.service
fi
ok=0
for _ in $(seq 1 60); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:8094/health 2>/dev/null)
  [ "$code" = "200" ] && { ok=1; break; }
  sleep 2
done
TOKEN=$(grep -o 'token [a-zA-Z0-9_-]*' /etc/systemd/system/helix.service 2>/dev/null | tail -1 | awk '{print $2}')
TOKEN=${TOKEN:-spark-helix-token}
echo "=== HELIX ==="
systemctl --no-pager --lines=0 status helix.service 2>/dev/null | head -4
echo "health=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8094/health)"
echo "learned=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 -H "X-Qwen-Token: $TOKEN" http://127.0.0.1:8094/api/learned)"
echo "llama=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8091/health)"

# --- Optional model server ----------------------------------------------
if [ "$MODEL" = 1 ]; then
  echo "=== restarting the model server from deploy/serve-1m-vision.sh ==="
  install -m 700 "$ROOT/deploy/serve-1m-vision.sh" "$HOME/qwen4-spark/serve-1m-vision.sh"
  pkill -f 'llama-server.*--port 8091' 2>/dev/null || true
  for _ in $(seq 1 30); do
    pgrep -f 'llama-server.*--port 8091' >/dev/null || break
    sleep 1
  done
  cd "$HOME/qwen4-spark" || exit 1
  umask 077
  setsid nohup bash ./serve-1m-vision.sh > server-vision.log 2>&1 < /dev/null &
  echo $! > server.pid
  mok=0
  for _ in $(seq 1 150); do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8091/health 2>/dev/null)
    [ "$code" = "200" ] && { mok=1; break; }
    sleep 2
  done
  echo "model_health=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8091/health)"
  curl -s --max-time 5 http://127.0.0.1:8091/props 2>/dev/null | grep -o '"n_ctx":[0-9]*' | head -1
  [ "$mok" = 1 ] || { echo "DEPLOY_FAIL: model server did not come up"; exit 1; }
fi

[ "$ok" = 1 ] && echo "DEPLOY_OK" || { echo "DEPLOY_FAIL"; exit 1; }
