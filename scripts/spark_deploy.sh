#!/usr/bin/env bash
# One-command Spark update for HELIX: pull, install the systemd units and the
# company tick timer, restart the services, and verify. The model server
# restart is opt-in (--model) because it costs ~60 s of load time.
#
#   bash scripts/spark_deploy.sh                  # pull + HELIX + autonomy + verify
#   bash scripts/spark_deploy.sh --model          # ... and install/restart the model server
#   bash scripts/spark_deploy.sh --no-pull        # deploy the current checkout
#   bash scripts/spark_deploy.sh --enable-sleep   # opt-in: enable maintenance-gated sleep timer
#   bash scripts/spark_deploy.sh --enable-node-b-train # opt-in: enable maintenance-gated Node B timer
#
# sudo password: set HELIX_SUDO_PASS (never stored in the repo) or let sudo
# prompt once. Units are installed from the repo only when they changed.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
PULL=1
MODEL=0
ENABLE_SLEEP=0
ENABLE_NODE_B_TRAIN=0
for arg in "$@"; do
  case "$arg" in
    --no-pull) PULL=0 ;;
    --model) MODEL=1 ;;
    --enable-sleep) ENABLE_SLEEP=1 ;;
    --enable-node-b-train) ENABLE_NODE_B_TRAIN=1 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg"; exit 2 ;;
  esac
done

echo "== HELIX deploy $(date '+%Y-%m-%d %H:%M:%S') =="
if [ "$PULL" = 1 ]; then
  git fetch --quiet origin || { echo "FATAL: git fetch failed"; exit 1; }
  git pull --ff-only || { echo "FATAL: not a clean fast-forward"; exit 1; }
fi
chmod +x scripts/tts_piper.sh scripts/spark_sleep_maintenance.sh scripts/spark_node_b_maintenance.sh 2>/dev/null || true
echo "HEAD: $(git log --oneline -1)"

PW=${HELIX_SUDO_PASS:-}
# The Windows wrapper pipes the password on stdin. Only read it when the env
# var is absent: when this script is itself piped over ssh, stdin is the
# script stream, so callers using that path pass HELIX_SUDO_PASS explicitly.
if [ -z "$PW" ] && [ ! -t 0 ]; then IFS= read -r PW || true; fi
sudo_run() {
  if [ -n "$PW" ]; then printf '%s\n' "$PW" | sudo -S -p '' "$@"; else sudo "$@"; fi
}
if ! sudo_run true >/dev/null 2>&1; then
  echo "FATAL: sudo unavailable (set HELIX_SUDO_PASS or run from a sudo-capable account)"
  exit 1
fi

# The bearer key lives outside the checkout and survives upgrades. Publish the
# complete file atomically, even if two installs run together.
inference_env="$HOME/.config/helix/inference.env"
if [ ! -f "$inference_env" ]; then
  python3 - "$inference_env" <<'PY' || exit 1
import os, secrets, sys, tempfile
from pathlib import Path

path = Path(sys.argv[1])
path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="ascii") as tmp:
    tmp.write("HELIX_INFERENCE_API_KEY=" + secrets.token_urlsafe(32) + "\n")
    tmp.flush()
    os.fsync(tmp.fileno())
    try:
        os.link(tmp.name, path)
    except FileExistsError:
        pass
PY
fi

# The dedicated Omni Gateway token lives outside the checkout too (mode 0600).
omni_env="$HOME/.config/helix/omni.env"
if [ ! -f "$omni_env" ]; then
  python3 - "$omni_env" <<'PY' || exit 1
import os, secrets, sys, tempfile
from pathlib import Path

path = Path(sys.argv[1])
path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="ascii") as tmp:
    tmp.write("HELIX_OMNI_TOKEN=" + secrets.token_urlsafe(32) + "\n")
    tmp.flush()
    os.fsync(tmp.fileno())
    os.chmod(tmp.name, 0o600)
    try:
        os.link(tmp.name, path)
    except FileExistsError:
        pass
PY
fi

# Declaratively bridge ~/ft-venv site-packages (torch/CUDA) into the repo .venv
# via helix_ft_venv.pth whenever both venvs exist with the same Python X.Y.
if [ -x "$ROOT/.venv/bin/python" ] && [ -x "$HOME/ft-venv/bin/python" ]; then
  venv_pyver=$("$ROOT/.venv/bin/python" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || true)
  ft_pyver=$("$HOME/ft-venv/bin/python" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || true)
  venv_site=$("$ROOT/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib") or "")' 2>/dev/null || true)
  ft_site=$("$HOME/ft-venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib") or "")' 2>/dev/null || true)
  if [ -n "$venv_pyver" ] && [ "$venv_pyver" = "$ft_pyver" ] && [ -d "$venv_site" ] && [ -d "$ft_site" ] && [ "$venv_site" != "$ft_site" ]; then
    pth_file="$venv_site/helix_ft_venv.pth"
    python3 - "$pth_file" "$ft_site" <<'PY' || echo "WARN: failed to update $pth_file"
import os, sys, tempfile
from pathlib import Path

pth = Path(sys.argv[1])
ft_dir = Path(sys.argv[2]).resolve()
if pth.parent.resolve() == ft_dir:
    sys.exit(0)
target = str(ft_dir) + "\n"
if pth.is_file() and pth.read_text(encoding="utf-8", errors="ignore") == target:
    sys.exit(0)
fd, tmp = tempfile.mkstemp(dir=str(pth.parent), prefix=".helix_ft_venv.", suffix=".tmp")
try:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(target)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, pth)
    print(f"installed {pth} -> {ft_dir}")
except BaseException:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
PY
  elif [ -n "$venv_pyver" ] && [ -n "$ft_pyver" ] && [ "$venv_pyver" != "$ft_pyver" ]; then
    echo "WARN: skipping helix_ft_venv.pth bridge (Python minor mismatch: .venv=$venv_pyver vs ft-venv=$ft_pyver)"
  fi
fi

SYSTEMD=/etc/systemd/system
changed=0
install_unit() {
  local src=$1 name=$2
  if ! sudo_run cmp -s "$src" "$SYSTEMD/$name"; then
    echo "installing $name"
    sudo_run cp "$src" "$SYSTEMD/$name"
    changed=1
  fi
}
install_unit "$ROOT/helix.service" helix.service
install_unit "$ROOT/deploy/llama.service" llama.service
install_unit "$ROOT/deploy/helix-autonomy.service" helix-autonomy.service
# Company worker template unit (one instance per named worker). It is not
# enabled/started by deploy: scripts/company_reconcile.py (called by the
# autonomy driver each cycle) or an operator starts helix-worker@<name>.service
# only for the current company roster.
install_unit "$ROOT/deploy/helix-worker@.service" "helix-worker@.service"
# Company tick timer: one bounded oneshot company.tick every 5 minutes. It is
# independent of the autonomy driver (completions keep being observed while
# autonomy is paused/restarting) and runs as nollspark over ~/helix-state with
# no sudo; the script itself exits 0 with a skipped summary when company_mode
# or company_workers are off. The oneshot .service is not enabled: the timer
# drives it.
install_unit "$ROOT/deploy/helix-company-tick.service" helix-company-tick.service
install_unit "$ROOT/deploy/helix-company-tick.timer" helix-company-tick.timer
# GPU/torch tuning timer: bounded receipts, no source/system mutation. Enable it
# only when the helix-gpu:local image has been built on this host.
install_unit "$ROOT/deploy/helix-gpu-tune.service" helix-gpu-tune.service
install_unit "$ROOT/deploy/helix-gpu-tune.timer" helix-gpu-tune.timer
# Recursive self-improvement cycle: bounded meta-policy adaptation + preserved
# explore/branch records for every learning domain (no source or setting writes).
install_unit "$ROOT/deploy/helix-improve.service" helix-improve.service
install_unit "$ROOT/deploy/helix-improve.timer" helix-improve.timer
# Unified Omni Gateway (verified Unified/Cortical checkpoint + /api/omni/chat).
install_unit "$ROOT/deploy/helix-omni-gateway.service" helix-omni-gateway.service
# Node B split-brain learner endpoint (token-gated; refresh when learner.env or unit exists).
if [ -f "$ROOT/deploy/helix-split-brain-learner.service" ] && { [ -f "$HOME/.config/helix/learner.env" ] || [ -f "$SYSTEMD/helix-split-brain-learner.service" ]; }; then
  install_unit "$ROOT/deploy/helix-split-brain-learner.service" helix-split-brain-learner.service
fi
# Nightly sleep consolidation & Node B training units: installed ONLY behind
# their maintenance-gate wrappers (scripts/spark_sleep_maintenance.sh and
# scripts/spark_node_b_maintenance.sh) and NEVER enabled without explicit opt-in.
if [ "$ENABLE_SLEEP" = 1 ]; then
  install_unit "$ROOT/deploy/helix-sleep.service" helix-sleep.service
  install_unit "$ROOT/deploy/helix-sleep.timer" helix-sleep.timer
elif [ -f "$SYSTEMD/helix-sleep.service" ]; then
  # Upgrade safety: refresh any previously installed ungated unit and disable timer.
  install_unit "$ROOT/deploy/helix-sleep.service" helix-sleep.service
  sudo_run systemctl disable --now helix-sleep.timer >/dev/null 2>&1 || true
fi
if [ "$ENABLE_NODE_B_TRAIN" = 1 ]; then
  install_unit "$ROOT/deploy/helix-node-b-train.service" helix-node-b-train.service
  install_unit "$ROOT/deploy/helix-node-b-train.timer" helix-node-b-train.timer
elif [ -f "$SYSTEMD/helix-node-b-train.service" ]; then
  # Upgrade safety: refresh any previously installed ungated unit and disable timer.
  install_unit "$ROOT/deploy/helix-node-b-train.service" helix-node-b-train.service
  sudo_run systemctl disable --now helix-node-b-train.timer >/dev/null 2>&1 || true
fi
# Fast-forward-only repo & artifact sync timer (never force-pushes or resets).
install_unit "$ROOT/deploy/helix-sync.service" helix-sync.service
install_unit "$ROOT/deploy/helix-sync.timer" helix-sync.timer
[ "$changed" = 1 ] && sudo_run systemctl daemon-reload
for unit in helix.service llama.service helix-autonomy.service; do
  sudo_run systemctl enable "$unit" >/dev/null 2>&1
done
if [ -x "$HOME/ft-venv/bin/python" ]; then
  sudo_run systemctl enable helix-omni-gateway.service >/dev/null 2>&1
else
  echo "helix-omni-gateway.service NOT enabled (missing ~/ft-venv/bin/python with torch)"
fi
if [ -f "$HOME/.config/helix/learner.env" ] && [ -f "$SYSTEMD/helix-split-brain-learner.service" ]; then
  sudo_run systemctl enable helix-split-brain-learner.service >/dev/null 2>&1 || true
fi
# Enable + (re)start only the timer; restarting is harmless and makes the
# schedule pick up a changed unit after deploy. Never enable the oneshot
# service itself, and never auto-start every company worker.
sudo_run systemctl enable helix-company-tick.timer >/dev/null 2>&1
sudo_run systemctl restart helix-company-tick.timer 2>/dev/null \
  || sudo_run systemctl start helix-company-tick.timer 2>/dev/null || true
# GPU tuning timer is opt-in by image presence: no image means no wasted runs.
if docker image inspect helix-gpu:local >/dev/null 2>&1; then
  sudo_run systemctl enable helix-gpu-tune.timer >/dev/null 2>&1
  sudo_run systemctl restart helix-gpu-tune.timer 2>/dev/null \
    || sudo_run systemctl start helix-gpu-tune.timer 2>/dev/null || true
  echo "helix-gpu-tune.timer enabled (image present)"
else
  echo "helix-gpu-tune.timer NOT enabled (build helix-gpu:local first)"
fi
# Self-improvement cycle & fast-forward sync timer: safe (no memory contention with llama).
for tunit in helix-improve.timer helix-sync.timer; do
  sudo_run systemctl enable "$tunit" >/dev/null 2>&1
  sudo_run systemctl restart "$tunit" 2>/dev/null \
    || sudo_run systemctl start "$tunit" 2>/dev/null || true
done

# --- passwordless pause/resume for the model + service units ------------
# The maintenance-gated sleep/finetune runners pause llama.service and
# helix-autonomy.service for memory and resume them on any exit; that must
# work unattended. Unit installation still needs the password.
if ! sudo_run cmp -s "$ROOT/deploy/helix-sudoers" /etc/sudoers.d/helix-services; then
  echo "installing the sudoers drop-in (service stop/start without a password)"
  tmp=$(mktemp)
  cp "$ROOT/deploy/helix-sudoers" "$tmp"
  sudo_run chown root:root "$tmp"
  sudo_run chmod 440 "$tmp"
  if sudo_run visudo -cf "$tmp" >/dev/null 2>&1; then
    sudo_run cp "$tmp" /etc/sudoers.d/helix-services
    sudo_run systemctl reset-failed 2>/dev/null || true
  else
    echo "WARN: deploy/helix-sudoers failed visudo validation; not installed"
  fi
  sudo_run rm -f "$tmp"
fi

# Enable sleep / Node B timers ONLY when explicitly requested AND maintenance
# gate prerequisites (wrapper + validated sudoers drop-in + ft-venv) are present.
if [ "$ENABLE_SLEEP" = 1 ]; then
  if [ -x "$ROOT/scripts/spark_sleep_maintenance.sh" ] && [ -f /etc/sudoers.d/helix-services ] && [ -x "$HOME/ft-venv/bin/python" ]; then
    sudo_run systemctl enable helix-sleep.timer >/dev/null 2>&1
    sudo_run systemctl restart helix-sleep.timer 2>/dev/null \
      || sudo_run systemctl start helix-sleep.timer 2>/dev/null || true
    echo "helix-sleep.timer enabled (maintenance gate verified)"
  else
    echo "WARN: refusing to enable helix-sleep.timer (missing maintenance gate wrapper, sudoers drop-in, or ft-venv)"
  fi
else
  echo "helix-sleep.timer NOT enabled (pass --enable-sleep to install behind maintenance gate)"
fi

if [ "$ENABLE_NODE_B_TRAIN" = 1 ]; then
  if [ -x "$ROOT/scripts/spark_node_b_maintenance.sh" ] && [ -f /etc/sudoers.d/helix-services ] && [ -x "$HOME/ft-venv/bin/python" ]; then
    sudo_run systemctl enable helix-node-b-train.timer >/dev/null 2>&1
    sudo_run systemctl restart helix-node-b-train.timer 2>/dev/null \
      || sudo_run systemctl start helix-node-b-train.timer 2>/dev/null || true
    echo "helix-node-b-train.timer enabled (maintenance gate verified)"
  else
    echo "WARN: refusing to enable helix-node-b-train.timer (missing maintenance gate wrapper, sudoers drop-in, or ft-venv)"
  fi
else
  echo "helix-node-b-train.timer NOT enabled (pass --enable-node-b-train to install behind maintenance gate)"
fi

# --- model server (systemd-owned) ---------------------------------------
model_started=0
if [ "$MODEL" = 1 ]; then
  echo "=== installing the model launch script and restarting llama.service ==="
  install -m 700 "$ROOT/deploy/serve-1m-vision.sh" "$HOME/qwen4-spark/serve-1m-vision.sh"
  # A bare llama-server (old manual launch or an experiment) must not hold
  # the port while systemd starts the unit, or the unit loops in auto-restart.
  sudo_run systemctl stop llama.service >/dev/null 2>&1 || true
  pkill -f 'llama-server.*--port 8091' 2>/dev/null || true
  for _ in $(seq 1 30); do pgrep -f 'llama-server.*--port 8091' >/dev/null || break; sleep 1; done
  sudo_run systemctl start llama.service
  model_started=1
elif ! systemctl is-active --quiet llama.service; then
  # Migrate a bare llama-server (from an older manual launch) to systemd.
  if pgrep -f 'llama-server.*--port 8091' >/dev/null; then
    echo "=== migrating the bare llama-server process to llama.service ==="
    pkill -f 'llama-server.*--port 8091' 2>/dev/null || true
    for _ in $(seq 1 30); do pgrep -f 'llama-server.*--port 8091' >/dev/null || break; sleep 1; done
  fi
  sudo_run systemctl start llama.service
  model_started=1
fi

# --- HELIX service ------------------------------------------------------
# A manual process (e.g. left by an older fallback) must not hold the port.
pkill -f 'qwen_learning.*--port 8094' 2>/dev/null || true
sleep 1
if systemctl is-active --quiet helix.service; then
  sudo_run systemctl restart helix.service
else
  sudo_run systemctl start helix.service
fi

# --- autonomy driver & omni gateway -------------------------------------
# Always restart: no durable in-flight work, and "start" on an already-active
# unit is a no-op that would keep OLD code running.
sudo_run systemctl restart helix-autonomy.service 2>/dev/null \
  || sudo_run systemctl start helix-autonomy.service 2>/dev/null || true
if [ -x "$HOME/ft-venv/bin/python" ]; then
  sudo_run systemctl restart helix-omni-gateway.service 2>/dev/null \
    || sudo_run systemctl start helix-omni-gateway.service 2>/dev/null || true
fi
if systemctl is-active --quiet helix-split-brain-learner.service || [ -f "$HOME/.config/helix/learner.env" ]; then
  sudo_run systemctl restart helix-split-brain-learner.service 2>/dev/null \
    || sudo_run systemctl start helix-split-brain-learner.service 2>/dev/null || true
fi

# --- verify -------------------------------------------------------------
hok=0
for _ in $(seq 1 60); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:8094/health 2>/dev/null)" = "200" ] && { hok=1; break; }
  sleep 2
done
if [ "$MODEL" = 1 ] || [ "$model_started" = 1 ]; then
  mok=0
  for _ in $(seq 1 150); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8091/health 2>/dev/null)" = "200" ] && { mok=1; break; }
    sleep 2
  done
  [ "$mok" = 1 ] || echo "WARN: model server not healthy yet"
fi
TOKEN=$(awk '/--token/ {for (i=1;i<=NF;i++) if ($i=="--token") print $(i+1)}' "$SYSTEMD/helix.service" 2>/dev/null | tail -1)
# No hard-coded fallback: a literal default here ends up in git history and never matches the
# random per-start token a service launched without --token generates. Use HELIX_UI_TOKEN if set;
# otherwise the authenticated /api/learned probe below is skipped, not guessed.
TOKEN=${TOKEN:-${HELIX_UI_TOKEN:-}}
echo "=== units ==="
for unit in llama.service helix.service helix-autonomy.service helix-omni-gateway.service helix-split-brain-learner.service; do
  printf '%-36s %s\n' "$unit" "$(systemctl is-active "$unit" 2>/dev/null)"
done
if [ -f "$SYSTEMD/helix-worker@.service" ]; then
  printf '%-36s %s\n' "helix-worker@ (template)" "installed"
  systemctl list-units --type=service --all --no-legend 'helix-worker@*.service' 2>/dev/null | head -8 || true
fi
for tunit in helix-company-tick.timer helix-improve.timer helix-sync.timer; do
  printf '%-36s %s\n' "$tunit" "$(systemctl is-active "$tunit" 2>/dev/null)"
done
if command -v systemctl >/dev/null 2>&1; then
  systemctl list-timers helix-company-tick.timer --no-legend 2>/dev/null | head -1 || true
fi
echo "=== health ==="
echo "helix=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8094/health)"
echo "llama=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8091/health)"
if [ -n "$TOKEN" ]; then
  echo "learned=$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 -H "X-Qwen-Token: $TOKEN" http://127.0.0.1:8094/api/learned)"
else
  echo "learned=skipped (no UI token known here; export HELIX_UI_TOKEN to check /api/learned)"
fi
curl -s --max-time 5 http://127.0.0.1:8091/props 2>/dev/null | grep -o '"n_ctx":[0-9]*' | head -1
# Check discovery separately from upstream health, with no model generation.
# curl reads the bearer header on stdin so it is absent from process arguments.
inference_http=$(
  . "$inference_env" &&
  printf 'Authorization: Bearer %s\n' "$HELIX_INFERENCE_API_KEY" |
    curl -s -o /dev/null -w '%{http_code}' --max-time 5 --header @- http://127.0.0.1:8094/v1/models
)
echo "HELIX /v1/models: HTTP $inference_http"
if [ "$hok" = 1 ] && [ "$inference_http" = "200" ]; then echo "DEPLOY_OK"; else echo "DEPLOY_FAIL"; exit 1; fi
