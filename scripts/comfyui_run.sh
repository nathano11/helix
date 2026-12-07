#!/usr/bin/env bash
# Start/stop/inspect the persisted HELIX ComfyUI container on the Spark host.
#
#   scripts/comfyui_run.sh start|stop|restart|status|logs|free
#
# Safety contract (from the read-only Spark audit):
#   - publish loopback only: 127.0.0.1:8188 (never 0.0.0.0)
#   - bridge network, read-only root, noexec /tmp tmpfs, cap-drop ALL,
#     no-new-privileges, 24 GiB memory cap, 12 CPUs, NVIDIA runtime
#   - only /home/nollspark/comfyui-data is mounted writable (/data)
#   - ComfyUI gets --reserve-vram 1 --disable-pinned-memory
set -euo pipefail

NAME="${HELIX_COMFY_NAME:-helix-comfy}"
IMAGE="${HELIX_COMFY_IMAGE:-helix-comfy:local}"
DATA_ROOT="${HELIX_COMFY_DATA_ROOT:-/home/nollspark/comfyui-data}"
PORT="${HELIX_COMFY_PORT:-8188}"
# Optional extra ComfyUI flags for a measured A/B test (e.g. "--fast").
EXTRA_ARGS="${HELIX_COMFY_EXTRA_ARGS:-}"

prepare_dirs() {
  mkdir -p "$DATA_ROOT"/{models/checkpoints,models/upscale_models,input,output,user,temp,cache}
}

start() {
  prepare_dirs
  if docker container inspect "$NAME" >/dev/null 2>&1; then
    if [ "$(docker container inspect -f '{{.State.Running}}' "$NAME")" = "true" ]; then
      echo "$NAME already running"
      return 0
    fi
    docker rm "$NAME" >/dev/null
  fi
  # Extra flags need the image entrypoint hook. Images built before the hook was
  # added have ENTRYPOINT=[] and a python CMD, so appending args would replace the
  # CMD; fall back to an explicit ComfyUI command for those images.
  local entry
  entry="$(docker image inspect "$IMAGE" --format '{{json .Config.Entrypoint}}' 2>/dev/null || echo null)"
  local -a command=()
  if [ "$entry" = "null" ] || [ "$entry" = "[]" ]; then
    if [ -n "$EXTRA_ARGS" ]; then
      echo "WARNING: $IMAGE has no entrypoint hook; using explicit ComfyUI command + extras" >&2
      # shellcheck disable=SC2086 - deliberate word splitting of the flag list
      command=(python main.py --listen 0.0.0.0 --port 8188 --disable-auto-launch \
        --base-directory /data --reserve-vram 1 --disable-pinned-memory $EXTRA_ARGS)
    fi
  else
    # shellcheck disable=SC2086
    command=($EXTRA_ARGS)
  fi
  docker run -d --name "$NAME" --restart unless-stopped --runtime nvidia \
    --network bridge -p "127.0.0.1:${PORT}:8188" \
    --read-only --tmpfs /tmp:rw,noexec,nosuid,size=2g \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --memory=24g --cpus=12 \
    -e HOME=/tmp \
    -v "$DATA_ROOT:/data" \
    "$IMAGE" "${command[@]}"
  echo "started $NAME on 127.0.0.1:$PORT (data $DATA_ROOT) extra=[$EXTRA_ARGS]"
}

stop() { docker stop "$NAME" >/dev/null 2>&1 || true; echo "stopped $NAME"; }

status() {
  docker ps -a --filter "name=^${NAME}$" --format 'container {{.Names}} {{.Status}} image={{.Image}}'
  curl -sS --max-time 5 "http://127.0.0.1:${PORT}/system_stats" || echo "comfyui endpoint not answering"
}

logs() { docker logs --tail "${2:-200}" "$NAME"; }

free_mem() { # unload resident models so a bounded test does not squat GPU memory
  curl -sS --max-time 10 -X POST -H 'Content-Type: application/json' \
    -d '{"unload_models":true,"free_memory":true}' \
    "http://127.0.0.1:${PORT}/free" || true
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  logs) logs "$@" ;;
  free) free_mem ;;
  *) echo "usage: $0 start|stop|restart|status|logs|free" >&2; exit 2 ;;
esac
