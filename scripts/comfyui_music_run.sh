#!/usr/bin/env bash
# Start/stop/inspect the isolated HELIX music service (MusicGen-small).
#
#   scripts/comfyui_music_run.sh start|stop|restart|status|logs|free
#
# Runs a second container from the same helix-comfy:local image. It is isolated
# on 127.0.0.1:8189, has its own memory cap, lazily loads MusicGen-small only
# when a job arrives, and unloads it after an idle period. It never touches
# ComfyUI's container or port 8188.
set -euo pipefail

NAME="${HELIX_MUSIC_NAME:-helix-music}"
IMAGE="${HELIX_COMFY_IMAGE:-helix-comfy:local}"
DATA_ROOT="${HELIX_COMFY_DATA_ROOT:-/home/nollspark/comfyui-data}"
PORT="${HELIX_MUSIC_PORT:-8189}"

prepare_dirs() { mkdir -p "$DATA_ROOT"/music/models "$DATA_ROOT/output/music"; }

start() {
  prepare_dirs
  if docker container inspect "$NAME" >/dev/null 2>&1; then
    if [ "$(docker container inspect -f '{{.State.Running}}' "$NAME")" = "true" ]; then
      echo "$NAME already running"; return 0
    fi
    docker rm "$NAME" >/dev/null
  fi
  docker run -d --name "$NAME" --restart unless-stopped --runtime nvidia \
    --network bridge -p "127.0.0.1:${PORT}:8189" \
    --read-only --tmpfs /tmp:rw,noexec,nosuid,size=1g \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --memory=12g --cpus=8 \
    -e HOME=/tmp -e HF_HOME=/data/cache/huggingface \
    -v "$DATA_ROOT:/data" \
    --entrypoint python "$IMAGE" /opt/helix-music/music_server.py \
    --data /data --host 0.0.0.0 --port 8189
  echo "started $NAME on 127.0.0.1:$PORT (data $DATA_ROOT)"
}

stop() { docker stop "$NAME" >/dev/null 2>&1 || true; echo "stopped $NAME"; }
status() {
  docker ps -a --filter "name=^${NAME}$" --format 'container {{.Names}} {{.Status}} image={{.Image}}'
  curl -sS --max-time 5 "http://127.0.0.1:${PORT}/system_stats" || echo "music endpoint not answering"
}
logs() { docker logs --tail "${2:-200}" "$NAME"; }
free_mem() { curl -sS --max-time 10 -X POST -H 'Content-Type: application/json' -d '{}' "http://127.0.0.1:${PORT}/free" || true; }

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) status ;;
  logs) logs "$@" ;;
  free) free_mem ;;
  *) echo "usage: $0 start|stop|restart|status|logs|free" >&2; exit 2 ;;
esac
