#!/bin/sh
# HELIX ComfyUI container entrypoint.
#
# The flags below are the deployment contract (loopback-only is enforced by the
# docker -p binding, /data is the only writable mount, and the memory flags keep
# headroom for the live llama-server). A caller may append extra flags for a
# measured A/B test, e.g.:
#
#   HELIX_COMFY_EXTRA_ARGS="--fast" scripts/comfyui_run.sh restart
set -eu
exec python main.py   --listen 0.0.0.0 --port 8188 --disable-auto-launch   --base-directory /data --reserve-vram 1 --disable-pinned-memory "$@"
