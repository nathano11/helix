#!/usr/bin/env bash
# Fetch ComfyUI model weights into the host data directory for helix-comfy.
#
#   scripts/comfyui_models.sh [--stage image|music|all]
#
# The default stage is "image": SD1.5 EMA fp16 (~2.1 GB) + RealESRGAN x4plus
# (~64 MiB). These are the only models that fit the currently available GPU
# memory next to the live llama-server (~5.7 GiB free of 121.7 GiB unified).
# Video/3D stage entries are documented in docs/COMFYUI.md and intentionally
# NOT downloaded by default: they need 10-18 GiB of weights and a paused llama.
#
# Downloads are resumable (`curl -C -`) and every file is re-hashed after
# download; a receipt is appended to /home/nollspark/comfyui-data/models/inventory.json.
set -euo pipefail

DATA_ROOT="${HELIX_COMFY_DATA_ROOT:-/home/nollspark/comfyui-data}"
MODELS="$DATA_ROOT/models"
STAGE="${HELIX_COMFY_STAGE:-image}"
if [ "${1:-}" = "--stage" ]; then
  STAGE="${2:?--stage needs image|music|all}"
fi

mkdir -p "$MODELS/checkpoints" "$MODELS/upscale_models" "$DATA_ROOT/output" "$DATA_ROOT/input" "$DATA_ROOT/user"

fetch() { # fetch <relative-dest> <url> <expected-bytes>
  local dest="$1" url="$2" want="$3"
  local path="$MODELS/$dest"
  if [ -f "$path" ] && [ "$(stat -c%s "$path")" = "$want" ]; then
    echo "present $dest ($(stat -c%s "$path") bytes)"
  else
    echo "fetching $dest ($want bytes) <- $url"
    curl -fL --retry 5 --retry-delay 5 -C - --connect-timeout 20 -o "$path" "$url"
    local got
    got="$(stat -c%s "$path")"
    if [ "$got" != "$want" ]; then
      echo "ERROR: $dest size $got != expected $want" >&2
      exit 3
    fi
  fi
  sha256sum "$path"
}

IMAGE_MODELS=(
  "checkpoints/v1-5-pruned-emaonly-fp16.safetensors|https://huggingface.co/Comfy-Org/stable-diffusion-1.5/resolve/main/v1-5-pruned-emaonly-fp16.safetensors|2132696762"
  "upscale_models/RealESRGAN_x4plus.safetensors|https://huggingface.co/Comfy-Org/Real-ESRGAN/resolve/main/RealESRGAN_x4plus.safetensors|66857836"
)

run_stage() {
  case "$1" in
    image) for m in "${IMAGE_MODELS[@]}"; do echo "$m"; done ;;
    music) echo "music weights are fetched by scripts/comfyui_music_models.sh" ;;
    *) echo "ERROR: unknown stage $1 (image|music|all)" >&2; exit 2 ;;
  esac
}

while IFS='|' read -r rel url size; do
  [ -z "$rel" ] && continue
  fetch "$rel" "$url" "$size"
done < <(run_stage "$STAGE")

python3 - "$MODELS" "$STAGE" <<'PY'
import datetime, json, os, sys
models, stage = sys.argv[1], sys.argv[2]
inv = {"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
       "stage": stage, "files": []}
for root, _dirs, files in os.walk(models):
    for name in sorted(files):
        if not name.endswith((".safetensors", ".ckpt", ".pth", ".pt")):
            continue
        path = os.path.join(root, name)
        inv["files"].append({"path": os.path.relpath(path, models),
                             "bytes": os.path.getsize(path)})
with open(os.path.join(models, "inventory.json"), "w", encoding="utf-8") as fh:
    json.dump(inv, fh, indent=2)
    fh.write("\n")
print(json.dumps(inv, indent=2))
PY
