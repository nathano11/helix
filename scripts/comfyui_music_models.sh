#!/usr/bin/env bash
# Fetch MusicGen-small weights for the isolated HELIX music service (port 8189).
#
#   scripts/comfyui_music_models.sh
#
# facebook/musicgen-small is 300M parameters, ~2.36 GiB fp32. It is the only
# music model small enough to run inside the ~5.7 GiB of free unified GPU memory
# next to the live llama-server; ACE-Step 1.5 (10 GiB) does not fit and is left
# as a documented staged option. License: CC-BY-NC-4.0 (non-commercial).
set -euo pipefail
DATA_ROOT="${HELIX_COMFY_DATA_ROOT:-/home/nollspark/comfyui-data}"
DEST="$DATA_ROOT/music/models/musicgen-small"
BASE="https://huggingface.co/facebook/musicgen-small/resolve/main"
mkdir -p "$DEST"

# name|expected bytes (from the HuggingFace file listing)
FILES=(
  "config.json|7866"
  "generation_config.json|224"
  "model.safetensors|2364427288"
  "preprocessor_config.json|275"
  "special_tokens_map.json|2201"
  "spiece.model|791656"
  "tokenizer.json|2422095"
  "tokenizer_config.json|2366"
)

for row in "${FILES[@]}"; do
  name="${row%%|*}"
  want="${row##*|}"
  path="$DEST/$name"
  if [ -f "$path" ] && [ "$(stat -c%s "$path")" = "$want" ]; then
    echo "present $name ($want bytes)"
  else
    echo "fetching $name ($want bytes) <- $BASE/$name"
    curl -fL --retry 5 --retry-delay 5 -C - --connect-timeout 20 -o "$path" "$BASE/$name"
    got="$(stat -c%s "$path")"
    if [ "$got" != "$want" ]; then
      echo "ERROR: $name size $got != expected $want" >&2
      exit 3
    fi
  fi
  sha256sum "$path"
done

python3 - "$DEST" <<'PY'
import datetime, hashlib, json, os, sys
root = sys.argv[1]
files = []
for name in sorted(os.listdir(root)):
    path = os.path.join(root, name)
    if not os.path.isfile(path):
        continue
    files.append({"path": name, "bytes": os.path.getsize(path)})
inv = {"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
       "model": "facebook/musicgen-small", "license": "CC-BY-NC-4.0",
       "files": files}
with open(os.path.join(root, "inventory.json"), "w", encoding="utf-8") as fh:
    json.dump(inv, fh, indent=2)
    fh.write("\n")
print(json.dumps(inv, indent=2))
PY
