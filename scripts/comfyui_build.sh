#!/usr/bin/env bash
# Build the HELIX ComfyUI image on the Spark host (never pulls the 18 GB base).
#
#   scripts/comfyui_build.sh [--no-cache]
#
# Build context is deploy/comfyui/ (Dockerfile + the HELIX music service only),
# so the build does not depend on the rest of the checkout. The base image
# helix-gpu:local must already exist on the host (see deploy/gpu/Dockerfile).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${HELIX_COMFY_IMAGE:-helix-comfy:local}"
CONTEXT="$ROOT/deploy/comfyui"
EXTRA=()
if [ "${1:-}" = "--no-cache" ]; then
  EXTRA+=(--no-cache)
fi

if ! docker image inspect helix-gpu:local >/dev/null 2>&1; then
  echo "ERROR: base image helix-gpu:local is missing; build deploy/gpu/Dockerfile first" >&2
  exit 2
fi

echo "building $IMAGE from $CONTEXT (base helix-gpu:local)"
docker build "${EXTRA[@]}" -f "$CONTEXT/Dockerfile" -t "$IMAGE" "$CONTEXT"
docker image inspect "$IMAGE" --format 'image {{.RepoTags}} size={{.Size}} created={{.Created}}'
