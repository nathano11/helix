#!/usr/bin/env bash
# CANDIDATE (NOT DEPLOYED, NOT MEASURED): known-good serve-1m-vision.sh plus the
# built-in Qwen4 MTP speculative-decoding heads. The Q8_K_XL GGUF already contains
# the MTP layer (blk.40.nextn.* tensors are present; llama.cpp currently logs them
# as "unused tensor ... ignoring" because --spec-type is unset).
#
# Requires an approved maintenance window and the gated measurement below:
#   deploy/llama-opt-tune.py burnin/confirm  (state: ~/helix-state/llm-tuning/)
# Adoption gate (qwen_learning.gpu_autotune): >=2 valid, quality-equal wins at
# >=1.05x decode; greedy output must be byte-identical to the known-good service.
# Rollback: restore serve-1m-vision.sh (or start llama.service) and restart.
set -euo pipefail
cd "$HOME/qwen4-spark"

lora=()
if [ -f "$HOME/qwen4-spark/preload-lora.txt" ]; then
  candidate=$(head -c 4096 "$HOME/qwen4-spark/preload-lora.txt" | tr -d '\r\n')
  case "$candidate" in
    /*.gguf)
      if [ -f "$candidate" ]; then
        lora=(--lora-scaled "$candidate:0.0")
        echo "serve-1m-vision-mtp: preloading staged LoRA $candidate at scale 0.0" >&2
      else
        echo "serve-1m-vision-mtp: WARNING preload-lora.txt points at a missing file; serving base model" >&2
      fi
      ;;
    *) echo "serve-1m-vision-mtp: WARNING preload-lora.txt is not an absolute .gguf path; serving base model" >&2 ;;
  esac
fi

# MTP sweep: try --spec-draft-n-max 2, then 3/4 (vendor reports gain from draft
# tokens 2-3: mean accepted length 3.07 at n-max 3; more draft tokens can regress).
exec "$HOME/qwen4-spark/build/bin/llama-server" \
  --host 127.0.0.1 --port 8091 --alias qwen4-35b-a3b \
  -m models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -c 1048576 -np 1 -ngl 99 -fa on -b 4096 -ub 1024 \
  --mmproj models/vision/mmproj-BF16.gguf \
  -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  "${lora[@]}"
