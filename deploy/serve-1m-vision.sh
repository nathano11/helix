#!/usr/bin/env bash
# The live Spark model server: Qwen4-35B-A3B-UD-Q8_K_XL with the vision
# projector and the full 1M context, q8_0 KV cache. Installed to
# ~/qwen4-spark/serve-1m-vision.sh by scripts/spark_deploy.sh --model and
# managed by llama.service (/etc/systemd/system, Restart=always).
#
# 2 slots x full 1M context (2026-12-07 measured: total_slots=2, n_ctx_slot=1,048,576,
# 8GiB available at idle; parallel requests both completed; MTP n-max2 retained).
# Measured tuning (2026-12-06, 3 fresh 7000-token prompts per config,
# medians, same box): -b 4096 -ub 1024 processes prompt tokens at
# 2638 t/s vs 2501 t/s at the stock -b 2048 -ub 512 (~+5.5%).
# MTP built-in speculative decoding (2026-12-07 measured, quality byte-identical):
# short decode 38.7 -> 48.1 t/s (1.24x), 2k-prompt decode 38.4 -> 65.7 t/s (1.71x);
# draft acceptance 0.50-0.91, mean accepted length 2.0-2.82 at --spec-draft-n-max 2.
# a repeated prompt is served from the KV cache in ~0.25 s both ways.
set -euo pipefail
cd "$HOME/qwen4-spark"

# Optional staged-adapter overlay (R6): scripts/adapter_lifecycle.sh stage
# writes preload-lora.txt with one validated GGUF LoRA adapter path. The
# adapter is PRELOADED at scale 0.0 (base behavior) so evaluation and instant
# activation/rollback can happen through /lora-adapters without another
# restart; scripts/apply_activated_lora.sh (ExecStartPost) re-applies a
# recorded active scale after a restart. Launch is unchanged when the file is
# absent, empty, or points at a missing file, so a wiped adapter state can
# never crash-loop the model server.
lora=()
if [ -f "$HOME/qwen4-spark/preload-lora.txt" ]; then
  candidate=$(head -c 4096 "$HOME/qwen4-spark/preload-lora.txt" | tr -d '\r\n')
  case "$candidate" in
    /*.gguf)
      if [ -f "$candidate" ]; then
        lora=(--lora-scaled "$candidate:0.0")
        echo "serve-1m-vision: preloading staged LoRA $candidate at scale 0.0" >&2
      else
        echo "serve-1m-vision: WARNING preload-lora.txt points at a missing file; serving base model" >&2
      fi
      ;;
    *) echo "serve-1m-vision: WARNING preload-lora.txt is not an absolute .gguf path; serving base model" >&2 ;;
  esac
fi

exec "$HOME/qwen4-spark/build/bin/llama-server" \
  --host 127.0.0.1 --port 8091 --alias qwen4-35b-a3b \
  -m models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -c 2097152 -np 2 -ngl 99 -fa on -b 4096 -ub 1024 \
  --mmproj models/vision/mmproj-BF16.gguf \
  -ctk q8_0 -ctv q8_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  "${lora[@]}"
