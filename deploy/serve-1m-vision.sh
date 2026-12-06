#!/usr/bin/env bash
# The live Spark model server: Qwen4-35B-A3B-UD-Q8_K_XL with the vision
# projector and the full 1M context, q8_0 KV cache. Installed to
# ~/qwen4-spark/serve-1m-vision.sh by scripts/spark_deploy.sh --model.
#
# --cache-reuse 256 lets llama.cpp reuse KV chunks for a shared prefix
# instead of reprocessing it (multi-turn chat, the harness's stable system
# prompt + history); measured effect is recorded in docs/DEPLOY.md.
set -euo pipefail
cd "$HOME/qwen4-spark"
exec "$HOME/qwen4-spark/build/bin/llama-server" \
  --host 127.0.0.1 --port 8091 --alias qwen4-35b-a3b \
  -m models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -c 1048576 -np 1 -ngl 99 -fa on \
  --cache-reuse 256 \
  --mmproj models/vision/mmproj-BF16.gguf \
  -ctk q8_0 -ctv q8_0
