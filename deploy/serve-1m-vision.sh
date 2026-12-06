#!/usr/bin/env bash
# The live Spark model server: Qwen4-35B-A3B-UD-Q8_K_XL with the vision
# projector and the full 1M context, q8_0 KV cache. Installed to
# ~/qwen4-spark/serve-1m-vision.sh by scripts/spark_deploy.sh --model and
# managed by llama.service (/etc/systemd/system, Restart=always).
#
# Measured tuning (2026-12-06, 3 fresh 7000-token prompts per config,
# medians, same box): -b 4096 -ub 1024 processes prompt tokens at
# 2638 t/s vs 2501 t/s at the stock -b 2048 -ub 512 (~+5.5%); text
# generation is unchanged (~39 t/s, bandwidth-bound by the Q8 weights) and
# a repeated prompt is served from the KV cache in ~0.25 s both ways.
set -euo pipefail
cd "$HOME/qwen4-spark"
exec "$HOME/qwen4-spark/build/bin/llama-server" \
  --host 127.0.0.1 --port 8091 --alias qwen4-35b-a3b \
  -m models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -c 1048576 -np 1 -ngl 99 -fa on -b 4096 -ub 1024 \
  --mmproj models/vision/mmproj-BF16.gguf \
  -ctk q8_0 -ctv q8_0
