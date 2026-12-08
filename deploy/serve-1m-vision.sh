#!/usr/bin/env bash
# The live Spark model server: Qwen4-35B-A3B-UD-Q8_K_XL with the vision
# projector and MTP speculative decoding. Installed to
# ~/qwen4-spark/serve-1m-vision.sh by scripts/spark_deploy.sh --model and
# managed by llama.service (/etc/systemd/system, Restart=always).
#
# Live verified default (1 slot x 1M context):
#   1m_1slot_q8 (default) : -c 1048576 -np 1 -ctk q8_0 -ctv q8_0
#     Measured on Spark (2026-12-06..07): -b 4096 -ub 1024 (+5.5% prompt eval),
#     MTP --spec-type draft-mtp --spec-draft-n-max 2 (1.24x-1.71x decode,
#     byte-identical greedy output; single slot with foreground lease yielding).
#
# Opt-in profiles via LLAMA_SERVE_PROFILE env var or ~/qwen4-spark/serve-profile.txt
# (UNADOPTED by default — run scripts/spark_benchmark_profiles.py --execute-maintenance
#  for a fresh memory/throughput/exact-greedy measurement BEFORE adopting 2-slot or 4M!):
#   1.5m_2slot_q4v : -c 1572864 -np 2 -ctk q8_0 -ctv q4_0  (768K/slot x 2; benchmark before adopting)
#   1.5m_2slot_q8  : -c 1572864 -np 2 -ctk q8_0 -ctv q8_0  (768K/slot x 2; benchmark before adopting)
#   2m_2slot_q4v   : -c 2097152 -np 2 -ctk q8_0 -ctv q4_0  (1M/slot x 2; benchmark before adopting)
#   4m_1slot_q4    : -c 4194304 -np 1 -ctk q4_0 -ctv q4_0  (+ YaRN-4x 4M; benchmark live on Spark first)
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

# Resolve selectable serving profile (env > serve-profile.txt > safe measured default 1m_1slot_q8).
# Only adopt a 2-slot or 4M profile after a fresh Spark memory/throughput benchmark receipt!
PROFILE=${LLAMA_SERVE_PROFILE:-}
if [ -z "$PROFILE" ] && [ -f "$HOME/qwen4-spark/serve-profile.txt" ]; then
  PROFILE=$(head -c 64 "$HOME/qwen4-spark/serve-profile.txt" | tr -d '\r\n[:space:]')
fi
PROFILE=${PROFILE:-1m_1slot_q8}

yarn_args=()
case "$PROFILE" in
  1m_1slot_q8)
    CTX_SIZE=1048576; PARALLEL=1; CTK=q8_0; CTV=q8_0 ;;
  1.5m_2slot_q8)
    CTX_SIZE=1572864; PARALLEL=2; CTK=q8_0; CTV=q8_0 ;;
  1.5m_2slot_q4v)
    CTX_SIZE=1572864; PARALLEL=2; CTK=q8_0; CTV=q4_0 ;;
  2m_2slot_q4v)
    CTX_SIZE=2097152; PARALLEL=2; CTK=q8_0; CTV=q4_0 ;;
  4m_1slot_q4)
    CTX_SIZE=4194304; PARALLEL=1; CTK=q4_0; CTV=q4_0
    yarn_args=(--rope-scaling yarn --rope-freq-scale 0.25 --yarn-orig-ctx 1048576 --yarn-attn-factor 1.138629) ;;
  *)
    echo "serve-1m-vision: WARNING unknown profile '$PROFILE'; falling back to 1m_1slot_q8" >&2
    PROFILE=1m_1slot_q8
    CTX_SIZE=1048576; PARALLEL=1; CTK=q8_0; CTV=q8_0 ;;
esac

echo "serve-1m-vision: profile=$PROFILE ctx=$CTX_SIZE slots=$PARALLEL ctk=$CTK ctv=$CTV" >&2

exec "$HOME/qwen4-spark/build/bin/llama-server" \
  --host 127.0.0.1 --port 8091 --alias qwen4-35b-a3b \
  -m models/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -c "$CTX_SIZE" -np "$PARALLEL" -ngl 99 -fa on -b 4096 -ub 1024 \
  --mmproj models/vision/mmproj-BF16.gguf \
  -ctk "$CTK" -ctv "$CTV" \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  "${yarn_args[@]}" \
  "${lora[@]}"
