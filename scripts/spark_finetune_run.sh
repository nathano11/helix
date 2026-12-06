#!/usr/bin/env bash
# The guarded LoRA fine-tune on the Spark, exactly as the pipeline intends.
# Run AFTER the HF weights exist at ~/models/Qwen4-35B-A3B-HF and the
# ~/ft-venv training stack imports. Pauses the llama server (memory),
# trains a tiny measured LoRA, records the summary, and resumes serving.
#
# 2026-12-06: Triton's CUDA backend JIT-compiles cuda_utils.c, which #includes
# <Python.h>. This image has no python3.12-dev and sudo needs a password, so
# the CPython headers are extracted rootlessly from the Ubuntu noble arm64
# .debs (python3.12-dev + libpython3.12-dev) into ~/python-dev and exported
# through C_INCLUDE_PATH/CPLUS_INCLUDE_PATH before torch can load Triton.
# The llama vision server MUST come back on any exit path, so the resume runs
# from an EXIT trap and the script always ends with a health report.
#
# 2026-12-06 loader fix: scripts/ngram_loader.py (imported by
# scripts/finetune_pipeline.py) streams the 128-shard / 38.15 GiB PLE n-gram
# embedding straight into its fused GPU tensor instead of letting transformers
# 5.26 materialise+torch.cat it on the CPU (~76 GiB host spike). Measured
# MemAvailable with llama paused: ~119.6 GiB; model weights: 105.8 GiB.
#
# Env knobs (all optional):
#   FINETUNE_PHASE=load|step|full   (default full)  how far to go
#   FINETUNE_LOG=/path/log          (default $HOME/finetune-run.log)
#   FINETUNE_TIMEOUT=2400           hard cap in seconds for the python run
#   FINETUNE_DEVICE_MAP=cuda:0      target device (default below)
set -euo pipefail

llama_health() {
  curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:8091/health 2>/dev/null || true
}

llama_nctx() {
  curl -s --max-time 3 http://127.0.0.1:8091/props 2>/dev/null \
    | grep -o '"n_ctx":[0-9]*' | head -n 1 || true
}

mem_avail_gib() {
  awk '/^MemAvailable:/{printf "%.1f", $2/1048576}' /proc/meminfo
}

resume_llama() {
  local rc=$? code i props
  set +e
  echo "=== resume serving (EXIT trap, training status $rc) ==="
  code=$(llama_health)
  if [ "$code" != "200" ]; then
    cd "$HOME/qwen4-spark" || true
    umask 077
    setsid nohup bash ./serve-1m-vision.sh > server-vision.log 2>&1 </dev/null &
    echo $! > server.pid
    echo "llama-server resume requested, pid $(cat server.pid 2>/dev/null)"
    for i in $(seq 1 120); do
      code=$(llama_health)
      [ "$code" = "200" ] && break
      sleep 2
    done
  else
    echo "llama already healthy on 8091"
  fi
  code=$(llama_health)
  props=$(llama_nctx)
  echo "=== final llama health: http=$code ${props:-n_ctx absent} ==="
  if [ "$code" = "200" ]; then echo "LLAMA_HEALTH_OK"; else echo "LLAMA_HEALTH_FAIL"; fi
  echo "done - see $log and finetune-out/summary.json"
  exit "$rc"
}

# bash skips the EXIT trap on SIGTERM by default; route every catchable
# termination signal through it so the model server can never be stranded.
trap 'exit 143' TERM INT HUP
trap resume_llama EXIT

# --- rootless CPython header fix for Triton -------------------------------
PYINC="$HOME/python-dev/usr/include"
if [ ! -f "$PYINC/python3.12/Python.h" ]; then
  echo "FATAL: $PYINC/python3.12/Python.h missing (rootless deb extract not done)" >&2
  exit 1
fi
export C_INCLUDE_PATH="$PYINC:$PYINC/python3.12:$PYINC/aarch64-linux-gnu/python3.12"
export CPLUS_INCLUDE_PATH="$C_INCLUDE_PATH"
export TRITON_CACHE_DIR="$HOME/ft-triton-cache"

cd "$HOME/helix"
log="${FINETUNE_LOG:-$HOME/finetune-run.log}"
echo "=== pause llama (memory) ==="
pid=$(cat "$HOME/qwen4-spark/server.pid" 2>/dev/null || true)
if [ -n "${pid:-}" ] && ps -p "$pid" -o comm= 2>/dev/null | grep -q llama; then
  kill "$pid" 2>/dev/null || true
fi
# A stale pid file must not leave a second model resident.
for stray in $(pgrep -f 'llama-server.*--port 8091' 2>/dev/null || true); do
  [ "$stray" = "$$" ] || kill "$stray" 2>/dev/null || true
done
for i in $(seq 1 60); do
  if ! curl -s -o /dev/null --max-time 2 http://127.0.0.1:8091/health; then
    if awk '/^MemAvailable:/{ok=$2>=80*1024*1024} END{exit !ok}' /proc/meminfo; then break; fi
  fi
  sleep 3
done
echo "=== llama paused, MemAvailable $(mem_avail_gib) GiB ($(date +%H:%M:%S)) ==="
echo "=== training ($(date +%H:%M:%S)) ==="
export FINETUNE_BASE_MODEL="$HOME/models/Qwen4-35B-A3B-HF"
export FINETUNE_DATASET="$HOME/helix-state/dataset.jsonl"
export FINETUNE_DTYPE="bfloat16"
export FINETUNE_GRAD_CHECKPOINT="1"
export FINETUNE_MAX_STEPS="20"
# Stream the ~114 GB base straight onto the GPU: a CPU-first load followed by
# Trainer's model.to(cuda) needs both copies on this 128 GB unified box and
# swap-thrashes (2026-12-06, pid 3184718 stuck in D-state for 20+ minutes).
export FINETUNE_DEVICE_MAP="${FINETUNE_DEVICE_MAP:-cuda:0}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
# Transformers v5 loads shards with 4 worker threads by default; on this
# 128 GB box the 4 in-flight shards (~13.9 GB) plus the ~114 GB GPU copy
# trigger the global OOM killer (2026-12-06 10:00:37). Sequential loading
# is what the loader itself recommends under memory constraints.
export HF_DEACTIVATE_ASYNC_LOAD=1
# The pipeline refuses to load if MemAvailable is below this guard.
export FINETUNE_MIN_AVAIL_GIB="${FINETUNE_MIN_AVAIL_GIB:-100}"
# Hard cap so a wedged step can never hold the model server down forever.
timeout --signal=TERM --kill-after=120 "${FINETUNE_TIMEOUT:-2400}" \
  "$HOME/ft-venv/bin/python" -B scripts/finetune_pipeline.py 2>&1 | tee "$log"
echo "=== training finished cleanly ($(date +%H:%M:%S)), MemAvailable $(mem_avail_gib) GiB; trainer summary above ==="
