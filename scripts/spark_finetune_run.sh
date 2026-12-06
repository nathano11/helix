#!/usr/bin/env bash
# The guarded LoRA fine-tune on the Spark, exactly as the pipeline intends.
# Run AFTER the HF weights exist at ~/models/Qwen4-35B-A3B-HF and the
# ~/ft-venv training stack imports. Pauses the llama server (memory),
# trains a tiny measured LoRA, records the summary, and resumes serving.
set -euo pipefail
cd "$HOME/helix"
log="$HOME/finetune-run.log"
echo "=== pause llama (memory) ==="
pid=$(cat "$HOME/qwen4-spark/server.pid" 2>/dev/null || true)
if [ -n "$pid" ] && ps -p "$pid" -o comm= | grep -q llama; then kill "$pid"; fi
for i in $(seq 1 60); do
  if awk '/^MemAvailable:/{ok=$2>=80*1024*1024} END{exit !ok}' /proc/meminfo; then break; fi
  sleep 3
done
echo "=== training ==="
export FINETUNE_BASE_MODEL="$HOME/models/Qwen4-35B-A3B-HF"
export FINETUNE_DATASET="$HOME/helix-state/dataset.jsonl"
export FINETUNE_DTYPE="bfloat16"
export FINETUNE_GRAD_CHECKPOINT="1"
export FINETUNE_MAX_STEPS="20"
"$HOME/ft-venv/bin/python" -B scripts/finetune_pipeline.py 2>&1 | tee "$log"
echo "=== resume serving ==="
cd "$HOME/qwen4-spark"
umask 077
setsid nohup bash ./serve-1m-vision.sh > server-vision.log 2>&1 </dev/null &
echo $! > server.pid
echo "done - see $log and finetune-out/summary.json"
