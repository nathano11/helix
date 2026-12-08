#!/usr/bin/env bash
# Operator-run standalone Qwen4-35B-A3B-HELIX merge + imatrix GGUF release script (DGX Spark Node B).
#
# Never stops/restarts llama.service automatically and never auto-activates a
# release. Run inside an operator-approved maintenance window when merging the
# 113.6 GB BF16 checkpoint so unified memory headroom stays safe.
#
# Usage:
#   bash scripts/spark_qwen4_release.sh \
#       --base ~/models/Qwen4-35B-A3B-HF \
#       --adapter ~/helix/finetune-out \
#       --calib ~/helix-state/imatrix-calib.txt \
#       --out ~/releases/qwen4-35b-a3b-helix \
#       --quants Q4_K_M,IQ4_XS,IQ3_XXS
set -euo pipefail

BASE_DIR="${HOME}/models/Qwen4-35B-A3B-HF"
ADAPTER_DIR=""
CALIB_FILE=""
OUT_DIR="${HOME}/releases/qwen4-35b-a3b-helix"
LLAMA_CPP_DIR="${HOME}/qwen4-spark/llama.cpp-b12994"
FT_PYTHON="${HOME}/ft-venv/bin/python"
QUANTS="Q4_K_M,IQ4_XS"
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE_DIR="$2"; shift 2 ;;
    --adapter) ADAPTER_DIR="$2"; shift 2 ;;
    --calib) CALIB_FILE="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --llama-cpp) LLAMA_CPP_DIR="$2"; shift 2 ;;
    --python) FT_PYTHON="$2"; shift 2 ;;
    --quants) QUANTS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "[qwen4-release] base=$BASE_DIR"
echo "[qwen4-release] adapter=${ADAPTER_DIR:-<none: quantize base only>}"
echo "[qwen4-release] out=$OUT_DIR quants=$QUANTS dry_run=$DRY_RUN"

# Safety check: refuse to OOM the live serving node
if [ -r /proc/meminfo ]; then
  AVAIL_KB=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  AVAIL_GIB=$(( AVAIL_KB / 1048576 ))
  echo "[qwen4-release] Host MemAvailable=${AVAIL_GIB} GiB"
  if [ "$AVAIL_GIB" -lt 60 ] && [ "$DRY_RUN" -eq 0 ]; then
    echo "[qwen4-release] REFUSING: need >= 60 GiB free unified RAM for 35B merge/GGUF conversion (pause llama.service in an approved window first)." >&2
    exit 1
  fi
fi

mkdir -p "$OUT_DIR"
MERGED_DIR="$OUT_DIR/hf-merged"
GGUF_BF16="$OUT_DIR/qwen4-35b-a3b-helix-bf16.gguf"
IMATRIX_DAT="$OUT_DIR/imatrix.dat"

if [ -n "$ADAPTER_DIR" ]; then
  echo "[qwen4-release] Step 1/4: Merge LoRA adapter into standalone BF16 HF weights (zero harness dependency)"
  if [ "$DRY_RUN" -eq 0 ]; then
    SAFETENSORS_FAST_GPU=1 "$FT_PYTHON" - "$BASE_DIR" "$ADAPTER_DIR" "$MERGED_DIR" <<'PY'
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_dir, adapter_dir, out_dir = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
model = PeftModel.from_pretrained(model, adapter_dir)
model = model.merge_and_unload()
model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="4GB")
AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
print("[qwen4-release] Merged standalone HF checkpoint saved to", out_dir)
PY
  fi
  SRC_HF="$MERGED_DIR"
else
  SRC_HF="$BASE_DIR"
fi

echo "[qwen4-release] Step 2/4: Convert standalone HF checkpoint -> BF16 GGUF via pinned llama.cpp"
if [ "$DRY_RUN" -eq 0 ]; then
  "$FT_PYTHON" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$SRC_HF" --outfile "$GGUF_BF16" --outtype bf16
fi

IMATRIX_ARGS=()
if [ -n "$CALIB_FILE" ] && [ -f "$CALIB_FILE" ]; then
  echo "[qwen4-release] Step 3/4: Compute activation importance matrix (llama-imatrix) on decontaminated calibration text"
  if [ "$DRY_RUN" -eq 0 ]; then
    "$LLAMA_CPP_DIR/build/bin/llama-imatrix" \
      -m "$GGUF_BF16" \
      -f "$CALIB_FILE" \
      -o "$IMATRIX_DAT" \
      --chunks 64 -ngl 99 -c 2048
  fi
  IMATRIX_ARGS=(--imatrix "$IMATRIX_DAT")
else
  echo "[qwen4-release] Step 3/4: No --calib file supplied; quantizing without imatrix (pass --calib for best 2/3/4-bit quality)"
fi

echo "[qwen4-release] Step 4/4: Quantize release GGUFs ($QUANTS)"
IFS=',' read -r -a QUANT_LIST <<< "$QUANTS"
for Q in "${QUANT_LIST[@]}"; do
  OUT_GGUF="$OUT_DIR/qwen4-35b-a3b-helix-${Q}.gguf"
  echo "[qwen4-release]   -> $OUT_GGUF"
  if [ "$DRY_RUN" -eq 0 ]; then
    "$LLAMA_CPP_DIR/build/bin/llama-quantize" "${IMATRIX_ARGS[@]}" "$GGUF_BF16" "$OUT_GGUF" "$Q"
    sha256sum "$OUT_GGUF" >> "$OUT_DIR/SHA256SUMS.txt"
  fi
done

echo "[qwen4-release] DONE. Evaluate standalone weights (zero tools) on lm-eval / EvalPlus / LiveCodeBench before publishing."
