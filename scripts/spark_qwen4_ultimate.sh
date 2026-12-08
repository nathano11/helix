#!/usr/bin/env bash
# ==============================================================================
# HELIX-Ultimate: Full Qwen4-35B-A3B Training + MoE Router Surgery + Dual-Track
# Benchmark Pipeline on NVIDIA DGX Spark (128 GB Grace Blackwell GB10, aarch64)
# ==============================================================================
set -euo pipefail

MODEL_ID="${MODEL_ID:-unsloth/Qwen4-35B-A3B}"
RUN_NAME="${RUN_NAME:-qwen4-35b-a3b-helix-ultimate}"
SPARK_API_URL="${SPARK_API_URL:-http://127.0.0.1:8094/v1}"
BENCH_LIMIT="${BENCH_LIMIT:-50}"
OPTIMIZER="${OPTIMIZER:-muon}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=== [1/6] Verify Blackwell GB10 CUDA + Qwen4 transformers + Rust (aarch64 CIOS kernels) ==="
if [[ -d "$HOME/.cargo/bin" && ":$PATH:" != *":$HOME/.cargo/bin:"* ]]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi
if command -v rustc >/dev/null 2>&1; then
  echo "rustc: $(rustc --version) ($(uname -m))"
  # If the optional Round 30 homonculus checkout is mounted, auto-compile portable aarch64 libhomonculus_kernels.so
  FRONTIER_ROOT="${HELIX_FRONTIER_ROOT:-../Reimann}"
  if [[ -f "${FRONTIER_ROOT}/homonculus/rust_src/homonculus_kernels.rs" && ! -f "${FRONTIER_ROOT}/homonculus/libhomonculus_kernels.so" ]]; then
    echo "[spark-rust] Compiling portable Round 30 Rust CIOS kernels for $(uname -m)..."
    rustc --edition 2021 --crate-type cdylib -C opt-level=3 -C target-cpu=native \
      "${FRONTIER_ROOT}/homonculus/rust_src/homonculus_kernels.rs" \
      -o "${FRONTIER_ROOT}/homonculus/libhomonculus_kernels.so" || true
  fi
else
  echo "[warn] rustc not found on PATH; install rustc (apt-get install -y rustc) to auto-compile Round 30 aarch64 CIOS kernels."
fi
"$PYTHON_BIN" -c "
import torch, transformers
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
print('transformers:', transformers.__version__)
"

echo "=== [2/6] Generate 100% Zero-Leakage 5-Domain spark_5k (6,280-Task) + Round 28/29 RLVR Corpus ==="
"$PYTHON_BIN" scripts/train_qwen4_ultimate.py \
  --stage corpus \
  --scale-preset spark_5k

echo "=== [3/6] Track 1 BASELINE — Pure Standalone Qwen4-35B-A3B (Zero Tools!) ==="
if [[ -n "${OPENAI_API_KEY:-}" ]]; then
  "$PYTHON_BIN" scripts/qwen_benchmarks.py \
    --action run \
    --backend openai \
    --base-url "$SPARK_API_URL" \
    --model helix \
    --suites humaneval gsm8k math500 mmlu_pro aime24 ifeval \
    --limit "$BENCH_LIMIT" \
    --max-tokens 1024 \
    --out "state/benchmarks/results/base" || echo "[warn] Baseline live endpoint skipped"
else
  echo "[info] Set OPENAI_API_KEY to record live baseline against $SPARK_API_URL before training."
fi

echo "=== [4/6] Train 5 Specialist Selective-Top-M DoRA Experts (Muon/NatGrad + Nullspace + Joint MoE GRPO) ==="
"$PYTHON_BIN" scripts/train_qwen4_ultimate.py \
  --stage train-all \
  --model "$MODEL_ID" \
  --run-name "$RUN_NAME" \
  --domains math_frontier,code_swe,helix_arms,omni_cortex,long_context_yarn \
  --optimizer "$OPTIMIZER" \
  --rank 16 \
  --alpha 32.0 \
  --moe-top-k 8 \
  --epochs 2 \
  --grpo-steps 24 \
  --grpo-group 4 \
  --use-natural-grad \
  --nullspace-protect \
  --ties-density 0.45

echo "=== [5/7] Sign-Resolved TIES-Merge -> Standalone Qwen4-35B-A3B-HELIX-Ultimate Release ==="
"$PYTHON_BIN" scripts/train_qwen4_ultimate.py \
  --stage merge-release \
  --model "$MODEL_ID" \
  --run-name "$RUN_NAME" \
  --domains math_frontier,code_swe,helix_arms,omni_cortex,long_context_yarn \
  --ties-density 0.45 \
  --ties-scale 1.0

echo "=== [6/7] Attach & Jointly Train Single-Model UnifiedOmniBrainModel (4M Context + Text+Vision+Audio+3D+30 Arms) ==="
"$PYTHON_BIN" scripts/train_unified_omni_rtx5090.py \
  --backbone-dir "state/release/${RUN_NAME}-merged" \
  --out-dir "state/release/${RUN_NAME}-unified-omni" \
  --skip-backbone-sft \
  --omni-steps 120 || echo "[warn] Unified Omni attachment skipped (verify backbone path)"

echo "=== [7/7] Optional imatrix GGUF + Vision mmproj Export for llama.cpp / 4M YaRN Docker Serving ==="
MERGED_DIR="state/release/${RUN_NAME}-merged"
if [[ -d "${LLAMA_CPP_DIR:-$HOME/llama.cpp}" ]]; then
  LLAMA="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
  "$PYTHON_BIN" "$LLAMA/convert_hf_to_gguf.py" "$MERGED_DIR" \
    --outfile "${MERGED_DIR}/${RUN_NAME}-BF16.gguf" --outtype bf16
  # Export Vision Tower mmproj GGUF so llama-server serves native Qwen4 Vision + Video!
  "$PYTHON_BIN" "$LLAMA/convert_hf_to_gguf.py" "$MERGED_DIR" \
    --mmproj --outfile "${MERGED_DIR}/${RUN_NAME}-mmproj-BF16.gguf" --outtype bf16 || true
  # Build activation-weighted imatrix calibration text from decontaminated val corpus (0% test leak!)
  CAL_TXT="${MERGED_DIR}/imatrix_calib.txt"
  "$PYTHON_BIN" -c "
import json, pathlib
out = []
for p in sorted(pathlib.Path('state/ultimate-corpus').glob('*_val.jsonl')):
    for line in p.read_text(encoding='utf-8').splitlines():
        if line.strip():
            o = json.loads(line)
            out.append(o.get('prompt','') + '\n' + o.get('completion',''))
pathlib.Path('${CAL_TXT}').write_text('\n\n'.join(out), encoding='utf-8')
"
  IMATRIX_ARG=()
  if [[ -x "$LLAMA/build/bin/llama-imatrix" && -s "$CAL_TXT" ]]; then
    "$LLAMA/build/bin/llama-imatrix" \
      -m "${MERGED_DIR}/${RUN_NAME}-BF16.gguf" -f "$CAL_TXT" \
      -o "${MERGED_DIR}/${RUN_NAME}.imatrix" --chunks 32 -ngl 999 || true
    [[ -s "${MERGED_DIR}/${RUN_NAME}.imatrix" ]] && IMATRIX_ARG=(--imatrix "${MERGED_DIR}/${RUN_NAME}.imatrix")
  fi
  "$LLAMA/build/bin/llama-quantize" "${IMATRIX_ARG[@]}" \
    "${MERGED_DIR}/${RUN_NAME}-BF16.gguf" \
    "${MERGED_DIR}/${RUN_NAME}-Q4_K_M.gguf" Q4_K_M
  echo "imatrix GGUF ready: ${MERGED_DIR}/${RUN_NAME}-Q4_K_M.gguf"
else
  echo "Merged HF weights ready at: $MERGED_DIR (set LLAMA_CPP_DIR to auto-convert to imatrix GGUF + mmproj)"
fi
