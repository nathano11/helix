#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-serve}"
shift || true

cd /workspace/helix

case "$MODE" in
  serve)
    echo "[helix-ultimate] Starting optimized HELIX Harness + MoE Surgeon Gateway on :${HELIX_PORT:-8092}"
    exec python3 -m qwen_learning.service --host 0.0.0.0 --port "${HELIX_PORT:-8092}" "$@"
    ;;

  omni-gateway)
    echo "[helix-ultimate] Starting HELIX Spark-Omni Multimodal Gateway on :${OMNI_PORT:-8093}"
    exec python3 -c "from qwen_learning.omni_harness import serve_omni_gateway; serve_omni_gateway('0.0.0.0', ${OMNI_PORT:-8093}, '${HELIX_STATE_DIR:-/workspace/helix/state}')"
    ;;

  train)
    echo "[helix-ultimate] Launching Qwen4-35B-A3B Ultimate MoE Router Surgery + GRPO + TIES-Merge"
    exec bash /workspace/helix/scripts/spark_qwen4_ultimate.sh "$@"
    ;;

  bench-model)
    # Track 1: PURE STANDALONE MODEL BENCHMARK (zero tools, zero harness!)
    echo "[helix-ultimate] Track 1 — Standalone Zero-Tool Public Benchmark"
    exec python3 /workspace/helix/scripts/qwen_benchmarks.py \
      --action run \
      --backend "${BENCH_BACKEND:-openai}" \
      --base-url "${MODEL_BASE_URL:-http://127.0.0.1:${MODEL_PORT:-8094}/v1}" \
      --model "${MODEL_NAME:-helix}" \
      --suites ${BENCH_SUITES:-humaneval gsm8k math500 mmlu_pro aime24 ifeval} \
      --limit "${BENCH_LIMIT:-50}" \
      --max-tokens "${BENCH_MAX_TOKENS:-1024}" "$@"
    ;;

  bench-harness)
    # Track 2: FULL OPTIMIZED HELIX HARNESS + ARMS + 64KB SURGEONS
    echo "[helix-ultimate] Track 2 — Full HELIX Harness + Arms + Cerebellar Surgeons Smoke & Eval"
    python3 /workspace/helix/scripts/run_surgeon_integration.py
    exec python3 /workspace/helix/scripts/qwen_benchmarks.py \
      --action run \
      --backend "${BENCH_BACKEND:-openai}" \
      --base-url "${HARNESS_BASE_URL:-http://127.0.0.1:${HELIX_PORT:-8092}/v1}" \
      --model "${MODEL_NAME:-helix}" \
      --suites ${BENCH_SUITES:-humaneval gsm8k math500 mmlu_pro aime24 ifeval} \
      --limit "${BENCH_LIMIT:-50}" \
      --max-tokens "${BENCH_MAX_TOKENS:-1024}" "$@"
    ;;

  test)
    exec python3 -B -m pytest -q tests/test_moe_router_surgeon.py tests/test_sieve_surgeon_bridge.py tests/test_omni_brain.py tests/test_qwen_benchmarks.py "$@"
    ;;

  *)
    exec "$MODE" "$@"
    ;;
esac
