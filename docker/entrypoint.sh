#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-serve}"
shift || true

cd /workspace/helix

# Auto-prime lightweight 64KB Cerebellar Surgeons & Spark-Omni manifest if state volume is fresh
if [[ ! -f "${HELIX_STATE_DIR:-/workspace/helix/state}/spark-omni/spark_omni_manifest.json" ]]; then
  echo "[helix-ultimate] Fresh state dir detected — priming Spark-Omni manifest & 64KB surgeons..."
  python3 /workspace/helix/scripts/prime_spark_omni.py >/dev/null 2>&1 || true
fi

case "$MODE" in
  serve)
    echo "[helix-ultimate] Starting optimized HELIX Harness on :${HELIX_PORT:-8092} -> upstream ${HELIX_UPSTREAM_URL:-http://127.0.0.1:8094}"
    EXTRA_ARGS=()
    if [[ -n "${HELIX_TOKEN:-}" ]]; then
      EXTRA_ARGS+=(--token "${HELIX_TOKEN}")
    fi
    exec python3 -m qwen_learning.service \
      --state "${HELIX_STATE_DIR:-/workspace/helix/state}" \
      --host 0.0.0.0 \
      --port "${HELIX_PORT:-8092}" \
      --base-url "${HELIX_UPSTREAM_URL:-http://127.0.0.1:8094}" \
      --model "${MODEL_NAME:-helix-spark-omni}" \
      "${EXTRA_ARGS[@]}" "$@"
    ;;

  omni-gateway)
    if [[ -z "${HELIX_OMNI_TOKEN:-}" ]]; then
      echo "[helix-ultimate] HELIX_OMNI_TOKEN is required for the Omni Gateway (use loopback or set a token)" >&2
      exit 1
    fi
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

  sleep)
    echo "[helix-ultimate] Running Automated Night-Shift Model-Weight Sleep Consolidation Cycle"
    exec python3 /workspace/helix/scripts/run_sleep_cycle.py \
      --state-dir "${HELIX_STATE_DIR:-/workspace/helix/state}" "$@"
    ;;

  accel-verify)
    echo "[helix-ultimate] Running 9-Pass Mathematical & Blackwell Accelerator Self-Audit"
    exec python3 -m qwen_learning.accel --verify "$@"
    ;;

  test)
    exec python3 -B -m pytest -q \
      tests/test_moe_router_surgeon.py \
      tests/test_sieve_surgeon_bridge.py \
      tests/test_omni_brain.py \
      tests/test_spark_omni.py \
      tests/test_omni_continual_learner.py \
      tests/test_matrix_shortcuts.py \
      tests/test_advanced_matrix_barriers.py \
      tests/test_frontier_sorcery.py \
      tests/test_sleep_and_omni_wiring.py \
      tests/test_pass5_blackwell_r29_ifeval.py \
      tests/test_pass6_impossible_barriers.py \
      tests/test_pass7_beyond_classical.py \
      tests/test_pass8_mathematical_horizons.py \
      tests/test_pass9_final_horizons_and_consolidation.py \
      tests/test_round29_full_integration.py \
      tests/test_round30_full_integration.py \
      tests/test_unified_omni_and_audit_fixes.py \
      tests/test_qwen_benchmarks.py "$@"
    ;;

  *)
    exec "$MODE" "$@"
    ;;
esac
