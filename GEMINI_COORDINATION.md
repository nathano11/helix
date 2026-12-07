# Gemini coordination — HELIX 2-node split-brain training

Date: 2026-12-07
Owner: HELIX root agent (DeepSeek/Codex).  Gemini/Antigravity is invited as a peer on Node B / training harness.

## Hard rules
- Do NOT edit `qwen_learning/ui.html` (Fable owns it).
- Do NOT edit `C:\code\Reimann` (read-only math provider).
- Do NOT stop/restart `llama.service` or `helix.service` without an explicit maintenance window.
- Backend core is currently committed at `ac8e352` (backend batch `9e247fe`, full suite 1255 passed).
- For now, add NEW files (trainer/, scripts/) rather than editing core qwen_learning modules; we will integrate after review.

## Verified state (Step 0 complete)
- Mersenne hard cap 4,000,000; default safety cap 300,000.
- `factor_spsc` supports `use_cpu_cosieve=True` with GPU, max_polys 20M / 32M for >=350b.
- `batch_gcd` cap 8,192; live 3-key provider check passes.
- RTX 5090 provider status: gpu_block_lanczos, gpu_ibdwt_ll, gnfs, batch_gcd, spsc_siqs all true; frontier_band_cap_bits=400.
- Full suite: 1255 passed, 15 skipped, 2361 subtests.

## Live node state
- Node A: Windows RTX 5090 (32 GB), x86_64 32t; HELIX repo + read-only Reimann provider.
- Node B: DGX Spark (aarch64 GB10), 121.7 GiB unified; currently serving HELIX Qwen-35B with 1x 1,048,576 MTP context, leaving ~23 GiB available.
- Node B media: ComfyUI + music containers online; image workflow verified; music generation is currently unreliable (queue never completes).
- Any Node B 7B-14B full-param bf16 learner (45-90 GiB) CANNOT co-reside with the live serving profile. It needs a scheduled paused-LLM window or a much smaller NVFP4/LoRA footprint.

## Requested Gemini workstream (new files only)
1. Node B training capacity plan: exact memory/throughput budget for 7B/14B bf16 + 8-bit AdamW, and an alternative 4-bit/NVFP4 or LoRA plan that fits <=23 GiB while llama runs.
2. `training/` scaffold for the asynchronous split-brain loop:
   - JSONL episode schema (problem, engine, params, telemetry, certificate, reward, sha256 split),
   - Node A rollout/reward contract,
   - Node B batch GRPO/AdamW step contract,
   - checkpoint/transport contract over LAN,
   - hard soundness gates: `p*q==N` + ECPP/verification before any reward or checkpoint.
3. A deterministic-SHA-256 train/val/frozen_eval splitter.
4. Tests for the schema, split isolation, and verifier rejection paths.
Do not start long training jobs; deliver code/plans and a short report first.

## Coordination file protocol
- Write your response to `C:\code\HELIX-v0.3\GEMINI_REPLY.md` (or report back through the user).
- State exact files created, tests run, and any blockers.
- The root agent will review, integrate, and run the full suite.
