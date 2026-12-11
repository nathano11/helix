# Handoff for the next agent: 2026-12-11

Written by the Opus coordinator at the end of a ~20 h session (12-10 evening → 12-11 morning). Read in this order:
`AGENTS.md` → this file → `docs/MORNING_REPORT_2026-12-11.md` → the workstream docs linked below.

## 1. How this repo is worked on (rules that saved us)
- **Delegation:** coordinator → Sonnet leads → Haiku juniors → local-model interns (`python scripts/local_agent.py --intern ...`,
  thinking off by default, one request at a time, via the Spark tunnel `127.0.0.1:18091`). Each level verifies the level below.
  Intern output is a draft and overclaims ("exact", "verified").
- **Git:** only the `git-steward` agent commits: explicit pathspecs, never `add -A`/`.`, never force. A safety snapshot lives in
  `refs/backup/*`. `.gitattributes` enforces LF (`tests/test_repo_eol.py`).
- **GPU ownership:** one owner at a time. Agents run Python with `CUDA_VISIBLE_DEVICES=-1` unless assigned GPU work.
  The 5090 serves `:8000`. The Spark GB10 is used only via reviewed runbooks (memory floor ≥ 8 GiB; abort at 82 °C;
  never touch llama/ComfyUI/models/repos).
- **Parity or it doesn't ship.** Pre-register priors and decision rules before every experiment. We missed several
  priors in both directions, and recording them made the results trustworthy.
- **Secrets:** never in files, logs or commits. Don't read `*.env`.
- **opencode quirks:** agents crash with "assistant message prefill" at their `steps` cap (now 200/100). Permission
  allows are exact strings. Compound commands like `$env:X=1; git push` are denied. New sessions pick up config changes;
  running sessions don't.

## 2. Current state
| Where | What | Notes |
|---|---|---|
| PC `:8000` | `scripts/serve_compressed_5090.py`, Qwen4-35B-A3B-E8-IQHQ, text-only | OOM recovery + 503 (`b5cb20e`). Peak VRAM came within 0.7 GiB of the cap. |
| PC `:8094` / `:8787` | HELIX UI / Claude-company router | both use `:8000` |
| Spark `helix.service` (`:8094`) | systemd, restart backoff deployed | the crash loop (~9,250 restarts, port conflict) is fixed (`19b6de4`) |
| Spark `:8095` | a manual HELIX process outside systemd | decide: make it a unit, or retire it |
| Spark `:8091` | llama-server Q8_K_XL + vision projector, loopback only | reach it via the PC tunnel ssh PID 54988 → `127.0.0.1:18091` (no auto-reconnect) |
| GitHub | `main` == local `main` after this commit | |

Official benchmark (compressed Qwen4, 5090, deduped, 0 errors):

| Suite | Score |
|---|---|
| GPQA-Diamond | 72.7% (card 86.9%) |
| MATH-500 | 84.2% |
| HumanEval | 93.3% |
| MMLU-Pro | 86.0% |
| IFEval | 74.0% |

The 10 unextractable GPQA answers are sampling/non-answers, not a grader bug.

## 3. What exists now (all committed)
- `qwen_learning/inference_backend.py` + `scripts/backend_parity.py`: one backend contract plus a parity/KL harness.
- `qwen_learning/model_dir_check.py`: refuses config-only, partial and stub weight dirs. Used at 6 call sites.
- `scripts/bench_watchdog.py`, plus runner 5xx backoff in `scripts/run_official_qwen4_benchmarks.py`: transport errors are never graded as failures.
- `native/taurus_bpe*`: a C11 tokenizer, tiktoken-exact, 48–50 MB/s in-process.
- `qwen_learning/codec_registry.py`, `qwen_learning/tool_aliases.py` (not wired), `scripts/repo_census.py`.
- `qwen_learning/e8_code_layout.py` (coalesced layout; measured, no gain) and `qwen_learning/e8_factored_decode.py`
  (an EXACT E8 decode from 43 KB of tables, 0 extra bits).
- Docs:
  - `docs/LANGUAGE_AND_LEARNERS_AUDIT.md`: the GB10 measurements G1–G9 in §0b–§0i.
  - `docs/E8_LUT_DECODE_PLAN.md`: the ship order is in §9.5.
  - `docs/CONSOLIDATION_CENSUS.md`, `docs/REGISTRIES.md`, `docs/INFERENCE_BACKEND_CONTRACT.md`.

## 4. Key findings to build on
- E8 cold decode is gather-bound (reads from the 512 KiB table). Measured against the runtime's own cold kernel, per layer, on GB10:

  | Path | Exactness | B=1 | B=8 |
  |---|---|---|---|
  | v1/v2a | bit-exact | 1.7–2.2× | — |
  | g8s / g8f | int8 path (≤ 0.48% error, needs a KL gate) | up to 4.8× | ~21× |

  Not yet in the runtime. The 5090 transfer is unmeasured.
- Falsified: the analytic cost model (a learned model works better), entropy coding of the cold tier, wide loads, the coalesced
  layout, prefetch, and parallel gate‖up branches.
- **The current Qwen4 compression was done with quality features OFF** (`iq_hq=False`; no LDLQ, Hessian or error feedback).
  Its calibration came from the embedding subspace, not real hidden states. Hero/warm experts store rank-256 BF16
  factors (~14.5 bpw, 31% of the file). This is the prime suspect for the IQ loss. See `docs/IQ_LOSS_LAB.md`.
- False claims found in older docs/code: SIGIL fusion, self-optimising learners (they score against hand tables), "zero IQ loss",
  `spark_overnight_mode.py` (logs text and verifies nothing), and `tokenizer.json` files that are 15-byte stubs.

## 5. Priorities (in order)
1. **IQ loss → best compression method** (`docs/IQ_LOSS_LAB.md`):
   - Copy BF16 Qwen4 layers 3/20/37 (~5.1 GB) from `/home/nollspark/models/Qwen4-35B-A3B-HF`.
   - Capture REAL calibration activations + a routing histogram on the 5090 (a `:8000` downtime window). See the plan in `docs/status/5090_LAB.md`.
   - Build the 3-level IQ meter: per-layer activation-weighted error, KL vs the Spark Q8 via `backend_parity.py`, and a small benchmark gate.
   - Bake-off at matched bits/weight: error compensation (GPTQ/LDLQ), tower (`ActivationWeightedHessianSVDTower`),
     lift (cross-layer error feedback), the Voronoi healer on real data, rotations, usage-aware bits, Woodbury fast-weight
     corrections, and expert skipping.
   - Recompress Qwen4 with the winner.
   - Note: real calibration has no CLI flag; you need a wrapper around the Python API.
2. **Inkling-2-Mini** (`C:\code\Inkling\model`, same weights as the Spark copy):
   - It's a looped 128-expert MoE already in NVFP4/MXFP8 (no BF16 source).
   - Layers 6–18 run 3 passes each, so errors compound.
   - Compress it with the winning method, gated by the IQ meter. It needs a 5090 window.
3. **5090 lab leftovers:** routing/calibration capture, the GB10 G6/G9 benches on the 5090 (do the wins transfer?), and the Wave 44B
   fused-FP8 check outside graph capture (possibly free speed).
4. **E8 LUT ship order:** mode 1 (bit-exact) → g8s after the KL gate → g8f after the 5090 check → expert-grouped tree-verify.
5. **Benchmarks:** all 12 from the model card (`docs/BENCHMARK_PARITY.md`, `state/benchmarks/reference/model_card_2026.json`).
   - Build agent loops on HELIX tools.
   - Two tracks: MODEL (comparable to the card) and HELIX SYSTEM (tools/aux models, labelled).
   - Run the Spark Q8 GPQA reference overnight.
   - Paid judges need the user's approval: the user had ~$20 of credits left at handoff, so assume none.
6. **Learners:**
   - Make them redeployable jobs with REAL objectives (the IQ meter, G-series benches).
   - Replace `spark_overnight_mode.py` with a verified job queue plus nightly consolidation.
   - Fast weights (Woodbury/Sherman–Morrison) as runtime corrections.
7. **Consolidation:**
   - Wire the registries (the user decides on duplicate tools).
   - Census archive phase.
   - Quarantine the default-off stack under the 29k-line `qwen4_e8_native_runtime.py`.
   - Make `spark_deploy.sh` restart-only (today it ENABLES autonomy/gateway).
   - Add the maintenance lock.
   - Make `compile_sigil_to_ptx` raise on unmatched chains.

## 6. Open decisions for the user
- Coordinate the Antigravity agent: it launched a duplicate server/benchmark and edited the checkpoint on 12-11 ~06:38Z.
- Set up an SSH key PC→Spark, then rotate the Spark password. The tunnel process (PID 54988) holds it in its environment.
- Make Spark `:8095` a unit or retire it.
- Investigate the unexplained ssh `bash -s` session PID 49016, started 21:11, which matches the stray HELIX launch.
- Approve the census phase-1 archive.
- Decide on paid benchmark judges.

## 7. Traps
- **Benchmarks:** HealthBench without `--judge-url` falls back to a keyword proxy, which is not a score.
- **Spark tooling:** Triton on the Spark needs `CPATH=/home/nollspark/python-dev/`. The GB10 hit 83 °C under load, so space runs out.
- **Measurement:**
  - The G1 script's "546 GB/s" peak is wrong; it's 273.
  - GB10 results may not transfer to the 5090's 170 SMs.
- **Infrastructure:**
  - `spark_deploy_bundle.py` derives its page markers from `ui.html`.
  - `docs/CHAT_PERFORMANCE.md` has another agent's uncommitted edits.
  - Someone outside our agents pushed commits overnight.
