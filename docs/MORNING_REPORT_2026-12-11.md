# Morning report: 2026-12-11 (overnight batch 12-10 -> 12-11)

*Written ~02:30 local (08:30Z; local = UTC-6) by the Sonnet report lead. HEAD `d3feee2`. Tags: **MEASURED** = a command or file I read/ran
tonight; **DERIVED** = arithmetic on measured numbers; **HYPOTHESIS** = untested, falsifier given; **(reported, unverified)** = I had no
source I could open (Spark state, commit-message numbers). Python ran with `CUDA_VISIBLE_DEVICES=-1`; no traffic to :8000/:8787; no Spark access.*

## 1. TL;DR

* **Nothing is pushed.** `main` is 52 commits ahead of `origin/main` (`57f4bec`); 18 are tonight's, 34 predate it. A push is needed (needs your yes).
* **Benchmark is healthy again** after a 7-hour mess: 0 error rows, GPQA 72.7 % (144/198), MATH-500 85.4 % (263/308 so far); ~750 items left, ~5-8 h.
* **The biggest measured win:** the E8 2-bit decode is ALU-bound (143-154 instr/weight). On GB10 (production shapes, 8 experts/launch) the LUT ladder vs the runtime's own cold kernel is, per layer at B=1 / B=8: **bit-exact fp path** (v1/v2a, <= 7.6e-7, no KL gate) 1.7-2.2x / 3.4-5.0x; **int8 `dp4a` path** (<= 0.48 % max rel, **KL gate mandatory**) g8s 3.6x / 20x, and with the exact factored decode (renumbered codes, 42,978 B tables, bit-identical to g8s) **g8f 4.8x / 21x** (per projection 4.5x-5.9x at B=1, 19.7x-25.2x at B=8; 1.24x-1.69x over g8s at B=1, 1.0x-1.17x at B=8). Designed, not integrated; it waits on the benchmark, a routing histogram, the KL gate and a 5090 run (GB10 ratios may not transfer).
* **Biggest falsified ideas:** the "self-optimising" cost model (rho -0.34...0.57 on silicon), entropy-coding the cold tier (<=5.3 %), "vectorise loads for 1.5x" (1.10x at DRAM size).
* **Spark crash loop fixed and deployed** (~9,250 restarts on a stray-process port clash); a plaintext password and a token were scrubbed; **you still need an SSH key + password rotation.**
* **Open risk to chase today:** the new :8000 server logged `Wave 44B fused FP8 multi-projection ... failing closed` and a tree-verify fallback to B=1. Possibly free speed.

## 2. Shipped tonight (18 commits, all local only)

Tests below were re-run by me on CPU just now (`python -B -m pytest -q`, GPU hidden), not copied from commit messages.

| id | commit | what | evidence |
|---|---|---|---|
| A | `d166f83` | `scripts/local_agent.py` (Haiku -> local-model delegation) + AGENTS.md safety rules | `test_local_agent` 20 passed |
| B | `13fa45a` | `check_model_dir_runnable`: refuse config-only/partial model dirs, wired into 6 call sites | `test_model_dir_check` 72 passed |
| C | `19b6de4` | `serve()` exits 75 with one actionable line on EADDRINUSE; unit gets `RestartSteps`/`RestartMaxDelaySec` | `test_serve_port_conflict` 6 passed, 1 skipped |
| D | `fe2e900` | One inference contract `inference_backend.py` + `backend_parity.py` harness; router via `BackendPool`; intern file lock | `test_inference_backend` 27, `test_backend_parity` 15 passed |
| plan | `b8e54c2` | Overnight plan and rules | doc only |
| E | `3da6fa5` | AGENTS.md: PC GPU reserved for :8000 (`CUDA_VISIBLE_DEVICES=-1` for agents) | doc only |
| F | `54f2962` | Burned UI-token default removed from `spark_deploy.sh` + 3 docs | `test_deploy_script_secrets` 9 passed |
| G | `4678781` | TAURUS native C11 BPE tokenizer for Qwen4 | `test_taurus_bpe_parity` **7 skipped here (tiktoken not installed)**; 24,004/24,004 encode+decode, 0 mismatches in the 23:50 log (24,407 in the final corpus: the 403-string difference is the intern-string category, 3 vs 406 strings; plus all code points, ASan/UBSan, per the commit message, not re-run by me) |
| H | `164f6a1` | Repo census script + consolidation map | doc + `scripts/repo_census.py` (no test) |
| I | `3f26d57` | Stub weight files rejected (HF "Entry not found", HTML, LFS, bad magic) | included in `test_model_dir_check` (72); real-dir scan 50 ok / 0 false negatives (reported, unverified) |
| J | `6f19556` | Adopt `spark_deploy_bundle.py` (fast-forward bundle deploy, Windows pipe-fed ssh) | `test_spark_deploy_bundle` 38 passed (+23 subtests) |
| K | `78cf892` | Language/compiler + learner audit (7 IRs, 3 e-graphs, 43 PTX emitters) | doc; `scripts/sigil_codegen_audit.py` |
| L | `b5cb20e` | :8000 OOM recovery (evict+gc+empty_cache, retry once, 503), runner 5xx/transport backoff that never scores transport errors, `bench_watchdog` | `test_bench_watchdog` 15, `test_runner_transport_resilience` 12, `test_serve_oom_recovery` 6 passed |
| M | `c0809d5` | `local_agent --intern`: thinking off by default, retry once on empty length-stop | in `test_inference_backend` / `test_local_agent` |
| N | `8f5b06b` | EOL policy: complete `.gitattributes`, EOL guard test | `test_repo_eol` 2 passed (66 files normalised, byte-identical to index) |
| O | `3775ab8` | Register `HELIX_LOCAL_AGENT_*`/`HELIX_INTERN_*`/`HELIX_SAPI_*` settings | `test_settings` 78 passed (+710 subtests) |
| P | `0713bd1` | `codec_registry` (82 codecs / 8 namespaces, lazy), tool-registry diff + graded aliases (not wired), int2/FP8 probes | `test_codec_registry` 355, `test_tool_registry_diff` 22, `test_codec_equivalence_probes` 8 passed |
| Q | `d3feee2` | GB10 results (G1-G4) folded into the audit; E8 LUT plan + CPU parity test | `test_e8_lut_decode_parity` 2 passed, 1 skipped (full 65,536-entry run needs `HELIX_E8_LUT_FULL=1`, ~5 min) when pointed at the blackwell venv |

Predating tonight (34 commits, 12-10 13:37-22:45, `b295407`...`d9f3d7a`): TAURUS runtime, SIGILTorch, agent hierarchy, Wave 49 merges, the
handoff expansions. Not reviewed by this report.

## 3. Ops status

### 3.1 PC :8000 and the official benchmark

Checkpoint `state/benchmarks/full_e8_iqhq_checkpoint.jsonl`, 506 rows at 08:30Z, error rows excluded (`request_error`/non-null `error`):

| suite | items | valid | passed | accuracy | error rows left |
|---|---|---|---|---|---|
| gpqa_diamond | 198 | 198 | 144 | **72.7 %** (script's model-card reference: 86.9 %) | 0 |
| math500 | 500 | 308 | 263 | **85.4 %** (partial) | 0 |
| humaneval / mmlu_pro / ifeval | 164 / 200 / 200 | 0 | - | not started | - |

* **What went wrong (MEASURED from the backup `full_e8_iqhq_checkpoint.pre-retry-20261211T061843Z.jsonl`):** 569 rows, **249 were HTTP 500** (73 GPQA, 176 MATH-500), first 05:03:38Z, last 06:18:25Z. (The coordinator's "229 of 519" was an earlier snapshot; the backup says 249 of 569.)
* **Root cause (reported by the coordinator, consistent with the logs):** the server's own CUDA OOM at its 0.92 VRAM cap, memory not released on the non-streaming error path. Not agent contention, not router traffic.
* **Recovery:** 06:21Z backup + restart + `--retry-errors`; then OOM recovery/503 (`b5cb20e`); switchover to the new server + watchdog at 07:20Z. Since then 169 new rows, **0 errors**.
* **Watchdog** (`state/benchmarks/logs/watchdog.log`, 42+ lines): 1 recovery (#0, the operator switchover at 07:20Z; first smoke after restart returned 500 `cudaErrorStreamCaptureInvalidated`, second was OK); `recovery_times` in `watchdog_state.json` is empty, so **0 automatic recoveries**; no `WATCHDOG_ALERT.txt`. Latest: allocated 26,062 MiB, **headroom 3,912 MiB** to cap (about 3.9 GiB; was 4.5 GiB at launch), bench alive, health streak 0. Idle gaps of up to 10 min between rows are single long generations, not stalls (rows resumed).
* **ETA (DERIVED, soft):** 748 items left. 148 rows/h measured over 07:24-08:26Z on MATH-500 only; HumanEval/MMLU-Pro with thinking may be slower. ~5 h at that rate, ~8 h if 1.6x slower: **~13:30-16:30Z (07:30-10:30 local)**. Do not stop :8000 before then.
* **Wave 44B (not fixed, HYPOTHESIS):** warmup of the 07:20Z server logged `Wave 44B Fused FP8 Multi-Proj parity check failed (failing closed): CUDA error: operation not permitted when stream is capturing` then `err=inf > tol=2.0e-02`, and `Wave 34B Tree-Verify CUDAGraph capture failed (falling back cleanly to B=1 graph)`. The message is a CUDA capture error, not a numerical mismatch, so the check probably ran inside graph capture. The 06:21Z server log has no such lines (grep), so this may be new. Cost unknown: fused path off and tree-verify at B=1.
* **Another agent:** an Antigravity language-server session (PID 19292, reported) stripped error rows and launched a duplicate server + benchmark at ~06:38Z; our lead killed the duplicates. Currently running (MEASURED): watchdog 56108, server 30236 (+ its launcher child 55752), benchmark 53560.

### 3.2 DGX Spark (all reported by the coordinator, no Spark access from me)

* `helix.service` restarted ~9,250x since 12-10 15:16 on `OSError [Errno 98] Address already in use :8094` because hand-launched HELIX instances sat outside systemd. Stray SIGTERMed; `19b6de4` (exit 75 + backoff) deployed by bundle (fast-forward `d9f3d7a` -> `19b6de4`) plus a narrow unit install. NRestarts 0, health 200, llama untouched.
* **`:8095` is still a manual process outside systemd** (census: it answers with the harness `/health`, nothing in the repo starts it).
* GB10 run: 19 min wall, ~4.5 GPU-min, llama-server healthy before/after each run (raw JSON under `...\Temp\opencode\gb10_results\g1..g4`).
* DeepSeek: `~/models/DeepSeek-V4.1-Flash-1017` is an in-progress download (config/code only, `.incomplete` partials). `check_model_dir_runnable` now says `incomplete_download`.
* Spark `llama-server` through the tunnel `127.0.0.1:18091` is the intern backend (~57 tok/s decode in the parity log, MEASURED).

### 3.3 Push and repo

* `git rev-parse HEAD origin/main`: `d3feee2...` vs `57f4bec...`; `main...origin/main [ahead 52]`. No push in progress.
* Working tree: `docs/CHAT_PERFORMANCE.md` has another agent's uncommitted edit (+42/-4). Untracked: `.claude/`, `AGENT_NOTEBOARD.md` (636 KB, stale), `KESTREL_CONSOLIDATION_2026-12-08.md`.
* Secret scan before any push is the steward's job (plan item 2); I did not run it.

## 4. What we measured

| finding | number | tag | source |
|---|---|---|---|
| Decode vs memory roofline (5090) | 108.9 tok/s (9.2 ms) vs 1.2-1.6 ms roofline = **13-18 %** | DERIVED (from handoff tok/s + config bytes) | audit §A.5 |
| Non-expert share of bytes/token | attention + shared + lm_head = **66-88 %** of 2.2-2.9 GB; routed experts only 12-34 % | DERIVED (8-bit assumed for non-experts; manifest only lists experts) | audit §A.5 |
| E8 2-bit decode cost | **143-154 PTX instr/weight**, 154 regs at `BLOCK_M=16`, spills at `BLOCK_M>=32`; budget ~7.3 | MEASURED (static PTX; ptxas on the 6 runtime Triton kernels) | audit §0b.4, §A.4 |
| GB10 baseline decode rate | 65.5 G weights/s = 16.4 GB/s of codes = **6 %** of peak; 65 % of the static ALU ceiling | MEASURED (G3) | `g3.json`: `base_codes_gbps` 16.4 |
| LUT decode on GB10 | **exact (0.0 max err at B=1,2,4,8)**; speedup **1.91-1.98x @B1** (1.98/1.91/1.94 in three runs), 3.46-3.56x @B2, 4.76-4.87x @B4, **5.69-5.71x @B8** | MEASURED (3 runs, I re-read the JSON) | `g3`, `g3b`, `g3c` |
| Baseline linear in B | 2.05 -> 16.09 ms for B 1 -> 8 (7.85x): re-decodes every weight per token | MEASURED | `g3.json` |
| LUT kernel is gather-bound | 12 % of peak (32 GB/s of codes); room for LUT v2 | MEASURED + DERIVED | `g3.json`; audit §0b.3 |
| End-to-end LUT on 5090 | +6.4 % / +10.7 % tok/s at cold share 0.25 / 0.40 with 1.95x; +10-17 % at 4x; **cold share is unmeasured** | PROJECTION (GB10-calibrated) | audit §0b.6 |
| Analytic cost model as ranker | rho **0.57 / -0.34 / 0.39 / 0.00** (G2), picks within 1-12 % of best; CPU "speedups" 1.9-3.4x were priors; live winners 1.0-1.1x on 3/4 kernels, 1.5-1.7x only fp8 GEMV | MEASURED -> **FALSIFIED** | audit §0b.2 |
| Learned model (GBDT/KRR/ridge) | held-out rho **0.61-0.91** (0.76 / 0.91 / 0.83 / 0.61 CV), 0.77-0.91 external; 80-160 samples/kernel; **no cross-kernel transfer** | MEASURED (CPU fit on 2,129 live samples) | audit §0b.5 |
| GB10 bandwidth | peak **273 GB/s (the script's 546 double-counted)**; achieved **248 GB/s = 0.91**; 16 B vs 4 B only 1.10x at 512 MiB; 1 B loads 0.43x | MEASURED | `g1.json` (re-read: 105.5 / 225.3 / 243.0 / 247.7 GB/s at 1/4/8/16 B) |
| Launch cost | **3.19 us** host submit (= the pipelined number: host-bound); launch+sync 5.22 us; **graph-node cost not measured** | MEASURED / INCONCLUSIVE for megakernel | `g1.json` |
| Cold-tier entropy | **15.15 of 16 bits/code** (all 65,536 codes occur; <=5.3 % lossless headroom) on 3 layers | MEASURED -> entropy coding **FALSIFIED** | audit §0b.4 |
| FP8 encoder tie-rounding | the "~15 FP8 copies" are not one codec: torch-backed ones are bit-exact vs torch; numpy fallbacks round ties down (512/1024 tie codes differ), UVA/wire encoders round ties **up** (504/1024) | MEASURED (probes now in `test_codec_equivalence_probes`, 8 pass) | `docs/REGISTRIES.md` §5 |
| int2 layouts | `torch_int2.decode_int2` == `packed_int2._pack_2bit_codes`, 0 mismatches over 7 shapes x 2 codebooks x 256 bytes | MEASURED | `docs/REGISTRIES.md` §5 |
| Static codegen | 72 emitter kernels x 2 archs, 0 spills; `sm_120a` == `sm_121a` in all 72; 0 packed f16x2/bf16x2; 0 `ld.global.nc` | MEASURED (ptxas, static) | audit §A.4 |
| Contract self-parity | llama-server vs itself: **5/5 exact, 306 logprob positions, top-1 1.0, KL 0**; speed ratios 0.98 | MEASURED, but a harness sanity check (same backend both sides), not a native-engine proof | `...\Temp\opencode\parity\self_parity.md` |
| Tokenizer speed | C library encode **48–50 MB/s in-process** (4 runs; the earlier single run quoted in commit `4678781` was 54.1), **~31 MB/s end-to-end per CLI call** (spawn + vocab load + file I/O), vs tiktoken **4.9–5.1 MB/s** single-thread on identical input. That's ≈10× (library) / ≈6× (end-to-end). Token counts are identical (4,166,292). The 4.66 MB/s log line came from a stand-in harness that called tiktoken, not the C code. Disregard it. | MEASURED by the tokenizer lead (coordinator-relayed; same 24,407-string corpus, sha256 `9D2A05F6…642C8`, 11,474,532 payload bytes, single-thread; not re-run by me) | tokenizer lead's re-measure |

## 5. Claims vs reality (top 10)

| # | claim | reality | severity |
|---|---|---|---|
| 1 | "Any SIGIL chain without a pipe barrier fuses into one persistent megakernel" | 14 chains compile to 5 PTX bodies; 8 different chains give the byte-identical kernel; the barrier is not an opcode; the e-graph optimiser is 7 peephole rules and is never called. Fusion is a property of 5 hand templates. | HIGH |
| 2 | "80-97 % token savings from 1-char SIGIL" | Real vs raw ComfyUI JSON, but ~96 % of it is macro expansion; 1-char adds 1.3-1.5x over plain keywords (45 vs 59 tokens). For kernels, 1-char is worse (54 vs 49 tokens). | MED |
| 3 | "Sealed MTP / lm_head / KV-pager SIGIL kernels" | SHA-256 of text; the runtime parser rejects all three. MTP drafter (760 lines, 915 MB head) is imported by nothing but its test. | HIGH |
| 4 | Learners "self-optimise" kernels | Analytic mode scores against hand tables (`vec_eff`, `cop_eff`); on silicon rho was -0.34...0.57. Only 7/32 learners have a measured objective. | HIGH |
| 5 | "Zero IQ loss" compression | Manifest calibration is synthetic Gaussian, cold-swiglu cosine 0.85. Checkpoint GPQA 72.7 % vs model-card 86.9 % (not like-for-like: different harness/sampling, but not "zero"). | HIGH |
| 6 | Overnight mode is "bounded, receipt-verified learning" | `spark_overnight_mode.py`: one chat call per cycle, no tool, no test, no receipt; the "verified" summary is a hard-coded string. `night_autonomy.py` is the real loop. | HIGH |
| 7 | HANDOFF: "Spark :8094/:8095 both synced + running" | :8094 was crash-looping (~9,250 restarts); :8095 is a manual process with no unit. | HIGH |
| 8 | `state/compressed/*/tokenizer.json` are tokenizers | 15-byte "Entry not found" stubs (broken download). Only `helix-unified-omni-1.5b` has a real one; token counts in the audit are approximate. | MED |
| 9 | `spark_deploy.sh` "restarts" units | It also **enables** autonomy, omni gateway, learner and timers: a routine deploy can start things you stopped on purpose. | HIGH |
| 10 | "Dual-silicon" specialisation; 117/122 profile flags default on | `sm_120a` and `sm_121a` code is identical in all 72 kernels; ~58 default-on booleans = a 2^58 untestable space. The 29,420-line runtime is the sole anchor of 77 modules (53 % of library LOC). | MED |
| 11 | Commit `4678781` message says 54 MB/s | Measured 48–50 MB/s in-process. Corrected here (commits can't be amended). | LOW |

## 6. Decisions needed from you

| # | decision | my recommendation |
|---|---|---|
| 1 | **Antigravity agent (PID 19292, reported):** it mutated the checkpoint and started duplicate servers | Tell that agent to stand down from `state/benchmarks/` and :8000; AGENTS.md rules should be loaded into its session. |
| 2 | **SSH key PC -> Spark + password rotation** (plaintext password files and a token were found and removed; password was in a Spark script and local files) | Yes, both today. Key first, then rotate, then disable password SSH. |
| 3 | **Repo-local `core.autocrlf=false` + `core.eol=lf`** (system `autocrlf=true` is the root of the CRLF noise; `.gitattributes` is now complete) | Yes (optional now): EOL normalisation and `.gitattributes` are done in `8f5b06b` with a guard test; the repo-local setting only stops warnings for file types the attributes don't cover. One `git config` by you or an approved steward. |
| 4 | **Census phase-1 archive/quarantine** (stale root docs, 41 orphan scripts, `.claude/`, noteboard) | Approve phase 0/1 only (move, don't delete, steward does it). Defer test-only/hub-only module moves until a GPU parity window. |
| 5 | **E8 LUT integration go** | Go **after** the benchmark ends: (a) routing-histogram capture, (b) `g3_e8_decode_bench.py` on the 5090 (30 s), then flag-gated, default off, bit-exact A/B (plan §5, gates L0-L6). |
| 6 | **Investigate Wave 44B fail-closed + tree-verify fallback** | Yes, after the benchmark: restart-free check first (read the code path for capture-time execution), then one warmup on the 5090. |
| 7 | **`:8095`:** systemd unit or retire | Retire unless you use it; an unmanaged second instance sharing state with `helix.service` is a split-brain risk. |
| 8 | **`spark_deploy.sh` starts autonomy/omni gateway** | Add `--units` allow-list / "only touch active units"; default to restart-only. |
| 9 | **`compile_sigil_to_ptx` on unmatched chains** (silently gets a fixed elementwise "RMSNorm over pairs" kernel) | Make it raise. One-line behaviour change, tests exist. |
| 10 | **Capability-duplicate tools** (image/speech/music/3D/video each exist as `harness_*`, `omni_*`, `specialist_*`; one custom-tool system to retire) | Needs your call; I suggest `harness_*` as canonical, aliases only where `tool_aliases.py` marks fidelity OK (4 of 17 aliases are broken, 10 lossy). |
| 11 | **Push** the 52 commits | Yes after the steward's secret scan says SAFE. Never force. |

## 7. Wild bets (ranked by payoff x probability / effort)

| # | bet | why it might work | cheapest falsifier | payoff if true |
|---|---|---|---|---|
| 1 | **LUT decode inside tree-verify + MTP drafts.** Verify tokens sharing an expert go through one LUT call (B = tokens per expert); wire the already-extracted MTP drafter. | GB10: 5.7x at B=8, baseline linear in B. Verify is exactly the "B>1 per expert" case. HYPOTHESIS that overlap is 1.5-3 tokens/expert. **Status (G6/G7): strengthened** - on production shapes B=8 costs only 1.15-1.26x B=1 per launch (the runtime kernel pays 6.7-7.6x), i.e. 22x per launch over it at B=8; the overlap itself is still unmeasured (section 11). **G8 (section 12):** the kernel direction is now to shrink the gather. | Routing-histogram hook over 2,000 official-benchmark tokens: if mean tokens/expert < 1.3, kill it. Then the 5090 bench at B=1..8. | decode part of verify x3.5-4.8; +10-17 % tok/s at 4x (projection), MTP stacks on top |
| 2 | **Wave 44B is a capture-context bug, not a parity failure.** | Log shows a CUDA capture error, `err=inf`; absent from the previous server's log. Fixing it re-enables a fused FP8 path and maybe tree-verify. | Run the parity check outside graph capture on the 5090 after the benchmark; if err < 2e-2, move it. | free tok/s (unknown size); zero new code in the kernel |
| 3 | **Backend parity as a continuous IQ-loss meter.** Spark llama-server (reference) vs 5090 E8-IQHQ (candidate) through `backend_parity.py`. | The same harness gave 5/5 exact on self-parity. Top-1/KL between the two quantisations measures the true "IQ loss" and tells us if the 5090 can **draft** for the Spark (or the Spark audit the 5090). | After the benchmark: 20 prompts, `--require-logprobs`, ref :18091 / cand :8000. top-1 >= 0.9 = tandem viable; < 0.7 = the compression loses more than claimed. | settles "zero IQ loss" with data; opens 5090-drafts / Spark-verifies |
| 4 | **Integer-domain E8 (LUT v2):** gather one 32-bit word per code, int8 `dp4a`/IMMA against int8-quantised rotated activations. | LUT v1 is at 19 % of its ALU ceiling, 12 % of DRAM peak; coefficients fit int4. **Status (G5, 09:05Z): PASS on GB10 at tile 128** (1.64x over v1 at B=1, 3.88 instr/weight; not bit-exact, 0.35-0.63 % max rel error, so the KL gate is mandatory; **G6 (production shapes): PASS** - on the runtime's own cold kernel, v2b is 3.82x / 3.29x (gate_up / down) at B=1 and 18.1x / 16.3x at B=8 with no derating vs the big matrix; the preferred `g8s` variant is 4.32x / 3.46x and 20.7x / 22.5x; KL gate still mandatory; see section 10). **G8 (section 12): the remaining limiter is the 16-bit table gather**; a <= 12-bit table is 1.7-2.4x faster, an exact SMEM-sized decode of the 16-bit codebook exists (42,978 B, section 12) **and is GPU-exact and 3.45x faster than the gather in decode-only (G9-lite, section 13)**. | GB10 PTX micro-kernel on the G3 code set: >= 1.5x over LUT v1 at B=1 and < 8 instr/weight. | cold GEMV DRAM-bound (up to ~8x over baseline); not bit-exact, gate on KL |
| 5 | **Cold-only serving: spend the VRAM that promotions waste.** `promote_*_fp8` and `cold_decode_cache_slots` exist only to dodge decode ALU. | If LUT makes cold ~NVFP4-speed, 26.6 GiB reserved is mostly dead weight. | LUT on; promotions off: tok/s >= 0.9x and >= 6 GiB less reserved VRAM. | long-context KV, a second resident specialist, or Inkling/DeepSeek resident; also more benchmark headroom (3.9 GiB today) |
| 6 | **Re-quantise the 66-88 % non-expert bytes** (attention, shared, lm_head) to 2-3-bit LUT lattice with a measured-Fisher bit budget. | Bytes are the floor once decode is cheap; 2.5 -> 1.0-1.3 GB/token. Cold codes are incompressible (15.15/16) so only lower-rate codes cut bytes. | Per-tensor output cosine + held-out KL on real text for 3 tensors (P3). If cosine < the existing E8 model's, stop. | up to 1.9-2.4x on the roofline; **IQ risk high** |
| 7 | **Token loop as one CUDA-graph WHILE node + persistent megakernel** (no D2H per step). | Host submit is 3.19 us/launch and decode is at 13-18 % of roofline; the host loop is one 2,515-line function with >= 1 sync per step. **Status (G5, 09:05Z): node cost PASS** (0.408 us per graph node vs 3.22 us per stream launch; the conditional WHILE works), **but mostly banked already** (live decode is already CUDA-graph captured), so the upside is small (~4 % node floor + 1-5 % host round-trip, see section 9). | **G5** on the Spark (~30 min): 1,000 empty graph nodes with/without a conditional WHILE; compare us/node to 3.19. | 5-25 % (HYPOTHESIS); if node cost ~1 us, a megakernel is worth weeks |
| 8 | **Nightly GB10 autotune driven by the learned cost model**, with a static-PTX "linter" gate (instr/weight vs bytes/weight predicts ALU vs BW vs gather bound). | rho 0.61-0.91 with ~100 samples/kernel; the static model predicted baseline decode within 35 %. Demoted: gains <= 1-10 %. | Model prunes 10,800 -> 20 schedules, live top-5 picks the exhaustive winner in >= 90 % of kernel x arch cells; linter matches measured bound on 3/3 kernels. | calibrated honesty for every CPU learner; fp8 GEMV 1.6x already known |
| 9 | **Collapse the 7 IRs into one with real fusion** (SIGIL as surface/container over HLX v5; one typed PTX builder). | Duplicated RMSNorm+residual in 4 emitters with 150 vs 724 instrs; ptxas is 99.8 % of compile time. | Port `resid_rmsnorm`, `fp8_gemv`, `swiglu_lut2` to one builder; require <= ptxas regs/instrs + parity. | single definitions for bets 1, 4; 4-8 weeks |
| 10 | **Quarantine the default-off stack under the 29k-line hub.** | 77 modules / 320k LOC live only via lazy flags; the live product imports 9 modules. | `sys.modules` diff under `tests/test_serve_compressed_5090.py` (CPU, 10 min): if >= 80 % of the 77 never load, the quarantine is a pure move. | reviewable serving core; a `lab` pytest tier |
| 11 | **TAURUS native backend behind the new contract.** Tokenizer exists; first step is not the engine. | `TaurusNativeBackend` is a stub; llama-server has `/tokenize`. | Tokenise the 24k-string corpus with llama-server `/tokenize` (Spark) vs the C BPE: bit-exact or find the diff. Then prefill-logits parity on the 5 prompts. | a parity-gated path off llama.cpp (never ships without `backend_parity.py` evidence) |
| 12 | **Expert-specialised tiers:** re-pick hero(16)/warm(48) from the routing histogram. | Tier sizes were set before any histogram; tok/s scales with the share on the slow path. | After bet 1's histogram: coverage of the current hero/warm sets vs actual hits. | shifts activations off E8 with no new kernel |
| 13 | **Coalesced cold-code layout:** repack cold E8 codes tile-major (`[row-tile][8-block group][row][8 codes]`, one 16 B load per lane). | Row-strided code reads cap at ~0.53 of the coalesced peak (123-132 GB/s, width-independent, G5c); once decode is cheap this is the next wall. A pure permutation, so bit-exact vs the same kernel on the old layout. **Status (G6): FALSIFIED for now** - tile-major vs strided is 0.93-1.07x in all 12 cells (outputs identical); the kernels are latency-bound at 44-60 GB/s of codes, far below the 130 GB/s strided cap; revisit only at ~4x faster kernels (section 10). | (1) CPU: permutation round-trip on a real `[192, 131072]` cold tensor, and v2a old vs new indexing identical under the Triton interpreter. (2) G6 on GB10: >= 1.3x over strided v2b at B=1 and >= 150 GB/s of codes at B=8; failure = the gather, not the code read, is the limiter (LUT v3 first). | up to 1.9x on the cold GEMV (projection; floor 0.258 ms strided vs 0.137 ms coalesced per 32 MiB) |
| 14 | **Exact factored decode of the 16-bit E8 codebook** (block-product factorisation, renumbered codes, 42,978 B, zero extra bits per weight). | Proven exact on all 65,536 codes + 226 M real cold codes (CPU); **G9-lite (GPU): 0 mismatches, 116.6-121.9 Gcodes/s decode-only vs 35.3 for the 16-bit gather (3.45x), 95 % of a 12-bit table.** **G9 (section 14): in the full dot kernel it is bit-identical to g8s and WORTH_IT - 1.24x / 1.69x over g8s at B=1, 1.00x / 1.17x at B=8 (bar 1.4x missed on gate_up).** | **G9 (`gb10_runbook_g9.md`):** g8s with the factored decode >= 1.4x over g8s at B=1 on both production shapes, bit-identical outputs; else drop. | up to 1.7-2.4x on the cold GEMV on top of g8s (ideal bound; +2-3 points tok/s on the 5090 model if the ratio transfers) | renumbering touches digit-based consumers (healers); 43 KB tables; the dot competes with the decode for issue slots |

Struck (measured dead): entropy-coding the cold tier; "vectorise all loads for 1.5x"; general cross-kernel cost model; own SASS assembler.

## 8. Proposed plan for today

1. **Now, no risk:** you review this and say yes/no to #1, #2, #11 of section 6 (push, SSH key, Antigravity).
2. **Steward** (explicit pathspecs): secret scan -> push `main`; then commit the untracked-but-referenced items (BPE set is already in `4678781`; `scripts/spark_deploy_bundle.py` landed in `6f19556`); leave `docs/CHAT_PERFORMANCE.md` to its owner.
3. **Security:** install the SSH key, rotate the Spark password, confirm no token literal is live (the old default was public since `6c92410`; the live service doesn't use it).
4. **Do not touch :8000** until the benchmark finishes (~13:30-16:30Z). The watchdog covers it; check `state/benchmarks/logs/watchdog.log` and for `WATCHDOG_ALERT.txt` in the same folder.
5. **Spark G5 (~30 min, allowed from the runbook):** graph-node/WHILE cost (bet 7), LUT v2 micro-kernel (bet 4), 2 B load variant, static-linter check. Keep MemAvailable >= 8 GiB.
6. **Spark ops decision:** `:8095` retire or unit; `spark_deploy.sh --units` allow-list; read-only inventory (`systemctl list-units 'helix*'`, `ss -ltnp`) to close the live-unit drift question.
7. **When the benchmark ends (5090 free):** record final scores; (i) `g3_e8_decode_bench.py` on the 5090 (30 s; falsifier: B=1 < 1.5x re-plan, > 2.5x promote to P0); (ii) routing-histogram capture; (iii) Wave 44B check outside graph capture; (iv) P2 graph census of one decode step; (v) restart :8000 with current code, one smoke request.
8. **Then:** LUT v1 behind `HELIX_E8_LUT_DECODE`, default off, gates L2 (480 bitwise cases) and L3 (32 prompts x 128 greedy tokens, flag off/on) before any speed claim.
9. **Parity run (bet 3):** `backend_parity.py` Spark vs 5090, 20 prompts with logprobs.
10. **Quiet-window hygiene:** archive stale root docs and the orphan scripts; fix `compile_sigil_to_ptx` to raise; add the `maintenance` flock to the Spark sleep/node-b wrappers.

## Appendix: what I verified myself vs what I did not

* **Ran:** `git log`/`status`/`rev-parse` (read-only); per-suite stats over the checkpoint and its pre-retry backup (Python, GPU hidden); the watchdog log/state; 17 test files (counts in section 2, results above); process list (parent/child of server and benchmark); GB10 JSON re-read (`g1`, `g3`, `g3b`, `g3c`; I did not re-derive G2/G4 or the cost-model fit, those come from the audit).
* **Did not verify:** anything on the Spark (crash-loop count, deploy, `:8095`, DeepSeek dir, the plaintext-file/token scrubs); the 5090 OOM root cause beyond the logs; the tokenizer throughput and 24,407-string parity (relayed from the tokenizer lead's re-measure; tiktoken is not installed on this PC, so `test_taurus_bpe_parity` skips here); the "50 ok / 0 false negatives" real-dir scan; the Antigravity PID; the secret scan.
* **Report conflicts:** coordinator "229 of 519" vs backup file 249 of 569 (I used the file); coordinator "headroom ~3.9 GiB" matches the watchdog (3,912 MiB); the commit message corpus (24,407) differs from the log corpus (24,004) because of the intern-string category (3 vs 406 strings).

## 9. Addendum: G5 on GB10 (09:05Z)

*Source: audit `docs/LANGUAGE_AND_LEARNERS_AUDIT.md` section 0c (re-read from the raw JSONs by the audit lead; I checked every number below against that section, not against the JSONs). About 22 s of GPU, llama-server undisturbed. Section 7 rows 4, 7 and the new row 13 were updated; ranking unchanged.*

| test | result | tag |
|---|---|---|
| G5a graph node cost | **0.408 us per graph node vs 3.22 us per stream launch (7.9x)**; dependent-kernel gap 0.4 us (graph) vs 2.5-3.2 us (stream); 2.06 us fixed per graph launch | MEASURED, PASS |
| G5a2 conditional WHILE | works on the first try (device counter exact in all 6 runs): **2.81 us per iteration + 0.406 us per body node** | MEASURED |
| G5b LUT v2b (dp4a) | **1.64x @B1 / 1.94x @B8 over v1**, **3.26x @B1 / 12.3x @B8 over the Voronoi baseline**, 3.88 instr/weight; **at tile 128 only** (tile 32 is 0.86x of v1 at B=1). Error vs the fp32 baseline **0.35-0.63 % max relative** (RMS 0.38-0.53 %); v2a is bit-exact but slower. **Not bit-exact, so the KL gate (L4: top-20 KL < 1e-4, top-1 >= 99.9 %, then the suite subset) is mandatory.** | MEASURED, PASS with gate |
| G5c code-read pattern | row-strided code reads are flat at **123-132 GB/s = ~0.53 of the coalesced peak**, whatever the load width; 2 B coalesced loads reach 0.76 of 16 B | MEASURED |
| Static linter | bound **class right 15/17, rate within [0.6, 1.67]x only 8/17**; over-optimistic at big tiles (v2b best tile 0.42x). Use it to classify, not to forecast. | MEASURED |

* **Honest caveat on launch cost:** the live runtime already captures decode in CUDA graphs, so most of the 3.2 -> 0.4 us/node saving is **already banked**. What a persistent megakernel or WHILE loop can still remove is about 4 % (node floor, at an assumed ~1,000 nodes/token that has never been counted) plus a 1-5 % host round-trip (HYPOTHESIS; the P2 graph-node census would settle it). The WHILE node is nearly free (0.69 % of a 1,000-node step, PROJECTION); its value is removing the host from the token loop, not launch cost.
* **Revised 5090 LUT projection (PROJECTION, not measured):** with v2b the plausible band (cold share c = 0.25-0.40) moves from +6-11 % to **+8-16 % tok/s**: tile 64 at 2.35x gives +7.7 % / +12.9 %; tile 128 at 3.26x gives +9.4 % / +16.0 %. c is still unmeasured, so this needs the routing histogram and the 5090 run of `g5b_lut_v2_bench.py`.
* **Production-shape derating (not measured):** the 3.26x is one 65,536-row matrix (512 CTAs at tile 128). Real experts are 512 rows (gate/up) or 2,048 rows (down), 8 experts per launch, so tile 128 gives only 32-128 CTAs on a 48-SM GB10 (170 SMs on the 5090). Expect less than 3.26x unless the kernel is redesigned. **G6 falsifier:** rerun G5b with `--rows 512 --bper 256` and `--rows 2048 --bper 64` with 8 experts on the grid; success = v2b still >= 2x v1-at-tile-32. G6 also tests the tile-major layout (wild bet 13).

## 10. Addendum: G6 (production shapes)

*Source: audit section 0d (re-read from `g6.json`/`g6_check.json` by the audit lead). 133 s of GPU, peak 83 C (5 C under the abort line), llama-server undisturbed. Section 7 rows 4 and 13 updated; ranking unchanged.*

| test | result | tag |
|---|---|---|
| G6a production shapes (8 experts/launch, vs the runtime's own cold kernel) | v2b **3.82x / 3.29x** (gate_up / down) at B=1, **18.1x / 16.3x** at B=8; `g8s` **4.32x / 3.46x** and **20.7x / 22.5x**; v1 1.55-2.11x / 4.7-5.6x. v2b does not derate vs the big matrix (0.99-1.22x); v1/v2a do on gate_up. gate_up B=1: 172.0 -> 39.8 us. v1/v2a <= 7.6e-7 rel, v2b <= 0.47 % (KL gate still mandatory) | MEASURED, PASS |
| G6b tile-major vs strided layout | **0.93-1.07x** in all 12 cells, outputs identical; kernels read only 44-60 GB/s of codes (latency-bound), not the 130 GB/s strided cap | MEASURED, FALSIFIED |
| G6c linter v2 (fill term) | in-band 101/192 vs 64/192; mean abs log error 0.54 vs 0.84; best tile right 50 % (chance 33 %); under-predicts tile-128 B=1 by 2.7-7.5x | MEASURED, partial |

* **Revised 5090 projection (PROJECTION, not measured):** per-layer ratio at B=1 (runtime 473.9 us vs g8s 117.2 us) is 4.0x: **+10-18 % tok/s at cold share c = 0.25-0.40** (was +8-16 %); bit-exact v1 only ~1.7x per layer = +5-9 %; downside +6-13 % if the ratio halves on the 170-SM 5090. Verify-step B = 2-8: 6-22x per launch. c is still unmeasured; run `g6_prod_shapes_bench.py` on the 5090 (133 s) after the benchmark.
* **New wild bet (not ranked):** software-pipelined code prefetch ("LUT v3") to lift the 44-60 GB/s plateau; falsifier = G7, g8s with a 2-stage pipeline >= 1.3x at B=1. **Result (G7): null, 1.0-1.12x; see section 11.**

## 11. Addendum: G7 (LUT v3, software-pipelined code prefetch)

*Source: audit section 0e (re-read from `g7.json`/`g7_check.json`). 43 s of GPU, peak 67 C, llama-server undisturbed. Section 7 row 1 updated (strengthened); ranking unchanged.*

* **G7 result: null.** pf1/pf2 over g8s: gate_up B=1 1.06x / 1.07x, down B=1 1.02x / 0.91x; 0.88-1.12x over all 8 production cells; the `num_stages=3` control is 1.00x; 72/72 bit-identity checks pass; codes 54 -> 57 GB/s. My prior (P(success) ~45 %, median 1.3x) was too optimistic; verdict PARTIAL by the pre-registered rule (one B=8 cell hit 1.12x), FALSIFIED in effect at B=1. Not ruled out: ptxas already overlapping or undoing the pipelining (no SASS tools on the PC, no profiler on the Spark).
* **Per-launch floor:** g8s takes 38-49 us per launch (8 experts, 1,048,576 codes), almost flat in B (B=8 / B=1 = 1.26x gate_up, 1.15x down; runtime kernel 6.7-7.6x). **The verify batch is nearly free per launch** (22x over the runtime kernel at B=8), which strengthens the expert-grouped tree-verify bet (row 1).
* **New bet (audit 0e.3b, not ranked here):** amortise the floor - gate and up as parallel graph branches, fused gate+up, more experts per launch. Leading explanation to test first: LUT-gather L2 sector traffic (~0.86 TB/s, ~75 % of the L2 stream peak) vs a latency/ramp floor. Falsifiers (G8, ~1 min GPU): gather-table-size sweep, K-scaling, two-branch graph.
* **Projection caveat (5090):** plain B=1 gains may fall toward 1x if the floor does not shrink with SM count (band +0 % to +10 % at cold share 0.25 for per-layer speed-up 1x to 4x); verify gains stay large. The 133 s `g6_prod_shapes_bench.py` run on the 5090 decides it.

## 12. Addendum: G8 (gather-bound) and the factored-decode study

*Source: audit sections 0f-0g (re-read from `g8.json`/`g8_check.json`; CPU study with tests). 1-2 GPU-min, peak 57 C, llama-server undisturbed. Section 7 rows 1 and 4 updated; the amortise-the-floor bet is demoted; ranking in audit 0f.4.*

* **G8: GATHER-BOUND on both shapes** (my 45 % favourite). Codes masked to 12 bits (32 KiB table) are 1.68x (gate_up) / 2.44x (down) faster than 16-bit g8s at B=1; K-scaling is linear (T(16)/T(8) = 1.9); **gate || up as parallel graph branches is slower than serial** (1.56x one gate), so floor amortisation is demoted. SMEM 12-bit kernel net of fill: 0.37x / 0.19x of g8s-16 (fill 5.8-6.2 us per 32 KiB, so it must be persistent); numerics 2.6e-7..6.5e-7.
* **Caveats:** the SMEM win vs the same 12-bit codes in plain Triton is only 1.15x / 0.99x (the gain is the small table, not SMEM per se); a 20 / 13 us residual floor remains at 8-bit; the part-C single-gate baseline (53.8 us) is 1.4x part A's 38.0 us (unexplained); no profiler, 5090 transfer unmeasured.
* **Innovation result (CPU, exact):** the 65,536-entry E8 codebook decodes **bit-exactly from 42,978 B of tables (32,243 B packed)** after a fixed renumbering of the 16-bit codes, no extra bits: 1,004 distinct 4-vector halves, 158 product blocks. Proven on all 65,536 codes and 226 M real cold codes (layers 0-2); `qwen_learning/e8_factored_decode.py`, `tests/test_e8_factored_decode.py`. Sign folding needs 89 KB or 17-20 bits/block; an additive+carry scheme has no low-rank structure.
* **Next (G9, outline in audit 0g.4):** >= 1.3x over g8s at B=1 on both shapes with bit-exact decode, else drop; prior P(success) ~ 45 %. Estimated cost 32 ALU + 5 SMEM loads per code (derived, not measured).
* **Projection (5090, not measured):** an ideal 12-bit-equivalent gather would add 2-3 points of tok/s on top of g8s (+12 % / +21 % at cold share 0.25 / 0.40 vs +10 % / +18 %) *if* the ratio transfers.

## 13. Addendum: G9-lite (factored decode on the GPU)

*Source: audit section 0h (re-read from `g9lite.json`/`g9lite_check.json`). ~15 s of GPU, peak 51 C, llama-server undisturbed. Section 7 rows 4 and 14 updated; ranking in audit 0h.3.*

* **Verdict GO_FULL_G9.** Exactness on sm_121: **0 mismatches** on all 65,536 codes and 2 x 4.19 M random codes (uniform + entropy-matched skewed), factored kernel vs 16-bit gather kernel vs numpy, plus XOR folds.
* **Decode-only throughput** (Gcodes/s, no dot, uniform codes): stream 126-131, lut16 **35.3**, lut12 127-128, **factored (tables in global memory) 116.6-121.9** = **3.45x** the 16-bit gather, 95 % of lut12, 93 % of the stream ceiling.
* **Prior vs outcome:** I predicted R = 0.9 (range 0.5-1.8, P(GO) 25 %); measured 3.45. My instruction-count model (44 extra PTX instr, 5 dependent loads) treated the kernel as issue-bound; it is not, in isolation. SMEM staging is not needed for this result.
* **Not settled:** no dot (G8's 12-bit full-kernel control reached only 46/70 Gcodes/s vs 127 here, so the full-kernel gain is bounded by 1.68x / 2.44x, not 3.4x); the decode may compete with the dot for issue slots; B = 2..8; uniform codes; GB10 only. **Next: G9** (g8s with the factored decode, production shapes, graph-captured; bar >= 1.4x at B=1 on both shapes).

## 14. Addendum: G9 (g8f = g8s with the exact factored decode) and the whole E8 ladder

*Source: audit section 0i (re-read from `g9.json`/`g9_check.json`). ~1 GPU-min, peak 68 C, llama-server undisturbed. TL;DR bullet and section 7 row 14 updated; ranking in audit 0i.5.*

* **Verdict WORTH_IT** (>= 1.15x at B=1 on both shapes, below the 1.4x bar). g8f is **bit-identical to g8s** (24 cell/tile checks + all 65,536 codes). Over g8s: gate_up 1.24x / 1.11x / 0.99x / 1.00x and down 1.69x / 1.58x / 1.25x / 1.17x at B = 1/2/4/8 (per layer 1.36x at B=1, 1.05x at B=8). Over the runtime kernel: 4.5x / 5.9x at B=1, 19.7x / 25.2x at B=8. It captures 45 % / 65 % of the 12-bit control's gain at B=1 (< 50 % in 5 of 8 cells); tile 32 best, tile 128 loses.
* **Prior vs outcome:** I gave SUCCESS 50 %, WORTH_IT 20 %; gate_up B=1 median 1.45x, measured 1.24x. G9-lite's decode-only 3.45x did not survive the dot: the decode's extra instructions / dependent loads are hidden decode-only but not next to the `dp4a` work; gate_up (fewer warps per SM) suffers most, which points to latency/occupancy as much as issue slots (not distinguishable without a profiler).
* **The ladder, per layer vs the runtime cold kernel (B=1 / B=8):** bit-exact fp path v1 1.7x / 5.0x, v2a 2.2x / 3.4x (<= 7.6e-7, no KL gate); int8 path (<= 0.48 % max rel, KL gate mandatory) v2b 3.7x / 17x, g8s 3.6x / 20x, **g8f 4.8x / 21x**. G6 gate_up baselines were 18 % slower than in G7/G9, so cross-run gate_up ratios are inflated.
* **Token level (PROJECTION, not measured on the 5090):** g8f adds only ~1-2 points of tok/s over g8s (+10.9 % / +18.7 % vs +9.8 % / +16.7 % at cold share 0.25 / 0.40). Ship order (plan 9.5): v1/v2a, then g8s, then g8f behind a flag after a 5090 check.
* **Next levers (audit 0i.4, none run):** trim the decode's instruction count (target >= 1.4x on gate_up), the exact-fp factored v1 (>= 1.3x over v1), SMEM staging (low priority), per-shape dispatch (not worth it: <= 1.2 %).
