# HELIX / SIGIL / HLX / TAURUS — languages, compilers and learners audit

**Date:** 2026-12-10/11 · **Author:** Sonnet audit lead (subagents: 3 Haiku juniors; local-model interns tried, unusable — see §7) · **Mode:** compile-only on the PC (`CUDA_VISIBLE_DEVICES=-1` for every Python process; no GPU kernel launched on the PC; no live-service traffic; no git writes). GPU numbers in §0b were produced by Spark-ops running the GB10 runbook (not by me).
**Regenerate the measurements:** `python -B scripts/sigil_codegen_audit.py --section all --out <dir>` (new script, stdlib + repo modules; Triton part auto-respawns in `~\.venvs\helix-blackwell`). Raw artifacts from this run: `C:\Users\natha\AppData\Local\Temp\opencode\` (`audit_full\sigil_codegen_audit.json`, `ptx_superopt_results.json`, `evolve_roofline.json`, `proto_e8_results.json`, `lut_build_cpu.json`, `learner_test_results.md`, `emitter_inventory.md`, `learner_inventory.md`, `gb10_runbook.md`, `gb10_pack\`).

Every claim is tagged **[M] measured** (a command I ran, output seen), **[D] derived** (arithmetic on measured/config numbers; assumptions stated), or **[H] hypothesis** (not measured; the falsifiable experiment is given).

**Update 2026-12-11:** the GB10 overnight run (G1-G4) is folded in as **§0b**; statuses of earlier hypotheses are updated there, Part C is re-ranked, §B.3 shows run results, and the E8 LUT integration plan is in `docs/E8_LUT_DECODE_PLAN.md`. Where §0-§A below still say "H"/"pending G3", §0b supersedes. **Update 2026-12-11 (G5):** §0c adds graph-node cost, the conditional-loop measurement, LUT v2, load widths and the linter check. **Update 2026-12-11 (G6):** §0d adds production-shape results (v2b/g8s 3.3–4.3× at B=1, 16–22× at B=8 over the runtime kernel), the falsified layout bet, the linter v2 scoring and a revised 5090 projection band (+10–18 % for g8s at cold share 0.25–0.40); §0d.5 supersedes the ranking of §0c.8. **Update 2026-12-11 (G7):** §0e records the null result of the software-pipelined code prefetch (LUT v3), the ~40 µs per-launch floor (flat in B: the verify batch is nearly free), a new bet to amortise that floor, and the re-ranking of §0e.5 (supersedes §0d.5). **Update 2026-12-11 (G8):** §0f records that the ~40 µs per-launch floor is mostly the 16-bit table gather (GATHER-BOUND on both shapes; parallel gate/up branches refuted); §0g is the CPU study of an exact SMEM-sized decode of the codebook (block-product factorisation, 42,978 B, unchanged 16-bit codes) and a G9 falsifier; the re-ranking of §0f.4 supersedes §0e.5. **Update 2026-12-11 (G9-lite):** §0h: the factored decode is GPU-exact (0 mismatches, 65,536 + 8.4 M random codes) and 3.4× faster than the 16-bit gather in decode-only (95 % of a 12-bit table); my prior (R ≈ 0.9) was wrong; the full-kernel test G9 is next and the re-rank of §0h.3 supersedes §0f.4. **Update 2026-12-11 (G9):** §0i: the factored decode inside the dot kernel (g8f) is bit-identical to g8s and WORTH_IT (1.24× / 1.69× over g8s at B = 1, ≈ 1.0–1.17× at B = 8; bar 1.4× missed on gate_up); the E8 decode ladder vs the runtime kernel is tabulated in §0i.3; next levers (trim the decode, exact-fp v1f) in §0i.4; the re-rank of §0i.5 supersedes §0h.3.

## 0. Executive summary

1. **SIGIL is not (yet) a compiler; it is a template selector + sealed packaging format.** 14 different op chains compile to **5** distinct PTX bodies; 8 completely different chains (`*>*>*`, `@>@>@`, `$>$>$`, `^>^>^`, `~8>*>%z`, `*>%z`, `@>*`, `?k>s*>*>+`) compile to the byte-identical kernel [M]. The "any chain without `|` fuses into one persistent megakernel" guarantee is not implemented: `|` is not an opcode, and the generic fallback emits a fixed elementwise template that ignores the chain [M]. The E-graph "optimizer" bridge (`optimize_sigil_with_egraph`, 7 peephole rules, no e-graph) is not called by the compile path [M]. `native/taurus_sgl.c` executes three prebuilt kernels from a `.sgb`, it does not interpret op chains [M/read]. The three "SIGIL kernel programs" the handoff calls "sealed" (`mtp_draft_step`, `bnb_lmhead_sampler`, `taurus_kv_dma_pager`) are SHA-256-hashed *text*; the runtime parser rejects all three [M].
2. **The ecosystem has 7 program IRs, 3 e-graph implementations, ≥4 rewrite-rule registries, 43 PTX-emitter files (6.3 MB) and 2 ptxas discoverers**; only ptxas/driver glue is shared; there is no shared PTX builder, which is why load widths, packing and arch handling are inconsistent (§A.1).
3. **Codegen quality [M, static]:** all 72 distinct emitter kernels assemble for `sm_120a` and `sm_121a` with **0 spills** (144/144). But: `sm_120a` and `sm_121a` code is **identical** (regs, instruction count) in all 72 — "dual-silicon" specialisation is cosmetic; **0** kernels use packed `f16x2/bf16x2` math (10,293 scalar fp32 math instrs vs 0 packed); **0** use `ld.global.nc`; 21 % of all static global loads are ≤ 2 B and only 12 % are ≥ 16 B (the grouped MoE kernels: 51–56 % narrow, 1–4 wide loads out of 83–125).
4. **The live E8 2-bit GEMV (Triton, the decode hot spot for cold experts) costs ≈ 152 PTX instructions per weight** vs a budget of ≈ 7.3 to sit at the HBM roofline — ≈ 21× over; an exact 65 536 × 8 int8 LUT decode (verified bit-exact against the repo kernel in the Triton CPU interpreter) cuts the static loop cost to 23 (B = 1) → 9.9 instr/weight/token (B = 8) [M static]. **GB10 confirmed (§0b.3):** exact parity, 1.91–1.98× at B = 1 up to 5.7× at B = 8; the baseline runs at 6 % of DRAM peak; its time is linear in B (it re-decodes every weight once per token). Caveat found later (§0b.4): the runtime's own six E8 kernels (143–154 instr/weight, 154 regs, spills at BLOCK_M ≥ 32) are the ones to replace, not the `blackwell_triton_kernels` one I measured first.
5. **Whole-token roofline [D]:** from `config.json` + manifest, active bytes/token ≈ 2.2–2.9 GB (non-expert weights — attention, shared expert, lm_head — are 66–88 % of that, routed experts only 12–34 %). At 1.79 TB/s that is 1.2–1.6 ms/token (620–850 tok/s); measured live decode is 108.9 tok/s (9.2 ms) ⇒ **13–18 % of the memory roofline**. The gap is *not* explained by Python (≈ few % [H]) or by schedule tuning (§A.5); it is decode ALU + launch/sync structure [H until profiled].
6. **The "self-optimising" CPU learner modes are circular [M].** `ptxas_roofline` (HLX supercompiler) and the PTX superoptimiser's analytical mode rank schedules with hand-typed efficiency tables (`vec_eff {1:.62,2:.84,4:1.0}`, `cop_eff`, `l2_eff` …); the only real measurement fed in is the register count. Running them tonight gave "speedups" of 1.09–3.42× that are the tables' priors; the real ptxas metrics of the winners are 2.0–7.0× **more** PTX instructions and 1.14–1.7× more registers than baseline (0 spills). **GB10 verdict (§0b.2): FALSIFIED as a ranker** (ρ 0.57 / −0.34 / 0.39 / 0.00); live winners are 1.0–1.1× on 3 of 4 kernels and 1.5–1.7× only for fp8 GEMV, so the CPU "speedups" were fiction. A fitted per-kernel model reaches held-out ρ 0.61–0.91 (§0b.5).
7. **Learners:** 33/33 learner/compiler test files pass (412 passed, 15 skipped, 0 failed; I re-ran 4 files: 38 passed/4 skipped, identical) [M], but tests encode template behaviour, not performance. Of 32 learner modules inventoried, only 7 have a MEASURED_REAL objective (and 3 of those need a GPU by default); 3 have no production importer; the combo/chain/strategy learners optimise *dispatch ordering*, never kernels or weights.
8. **Top bets (re-ranked after GB10, §C):** (1) E8 LUT decode — measured 1.9–5.7× on silicon, exact; projection +6–11 % tok/s on the 5090 at ~2× if 25–40 % of routed activations are cold (+17 % at 4×); (2) measure the routing histogram (it sizes the prize); (3) LUT v2 (wide gather + int8 dot; LUT v1 is gather-bound); (4) re-quantise the non-expert 66–88 % of bytes; (5) token loop in one CUDA graph (still unmeasured); (6) a per-kernel learned cost model as pre-filter (demoted: decision value ≤ 1–10 %); falsified: entropy-coding cold codes (≤ 5.3 %), "vectorise loads for 1.5×".
9. **GB10 run done (19 min, ≈ 4.5 GPU-min, llama-server undisturbed):** peak is 273 GB/s (the script's 546 double-counted), 248 GB/s achieved; see §0b. E8 LUT integration design: `docs/E8_LUT_DECODE_PLAN.md`; CPU parity test: `tests/test_e8_lut_decode_parity.py`.

---

## 0b. Measured on GB10 (2026-12-11) — what the Spark run settled

GB10 = 48 SMs, 24 MiB L2, 256-bit LPDDR5X, run through `gb10_runbook.md` (19 min wall, ≈ 4.5 GPU-min, llama-server healthy before/after each run). Raw data: `C:\Users\natha\AppData\Local\Temp\opencode\gb10_results\` (`g1`…`g4`, archive SHA verified by Spark-ops). Status tags below: **CONFIRMED / FALSIFIED / INCONCLUSIVE**; `[M]` = measured on GB10 (or on the PC from that data).

### 0b.1 G1 — bandwidth and launch cost [M]

* **Peak is 273 GB/s, not 546.** The G1 script printed `theoretical_gbps_ddr = 546` because it doubled a memory clock that CUDA already reports as the data rate (8,533 MHz × 256 b / 8 = 273 GB/s). The script is fixed in the pack; every roofline in this doc already used 273 GB/s.
* Best achieved stream read **248 GB/s = 0.91 of the true peak** (16 B `.cs`) ⇒ **CONFIRMED** "GB10 can reach the roofline" (criterion ≥ 0.75).
* Load width at DRAM size (512 MiB): 1 B **105.5 GB/s (0.43 of best)**, 4 B 225.3 (0.91), 8 B 243.0 (0.98), 16 B 247.7 (1.00); `.nc` / `.cs` qualifiers change nothing (246.8 / 248.1). 16 B vs 4 B = **1.10×** ⇒ **FALSIFIED**: "vectorise loads for 1.5×" (my H-vec, and audit item A.6 #5) does not hold at DRAM size for ≥ 4 B loads. It *does* hold (a) for 1 B loads (2.3×) and (b) L2-resident (8 MiB: 4 B 802 → 16 B 1,251 GB/s, 1.56×). Only 34 of 2,297 static loads in the emitters are 1 B (1.5 %); 2 B loads (19.5 %) were **not** in the G1 variant set ⇒ INCONCLUSIVE for 2 B.
* The analytic model's `vec_eff {1: 0.44, 2: 0.80, 4: 0.98}` is the one validated part of it: measured relative bandwidth 1 B 0.43, 4 B 0.91, 8 B 0.98, 16 B 1.00. This explains the single real schedule win in G2/G4: the baseline genome `vec=1` loads the fp8 weights one byte at a time (see 0b.2).
* **Launch:** empty-kernel launch 3.19 µs pipelined, **host submit = 3.19 µs** (the number is the Python/ctypes submit cost, i.e. host-bound), launch + sync 5.22 µs median. ⇒ the megakernel/"token loop in a graph" bet is **INCONCLUSIVE**: device-side per-node cost inside a CUDA graph was not measured. A host-side floor of ≥ 3.2 µs/launch from Python is real, but the live decode runs inside CUDA graphs (§A.5). Needs G5 (graph of N empty nodes + conditional WHILE), see Part C.

### 0b.2 G2 / G4 — is the analytic roofline model a usable ranker? [M] **FALSIFIED as a ranker**

Live CUDA mode, sm_121a, DRAM-sized shapes (fp8 GEMV 32 MiB, silu_mul 100 MB, hc_4stream 33.6 MB, deltanet 34 MB); 2,129 unique measured genomes in G4 (563 / 510 / 509 / 547).

| kernel | measured spread max/min | frac. of genomes within 5 % of best | random-pick regret | analytic ρ (G2 / G4) | analytic pick ÷ best (G2 / G4) | **live winner vs baseline** (G2 / G4) |
|---|---|---|---|---|---|---|
| fp8_splitk_gemv | 2.09× | 30 % | 1.13× | 0.57 / 0.43 | 1.078 / 1.059 | **1.49–1.55× / 1.61–1.68×** (238–250 GB/s = 0.87–0.92 of peak) |
| fused_silu_mul | 1.32× | 45 % | 1.08× | −0.34 / −0.28 | 1.106 / 1.112 | 1.04–1.05× / 1.01–1.04× (249 GB/s) |
| hc_4stream_rmsnorm | 4.01× | 51 % | 1.12× | 0.39 / 0.27 | 1.011 / 1.029 | 1.09–1.11× / 1.06–1.10× |
| deltanet_step | 1.21× | 72 % | 1.03× | 0.00 / 0.05 | 1.118 / 1.051 | 1.00–1.03× / 1.00× (reports **400 GB/s > 273 peak**: 34 MB state ≈ 1.4× L2, CUDA-graph replays re-hit L2 — byte-accounting artefact; use ≥ 4× L2 or flush) |

* The CPU-mode numbers I reported (1.94–3.42× "speedups") were model priors; live silicon gives **1.0–1.1× on 3 of 4 kernels and 1.5–1.7× only for fp8 GEMV**. Three of the four kernels are already within ~5–10 % of their best schedule for 45–72 % of the schedule space: **schedule search has little left to give on these kernels**; the byte/ALU structure does (§0b.3).
* The analytic model still *picks* within 1–12 % of the best (landscapes are flat), but it ranks wrongly (ρ < 0.7 on 4/4, negative on silu_mul).

### 0b.3 G3 — E8 2-bit decode: Voronoi (live algorithm) vs int8 LUT [M] **CONFIRMED (with one narrow miss)**

32 MiB of random codes (65,536 rows × 256 blocks = 134 M weights), three independent runs (`g3`, `g3b`, `g3c`):

| B (tokens) | baseline ms | LUT ms | speedup (3 runs) | LUT per-token ms | parity |
|---|---|---|---|---|---|
| 1 | 2.01–2.06 | 1.04–1.06 | **1.91 / 1.94 / 1.98×** | 1.04 | exact (0.0) |
| 2 | 4.03–4.08 | 1.13–1.18 | 3.46–3.56× | 0.57–0.59 | exact |
| 4 | 8.03–8.08 | 1.65–1.70 | 4.76–4.87× | 0.41–0.42 | exact |
| 8 | 16.07–16.09 | 2.82 | **5.69–5.71×** | 0.352 | exact |

* **LUT parity on silicon: 0.0 max abs error at every B** ⇒ the 65,536 × 8 int8 table is an exact replacement (CPU-interpreter evidence in §A.4 now confirmed on GPU).
* My success bar for B = 1 was ≥ 2.0×; measured 1.91–1.98× — **narrowly missed** (by 1–5 %). B = 8 bar (≥ 3×) met at 5.7×. The bet stands; the B = 1 gain is "≈ 2×".
* **ALU-bound hypothesis CONFIRMED:** baseline decodes at 65.5 G weights/s = **16.4 GB/s of codes = 6 % of the 273 GB/s peak** and 65 % of the static ALU ceiling predicted from the PTX instruction count (48 SM × 128 lanes × 2.5 GHz ÷ 152 instr/weight = 101 G weights/s). The static-PTX model is therefore validated to ≈ ±35 % for ALU-bound kernels.
* **Baseline time is linear in B (2.05 → 16.09 ms, 7.85×)** ⇒ "re-decodes every weight once per speculative token" **CONFIRMED**.
* **The LUT kernel is not ALU-bound:** 129 G weights/s vs a static ceiling of 668 (19 %), 32 GB/s of codes (12 % of peak) ⇒ it is gather/issue-bound (Triton emits byte gathers). There is headroom (LUT v2, Part C #3).
* Triton on the Spark needs `CPATH` pointing at a Python 3.12 dev include (no `Python.h` otherwise) — ops note for any future GB10 job.

### 0b.4 Facts about the real runtime found while planning the integration [M, compile-only / on-disk]

* The runtime does **not** call the `blackwell_triton_kernels` E8 kernel I audited first; it has its own six E8-2bit Triton kernels (`qwen4_e8_native_runtime.py` L648, 957, 1199, 1331, 1424, 1836; plus `live_e8_cuda_graph_speculative_decoder.py` L1268) that use the **same Voronoi snap** with `BLOCK_V = 16` blocks per iteration. Static cost of the real cold/warm GEMV: **143–154 PTX instr/weight**, **154 registers at the production `BLOCK_M = 16`** (≈ 25 % occupancy), and **register spills at `BLOCK_M ≥ 32`** (16 B at 32, 672–800 B at 64). (Correction to §A.4: "0 spills everywhere" holds for the hand-written PTX emitters, not for the live Triton kernels.)
* Tier layout in the checkpoint (index of 42,694 tensors): per layer **16 hero + 48 warm experts are NVFP4 + low-rank (`lr_a/lr_b`)**, **192 cold experts are E8-2bit** (`cold_e8_codes`, one `[192, 131072] uint16` tensor per layer and projection = 192 experts × 512 rows × 256 blocks for gate/up, × 2048 × 64 for down). So E8 is used by **75 % of the experts** but by an unknown share *c* of activations.
* **Cold codes are nearly incompressible** (measured on layers 3 / 20 / 37, gate and down, 25.2 M codes each): all 65,536 distinct codes occur; order-0 entropy **15.15 bits per 16-bit code (5.3 % lossless headroom)**; per-coordinate marginals 15.99 bits (≈ uniform). ⇒ **entropy coding the cold tier is FALSIFIED** as a bytes lever (≤ 5.3 %, and tANS decode would cost far more ALU than the LUT saves).

### 0b.5 Learned cost model on G4 — honest held-out results [M, CPU] (`C:\Users\natha\AppData\Local\Temp\opencode\costmodel\`)

Features: genome knobs, ptxas registers, occupancy estimate, **static PTX mix of the emitted kernel** (instr, load widths, cvt, f32…). Targets `log(latency)`. Families: ridge (physical features; physical + PTX; + analytic), RBF kernel-ridge (GP posterior mean, what the repo's RFF-ridge approximates), numpy histogram GBDT (depth 3, 200 trees; sklearn/lightgbm are not installed anywhere on this PC). Splits: 5-fold grouped by genome × 3 repeats (all genomes unique, so no row leakage), leave-one-**level**-out on threads/unroll/cache-op (extrapolation), and an **external** split: train on G4, test on 61–102 per kernel G2-only genomes from different seeds. Noise ceiling from 11 repeated baseline timings per kernel.

| kernel | analytic ρ | ridge[phys+ptx] ρ | KRR ρ | **GBDT ρ (CV)** | GBDT ρ (external) | pick ÷ best: analytic → **learned (best family)** | noise-limited ρ ceiling |
|---|---|---|---|---|---|---|---|
| fp8_splitk_gemv | 0.43 | 0.66 | 0.70 | **0.76** | 0.77 (KRR 0.80) | 1.060 → **1.015–1.019** | 0.95 |
| fused_silu_mul | −0.28 | 0.81 | 0.88 | **0.91** | 0.88 | 1.111 → **1.016** | 0.96 |
| hc_4stream_rmsnorm | 0.27 | 0.80 | 0.83 | **0.83** | 0.91 | 1.030 → **1.015–1.031** | 1.00 |
| deltanet_step | 0.05 | 0.65 | 0.65 | 0.61 (ridge 0.66) | 0.80 | 1.045 → **1.004** (KRR) | 0.98 |

* **Target ρ ≥ 0.85: met on 1/4 kernels in CV (silu_mul 0.91), 0.83 on a second (hc_4stream), missed on fp8 GEMV (0.76) and deltanet (0.66).** Externally (unseen genomes from other seeds) 0.77–0.91. Errors are model-limited, not noise-limited (ceilings 0.95–1.0).
* Extrapolation to unseen schedule levels holds up moderately: leave-one-level-out ρ 0.5–0.9 for the best family (analytic: −0.3–0.5; weakest cell: ridge on silu_mul unroll, 0.25).
* **Samples needed:** ρ is within 0.05 of its plateau at ≈ 80–160 samples per (kernel, arch); the 600 G4 samples were more than enough. Pick regret is ≤ 1.08 even at 20 samples.
* **No cross-kernel transfer:** leave-one-kernel-out ρ = −0.04–0.62 (one pick 1.59× worse) ⇒ per-kernel, per-arch models only.
* Pick quality is at the measurement noise floor (1.00–1.03 vs noise σ 0.7–4.4 %), so the learned models are better *rankers* but the *decision* they improve is worth ≤ 1–10 % of kernel time (random-pick regret is only 3–13 %; only fp8 GEMV's naive baseline genome is 1.66× off).
* **Verdict — worth wiring, in a narrow role:** (1) replace the hand efficiency tables in the CPU `ptxas_roofline` / analytical modes by a fitted per-kernel ridge/GBDT (`costmodel\cost_model_{ridge,gbdt}.json`; ~100 live samples per kernel per arch; 1–2 days) so offline results carry calibrated ρ and an honest uncertainty instead of fiction; (2) use it as a *pre-filter + prior* for the live GPU search (confirm the top-5 live), not as the final decider; (3) never emit `speedup_x` from a CPU-mode run. **Not worth** a general cross-kernel model or a bigger dataset. Its absolute value is small next to the LUT (5.7×) and the bytes work, so it ranks 6th (Part C).

Files: `fit_cost_model.py` (fit + evaluation), `export_models.py` (final GBDT/ridge dumps), `transfer_test.py`, `learning_curve.py`, `show.py`, results in `cost_model_results.json`, `transfer_results.json`, `learning_curve.json`.

### 0b.6 Projection to the RTX 5090 (labelled PROJECTION, not measured)

Model: routed-expert weights per token = 8 × 3 × 2048 × 512 × 40 = 1.007 G. If every routed weight went through the Voronoi decode at the GB10-calibrated ALU efficiency (0.65 of the static PTX ceiling; 5090 = 170 SM × 128 lanes × 2.41 GHz; 154 instr/weight as the production `BLOCK_M=16` kernel) the decode would take **4.6 ms = 50 % of the measured 9.18 ms/token**. Real tokens only pay for the cold share *c* of activations (cold = 192 of 256 experts but the rarest; *c* is **unmeasured**, plausible 0.25–0.40):

| scenario (5090 tok/s, base 108.9) | c = 0.25 | c = 0.40 | c = 1.0 (bound) |
|---|---|---|---|
| cold decode time now | 1.14 ms | 1.82 ms | 4.56 ms |
| **LUT v1, 1.95× (measured on GB10 at B = 1)** | 116.0 tok/s (+6.4 %) | 120.6 (+10.7 %) | 143.7 (+31.9 %) |
| LUT v2 / tree-verify-amortised, 4× (hypothesis) | 120.1 (+10.3 %) | 128.0 (+17.5 %) | 173.6 (+59.4 %) |

Caveats: efficiency transferred from GB10; the 154-register kernel's real occupancy/IPC may be worse; *c* depends on the routing histogram (Part C #2); the remaining ~7 ms/token is not touched by this. On GB10 itself an all-cold E8 token at the measured baseline rate (252 MB of codes at 16.4 GB/s) would take 15.4 ms; LUT v1 only halves that — GB10 needs LUT v2 or NVFP4 for the cold tier.

**5090-specific hypothesis:** the 5090 has 1.9× more memory bandwidth per ALU op than GB10 (0.034 vs 0.018 B/instr) ⇒ the Voronoi decode is *relatively more* ALU-bound there (projected ≈ 32× below the roofline on the 5090 vs 16.6× measured on GB10), so the LUT gain should be ≥ GB10's (≥ 2× at B = 1, ≥ 5× at B = 8); but a gather-bound LUT scales with L2/LSU throughput, not ALU, so it could be capped lower. The 30-second test is `g3_e8_decode_bench.py` unchanged on the 5090 once the benchmark ends (see `docs/E8_LUT_DECODE_PLAN.md`). *(Update: the LUT rows of the table above are superseded by §0c.6, which uses the measured v2b speed-ups.)*

---

---

## 0c. Measured on GB10: G5 (2026-12-11 09:05Z) — graph-node cost, conditional loop, LUT v2, load widths, linter

Raw data: `C:\Users\natha\AppData\Local\Temp\opencode\gb10_results\g5a\ … g5c\` (re-read from the JSONs, not from the summary). GB10, driver 13.0, llama-server undisturbed, ≈ 22 s of GPU. Run recipe: `gb10_runbook_g5.md`, pack `gb10_pack_g5\`. Tags: **[M]** measured on GB10, **[P]** projection, **[H]** hypothesis.

### 0c.1 G5a — CUDA-graph node cost [M] — **PASS (criterion ≤ 1.0 µs/node)**

| kernel | stream launch (pipelined) | graph, per node (slope N = 100 → 1000) | graph, T(1) (fixed cost per graph launch) | dependent-kernel gap: graph / stream |
|---|---|---|---|---|
| empty | 3.224 µs | **0.408 µs** | 2.06 µs | — |
| spin 5 µs | 8.187 µs | 5.409 µs | 8.18 µs | **0.41 µs / 3.19 µs** |
| spin 20 µs | 22.535 µs | 20.385 µs | 22.54 µs | **0.39 µs / 2.53 µs** |

* A captured-graph node costs **0.408 µs vs 3.224 µs for a stream launch (7.9×)**, and the *GPU-side* gap between dependent kernels is **0.4 µs in a graph vs 2.5–3.2 µs on a stream** (the long-kernel stream gap is not host-bound, so it is a real device-side serialisation cost, ≈ 6–8× larger than in a graph). My prior (0.8–2 µs) was too pessimistic.
* Fixed cost per `cuGraphLaunch`: 2.06 µs.
* **Projection [P] for ~1,000 nodes/token** (the node count is an assumption — never statically counted, §A.5): stream launches would cost **3.22 ms/token (35 % of the 9.18 ms token)**; the same nodes in one graph cost **0.41 ms (4.4 %)**; 500 nodes → 0.20 ms (2.2 %), 1,500 → 0.61 ms (6.7 %). **Important:** the live runtime already captures decode in CUDA graphs for its buckets (profile flags `cuda_graph`, `whole_model_cuda_graph`), so most of the 3.2 → 0.4 ms is *already banked*; what a persistent megakernel could still remove is the 0.41 ms node floor + dependent gaps (≤ ~4 % of the token) and any launches that currently fall *outside* a graph (tree-verify, non-captured buckets, per-step host work) [H — needs the P2 graph-node census].

### 0c.2 G5a2 — conditional WHILE node [M] — **MEASURED, worked first try**

CUDA 13 driver, PTX linked against `libcudadevrt.a` (217 KB cubin), hand-packed `CUgraphNodeParams`, `cudaGraphSetConditional` from the loop-body kernel; device counter exactly equals the limit (100 / 1000) in all 6 runs.

| extra empty nodes in body (W) | µs per loop iteration | marginal cost per extra node |
|---|---|---|
| 0 (body = the condition kernel only) | 3.218 | — |
| 3 | 4.381 | 0.388 |
| 9 | 6.876 | 0.406 (fit over W = 0–9) |

* **Loop fixed cost ≈ 2.81 µs per iteration + 0.406 µs per body node** (the same 0.41 µs as a plain graph node). For a decode step of 1,000 body nodes the loop overhead is 0.69 % of the iteration (2.8 µs of ≈ 409 µs): a device-side `while` is essentially free relative to the work it replaces. [P]
* What it buys is not launch cost (graphs already give 0.41 µs/node) but **removing the host from the token loop**: no D2H sync per token (≥ 5.2 µs launch+sync measured in G1 plus the Python decode loop, ~0.1–0.5 ms/token [H], §A.5), and device-side sampling / stop-token / accept-length decisions for K tokens per graph launch. Alternative without conditional nodes: an unrolled K-token graph (cost K × N × 0.41 µs + 2.06 µs, no per-iteration 2.8 µs, but fixed K and no early exit).

### 0c.3 G5b — LUT v2 [M] — **PASS at tile 128 (numerics: KL gate still required)**

Same 32 MiB code set as G3 (65,536 rows × 256 blocks), best tile per kernel, B = 1/2/4/8:

| B | baseline ms | v1 (best tile) | v2a (best) | **v2b dp4a (best tile; 128 at B = 1 and 8)** | v2b ÷ v1 (best) | v2b ÷ v1 (tile 32, G3-comparable) | **v2b ÷ baseline** | v2b max / RMS rel. error |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.038 | 1.029 | 0.744 | **0.626** | **1.64×** | 0.86× | **3.26×** | 0.35 % / 0.38 % |
| 2 | 4.073 | 1.087 | 0.972 | 0.668 | 1.63× | 1.25× | 6.10× | 0.49 % / 0.44 % |
| 4 | 8.058 | 1.480 | 1.418 | 0.795 | 1.86× | 2.13× | 10.14× | 0.38 % / 0.39 % |
| 8 | 16.088 | 2.539 | 2.676 | **1.307** | **1.94×** | 1.52× | **12.31×** | 0.45 % / 0.40 % |

* **Criterion (≥ 1.5× over v1 at B = 1 and < 8 instr/weight): met** at tile 128 (1.64×; **3.88 instr/weight**; tile 64: 7.75, also < 8). At **tile 32 v2b is slower than v1 (0.86×)** and 15.5 instr/weight: the static analysis was right that small tiles replicate work across the 128 threads. Spark-side static counts differ slightly from the PC's (baseline 156.5 vs 152, v1 29.5 vs 27.5): a Triton-version effect (≈ 3–7 %).
* **Error [M]:** v2b vs the fp32 Voronoi baseline over all 10 error rows (B = 1/8, shift 0 and 0.37, Gaussian and log-normal-mixture "heavy" activations): **max relative 0.35–0.63 %, RMS 0.38–0.53 %** — inside the PC-interpreter prediction (0.32–0.70 % / 0.33–0.69 %). v2a is **exactly** 0.0 in all rows (bit-identical to the baseline); v1 with the `shift·Σx` fold is ≤ 5.5e-5 absolute (fp32 reassociation). This activation-quantisation noise is ≈ 0.4 %, two orders of magnitude below the weight-quantisation error of the cold tier itself (cold-tier layer-output cosine 0.85–0.94, §0b.4), so I *expect* negligible KL impact [H] — but v2b is **not bit-exact**, so the L4 gate of `docs/E8_LUT_DECODE_PLAN.md` (KL top-20 < 1e-4, top-1 ≥ 99.9 %, then the official-suite subset) is mandatory before it can be enabled; v1/v2a remain the bit-exact options.
* **Quantiser cost:** unfused torch quantiser 0.059–0.064 ms (≈ 10 % of v2b at B = 1); in the runtime it folds into the existing FWHT-rotation kernel, so ≈ 0 extra launches [P].
* v2b at B = 1 reads codes at **53.6 GB/s (22 % of the 245 GB/s coalesced peak)**; at B = 8, 25.7 GB/s of codes feeds 8 tokens. v2b is still not DRAM-bound.
* **Production-shape caveat (not measured):** the benchmark is one 65,536-row matrix (512 CTAs at tile 128). Real expert matrices are 512 rows (gate/up) or 2,048 rows (down), run for K = 8 experts on grid axis 1: tile 128 ⇒ only 32–128 CTAs per launch (GB10 has 48 SMs, the 5090 170) — the 3.26× will be derated unless the kernel is redesigned (split the K-blocks across CTAs, or more rows per thread). Falsifier = **G6**: rerun G5b with `--rows 512 --bper 256` (and `--rows 2048 --bper 64`) and 8 experts on the grid; success = v2b still ≥ 2× v1-at-tile-32.

### 0c.4 G5c — load widths and the code-read pattern [M]; linter check [M]

| GB/s | 1 B | 2 B | 4 B | 8 B | 16 B | strided-row 2 B | 4 B | 8 B | 16 B |
|---|---|---|---|---|---|---|---|---|---|
| 512 MiB (DRAM) | 105.0 | **185.8** | 227.4 | 241.9 | 244.8 | 130.0 | 132.1 | 131.1 | 123.3 |
| 8 MiB (L2-resident) | 314.5 | 582.1 | 918.0 | 1,021.8 | 1,155.2 | 155.0 | 280.1 | 512.1 | 656.6 |

* **2 B loads reach 0.76 of the 16 B peak (185.8 / 244.8; 0.82 of 4 B)** — closes the G1 gap: 1 B 0.43, **2 B 0.76**, 4 B 0.93, 8 B 0.99, 16 B 1.00. So the ≤ 2 B loads (21 % of static emitter loads, §A.4; 1.5 % are 1 B) would cost up to ≈ 24 % of bandwidth *if they dominated* a coalesced stream (2 B: INCONCLUSIVE → CONFIRMED, modest). The analytic model's `vec_eff {2: 0.80}` is also validated.
* **A row-strided code read (lanes 512 B apart, as in `codes + offs_m*stride_cm + v`) is flat at 123–132 GB/s regardless of load width — 0.53 of the coalesced peak** (0.50 for 16 B, 0.70 for 2 B at the matching width). At L2 size it is 0.27 (2 B) … 0.57 (16 B) of the same-width coalesced rate. So **even with free decode, a row-major code layout caps the cold GEMV at ≈ 130 GB/s** (32 MiB floor 0.258 ms vs 0.137 ms coalesced; v2b B = 1 is at 0.626 ms, 2.4× above the strided floor).
* **Linter (static PTX → bound class + ceiling), pre-registered before the run:** class match **15 / 17** out-of-sample cases; rate within [0.6, 1.67]× only **8 / 17**. The brief's three-kernel test (baseline, v1, v2b best tile, B = 1) technically passes (3/3 class, 2/3 rate), **but two of the three rate hits are the calibration points** (baseline 1.01×, v1 1.01×); the one honest out-of-sample test — v2b at its best tile — has the right class (LSU) and the wrong rate (214 vs 516 Gw/s predicted = **0.42×**). The error is systematic: the model is good at tile 32 for B = 1 and for v2b (ratios 0.75–1.17; v2a at B = 8 is the exception, 1.6–1.7×) and over-optimistic at tile 128 (v1 0.41–0.46, v2b 0.20–0.42, B = 8 tile 128 v2b 0.20); the two class misses are v2a at B = 8 (predicted LSU, measured nearer the ALU ceiling, rate 1.6–1.7× *above* prediction). Verdict: the linter reliably says "ALU-bound vs gather/LSU-bound vs DRAM-bound" but not "how fast"; it needs an **occupancy / CTA-fill / registers** term (large tiles shrink the grid and per-SM parallelism) before its ceilings are trusted — wild bet W3 stays "classify, don't forecast".

### 0c.5 Bet statuses after G5

| bet | before | now | evidence |
|---|---|---|---|
| E8 LUT decode (Part C #1) | v1 measured 1.9–5.7× | v1 → **v2b measured 3.26× (B = 1) … 12.3× (B = 8) vs the Voronoi baseline** at tile 128; v2a exact; v2b needs the KL gate; production-shape derating unverified | 0c.3 |
| LUT v2 (Part C #3, wild W1) | hypothesis | **PASS** (1.64× over v1, 3.88 instr/weight) — numerics 0.35–0.63 % max rel | 0c.3 |
| Token loop / megakernel in a graph (Part C #5, bet 7) | H, launch cost unmeasured | **PROMOTED, feasible**: node 0.41 µs, gap 0.4 µs, conditional WHILE works (2.8 µs + 0.41 µs/node); upside is bounded (≈ 0.4 ms/token node floor ≈ 4 % + host round-trip ≈ 1–5 % [H]) because decode is already graph-captured | 0c.1–0c.2 |
| "Vectorise loads" (struck in §0b) | falsified for ≥ 4 B | refined: 2 B = 0.76 (real, modest); **strided code reads cap at 0.53 of peak** | 0c.4 |
| Static linter (W3) | validated ±35 % for ALU-bound | class 15/17, rate 8/17; over-optimistic at big tiles | 0c.4 |
| **NEW: coalesced cold-code layout** | — | see 0c.7 | 0c.4 |

### 0c.6 Revised projection for the 5090 (labelled PROJECTION; replaces the LUT rows of §0b.6)

Same model as §0b.6 (all-cold routed decode = 4.56 ms of the 9.18 ms token; cold share *c* unmeasured), with the measured GB10 B = 1 speed-ups of the *decode kernel* applied to the cold fraction:

| decode kernel (measured GB10 speed-up vs Voronoi, B = 1) | c = 0.25 | c = 0.40 | c = 1.0 (bound) |
|---|---|---|---|
| LUT v1, tile 32 (1.95×) | 116.0 tok/s (+6.4 %) | 120.6 (+10.7 %) | 143.7 (+31.9 %) |
| v2b, tile 64 (2.35×, derated for production shapes) | 117.3 (+7.7 %) | 123.0 (+12.9 %) | 152.5 (+40.0 %) |
| v2b, tile 128 (3.26×, big-matrix best case) | 119.2 (+9.4 %) | 126.3 (+16.0 %) | 166.1 (+52.5 %) |

So v2 moves the plausible band (c = 0.25–0.40) from **+6–11 % to +8–16 %**; speculative verification (B ≈ 2–4 tokens per expert, measured 6.1–10.1× vs baseline) adds on top for the decode part. Not included: quantiser (≈ 0), the strided-read cap (0.258 ms per 32 MiB ≈ the floor v2b is already within 2.4× of), production-shape under-fill, and the possibility that cold share *c* is smaller. **Everything above stays a projection until the routing histogram (Part C #2) and the 5090 run of `g5b_lut_v2_bench.py`.** Graph/megakernel adds a separate ≤ ~4–5 % (0c.1).

### 0c.7 New bet: coalesced cold-code layout

* **Why:** G5c shows a row-strided code read is capped at ≈ 130 GB/s (0.53 of the 245 GB/s coalesced peak), width-independent; the E8 code tensors are row-major `[192 experts, rows × blocks] uint16` read one 2 B code per lane with lanes a row apart. Once decode is cheap (v2b, 0.626 ms for 32 MiB) the next wall is this pattern: floor 0.258 ms strided vs 0.137 ms coalesced, i.e. up to **1.9×** on the cold GEMV (and up to 4.6× over today's v2b if the gather also keeps up) [P].
* **What:** repack once (at load, or at compress time) into a tile-major layout `[row-tile of BLOCK_M rows][block-group of 8 blocks][row in tile][8 codes]` (16 B per row per step): each lane then issues one 16 B load for 8 consecutive codes, a warp reads 512 contiguous bytes, load instructions per weight drop 8×. Zero extra bytes; pure permutation; the LUT/dp4a math is unchanged, so **bit-exact vs the same kernel on the old layout** (only the index arithmetic changes). Interacts with the cold-pool slot strides and the PLE E8 rows (leave PLE alone).
* **Falsifier (cheap, in this order):** (1) CPU now: permutation + inverse round-trip on a real `[192, 131072]` cold tensor, and the v2a kernel with the new indexing vs old indexing under the Triton interpreter — outputs must be identical (no GPU); (2) **G6 on GB10:** v2b with tile-major codes on the G5b set (`--rows 65536`, then the production shapes of 0c.3); success = ≥ 1.3× over v2b-strided at B = 1 and ≥ 150 GB/s of codes at B = 8 (strided cap 130); failure = the gather, not the code read, is the limiter (then LUT v3 first).
* **Rank:** #3 below (after LUT v2b integration and the routing histogram), because the benefit only shows once decode is no longer the wall.

### 0c.8 Re-ranked top of Part C after G5 (full table below keeps the older rows; this ordering supersedes the `rank` column)

1. **E8 LUT decode: v1 now (bit-exact), v2b behind a KL gate** — measured 1.95× → 3.26× (B = 1), 12.3× (B = 8) on GB10; projection +8–16 % tok/s at c = 0.25–0.40 (§0c.6).
2. **Routing histogram** (sizes *c* and the verify overlap; gates #1's real value).
3. **Coalesced cold-code layout** (new; free once decode is cheap; falsifier above).
4. **Token loop in a graph / persistent megakernel** — promoted from #5: feasible and cheap per node, bounded upside (≈ 4 % node floor + host round-trip), best done together with device-side speculation (WHILE node).
5. Re-quantise non-expert bytes; 6. cost model as pre-filter; 7. one IR; … (unchanged).
* **Next GB10 jobs (if more budget):** G6 = production-shape v2b + tile-major layout; linter occupancy term refit from the 17 out-of-sample rows; G7 = unrolled-K-token graph vs WHILE loop on a realistic 40-layer node mix.

---

## 0d. Measured on GB10: G6 (production shapes, coalesced layout, linter v2) — 2026-12-11

Raw data re-read from `gb10_results\g6\g6.json` (12 rows) and `g6_check.json`; ≈ 133 s of GPU, peak 83 °C (5 °C under the abort line — space out heavy jobs), llama-server undisturbed. Workload: K = 8 experts per launch from a 192-expert pool (48 MiB per projection, > L2), B tokens per expert, 48 launches with different expert sets per CUDA graph; baseline = the **runtime's own** `_triton_batched_cold_e8_2bit_gemv_kernel` (BLOCK_M 16, B tokens ⇒ K·B separate (token, expert) pairs). Pack `gb10_pack_g6\`, runbook `gb10_runbook_g6.md`. Tags: **[M]** measured, **[P]** projection.

### 0d.1 (a) Production shapes — **PASS** [M]

Per-launch time and best-tile speed-up over the runtime kernel (µs per launch, 8 experts; `gate_up` = 512 rows × 256 blocks, `down` = 2,048 × 64):

| shape, B | runtime µs | v1 | v2a | **v2b** | **v2b_g8s** | best tile v2b / g8s |
|---|---|---|---|---|---|---|
| gate_up, 1 | 172.0 | 1.55× | 2.03× | **3.82×** (45.0 µs) | **4.32×** (39.8 µs) | 128 / 32 |
| gate_up, 2 | 257.3 | 2.15× | 2.19× | 5.98× | 6.67× | 64 / 32 |
| gate_up, 4 | 502.3 | 3.45× | 2.49× | 12.56× | 12.71× | 32 / 32 |
| gate_up, 8 | 983.2 | 4.69× | 2.85× | **18.05×** (54.5 µs) | **20.67×** (47.6 µs) | 32 / 32 |
| down, 1 | 129.9 | 2.11× | 2.77× | **3.29×** (39.5 µs) | **3.46×** (37.6 µs) | 128 / 32 |
| down, 2 | 248.8 | 3.75× | 3.48× | 6.10× | 6.51× | 64 / 32 |
| down, 4 | 495.5 | 4.67× | 4.56× | 11.30× | 12.70× | 32 / 128 |
| down, 8 | 987.1 | 5.61× | 5.13× | **16.25×** (60.7 µs) | **22.46×** (43.9 µs) | 32 / 32 |
| big (1 expert, 65,536 rows), 1 / 8 | 1,987.7 / 16,259 | 2.00× / 6.57× | 2.65× / 6.06× | 3.13× / 16.39× | 3.56× / 27.23× | 128 / 64, 32 / 64 |

* **Success criterion (v2b ≥ 2× at B = 1 on both shapes, ≥ 3.5× at B = 8): met** — 3.82× / 3.29× and 18.1× / 16.3×. **v2b does not derate** vs the big matrix (production ÷ big speed-up 0.99–1.22×; the 3.26× of G5 was not an artefact). **v1 and v2a do derate on gate_up** (0.45–0.78× of their big-matrix speed-up; down: 0.82–1.06×), so the bit-exact modes are worth **≈ 1.7× (v1) / 2.2× (v2a)** per layer at B = 1 (gate_up + gate_up + down: runtime 473.9 µs vs v1 282.9, v2a 216.8, v2b 129.5, g8s 117.2 µs), not the 1.95× of the big-matrix test.
* **My written prior was wrong in one place:** I predicted tile 128 would lose on production shapes because of CTA fill (32 CTAs). At B = 1 **tile 128 is the best v2b tile on every shape** (and v2b@128 on gate_up beat my model by 7.5×); at B ≥ 2 the best tile is 64 then 32. `v2b_g8s` (8 codes = 16 B per lane per iteration) is best at **tile 32 on production shapes** (all 4 gate_up cells, 3 of 4 down cells; tile 64–128 only on the big matrix), so g8s does not need the large tile that plain v2b needs at B = 1.
* **g8s vs plain v2b (best over best): 1.13 / 1.11 / 1.01 / 1.15× on gate_up (B = 1/2/4/8), 1.05 / 1.07 / 1.12 / 1.38× on down, 1.14–1.66× on big** — the preferred variant everywhere, largest at B = 8.
* **Numerics [M]:** v1 and v2a match the runtime kernel to ≤ 7.6e-7 relative (fp32 reduction order); v2b ≤ 0.47 % max relative (the 0.35–0.63 % of G5b again). The KL gate for v2b/g8s remains mandatory.
* **What the kernels are limited by:** per launch the LUT kernels read 2 MiB of codes in 38–48 µs at **every B and both shapes** — **44–56 GB/s** (and 56–60 GB/s on the 32 MiB big matrix), i.e. their time tracks the bytes read, not the arithmetic (B = 8 does 8× the math in +20 % time). That is a bytes-in-flight / dependent-load-latency ceiling (code load → gather → `dp4a` chain), ~20 % of the 245 GB/s DRAM peak.

### 0d.2 (b) Coalesced (tile-major) layout — **FALSIFIED (for now)** [M]

Same kernel body, identical outputs (bit-for-bit in all 12 cells), only the code addressing differs: coalesced ÷ strided = **0.89–1.11× per tile, 0.93–1.07× best-over-best in all 12 (shape, B) cells; at B = 1: 1.00 / 1.04 / 1.07× (gate_up / down / big)**. Criterion (≥ 1.3× at B = 1) failed in every shape. The G5c strided cap (123–132 GB/s) is not binding because the kernel only moves 44–60 GB/s of codes; the limiter is the dependent gather/latency chain, not sector efficiency. **Revisit only if a later kernel (software-pipelined, §0d.5 #3) gets above ≈ 4× today's code throughput (≳ 130 GB/s).** The repack code and tests stay (`qwen_learning/e8_code_layout.py`, 8 passing tests; bit-exact on real cold tensors) as a ready option; it is no longer on the ship path.

### 0d.3 (c) Linter v2 (occupancy / CTA-fill term) — partial [M]

Pre-registered predictions (192, made before the run) scored out of sample: **in-band [0.6, 1.67×] 101 / 192 vs 64 / 192 (old), mean |log error| 0.541 vs 0.843** — the formal criterion (better on both counts) passes; the **tile pick is right in 30 / 60 cases = 50 %** (chance 1/3). But the fill term is **too pessimistic**: it under-predicts tile-128, B = 1 cases by 2.7–7.5× (e.g. v2b@128 gate_up predicted 24.7 Gw/s, measured 186.5; v2b_g8s@128 62.5 vs 160.5). Reading of the data: the missing quantity is not CTA fill but **bytes in flight per SM / load latency** (the near-constant 44–60 GB/s of codes across shapes, B and layouts). Status: the linter remains a *classifier* (ALU / LSU-gather / DRAM) with factor-2 rate accuracy on ~half the cases; to forecast it needs a Little's-law term (in-flight bytes ÷ latency) fitted on G5+G6 (≈ 200 labelled out-of-sample points from G5 + G6 now exist).

### 0d.4 Status of the bets after G6

| bet | status |
|---|---|
| E8 LUT decode, v2b / g8s on production shapes | **PASS and now the clear #1**: 3.3–4.3× at B = 1, 6–7× at B = 2, 12–13× at B = 4, 16–22× at B = 8 over the runtime's own kernel (GB10); bit-exact v1/v2a: ≈ 1.7–2.2× at B = 1 (derates on gate_up). Needs the KL gate (v2b/g8s are not bit-exact); `g8s` preferred (tile 32 on production shapes; plain v2b: tile 128 @ B = 1, 64 @ B = 2, 32 @ B ≥ 4) |
| Coalesced cold-code layout (Part C #3b / bet 13) | **FALSIFIED for now** (0.93–1.07×); revisit at ≳ 4× faster kernels |
| Token loop / graph / WHILE (bet 7) | unchanged (G5): feasible, bounded upside |
| Linter | classifier only; v2 term helps (101 vs 64 in band) but over-penalises fill; add an in-flight-bytes/latency term |
| **NEW bet: software-pipelined code prefetch (LUT v3)** | issue the next 8-block group's code load (and its gather) before the current group's `dp4a` (explicit double-buffer / `cp.async`) so each SM keeps several 16 B loads in flight; the 44–60 GB/s plateau says the kernels are latency-bound at ≈ 20 % of DRAM peak. **Falsifier (G7, GB10, ~2 min):** g8s with a 2-stage software pipeline on the production shapes; success ≥ 1.3× over g8s at B = 1 (⇒ > 70 GB/s of codes); failure = the gather itself (LSU) is the ceiling. Upper bound if it reaches DRAM peak: ≈ 4× over g8s [P] **[G7 2026-12-11: FALSIFIED / null — pf1/pf2 1.0–1.12× over g8s (B=1: 1.07× / 1.02×), bit-identical; see §0e]** |

### 0d.5 Re-ranked top of Part C (supersedes §0c.8)

1. **E8 LUT decode on production shapes: v2b/g8s behind the KL gate; v1/v2a (bit-exact, ≈ 1.7–2.2×) as the safe first step** — `docs/E8_LUT_DECODE_PLAN.md` §9.
2. **Routing histogram** (sizes cold share *c* and the tokens-per-expert overlap that decides B ≥ 2 gains).
3. **Software-pipelined code prefetch (LUT v3)** — new, replaces the layout bet as the way to raise code throughput.
4. Token loop in a graph / WHILE (bounded upside); 5. re-quantise non-expert bytes; 6. cost model as pre-filter; 7. one IR; … unchanged.
* Struck/falsified list now also includes: coalesced cold-code layout (this section).

### 0d.6 Revised 5090 tok/s projection (PROJECTION — not measured on the 5090)

Same model as §0b.6/§0c.6 (all-cold routed decode = 4.56 ms of the 9.18 ms token; cold share *c* unmeasured; speed-up applied to the cold fraction), now with the **production-shape, per-layer** speed-ups measured on GB10 at B = 1 (runtime 473.9 µs per layer for gate + up + down vs the candidate kernels at their best tile):

| decode kernel (GB10, B = 1) | s | c = 0.25 | c = 0.40 | c = 1.0 (bound) |
|---|---|---|---|---|
| v1 (bit-exact) | 1.68× | 114.7 tok/s (+5.3 %) | 118.4 (+8.7 %) | 136.2 (+25.0 %) |
| v2a (bit-exact) | 2.19× | 116.8 (+7.2 %) | 122.1 (+12.1 %) | 149.1 (+36.9 %) |
| v2b (KL gate) | 3.66× | 119.7 (+9.9 %) | 127.3 (+16.9 %) | 170.5 (+56.5 %) |
| **v2b_g8s (KL gate)** | **4.04×** | **120.2 (+10.3 %)** | **128.1 (+17.6 %)** | 174.0 (+59.7 %) |
| downside: ratio only 1.8× / 2.4× | | +5.8 % / +7.8 % | +9.7 % / +13.1 % | |

**Plausible band at c = 0.25–0.40: +10–18 % with g8s (was +8–16 % in §0c.6), +5–9 % for the bit-exact v1 (was +6–11 %); verify steps (B ≥ 2 tokens per expert) are 6–22× per launch (large, gated by the tokens-per-expert overlap).** What moved: (1) the kernel ratio is now measured on production shapes (3.7–4.0× per layer) instead of an assumed 2.35× derate — **up**; (2) v1/v2a are weaker on production gate_up shapes than on the big matrix (1.7× / 2.2× vs the assumed 1.95×) — **mode 1 down**; (3) c is still unmeasured and the all-cold 4.56 ms still rests on the GB10-calibrated ALU efficiency (0.65) — unchanged; (4) **new transfer risk**: GB10 has 48 SMs and the LUT kernels sit at a ~50 GB/s bytes-in-flight plateau; the Voronoi kernel's throughput scales with SM count while latency-bound kernels scale only with in-flight bytes per SM, so the 4× ratio may not transfer unchanged to the 170-SM 5090 — hence the downside rows. The 133-second `g6_prod_shapes_bench.py` run on the 5090 (after the benchmark, ≈ 1 GiB) is the test; until then every number in this table is a projection.

---

## 0e. Measured on GB10: G7 (LUT v3 = software-pipelined code prefetch) — 2026-12-11

Raw data re-read from `gb10_results\g7\g7.json` and `g7_check.json` (status OK, 43 s of GPU, peak 67 °C, thermal gate never waited). Same workload as G6 (K = 8 experts from a 192-expert pool, 48 cycled launches per CUDA graph, B = 1/2/4/8, tiles 32/64/128). `pf1` = 2-stage manual pipeline, `pf2` = 3-stage (codes g+2, LUT words g+1, `dp4a` g); `g8s_ns3` = g8s compiled with `num_stages = 3` (control; its PTX is byte-identical to g8s).

### 0e.1 Result [M] — **null: PARTIAL by my own rule, FALSIFIED in effect for B = 1**

| cell | g8s µs (tile) | pf1 µs | pf2 µs | pf1 / pf2 over g8s | ns3 control | codes GB/s g8s → pipelined |
|---|---|---|---|---|---|---|
| gate_up B = 1 | 39.1 (32) | 37.0 | 36.7 | **1.06× / 1.07×** | 1.00× | 54 → 57 |
| gate_up B = 8 | 49.4 (32) | 44.3 | 44.2 | 1.12× / 1.12× | 1.03× | 42 → 47 |
| down B = 1 | 38.0 (64) | 37.2 | 41.6 | **1.02× / 0.91×** | 1.03× | 55 → 56 |
| down B = 8 | 43.7 (32) | 43.3 | 45.9 | 1.01× / 0.95× | 1.01× | 48 → 48 |

All 8 cells: pf1 0.97–1.12×, pf2 0.88–1.12×; ns3 0.99–1.04× (noise level); same-tile ratios 0.82–1.20×. **72 / 72 bit-identity checks pass** (pf1, pf2, ns3 equal g8s exactly at every tile and cell; g8s vs the runtime kernel max rel. error 0.47 %). Only 1 of 8 cells reaches 1.1× (gate_up B = 8, 1.118×).

**Prior versus outcome (recorded as pre-registered):** I wrote P(SUCCESS ≥ 1.3× on both shapes at B = 1) ≈ 45 %, P(FALSIFIED) ≈ 25 %, P(PARTIAL) ≈ 30 %, median guess 1.3× at B = 1. Outcome: B = 1 speed-ups 1.065× (gate_up) and 1.021× (down); the criterion for SUCCESS missed by 1.2–1.3×; by the rule as written the verdict is PARTIAL only because one B = 8 cell hit 1.12×. **My prior was too optimistic.** All three failure reasons I listed beforehand remain open (ptxas hoisting, a working set too small for steady state, a gather ceiling); the data now favour the last two over a serial-latency story.

### 0e.2 What the data say (and what they cannot)

* **A ~38–49 µs per-launch floor, nearly independent of B and of shape.** g8s best-tile time by B = 1/2/4/8: gate_up 39.1 / 41.5 / 41.9 / 49.4 µs (B = 8 ÷ B = 1 = **1.26×**), down 38.0 / 38.0 / 37.8 / 43.7 µs (**1.15×**). The runtime kernel grows 6.7× / 7.6× over the same range (145 → 975 µs, 129 → 974 µs). gate_up and down have different row counts and loop lengths (32 vs 8 groups) but the **same number of codes per launch (1,048,576 = 8 experts × 131,072)** and the same time.
* **The prefetch did not move the plateau:** the idealised in-flight code bytes per SM went 1× → 2× → 3× (1.4 → 2.7 → 4.1 KB on gate_up) while achieved code throughput went 54 → 57 GB/s; the Little's-law in-flight estimate stays ≈ 31–34 KB total against ≈ 147 KB needed for 245 GB/s (that estimate is derived from the measured GB/s with an assumed 600 ns latency, so it cannot move unless GB/s moves — it is a restatement, not independent evidence).
* **2 MiB at 245 GB/s is 8.6 µs;** the other ≈ 30 µs per launch is not code-streaming time.
* **Candidate explanations (all hypotheses):**
  1. **LUT-gather L2 throughput (sector over-fetch).** Each code triggers one 8-byte gather from a 512 KiB table (larger than an SM's L1); a 32-byte L2 sector is fetched per gather ⇒ 1,048,576 × 32 B = **33.5 MB of L2→SM sector traffic per launch ⇒ ≈ 0.86–0.88 TB/s at 38–39 µs, ≈ 74–76 % of the 1.16 TB/s L2-resident stream measured in G5c.** This single mechanism would explain: flat in B (gathers are per code, shared by all tokens), identical gate_up/down times (same code count), no gain from pipelining, no gain from layout (G6b) and the earlier "LSU-bound" classification of LUT v1. It predicts time ∝ number of codes (linear in K) and strong sensitivity to the table size.
  2. A serial per-CTA latency chain / launch-ramp-and-tail floor: predicts a flat K-scaling (more experts per launch nearly free) and no sensitivity to table size; it should have responded to pipelining, which it did not.
  3. ptxas already overlapping what Triton wrote (or sinking my early load back to its use). **I cannot rule this out: there is no `cuobjdump`/`nvdisasm` on the PC and no profiler on the Spark**, so the SASS order and real stall reasons are unobserved; a null result is equally consistent with "pipelining undone by ptxas".
* Cheapest discriminating tests are in §0e.4 (G8).

### 0e.3 Implications

* **(a) The verify batch is nearly free per launch — this strengthens bet #1 (expert-grouped tree-verify).** With the LUT kernels, B = 8 tokens per expert cost 1.15–1.26× the time of B = 1 (g8s 43.7–49.4 µs vs 38.0–39.1 µs), whereas the runtime kernel pays 6.7–7.6×: **22× per launch** over the runtime kernel at B = 8 (22.0× gate_up, 22.5× down). Everything that increases tokens per expert per launch — grouped verify, MTP draft trees — is almost free on the LUT path. The unmeasured quantity remains the tokens-per-expert overlap (routing histogram).
* **(b) NEW wild bet: amortise the per-launch floor by putting more work in each launch.** If the ~40 µs is a floor rather than a throughput limit, three of the cheapest ways to use it:
  1. **Run gate and up as parallel branches of the captured graph** (they are independent; each uses only ~128 CTAs of a 48-SM part): a graph with a fork/join instead of two serial nodes costs no new kernel. Expected ≈ one floor instead of two if the GPU has room.
  2. **Fuse gate + up into one launch** (two code pools, one grid): one floor instead of two.
  3. **More experts per launch** — the union of the experts of all verify tokens (K up to 8 × tokens), or the cold experts of several independent sub-batches; and (hard) a persistent multi-phase kernel (gate/up → SiLU·mul → down behind a grid barrier) = one launch per layer.
  Potential if the floor is real and additive: per layer 117 µs (gate + up + down at g8s) → ≈ 80 µs (gate ‖ up) → ≈ 40–60 µs (one launch), i.e. up to ≈ 2–3× more on top of g8s, ≈ 1.5–2.5 ms/token on an all-cold decode [P].
* **Caveat for the 5090 projection (§0d.6):** a floor that does not depend on B or bytes need not shrink with SM count, whereas the Voronoi baseline's throughput scales with SMs. If the floor stays ≈ 40 µs on the 5090 while the baseline kernel drops to ≈ 38–50 µs per launch (ALU-throughput model), the plain B = 1 gain could collapse toward 1×, while B ≥ 2 (verify) gains stay large because the baseline is linear in B. Band for plain decode at cold share *c*, with per-layer speed-up *s* (projection): s = 1.0 → +0 %; s = 2.0 → +6.6 % (c = 0.25) / +11.0 % (c = 0.40); s = 4.0 → +10.3 % / +17.5 %. **The 133-second run of `g6_prod_shapes_bench.py` on the 5090 is now the decisive measurement for the B = 1 claim.**

### 0e.4 Next experiment (G8, ≈ 1 min of GPU) — cheapest falsifiers

1. **Gather-table size sweep (tests hypothesis 1):** run g8s with the codes masked to 8 / 10 / 12 / 14 / 16 bits (tables of 2 KB … 512 KiB; same instruction stream and traffic except gather locality). If time falls by ≳ 2× at ≤ 12 bits (table fits L1) the kernel is gather/L2-bound; if it stays ≈ 38 µs it is a ramp/latency floor.
2. **K-scaling (hypotheses 1 vs 2):** K = 2, 4, 8, 16, 32, 64 experts per launch. Linear with a small intercept ⇒ throughput (gather) bound; flat up to the SM-slot limit ⇒ per-CTA latency floor, and a bigger launch is nearly free.
3. **Two-branch graph:** gate and up as parallel graph branches vs serial; success if both together cost ≤ 1.3× one.
4. (If 1–3 are inconclusive) a minimal "load codes only, write zeros" and "gather only" kernel to bound the pieces.

### 0e.5 Re-ranked top of Part C (supersedes §0d.5)

1. **E8 LUT decode on production shapes — g8s/v2b behind the KL gate, v1/v2a bit-exact first — and expert-grouped tree-verify** (verify batch ≈ free per launch: strengthened).
2. **Routing histogram** (cold share *c* and tokens-per-expert overlap).
3. **NEW: amortise the per-launch floor** (parallel gate/up branches → fused gate+up → more experts per launch) — replaces LUT v3; first test is G8. **[G8: DEMOTED — see §0f.4]**
4. Token loop in a graph / WHILE; 5. re-quantise non-expert bytes; 6. cost model as pre-filter; 7. one IR; … unchanged.
* **Struck (measured null/dead):** LUT v3 software-pipelined code prefetch (1.0–1.12×, this section), coalesced cold-code layout (§0d.2), entropy-coding cold codes, "vectorise loads for 1.5×", cross-kernel cost model, own SASS assembler.

---

## 0f. Measured on GB10: G8 (why is g8s ~40 µs per launch?) — 2026-12-11

Raw data re-read from `gb10_results\g8\g8.json` and `g8_check.json` (status OK, thermal gate never waited, peak 57 °C, llama-server undisturbed). Same production shapes as G6/G7 (K = 8 experts from a 192-expert pool, 48 cycled launches per CUDA graph); parts A–D as pre-registered in `gb10_runbook_g8.md`.

### 0f.1 Result [M] — **GATHER-BOUND on both shapes** (my rule: rA ≤ 0.65 and kr ≥ 1.6)

| part | gate_up | down |
|---|---|---|
| **A** table-size sweep, B = 1 (µs: 8 / 10 / 12 / 14 / 16-bit) | 20.0 / 20.9 / 22.6 / 34.4 / **38.0** → rA(12/16) **0.60** | 13.0 / 13.0 / 14.9 / 32.7 / **36.4** → rA **0.41** |
| A at B = 8 (8 / 12 / 16-bit) | 36.3 / 38.2 / 47.3 → 0.81 | 29.9 / 30.2 / 43.5 → 0.69 |
| **B** K = 1 / 2 / 4 / 8 / 16 at B = 1 (µs) | 19.4 / 23.9 / 29.5 / 38.2 / 73.5 → kr **1.93**; fit 15.1 + 3.52·K | 7.2 / 10.2 / 19.5 / 37.5 / 71.0 → kr **1.89**; fit 2.4 + 4.30·K |
| **D** SMEM LUT (hand PTX), 12-bit, best CTA size, B = 1 | gross 19.7 µs (**1.93× over g8s-16**), net of table fill 13.9 µs = **0.37×** | gross 14.1 µs (**2.58×**), net 7.0 µs = **0.19×** |

* **C (two-branch graph):** gate ‖ up costs **1.56×** one gate at B = 1 (**slower** than serial: 84.1 vs 77.6 µs) and 1.98× at B = 8; the whole layer gets slower (115.7 → 125.3 µs at B = 1, 138.8 → 143.8 at B = 8). Gate and up compete for the same resource. Caveat: the "gate only" baseline inside part C is 53.8 µs, 1.4× the same kernel's 38.0 µs in part A (unexplained; ratios inside C stay valid).
* **D numerics:** 18 / 18 configurations within 2.6e-7 … 6.5e-7 relative error of the Triton kernel on the same masked codes. The fill of a 32 KiB table costs 5.8 / 6.2 µs per CTA at 128 threads and 19.5 / 67.7 µs at 32 threads (it dominates small CTAs).
* **Prior vs outcome (pre-registered):** I gave GATHER-BOUND 45 % (the favourite), OTHER-THROUGHPUT 20 %, FLOOR 10 %, MIXED 25 %. **Outcome: GATHER-BOUND.** Point guesses: rA median 0.6 (**0.60 / 0.41**), kr 1.85 (**1.93 / 1.89**), gate‖up 1.7× (1.56× / 1.98×; P(≤ 1.3×) = 25 % → correctly "not free"), SMEM-12/g8s-16 median 0.45 (**0.37 / 0.19**: better than I guessed, my confidence there was lowest). One miss: I expected the K-fit intercept to be ≈ 15–20 % of T(K = 8); it is **40 % on gate_up** (15.1 µs) and 6 % on down.

### 0f.2 What it means, and what it does not [M / D / H]

* The ~40 µs "floor" of G7 is mostly **the 16-bit table gather**: shrinking the table to ≤ 12 bits (32 KiB, L1-resident) removes 40 % (gate_up) / 59 % (down) of the time at B = 1; 14 bits (128 KiB) already loses most of it (34.4 / 32.7 µs). The knee between 12 and 14 bits is consistent with L1 capacity (hypothesis; no profiler).
* **What the SMEM kernel proves, and what it does not.** D's gross 1.93× / 2.58× is against the 16-bit g8s. Against Triton `g8s` run on the **same 12-bit codes** (L1-resident, no SMEM management) D is only 1.15× (gate_up 22.6 → 19.7 µs) and 0.99× (down 13.9 → 14.1). The win comes from the small table, not from shared memory per se: **a plain Triton kernel with a ≤ 12-bit (≤ 32 KiB) L1-resident table already gets 1.68× / 2.44×** over g8s-16 (38.0 → 22.6, 36.4 → 14.9 µs). D adds the information that a hand-written SMEM kernel can reach net 13.9 / 7.0 µs once the fill is amortised.
* **A residual floor remains after the gather is shrunk:** at 8-bit (2 KB table) the kernels still need 20.0 µs (gate_up) / 13.0 µs (down) at B = 1, and gate_up's fit intercept is 15.1 µs. The cause is unmeasured (loop length 32 vs 8 iterations per CTA is the obvious difference; no profiler).
* **B = 8 gains less from shrinking:** rA = 0.81 / 0.69 (8-bit: 36.3 / 29.9 µs). At B = 8 the `dp4a` + scale work for eight tokens becomes a co-limiter (as it must: g8s B = 8 costs 1.15–1.26× B = 1, not 1×).
* **Ideal-12-bit bound for a layer [D]:** gate + up + down at B = 1: 38.0 + 38.0 + 36.4 = 112.4 µs (g8s-16) → 22.6 + 22.6 + 14.9 = 60.1 µs, **1.87×** on top of g8s, i.e. ≈ 7.6× over the runtime kernel per layer (473.9 µs) instead of 4.0×. On the 5090 token-level model of §0d.6 (PROJECTION, if the per-layer ratio transfers): **+12 % / +21 % tok/s at cold share 0.25 / 0.40** (g8s-16: +10 % / +18 %) — a 2-3 point gain at token level, because cold decode is only part of a token.
* **Not ruled out:** that 8-bit/12-bit kernels get their speed-up from L1 hits rather than fewer L2 sectors (same conclusion for design), and the 5090's different L1/SMEM/L2 sizes (transfer unmeasured).

### 0f.3 Bet statuses after G8

* **Per-launch floor amortisation (§0e.3b / 0e.5 #3): DEMOTED.** Parallel gate ‖ up branches are refuted (C); K-scaling is linear (kr 1.9); fusion can only recover the non-gather residual (≈ 13–20 µs per launch at 8-bit) and should be re-tested **after** the gather is shrunk.
* **LUT decode inside tree-verify (#1): unchanged / still strengthened** (B = 8 per launch is cheap), but the kernel design direction is now **shrink the gather**.
* **NEW (from the "shrink the gather" direction): exact decode of the 65,536-entry codebook from SMEM-sized tables — §0g** (a factorisation that works, proven exact), and a G9 falsifier.

### 0f.4 Re-ranked top of Part C (supersedes §0e.5)

1. **E8 LUT decode on production shapes + expert-grouped tree-verify** (g8s/v2b behind the KL gate, v1/v2a bit-exact first), kernel direction = **smaller gather**. **[§0h.3: kernel path = factored decode, pending G9]**
2. **Routing histogram** (cold share *c*, tokens-per-expert overlap).
3. **NEW: exact SMEM/L1-resident decode of the 16-bit codebook (§0g, G9)** — replaces "amortise the floor" as #3; also unlocks fusion re-tests.
4. Token loop in a graph / WHILE; 5. re-quantise non-expert bytes; 6. cost model as pre-filter; 7. one IR; … unchanged. Floor amortisation (fusion) moves behind #3.
* **Struck (measured null/dead):** LUT v3 prefetch, coalesced layout, entropy-coding cold codes, "vectorise loads for 1.5×", cross-kernel cost model, own SASS assembler, **parallel gate ‖ up graph branches (G8-C)**.

---

## 0g. E8 factored decode study — can the 65,536-entry codebook be decoded EXACTLY from SMEM-sized tables? (CPU only, 2026-12-11)

**Question (coordinator):** G8 says a ≤ 12-bit table is 1.9–2.6× faster than the 16-bit gather. Codes are just indices, so the stored codes may be renumbered by a bijection (applied once offline). Is there an exact scheme with ≤ ~48 KiB of tables plus cheap ALU? **Answer: yes.** New module `qwen_learning/e8_factored_decode.py` (numpy only, not wired) + `tests/test_e8_factored_decode.py` (14 tests incl. repo-reference parity and real codes). Tags: [M] = proven/measured on CPU by exhaustion, [D] derived, [H] hypothesis.

### 0g.1 Structure of the codebook [M]

* Decode = `c = z − 4·Φ_E8((z+ε)/4)`, `z = k·G`, `k` = eight 2-bit digits, ε the prime-spaced tie-break; the float64 transcription (`reference_half_units`) equals the kernel-derived table, the repo's NumPy reference, and a pinned SHA-256.
* The coset bit (integer vs half-integer coordinates) **is the least significant bit of digit k7** (exact, all 65,536 codes).
* The decoded set is *E8 inside the Voronoi cell of 4·E8 shifted by −ε*: all codes satisfy the 2,400 facet inequalities of the cell, and **39,135 of 65,536 codes (60 %) lie ON a facet**, kept iff ⟨ε, p⟩ < 0 for all active facets (verified, `eps_rule_holds`). Interior 26,401. Consequence: the tie-break destroys almost all of the Weyl-group symmetry, so "fold by symmetry" schemes need explicit exception lists.
* Real data [M]: **226,492,416 cold codes** (layers 0–2, gate/up/down, all 192 experts) use all 65,536 values, empirical entropy 15.15 bits/code (as §0b.4).

### 0g.2 Schemes evaluated

| scheme | exact? (all 65,536) | tables | ALU / loads per code (8 weights) [D] | stored bits |
|---|---|---|---|---|
| S0 plain LUT (today) | yes | 512 KiB (L2-resident gather) | ≈ 1 gather | 16 |
| **S1 sign folding** (a): 3,443 `\|v\|` classes (sizes 1–192; 32 sorted-magnitude classes) + sign-pattern sets (1,402 distinct, 17,788 entries) | exact by construction (counts only, decoder not built), but **not at 16 bits** | **89 KB** with window-8 class-major layout (class mags 13.8 KB + sign sets 17.8 KB + window/remainder tables); 68,532 padded slots at chunk 4 | ≈ 25–30 ALU + 4 loads | **17** (+0.125 b/weight) with chunk-4 padding; **20** (+0.5 b/w) for 12-bit class + 8-bit sign |
| S2 coset / parity arithmetic (c) | the coset bit is free (k7's LSB), but the remaining nonlinear part is the Voronoi snap itself | none | ≈ 150 PTX/weight today; an integer-SIMD snap ≥ 40–60 per code [H, not implemented] | 16 |
| S3 additive + carry table (b/c): `z` is exactly `Z_lo[byte0] + Z_hi[byte1]` but `c = z − 4q` | exact but pointless | q has **600 distinct values** (only 2.6 % zero) and the 256×256 carry matrix has **255 / 254 distinct rows / cols** (even/odd split: 256 / 256) — no low-rank structure | — | 16 |
| **S4 block-product factorisation (new)** | **YES — all 65,536 codes bit-exact + 226 M real codes** | **42,978 B** (32,243 B with 10-bit partner lists) | **≈ 32 ALU + 5 SMEM loads** (4-deep dependent chain) | **16 (unchanged)** |

**Why S4 works [M].** Split the 8 coordinates into halves (c0..c3 | c4..c7). Only **1,004** distinct 4-vectors occur in each half, and the left halves fall into **158 groups with identical sets of admissible right halves** (162 groups on the right), so the codebook is *exactly a disjoint union of 158 product blocks* `A_g × P_g` (block sizes 1 … 1,956, total 65,536; 2,993 non-empty group pairs). The contiguous split is special: of the 35 4+4 splits it has by far the fewest group pairs (2,993; the next best 8,162; the worst 51,919) — the reason is not established (hypothesis: the difference structure of the generator G). Binary-splitting each left run into power-of-two pieces (208 blocks) removes the division. Decode of a renumbered code:

```
w   = win[code>>5 or tail]            blk = (w & 511) + ((code & 31) >= (w >> 9))          # window table, <=1 boundary per window
d   = desc[blk]  (64-bit: start 16 | a0 10 | lg 3 | poff 15)
r   = code - start;  i = r & (2^lg - 1);  j = r >> lg
lo  = Ha[a0 + i];   hi = Hb[ Plist[poff + j] ]            # two int8x4 words = the two dp4a operands, no combining ALU
```

Tables (window 32): `Ha` 4,016 B + `Hb` 4,016 B + `Plist` 14,314 × u16 = 28,628 B + descriptors 1,664 B + window table 4,654 B = **42,978 B (41.97 KiB)**; 10-bit-packed lists **32,243 B**; a "fat" list that stores the vectors directly (3 dependent loads) would be ≈ 67.6 KB. The same codebook serves **every expert and every layer**, so one table per SM.
The renumbering is a permutation of the uint16 code values (`perm`, 128 KB host-side): **no extra bits per weight**, the byte count of the checkpoint is unchanged.

### 0g.3 Cost model for a kernel [D] (not measured — G9 does that)

* ALU: ≈ 32 lane-instructions + 5 SMEM loads per code ≈ **4 ALU + 0.6 loads per weight**; g8s's loop is ≈ 3.6 instr/weight (58 instructions per iteration, 2 codes/thread, tile 32, B = 1), so the total is ≈ 8 instr/weight vs a ≈ 7.3 roofline budget on the 5090 and ≪ the GB10 issue ceiling (≈ 4.5 µs per launch at 8 instr/weight).
* SMEM traffic: 5 loads per code, random 4-byte words ⇒ ≈ 3 wavefronts per warp load ⇒ ≈ 6 µs per launch on 48 SMs if bank-conflict-bound.
* **Table fill:** 43 KB per CTA from L2; G8 measured 5.8–6.2 µs for 32 KiB at 128 threads per CTA, which is the same size as the whole kernel (net 7–14 µs). The kernel must be **persistent** (one CTA per SM looping over rows/experts) or use bulk copies; a per-tile fill erases the gain.
* **Costs / risks of renumbering:** every consumer that treats a code as eight 2-bit digits (turbo-Voronoi healer, flip proposals, KL healer, SIGIL emitters) must keep the old numbering and apply `perm` at the load boundary (or work on a derived tensor); the tANS/entropy tables are permuted but their statistics unchanged. A new checkpoint tensor (or an `fd1` flag) is needed; bytes unchanged.
* Near-misses: S1 fits only with extra bits or ≈ 89 KB; S4 with u16 lists is 42,978 B (inside the 48 KiB goal but not by much: two CTAs per SM would need ≤ 50 KiB each if an SM offers ≈ 100 KiB of SMEM — assumed, unchecked on both GB10 and the 5090).

### 0g.4 G9 falsifier (outline; runbook not written yet)

* **Variants (production shapes, K = 8, B = 1/2/4/8, tiles as G6):** V0 `g8s` (16-bit global gather); V1 `g8s` with 12-bit masked codes (the *ideal* control: 22.6 / 14.9 µs at B = 1); **V2a Triton `g8s` with the S4 tables in global memory (L1-resident)**; **V2b hand-PTX persistent kernel with S4 tables in SMEM** (fill once per CTA); V2c 10-bit-packed lists.
* **Exactness on the GPU:** a debug kernel decodes all 65,536 renumbered codes and must equal the LUT bit for bit; end-to-end outputs equal V0's outputs on the same (renumbered) codes (integer `dp4a` sums identical; float order the same loop ⇒ expect bit-identical, tolerance 1e-6 otherwise).
* **Pre-registered prior [H]:** the decode adds ≈ 4.6 instr/weight and 5 SMEM/L1 loads per code, and the L1 working set (43 KB) is above the 32 KB that G8 measured at 22.6 µs. **P(V2a or V2b ≥ 1.3× over g8s at B = 1 on both shapes) ≈ 45 %**, P(best < 1.05×) ≈ 30 %. Expected best ≈ 25–30 µs (gate_up) and ≈ 20–25 µs (down) between V0 (38.0 / 36.4) and V1 (22.6 / 14.9).
* **Rules:** SUCCESS ≥ 1.3× over V0 at B = 1 on both shapes (and bit-exact decode); FALSIFIED < 1.05× everywhere (then the ≤ 12-bit gain was an L1 effect not reachable by decode tables); a ceiling check: V2 ≥ 0.8× of V1's speed-up would make an inexact 12-bit codebook (a different, lossy bet) unnecessary.
* **Cheap precursor (≈ 10 s):** decode-only micro-kernel (each thread decodes N codes from the tables, XOR-folds the words): codes/s for S4 vs the 12-bit lookup and vs the 16-bit gather, plus the all-65,536 exactness check.
* **Not covered by G9:** transfer to the 5090 (SMEM 100 KB/SM, 170 SMs, different L1/L2); the quality gates (S4 is exact, so the KL gate is unchanged from g8s's v2b numerics).

---

## 0h. Measured on GB10: G9-lite (GPU exactness + decode-only throughput of the factored decode) — 2026-12-11

Raw data re-read from `gb10_results\g9lite\g9lite.json` and `g9lite_check.json` (status OK, start 47 °C, peak 51 °C over 13 samples, llama-server undisturbed). Random codes only (no model files on the Spark); tables built on the Spark from the embedded numpy module (sha of the reference table matched; 42,978 B factored / 524,288 B 16-bit).

### 0h.1 Result [M] — **GO_FULL_G9** by the pre-registered rule

* **Exactness on the GPU (sm_121, compiled Triton):** **0 mismatching codes** for the factored kernel and for the 16-bit gather kernel on all 65,536 codes, 0 for `factored(perm[c]) == lut16(c)`, and 0 mismatches on 2 × 4,194,304 random codes (uniform; skewed with entropy 15.117 bits vs 15.153 for the real cold codes), plus all XOR folds. The int64 shifts, 16-bit loads and `xor_sum` that I listed as unverified behave.
* **Decode-only throughput** (2^25 codes per launch, codes streamed as int16, decode to int8×8, XOR-folded, no dot; three launch shapes; best config each, Gcodes/s):

| variant | Gcodes/s | GB/s of codes | vs lut16 |
|---|---|---|---|
| stream (no table) | 126–131 | 252–262 | 3.6–3.7× |
| lut16 (512 KiB gather) | **35.2–35.4** | 70–71 | 1.00× |
| lut12 (32 KiB, masked codes) | 126.8–128.2 | 254–256 | **P = 3.62×** |
| **fact_L1** (tables in global memory, 43 KB) | **116.6–121.9** | 233–244 | **R = 3.45×** (R at lut16's best config 3.36×) |

  fact_L1 reaches **95 % of lut12 and 93 % of the stream ceiling**; the 16-bit gather sits at 27 % of the ceiling.
* **Prior vs outcome (pre-registered):** I put lut16 ≈ 45 Gcodes/s (range 25–80; measured 35.3), lut12 ≈ 90 (60–115; **measured 127, above my range**), P median 1.8 (**3.62**, P(P ≥ 1.3) was 80 %), and fact_L1 ≈ 40 Gcodes/s with **R median 0.9, range 0.5–1.8 (measured 3.45: far outside)**; GO was 25 %, MARGINAL 35 %, STOP 25 %. **The prior was wrong in the good direction, and the reason is a modelling error**: I reasoned from instruction count (fact ≈ 52.6 vs gather 13.1 PTX instructions per code, 6 vs 2 loads, 5 dependent table loads) as if the kernel were issue-bound; in this decode-only kernel it is not — the extra ≈ 44 instructions and the dependent L1 loads are hidden behind the code stream, and cost ≈ 5 % against the 12-bit control.

### 0h.2 What it settles, and what it does not

* **Settles (for decode-only):** the exact factored decode is, in isolation, as cheap as a ≤ 12-bit table lookup (95 %) and 3.4× faster than the 16-bit gather; a 43 KB table working set in plain global memory behaves as L1-resident (inferred from the throughput; no profiler); hand-written SMEM staging, which I thought necessary, is **not needed for this result**.
* **Does not settle — the dot is not in the kernel.** G8 part A shows the full g8s kernel with a 12-bit table reaching only 46.4 (gate_up) / 70.4 (down) Gcodes/s at B = 1 (16-bit: 27.6 / 28.8), against 127 here: with the dot, activation loads and scales the kernel is **no longer decode-bound once the table is small**. The full-kernel gain is therefore bounded by G8's 12-bit control, **1.68× / 2.44×**, not by 3.4×.
* **The decode competes for issue slots in the full kernel.** g8s's loop is ≈ 29 instructions per code; the factored decode adds ≈ 44 PTX instructions and 5 loads per code (≈ 2.5× the instructions). Decode-only had idle issue slots; the full kernel may not. This is exactly the full G9's question.
* Other limits: uniform random codes (the real histogram is mildly skewed; entropy-matched exactness only, timing used uniform — the worst case for caching); B = 1…8, the production loop shapes and the 48-launch graph are not exercised; GB10 only (the 5090 has a different L1/L2); the renumbering at the load boundary is not exercised end to end.

### 0h.3 Bet status and re-rank

* **Exact factored decode (Part C row 3c):** hypothesis → **GPU-exact; decode-only 3.4× over the 16-bit gather; the full-kernel test (G9) is next.** It moves up: it becomes the **preferred exact kernel path ahead of v2b-with-16-bit-gather** pending G9 (v2b/g8s numerics and the KL gate are unchanged — the factored decode only replaces the gather, bit for bit).
* **Top of Part C (supersedes §0f.4):** 1. **E8 LUT decode on production shapes, kernel path = factored decode (G9), g8s/v2b + KL gate, v1/v2a bit-exact first; expert-grouped tree-verify** — 2. routing histogram — 3. token loop in a graph / WHILE — 4. re-quantise non-expert bytes — 5. cost model as pre-filter — 6. one IR. Fusion (gate+up in one launch, more experts per launch) stays behind G9. **[Superseded by §0i.5.]**
* **G9 (full, simplified):** `g8s-factored` = g8s with the 16-bit gather replaced by the factored decode (tables in global memory, renumbered codes), production shapes, B = 1…8, graph-captured, vs g8s-16 and the runtime cold kernel; no hand-PTX. Runbook `gb10_runbook_g9.md`; bar ≥ 1.4× over g8s at B = 1 on both shapes (G8's 12-bit control: 1.68× / 2.44×).

---

## 0i. Measured on GB10: G9 (g8s-factored = g8f, the exact factored decode inside the dot kernel) — 2026-12-11

Raw data re-read from `gb10_results\g9\g9.json` and `g9_check.json` (status OK, start 49–50 °C, peak 68 °C over 19 samples, llama-server undisturbed). Same workload as G6/G7/G8 (K = 8 experts from a 192-expert pool, 48 cycled launches per CUDA graph, B = 1/2/4/8, tiles 32/64/128, best tile per kernel per cell). `g8f` = `g8s` with the 16-bit gather replaced by the factored decode (42,978 B of tables in global memory) on renumbered codes; `g8s12` = G8's 12-bit masked control (the ceiling for any smaller-table scheme).

### 0i.1 Result [M] — **WORTH_IT** by the pre-registered rule (≥ 1.15× at B = 1 on both shapes, below the 1.4× bar)

| cell | runtime µs | g8s µs | g8s12 µs (gain) | **g8f µs** | **g8f / g8s** | share of the 12-bit gain | g8f over runtime |
|---|---|---|---|---|---|---|---|
| gate_up B = 1 | 145.4 | 40.2 | 22.7 (1.77×) | **32.4** | **1.24×** | 45 % | 4.5× |
| gate_up B = 2 | 257.1 | 40.6 | 22.9 (1.77×) | 36.6 | 1.11× | 23 % | 7.0× |
| gate_up B = 4 | 502.4 | 40.4 | 28.4 (1.42×) | 40.9 | 0.99× | −4 % | 12.3× |
| gate_up B = 8 | 975.2 | 49.5 | 37.5 (1.32×) | 49.4 | 1.00× | 1 % | 19.7× |
| down B = 1 | 129.1 | 37.3 | 13.7 (2.72×) | **22.0** | **1.69×** | 65 % | 5.9× |
| down B = 2 | 246.9 | 39.7 | 17.2 (2.31×) | 25.2 | 1.58× | 64 % | 9.8× |
| down B = 4 | 489.1 | 39.0 (t128) | 20.4 (1.91×) | 31.1 (t64) | 1.25× | 42 % | 15.7× |
| down B = 8 | 972.6 | 45.1 | 32.1 (1.41×) | 38.5 | 1.17× | 50 % | 25.2× |

* **Exactness:** `g8f` outputs equal `g8s` outputs **bit for bit** in all 24 cell/tile identity checks (plus 24 non-zero guards) and in the dedicated all-65,536-codes case (B = 1 and 8; every code value present in each pool); the 16-bit table built from the live Triton kernel equals the numpy reference (`True`); `g8s` vs the runtime kernel max relative error 0.34–0.48 % (the usual int8-activation noise).
* **Tile 32 is best for `g8f` in 7 of 8 cells** (down B = 4: tile 64, +3 %); **tile 128 loses badly** (same-tile `g8f`/`g8s` 0.68–0.90× in 6 of 8 cells; 1.08× / 1.17× only at B = 8): 465 loop instructions per iteration at B = 1 (g8s 175) and 127 registers at B = 8 — per-thread work and register pressure.
* **Per layer (gate + up + down, same run) [D]:** B = 1: runtime 420.0 µs, g8s 117.7 (3.57×), **g8f 86.8 (4.84×)**, 12-bit control 59.0 (7.12×); B = 2: g8f 98.4 (7.74×); B = 4: g8f 112.9 (13.2×); B = 8: runtime 2,923 µs, g8s 144.1 (20.3×), **g8f 137.3 (21.3×)**, 12-bit control 107.1 (27.3×). `g8f`/`g8s` per layer: **1.36× (B = 1), 1.23× (B = 2), 1.06× (B = 4), 1.05× (B = 8)**. The minimum over all 8 cells is 0.988×.
* **Prior vs outcome (pre-registered):** B = 1 gate_up median 1.45× (range 1.0–1.7) → **1.24×** (in range, below the median); down median 1.8× (1.0–2.4) → **1.69×**; share of the 12-bit gain 65 % (30–100) → 45 % / 65 %; B = 8 median 1.2× (1.0–1.45) → 1.00× / 1.17×; over the runtime at B = 1 ≈ 5.5× / 6.4× → 4.5× / 5.9×, at B = 8 ≈ 25× → 19.7× / 25.2×. Probabilities: SUCCESS 50 %, **WORTH_IT 20 % (the outcome)**, PARTIAL 15 %, FALSIFIED 12 %. **The 1.4× bar was missed on gate_up (1.24×); the 50 % favourite did not happen.** The static warning I wrote into the runbook (g8f's loop has 2.2–2.7× g8s's instructions at B = 1) was right in direction: G9-lite's decode-only result had overstated what survives once the dot shares the SM.

### 0i.2 Interpretation (what is and is not established)

* **The decode costs something once the dot is in the kernel:** the 12-bit control reaches 1.77× / 2.72× at B = 1, `g8f` 1.24× / 1.69×; the extra ≈ 44 PTX instructions and four dependent loads per code (g8f loop 128 vs 58 instructions per iteration at B = 1 tile 32, 290 vs 220 at B = 8) are no longer hidden. **Working interpretation: the decode's per-thread work now competes with the dot** — but the data point to *how many warps are in flight*, not only to instruction count: both shapes have the same instructions per code and the same code count per launch, yet gate_up (128 CTAs ≈ 11 warps per SM at 4 warps per CTA) keeps 45 % → 0 % of the ceiling from B = 1 to B ≥ 4, while down (512 CTAs ≈ 43 warps per SM) keeps 65 % → 50 %. A pure issue-slot story predicts the busier shape (down) to suffer more; the observed order fits a **latency / occupancy** story (a 4-deep dependent chain that few warps cannot hide) **plus** the shrinking ceiling (the 12-bit control itself only gives 1.42× / 1.32× on gate_up at B = 4 / 8, because the `dp4a` and scale work of B tokens becomes the limiter). Not distinguishable without a profiler; cheap discriminators are in 0i.4.
* **What this settles:** the factored decode is exact on the GPU inside the real kernel (all 24 + 24 + 2 checks), it speeds up the production shapes at small B (1.24–1.69×), costs nothing at B ≥ 4 on gate_up (0.99–1.00×) and is ≥ 1.17× on down at every B. **What it does not:** B ≥ 4 on gate_up gains nothing; the gain over g8s is 1.36× per layer at B = 1, but at token level only ≈ +1–2 points of tok/s (below); no 5090 evidence; no L1-residency measurement.
* **Honest scale of the win:** over the runtime cold kernel the ladder tops out at 4.8× per layer at B = 1 and 21× at B = 8 on the **int8 `dp4a` path (≤ 0.48 % max relative error, KL gate mandatory)**; the **bit-exact fp path** (v1/v2a, ≤ 7.6e-7) tops out at 1.7–2.2× per layer at B = 1 and ≈ 3.4–5.0× at B = 8 (G6 data).
* **Projection (5090, PROJECTION, not measured; token model of §0d.6, per-layer ratios from this run's own baselines):** plain decode at cold share c = 0.25 / 0.40: g8s (3.57×) **+9.8 % / +16.7 %**, g8f (4.84×) **+10.9 % / +18.7 %** — g8f adds ≈ 1–2 points over g8s; the ratio's transfer to the 170-SM 5090 is the main uncertainty.

### 0i.3 The E8 decode ladder, measured on GB10 tonight vs the runtime's own cold kernel (8 experts per launch, production shapes)

Speed-up over the runtime cold kernel (best tile). "gate_up / down" are single projections; "layer" = gate + up + down. Rungs v1…v2b are G6 numbers (runtime gate_up 172.0 µs at B = 1 / 983 µs at B = 8 in that run), g8s and g8f are re-measured together in G9 (runtime 145.4 / 975.2 µs): **the same kernel's gate_up baseline differed by 18 % between G6 and G7/G9, so gate_up ratios of G6 are inflated by up to ≈ 18 % relative to G9** (down is stable: 129.9 vs 129.1 µs).

| rung | what | exactness class | B = 1: gate_up / down / **layer** | B = 8: gate_up / down / **layer** |
|---|---|---|---|---|
| runtime | Voronoi snap per block (≈ 152 instr/weight) | reference | 1× | 1× |
| **v1** | 16-bit LUT gather + fp32 FMA | **bit-exact fp**: ≤ 7.6e-7 rel vs runtime | 1.55× / 2.11× / **1.7×** | 4.69× / 5.61× / ≈ 5.0× |
| **v2a** | LUT, wide gather, fp32 | **bit-exact fp**: ≤ 7.6e-7 | 2.03× / 2.77× / **2.2×** | 2.85× / 5.13× / ≈ 3.4× |
| **v2b** | 16-bit LUT, int8 `dp4a` | **int8 path**: ≤ 0.48 % max rel; KL gate mandatory | 3.82× / 3.29× / **3.7×** | 18.1× / 16.3× / ≈ 17.4× |
| **g8s** | v2b with 8-block (16 B) code loads | int8 path (same numerics as v2b) | 3.62× / 3.46× / **3.57×** (G9 re-measure; G6: 4.32× / 3.46× / 4.04×) | 19.7× / 21.6× / **20.3×** (G6: 20.7× / 22.5×) |
| **g8f** | g8s + exact factored decode (renumbered codes, 42,978 B) | int8 path, **bit-identical to g8s** | **4.49× / 5.86× / 4.84×** | **19.7× / 25.2× / 21.3×** |
| *(12-bit control)* | g8s with 12-bit masked codes — not a valid decode | — | 6.4× / 9.4× / 7.1× | 26× / 30× / 27.3× |

Reading it: the **exact-class (fp) path** is worth 1.7–2.2× per layer at B = 1; the **int8 path** is worth 3.6–4.8×, and every rung on it needs the KL gate (L4). **Best vs g8s:** g8f is 1.24× / 1.69× at B = 1 (1.36× per layer) and 1.00× / 1.17× at B = 8. **Best vs runtime:** 4.5× / 5.9× at B = 1, 19.7× / 25.2× at B = 8.

### 0i.4 The obvious next levers, as bets with falsifiers (none has been run; priors are mine)

| # | bet | evidence / why | cheapest falsifier | prior |
|---|---|---|---|---|
| L1 | **Per-shape / per-B kernel choice** (g8f for down and small B, g8s otherwise) | measured: g8f ≥ 0.988× g8s in all 8 cells, so "g8f everywhere" loses ≤ 1.2 % (gate_up B = 4); and g8s can run on the *renumbered* codes with a permuted 16-bit table (`lut16_new[c] = lut[inv_perm[c]]`), so a dispatch costs no second copy of the codes | none needed — the data already say the gain of dispatching is ≈ 1 % (per layer at B = 4: 1.071× vs 1.061×) | **not worth building** |
| L2 | **Trim the factored-decode instruction count** | the share of the 12-bit gain is 45 % / 65 % at B = 1 and the control is 1.77× / 2.72×, so up to ≈ 0.5× of headroom remains; the decode is ≈ 44 PTX instr/code. Ideas (all offline-checkable): split the 64-bit descriptor into two 32-bit words and put `poff` elsewhere (−8–10 instr), store the partner lists as the `Hb` words (removes one load and its address ops; ≈ 67.6 KB of tables), renumber so the window lookup is exact (no compare), vector-load the codes | **(CPU/static, minutes):** PTX loop instructions of g8f tile 32, B = 1 from 128 to ≤ 100 with bit-identity re-proven; **(GB10, G10, ≈ 1 min):** gate_up B = 1 ≥ 1.4× and B = 4 ≥ 1.1× over g8s, and the share of the 12-bit gain ≥ 65 % on both shapes. Include two discriminators for the interpretation of 0i.2: g8f at **8 warps** and at **tile 16 (256 CTAs on gate_up)** — if they recover > 10 % on gate_up the limiter is latency/occupancy, not instructions | P(≥ 1.4× on gate_up B = 1) ≈ 40 % |
| L3 | **SMEM staging of the factored tables** (hand PTX, persistent CTA) | G9-lite showed L1-resident global tables already reach 95 % of the 12-bit control decode-only, and SMEM does **not** reduce the instruction count (it replaces global loads by shared loads, saves 64-bit address arithmetic and frees L1 for the activation/code streams). It pays only if the gate_up shortfall is L1 contention or latency | gate it on the L2 discriminators: build it only if 8 warps / tile 16 improve gate_up by > 10 % *and* a decode-only SMEM-vs-L1 microbench is ≥ 1.2× | P(≥ 1.15× over g8f on gate_up B = 1) ≈ 25 %; lowest priority |
| L4 | **Factored decode in the bit-exact fp path ("v1f")**: decode → two int8×4 words → fp32 → FMA with the fp32 activations, exactly v1's arithmetic | v1/v2a are the only rungs without a KL gate and are the slow ones (1.7–2.2× per layer at B = 1); v1 is gather-/issue-bound (G3: 19 % of its ALU ceiling) and does eight byte-gathers per code, which the factored decode replaces by four table loads | **(CPU):** interpreter bit-identity v1f ≡ v1 on all 65,536 codes and on production-structured inputs; **(GB10, G10b):** ≥ 1.3× over v1 at B = 1 on both shapes with ≤ 7.6e-7 vs the runtime kernel | P(≥ 1.3×) ≈ 45 % |

### 0i.5 Bet statuses and re-rank after G9

* **Exact factored decode (Part C row 3c):** GPU-exact in the full dot kernel; **1.24× / 1.69× over g8s at B = 1 (1.36× per layer), ≈ 1.0–1.17× at B = 8; WORTH_IT, bar 1.4× not met.** Moves from "hypothesis" to "measured, modest": the preferred mode-2 kernel **only after a 5090 check**; g8s (16-bit table, no renumbering) remains the simpler first step (plan §9.5).
* **Top of Part C (supersedes §0h.3):** 1. **E8 LUT decode on production shapes + expert-grouped tree-verify** (mode 1 bit-exact v1/v2a first; mode 2 = g8s, then g8f; KL gate) — 2. routing histogram — 3. **L2 (trim the decode) and L4 (exact-fp v1f)** as the next GB10 round — 4. token loop in a graph / WHILE — 5. re-quantise non-expert bytes — 6. cost model as pre-filter — 7. one IR. SMEM staging (L3) and per-shape dispatch (L1) are at the bottom.

---

## 1. Method, tools, caveats

* `ptxas` 12.9.86 (Triton wheel in `~\.venvs\helix-blackwell`; the PC has no CUDA toolkit). Supports `sm_120a`, `sm_121a`. **No `cuobjdump`/`nvdisasm`** exists on this PC (the pip `nvidia-cuda-nvcc-cu12` wheel ships ptxas only), so "instruction mix" is **PTX-level** (static, per kernel, not dynamic, not SASS). PTX→SASS is not 1:1 (ptxas CSEs and fuses), so PTX counts are an upper-ish proxy: use them for ratios and ranking, not absolute cycles.
* Triton 3.9 compile-only (`ASTSource` + `GPUTarget("cuda", 120|121, 32)`) works with `CUDA_VISIBLE_DEVICES=-1`; Triton interpreter (`TRITON_INTERPRET=1`) was used for CPU parity.
* Token counts use the only real Qwen-family `tokenizer.json` on disk (`state/release/helix-unified-omni-1.5b`); the `state/compressed/*/tokenizer.json` files are **15-byte "Entry not found" placeholders** (broken download; those dirs ship `tiktoken.model`). Absolute token counts therefore ≈, ratios robust.
* PC GPU hygiene: my processes never created a CUDA context. The only GPU-adjacent commands were `nvidia-smi` queries and one `torch.cuda.is_available()` call (no allocation) early in the session, before the 23:03 benchmark-contention report. Juniors' test runs used `CUDA_VISIBLE_DEVICES=-1`.

---

## Part A — Languages and compilers

### A.1 Inventory: how many languages / IRs / emitters?

| # | Artifact | What it really is | Production consumers |
|---|---|---|---|
| 1 | **SIGIL runtime dialect** — `.sgl` pipe chains `name: args -> @c>~8>*`, `sigil_lang_runtime.py` (3,256 lines) | 18 primary opcode chars / 57 (char,modifier) pairs, `>` = fuse, parsed into `SigilKernelIR`; dispatches by **kernel name or op-set pattern** to 5 hand-written PTX templates; `.sgb` = 8-byte kernel id + opcode bytes + embedded cubins, zlib + SHA-256-CTR mask + seal | `taurus_qwen4_sgl_runner`, `taurus_llama_sgl`, `sigil_torch`, `native/taurus_sgl.c` |
| 2 | **SIGIL workflow-kernel dialect** — `sigil_workflow_ir.SIGIL_KERNEL_PROGRAMS` (`~name`, `@c sm120:0.42`, `e = n(x0,w0)`, `!y`) | Expression form with a cost layer. **No compiler exists**; `seal_sigil_kernel_manifest()` only SHA-256s the text. 3/3 programs fail `parse_sigil` (`~bnb_lmhead_sample` is read as opcode `~` + bad modifier) [M] | none (manifest only) |
| 3 | **ComfyUI 1-char DSL** (`C0>L->D768x768>K28:…>V>R0>S`) | Macro expander to ComfyUI API JSON (a third, unrelated "SIGIL") | UI/ComfyUI path |
| 4 | **`.hlx` v1/v2** (`helix_lang_ir.py`, `HLXProgram`, `HLX_OPS`; `helix_lang_v2_triton_codegen.py`, `HLXV2Op` 7 members) | SSA tensor IR + Triton source emitter + rewrite-rule evolution | Triton kernels in runtime (via `blackwell_triton_kernels`) |
| 5 | **`.hlx` v3** (`hlx_v3_toolchain.py`, 32 classes, `.hlxb` v3, `MemoryTier` 7 members, Parseval/gauge/silicon proofs) | typed IR + proof-carrying rule ledger; emits PTX for the 4 built-in kernels via `hlx_blackwell_cubin_engine` | `hlx_blackwell_cubin_engine`, fused-transformer cubins |
| 6 | **HLX-IR S-expr** (`blackwell_hlx_ir_ptx_supercompiler.py`, `HLXIRProgram`, 36-rule `HLXEGraph`, 5 recipes) | elementwise/row-reduce fusion DAG → PTX, 4-knob schedule genome | runtime `hlx_ir_supercompiler` flag |
| 7 | **HLX v5** (`hlx_v5_self_evolving_compiler.py`, 31 classes, `HLXv5Program`, 86-rule `HLXv5EGraph` subclass of #6's e-graph, RLS cost model) | memory-tier-aware successor of #6 | tests only (no importer found) |
| 8 | **`.hlx` superopt** (`helix_egraph_superoptimizer.py`, own parser, own `ENode/EClass` e-graph #1) | equality saturation + roofline cost per e-node | tests / experiments |
| 9 | `learned_torch_cuda_hlx_compiler.py` (FX lifting), `persistent_hlx_megakernel_graph.py` | PyTorch-graph lifting; megakernel graph validator | **no production importer** (first) |
| 10 | **Hand-written PTX emitters**: 43 files, 6,330,435 bytes; 33 embed `.visible .entry` text; **29** import `hlx_blackwell_cubin_engine` (assembler/driver), **12** import nothing | ~72 zero-arg kernel templates (+34 parametrised) | runtime flags (`persistent_layer_cubin`, `deltanet_mega_cubin`, `fullattn_mega_cubin`, …; 117 of 122 profile booleans default `True`) |
| 11 | **Triton kernels** (`blackwell_triton_kernels.py` 3,131 lines, ≈ 20 `@triton.jit` kernels/helpers; + 36 `@triton.jit` in the 29,420-line runtime) | the E8/NVFP4 GEMV, MoE, flash-decode kernels actually used when the cubin flags fall back | `qwen4_e8_native_runtime.py` |
| 12 | `native/taurus_sgl.c` (2,964 lines, 115 KB) | C11 `.sgb` loader (SHA-256, inflate), `.safetensors` mmap, runs **3** prebuilt kernels + CUDA-graph replay + a probe socket | benchmarks only |

**Totals [M by inspection + AST]:** **7 program IRs** (SIGIL-runtime, HLX v1/v2, v3, HLX-IR, v5, superopt, + workflow-SIGIL text), **3 e-graph implementations** (superopt #1, supercompiler #2, v5 #3-as-subclass), **4 rewrite-rule registries** (`HLXRuleEvolutionEngine`, `ProofCarryingRuleLedger`, supercompiler 36 rules, v5 86 rules), **2 ptxas discoverers** (`hlx_blackwell_cubin_engine.discover_ptxas`; `sigil_lang_runtime.discover_ptxas` + its own `subprocess` wrapper), **3 SIGIL syntaxes with colliding meanings** (`@c` = ld.global.ca in the runtime dialect, a cost-layer prefix in the workflow dialect; `~` = dequant vs kernel-name sigil; `!` = PDL vs output marker). Runtime file `qwen4_e8_native_runtime.py` carries ~61 boolean feature flags per hardware profile (~58 default-on) [M] ⇒ an untestable 2^58 interaction space.

**Duplication that costs:** every emitter re-implements load/store/cache-qualifier choices by hand (hence 1 B…16 B loads mixed); three codegens re-implement RMSNorm+residual fusion (`sigil_lang_runtime._emit_ptx_resid_rmsnorm_pdl`, `hlx_blackwell_cubin_engine.emit_fused_rmsnorm_gated_residual_ptx`, supercompiler `_emit_resid_qwen4_rmsnorm_fp8_ptx`, `blackwell_pdl_layer_pipeline`), each with different instruction counts (e.g. 150 vs 724 PTX instrs for different fusions of the same family).

### A.2 Design audit and the stated guarantees

**SIGIL type system / opcodes.** No type system: ops are 1-char tags with modifiers; arguments are positional names that are *dropped* from `.sgb` (`encode_bytecode` keeps opcode+modifier bytes + `>` markers = 3 B/op). Bytecode is **lossy by construction**: `@>~8>*` (8 B) does not say which tensor is dequantised or its shapes/strides; semantics live in the template picked by the *kernel name* (`sgl_uva_fp8_gemv`) not in the ops. [M: 33 B source → 8 B bytecode; `.sgb` with 2-arch cubins = 2,807 B vs PTX 2,035 B — the "compression" in `SigilSealedBundle.source_compression_x` is PTX bytes / source bytes, i.e. a macro-expansion ratio.]

**"Any chain of SIGIL ops without `|` fuses into one persistent megakernel" — FALSE as implemented [M].**

| probe | result |
|---|---|
| 14 chains (`@c>~8>*>+>%z>!`, `~8>*>%z`, `*>*>*`, `@>@>@`, `$>$>$`, `^>^>^`, `*>%z`, `@>*`, `?k>s*>*>+`, `#p>@>~4>*`, `+>*>~8`, `~4>*`, `%z>+>%r`, `?8>*>s*>*>+4>%z>!`) | **5** distinct PTX bodies (group sizes 1, 8, 3, 1, 1) — `compile_sigil_to_ptx` picks by name or by op-set membership (`s`+`~2` → SwiGLU/LUT2, `^`+`&` → RoPE append, `%`+`+` w/o `~` → residual-RMSNorm, `~`+`*` w/o `%` → fp8 GEMV, else the generic template) |
| generic fallback (`k0: @c>~8>*>+>%z>!`) | fixed 8-param elementwise kernel, 17 regs: reads one scalar scale, multiplies `w·scale·x`, adds `r`, then computes "RMSNorm" over **element pairs** (`mean = (a²+b²)/2`) — no row reduction, no `shfl`/barrier. It is neither a GEMV nor a row RMSNorm; any chain not matching a named template silently gets it |
| opcodes `d` (DeltaNet), `b` (BnB prune), `k` (Koopman), `e` (E8 codec), `w` (FWHT), `z` (12+1), `?` (router), `#` | **no emitter** reached through the chain path (fixed templates only) |
| `\|` barrier | not in `SIGIL_OPCODES`; the pipe is `>` |
| `optimize_sigil_with_egraph` | 7 linear peephole rules (e.g. `s>*→s*`, `w>w→cancel`, `z>z→z2`), **not an e-graph**, and **never called** by `compile_sigil_to_ptx`/`compile_sigil_to_cubin` [M by source] |

Real fusion exists only in the hand-written templates (e.g. `+>%z>!` → one kernel); so "fusion" is a *property of 5 hand kernels*, not of the language. `taurus_sgl.c` likewise loads cubins from `.sgb`; it contains no op-chain interpreter.

**HLX family.** The most mature compiler is HLX-IR (#6): typed SSA, 36 rules, parity gate vs an FP64 interpreter, zero-spill gate. It covers elementwise/row-reduce *epilogue* fusions (5 recipes); **there is no GEMV/dequant op in the HLX-IR recipes**, so the byte-dominant kernels (E8/NVFP4/FP8 GEMV, MoE) are not expressible in the compiler that has the e-graph. HLX v3/v5 add tiers/proofs but have no production consumer.

### A.3 Encoding density — does the 1-char encoding save tokens/bytes? [M]

Same ComfyUI workflow (`C0>L->D768x768>K28:7.5:dpmpp_2m:karras>U1.5>K14:0.45>V>R0>S`), Qwen-family tokenizer:

| representation | bytes | tokens | vs SIGIL |
|---|---|---|---|
| SIGIL 1-char | 59 | **45** | 1× |
| plain `key=value` text (`txt2img steps=28 cfg=7.5 …`) | 144 | 59 | 1.31× tokens |
| compact JSON params | 148 | 66 | 1.47× |
| ComfyUI API JSON, minified | 1,333 | 437 | 9.7× |
| ComfyUI API JSON, pretty | 2,318 | 782 | 17.4× |

⇒ the "80–97 % token savings" is real **against the raw ComfyUI JSON** (89.7–94.2 %), but ~96 % of that saving ((437−59)/(437−45)) is *macro expansion* (the compiler regenerates node graphs); the 1-char encoding itself adds only 1.3–1.5× over a plain keyword text with the same macro. For GPU-kernel dialects 1-char is **worse in tokens** than readable code: the workflow-dialect `bnb_lmhead_sampler` is 54 tokens vs 49 for a Python equivalent; `@c>~8>*>+>%z>!` is 11 tokens (0.79 tok/char — rare symbols are multi-token) vs 17 tokens for `rmsnorm>dequant_fp8>gemv>add>rmsnorm>pdl` (1.5× gain, not 5×). The byte density is real (3 B/op), the token density is modest. **Recommendation:** keep SIGIL for *sealed distribution + opacity*, stop claiming token savings for kernel programs; for agents, a short-keyword DSL tokenises as well.

### A.4 Codegen quality, compile-only [M static]

Sweep: 31 modules → **72 distinct zero-argument emitters** (34 more need a `kernel_name`/schedule argument and were skipped) × `sm_120a`,`sm_121a` = 144 compiles, **0 errors, 0 spills, `sm_120a` ≡ `sm_121a` for all 72** (regs and instruction count equal; only `.target` differs). ptxas total 10.8 s (mean 75 ms, max 446 ms = flash-prefill); all Python `emit_*` calls total 17.6 ms ⇒ **compile time is 99.8 % ptxas**; Triton cold JIT for the E8 kernels is 154–518 ms per (BLOCK_M, num_warps) specialisation including ptxas.

Aggregate static counts over the 72 kernels: global loads 2,297 — **≤ 2 B: 483 (21 %), ≥ 16 B: 276 (12 %)**; `ld.global.nc`: **0 kernels**; `cp.async`: 6 kernels, **0 `cp.async.bulk`/TMA** (despite a module named `async_tma`); `mma`: 5 kernels (3 FP8 GEMMs + 2 flash-prefill), **none in a decode GEMV**; PDL (`griddepcontrol`): 14; **packed `f16x2/bf16x2` arithmetic: 0 kernels** (fp32 math 10,293 instrs, `cvt` 2,762); registers > 64: 13 kernels (flash-prefill 220–254); smem ≥ 48 KiB: none.

Representative hot kernels (sm_120a; regs / spills / smem / PTX instrs / loads by width):

| kernel | regs | smem | instr | loads (B: count) | comment |
|---|---|---|---|---|---|
| `e8_2bit_voronoi_dot` (engine builtin) | 47 | 0 | 416 | 4: 9, 2: 1 | 158 fp32 ops, 40 cvt for one 8-block; no wide code loads |
| `fused_fp8_splitk_gemv` | 40 | 4 | 313 | **16: 7**, 4: 6, 2: 3, 1: 1 | the best-vectorised GEMV in the tree |
| `fp8_multi_proj_gemv` (QKVZ) | 96 | 16 KiB | 1,265 | 16: 5, 8: 1, 4: 4, 2: 2 | 528 fp32 ops; 96 regs ⇒ occupancy-limited |
| `grouped_lut2_moe_coalesced` (MoE) | 78 | 19 KiB | 2,331 | **2: 70**, 4: 52, 8: 2, **16: 1** | 56 % of static loads are 2 B in the byte-dominant MoE kernel |
| `grouped_fp8_moe_coalesced` | 78 | 19 KiB | 2,294 | 2: 40, 4: 35, 16: 4 | idem (51 %) |
| `moe_3tier_gate_up_swiglu` | 63 | 8 KiB | 1,265 | 1: 8, 2: 21, 4: 32, 16: 2 | |
| `deltanet_state_gatednorm` | 66 | 11 KiB | 1,916 | 4: 104, 16: 48, 2: 10 | state 2×4.2 MB/layer/token fp32 |
| `flash_decode_fp8_kv` / `nvfp4_kv` | 37 / 40 | 0 | 392 / 465 | 2: 10, 4: 8, 16: 1 | KV decode with 2 B loads |
| `precond_lmhead_refine_fp8` / `lmhead_sparse_exact_gemv` | 44 / 54 | 2 KiB / 1 KiB | 663 / 750 | 16: 2 / 16: 10 | pruned lm_head (good design, scalar-heavy) |
| `fused_topp_philox_sample` (sampler) | 35 | 4 KiB | 1,161 | 4: 16, 8: 4 | |
| `sigil_k_outlier_kv_fold_f32` (KV compaction, `(K-1)+1`) | 40 | 0 | 441 | **4: 54** (all scalar f32) | no vector loads, 135 fp32 ops |
| `ptx_qsa_page_score` | 32 | 0 | 59 | 4: 2 | |
| MTP draft step | — | — | — | — | **no kernel**: `qwen4_mtp_drafter.py` (760 lines) is pure PyTorch eager and is **not referenced** by the runtime or `serve_compressed_5090.py` [M grep] |

The **live Triton E8 GEMVs** (what the profile falls back to / the 3-tier cold path; which tier handles what fraction of tokens is [H]):

| kernel (compile-only, sm_120 and sm_121) | regs / spills | loop PTX instr per thread-iter | **PTX instr per weight** | note |
|---|---|---|---|---|
| `_triton_e8_2bit_gemv_kernel` (Voronoi decode), 6 configs `BLOCK_M∈{32,64,128,256}` × warps `{4,8}` | 40–58 / 0 | 304–1,174 | **145.8–153.5** | tl.argmax + D8 snap + 2 snaps + `tl.sum`; one 2 B load per (row, block) |
| `_triton_e8_1bit_gemv_kernel` (256-entry LUT) | 40 / 0 | 72–114 | 14.3–18.0 | LUT variant already in repo |
| `_triton_e8_1p6bit_gemv_kernel` (trit unpack + Voronoi) | 64 / 0 | 933 | ≈ 233 | worst |

Budget [D]: 5090 = 170 SM × 128 lanes × 2.4 GHz = 52.2 T lane-instr/s; 2-bit weights are 0.25 B ⇒ at 1.79 TB/s the kernel must retire ≥ 7.16 T weights/s ⇒ **≤ 7.3 instr/weight**. 152 instr/weight caps the kernel at 0.34 T weights/s ≈ **86 GB/s of codes (≈ 5 % of HBM)**, i.e. ≈ 21× slower than the memory roofline if SASS ≈ PTX [H on that ratio: ptxas may trim 20–40 %, not 3×]. **Schedule tuning cannot fix this:** the 12-configuration sweep moved registers 40→58 but instr/weight stayed within ±2.5 % ⇒ the inefficiency is algorithmic (decode), not scheduling.

Prototype (compile-only, in `…\opencode\proto_e8.py`, not repo code) [M static]: int8 LUT decode with the batch amortised in-program:

| variant | B=1 | B=2 | B=4 | B=8 (instr / weight / token) |
|---|---|---|---|---|
| repo Voronoi kernel (batch via `program_id(1)`) | 152 | 152 | 152 | 152 (decode repeated per token) |
| LUT 65 536×8 int8 | **23.0** | 16.2 | 12.0 | **9.9** |
| Voronoi, batch-in-program (Triton layout replicates the snap; inconclusive) | 152 | 152 | 141.8 | 26.2 (non-monotone ⇒ layout artefact; do not trust) |

**LUT exactness [M, CPU Triton interpreter, `lut_build_cpu.py`]:** built from the repo kernel itself with unit-vector probes: 65 536/65 536 distinct vectors, every entry half-integer (|v| ≤ 4, so `2·v ∈ [−8, 7]` fits **int4**: a 256 KiB packed table, or 512 KiB int8), parity vs the repo kernel on random data (256×128 weights, 4 tokens): max abs err 7.6e-6 (rel 1.9e-7; fp32 accumulate-order only); the GPU-kernel version of the same check gave bit-identical output on the interpreter self-test (0.0). *Parity on silicon is G3.* (Shift/cubic-blend variants bake into the table per layer.)

### A.5 Roofline, launches and host overhead

Config/manifest-derived active params per token [D]: routed experts 8×3×2048×512×40 = **1.007 B**; shared expert 0.126 B; attention (30 linear-attn layers ≈ 33.6 M + 10 full-attn ≈ 27.3 M) **1.28 B**; lm_head 248 320×2048 = **0.508 B** ⇒ 2.92 B (matches "A3B").

| format assumption | bytes/token | 5090 roofline @1.79 TB/s | GB10 roofline @273 GB/s |
|---|---|---|---|
| everything 8-bit | 2.92 GB | 1.6 ms → 612 tok/s | 10.7 ms → 93 tok/s |
| experts at manifest blended 4.54 b, rest 8-bit | 2.49 GB | 1.4 ms → 720 | 9.1 ms → 110 |
| experts cold 2.04 b, rest 8-bit | 2.17 GB | 1.2 ms → 825 | 7.9 ms → 126 |
| + pruned lm_head (−0.5 GB) | 1.7–2.4 GB | → 740–1,070 | → 112–163 |

(Attention/shared/lm_head 8-bit is an assumption; the manifest lists only expert codecs.) Measured live decode 108.9 tok/s = 9.2 ms/token ⇒ **13–18 % of roofline** [D from handoff number]. Non-expert bytes are 66–88 % of the traffic ⇒ *expert E8-ification alone cannot reach the roofline*; the attention/lm_head weights are the next 2×.

Host side [M static, AST of `stream_generate_ids`]: **2,515 lines in one function**, main decode `while` = 929 lines, 295 `if`s, 971 call sites (353 inside the main loop), per loop iteration ≥ 4 `.item()`, 2 `.tolist()`, 2 `.cpu()`, 5 graph `replay` sites, 12 `copy_`. With CUDA-graph replay the per-launch Python cost is amortised; per-token host cost ≈ a few hundred Python ops ≈ 0.1–0.5 ms ⇒ **≤ ~5 % of a 9.2 ms token [H]**, but there is ≥ 1 device→host sync per step (sampling/acceptance), which forbids multi-token on-device loops. Kernel launches per token are **not** statically countable (the model is an HF-style module with hooks swapped by ~61 flags; the graph is captured at runtime); G1 measures the per-launch cost so a runtime graph-node count (`profile_decode_ops` exists) can be converted into ms.

### A.6 Ranked inefficiencies (estimated impact on tok/s or bytes)

| # | Inefficiency | Evidence | Est. impact | Tag |
|---|---|---|---|---|
| 1 | Decode at 13–18 % of memory roofline; cause unprofiled | §A.5 | up to 5–7× headroom in principle | D (gap), H (cause) |
| 2 | E8 2-bit Voronoi decode ALU-bound: 152 instr/weight vs 7.3 budget; plus re-decode per speculative token | §A.4; **GB10 G3: 16.4 GB/s of codes = 6 % of peak, 65 % of the static ALU ceiling; baseline time linear in B (7.85× for B=8); LUT 1.91–1.98× (B=1) … 5.7× (B=8), exact** | cold-tier GEMV ≈ 2× (B=1) to 5.7× (B=8); end-to-end projection +6–11 % tok/s at c = 0.25–0.4 (§0b.6) | **M on silicon** |
| 3 | Non-expert weights = 66–88 % of bytes/token at 8-bit (attention 1.28 B, lm_head 0.51 B, shared 0.13 B) | §A.5 | 8→~3 bit on these = −1.1–1.5 GB/token ≈ 1.8–2.2× fewer bytes (IQ risk) | D / H |
| 4 | Unpruned lm_head traffic 0.51 GB (≈ 17–23 % of bytes) when `precond_lmhead_bnb` not active; MTP head extracted but drafter unwired (P0 in handoff) | handoff §3 + grep | +20 % bytes; MTP ×1.5–2.5 tokens/step | D / H |
| 5 | MoE kernels dominated by ≤ 2 B loads (56 %/51 % of static loads), 1–4 16 B loads | §A.4; **GB10 G1: ≥ 4 B loads are within 10 % of 16 B at DRAM size, only 1 B loads (1.5 % of loads) are 2.3× slower; 2 B untested → downgraded** | MoE kernels may gain little from wider loads unless L2-resident | M static / **partly FALSIFIED** |
| 6 | Zero packed f16x2/bf16x2 math, 2,762 cvt vs 10,293 fp32 ops: dequant→fp32 per element | §A.4 | matters only where ALU-bound (#2); 1.3–1.8× on dequant epilogues | M static / H |
| 7 | `sm_120a` ≡ `sm_121a` codegen: no GB10-specific schedule although the Spark has 6.6× less bandwidth, 3.5× fewer SMs | §A.4 | tile/occupancy re-tune on GB10: 1.1–1.5× (llama-server replacement target) | M / H |
| 8 | CPU "learner" modes are circular (hand efficiency tables); tuned fixtures < 8 MB are L2-resident | §B.3; **GB10 G2/G4: analytic ρ −0.34–0.57; live winners 1.0–1.1× on 3/4 kernels, 1.5–1.7× only for fp8 GEMV; CPU "speedups" of 1.9–3.4× were fiction** | confirmed; a fitted per-kernel model reaches ρ 0.61–0.91 (§0b.5) | **M (confirmed on silicon)** |
| 9 | Decode loop = 2.5 k-line function, ≥ 1 D2H sync/step, ~61 flags | §A.5 | ≤ 5 % direct; blocks device-side loops/megakernel | M static |
| 10 | Duplicated IRs/e-graphs/emitters, SIGIL fusion claim false, workflow SIGIL uncompilable | §A.1–A.2 | engineering drag; correctness risk if SIGIL chains are used as "compiled" semantics | M |

---

## Part B — Learners

### B.1 Inventory (static, Haiku-built, spot-checked by me) and test status

Test run (serial, CPU only, `CUDA_VISIBLE_DEVICES=-1`, `SIGIL_FORCE_CPU=1`): **33 files PASS, 0 fail** — 412 passed, 15 skipped (12 skips across 6 files — the one I inspected needs a live GPU; scipy missing ×3 in `test_sparse_krylov_learner` ⇒ that file runs nothing). I re-ran `test_sigil_lang_runtime`, `test_adaptive_constant_learner`, `test_sparse_krylov_learner`, `test_hlx_evolutionary_ptx_superopt`: 38 passed, 4 skipped, same as the junior's counts.

| learner | optimises | objective is… | GPU? | in/out | prod importers | tests |
|---|---|---|---|---|---|---|
| `blackwell_profile_guided_cubin_autotuner` | tile/launch config of real cubins (GP-EI + CMA-ES) | **MEASURED** (`torch.cuda.Event`, ptxas) + analytic fallback | **yes** (default path) | kernel family, profile → `.hlxb` policy receipt | runtime flag `cubin_autotuner` | 21 pass / 1 skip |
| `hlx_evolutionary_ptx_superopt` | 7-knob PTX genome (10,800 schedules, 4 kernels) | MIXED: live CUDA timing **or** analytic roofline when GPU hidden | optional | kernel, shape → `.hlxb` receipt | runtime | 20 pass |
| `blackwell_hlx_ir_ptx_supercompiler.evolve_recipe` | 4-knob schedule (90 pts, 5–6 candidates/recipe) + 36-rule e-graph | MIXED: CUDA-graph timing live; **`ptxas_roofline` = hand table** | optional | IR recipe → signed receipt | runtime flag | 14 pass / 2 skip |
| `hlx_v5_self_evolving_compiler` | e-graph cost table (RLS/ridge) + schedule | MIXED (analytic prior; RLS update not traced to code) | optional | — | **none** | 14 / 2 skip |
| `helix_egraph_superoptimizer` | rewrite extraction | MIXED (per-e-node roofline + perf_counter) | optional | — | tests/experiments | 18 pass |
| `learned_speed_optimizer`, `learned_torch_cuda_hlx_compiler` | pass order / tile schedules (Riemannian bandit) | MIXED (roofline default, optional measure_fn) | optional | — | latter: none | 9 / 11 pass |
| `blackwell_meta_iq_evolver` | per-layer bit budget (MCKP, Fisher-Hessian) | MIXED: latency = roofline, **sensitivity defaults to a simulated profile** | no | specs → allocation receipt | runtime flag `iq_evolver` | 14 pass |
| `adaptive_constant_learner` | runtime constants (SIGIL fold K, checker, silicon knobs) | MIXED: silicon knobs = analytic roofline | no | traces → constants | runtime | 10 pass |
| `gpu_tuner` / `gpu_autotune` | torch matmul/SDPA/conv configs (5 arms) | **MEASURED** (`torch.cuda.Event`) | optional | tasks → receipts/jsonl | gpu_cli, self_improve | 2 / 3 pass |
| `learned_online_cascade_speculator` | which drafter arm per round | **MEASURED** (accepted tokens / perf_counter) | optional | — | runtime | 11 pass |
| `blackwell_adaptive_eagle_optimizer` | EAGLE drafter weights (trust region + Armijo-KL) | MIXED | optional | — | 2 | tests |
| `bottleneck_learning` | batch partition size | **MEASURED** (subprocess wall time) | no | — | `__main__` | 11 pass |
| `residue_learning` | residue-search plan weights | MEASURED timings | no | — | geometry_* | 12 pass |
| `learning`, `meta_router`, `chains`, `combo`, `genome_learning`, `learning_loops`, `self_tune`, `self_improve`, `omni_continual_learner` | dispatch order / policy scalars (LinUCB, EMA weights, gating) | caller-supplied verified-job rewards | no | JSON state | workflow/harness | all pass |
| `overnight_companion` | not an optimiser (goal anti-drift, check-in cadence) | heuristic | no | config JSON | service.py, spark_overnight_mode | in `test_wave51_fixes` (7 pass) |
| `idle_gpu_self_distill_scheduler`, `sleep_consolidator` | which idle job / LoRA consolidation under an eval gate | analytic utility / eval gate (not traced) | optional | — | 1–2 | pass |
| `fast_game_learner`, `split_brain_learner`, `sparse_krylov_learner` | games / HTTP endpoint / int2 least squares | simulated / none / numeric | no | — | none / none / 4 | 10 / 5 / **0 (3 skipped)** |

(Full table with docstring lines, search-space and write targets: `learner_inventory.md` in the temp dir.) Earlier `docs/LEARNERS_AUDIT.md` (2026-12-06) already established that the policy learners never change model tensors; this audit adds: **no learner currently closes a loop on kernel speed with real hardware measurements by default**, and the two that could (`cubin_autotuner`, PTX superoptimiser `mode=cuda`) were never run against DRAM-sized problems.

### B.2 What I deployed now (CPU/ptxas-only, ≤ 12 s each)

| run | scope | result |
|---|---|---|
| HLX supercompiler `evolve_recipe` (`ptxas_roofline`) | 5 recipes × {sm_120a, sm_121a}, f32 | "best" always `bx256/128, u1–2, v4, fast_rsqrt`: reported speedup 1.09–1.45× (sm_120a 1.09–1.15×, sm_121a 1.30–1.45×); real ptxas: 24–51 regs, 0 spill; wall 0.0–0.3 s per recipe |
| PTX superoptimiser (`HLXEvolutionaryPTXSuperoptimizer`, analytical mode, budget 20) | 4 kernels × 2 archs | model speedups **1.94–3.42×**, e.g. `fp8_splitk_gemv` "GB/s" 150→500 (5090) / 61→176 (GB10); winners are always `unroll 4–8, vec 4, cs/cg + L2 prefetch 128/256 B` |
| …real ptxas metrics (baseline → winner) | same | `fp8_splitk_gemv` 32→42 regs, **119→381** PTX instr (sm_120a), **→634** (sm_121a); `deltanet_step` 42→48 regs, **265→728** instr; `fused_silu_mul` 21→36 regs, 37→248; `hc_4stream_rmsnorm` 26→38, 168→339. 0 spills. |
| my compile-only Triton schedule sweep on the live E8 kernel | 12 configs | regs 40–58, instr/weight 145.8–153.5 ⇒ **flat landscape** (§A.4) |
| my algorithmic search (human + static cost) | decode → LUT | **152 → 23 (B=1) → 9.9 (B=8)** instr/weight/token, exact (§A.4) |

**Reading:** (a) the two CPU learners "work" but optimise a self-referential model — in analytic mode the oracle *is* the model (ρ = 1.0 trivially; my G2 dry run reproduces that), so "regret curves" and "speedups ×" printed there carry no hardware information; (b) the real ptxas data show their winners are *much longer* programs, which can be right (ILP) or wrong (I-cache/occupancy) — unknown until measured; (c) the highest-value finding came from a **static, measured objective on the actual kernel** (instruction count per weight), which no existing learner uses. **Fix:** feed learners (1) ptxas registers **and** static instruction counts per byte, (2) DRAM-sized fixtures, and (3) on GPU, measured latency; refit the efficiency tables from G4 data. Zero CPU-mode results should be written to receipts as `speedup_x`.

### B.3 Proposed GPU-backed deployments (not run; runbook for the GB10 ones)

| id | where / when | what | expected value | cost | falsifiable success criterion |
|---|---|---|---|---|---|
| G1 | GB10 (ran 2026-12-11) | stream-read GB/s by load width/qualifier; empty-launch cost | **result:** 248 GB/s = 0.91 of the true 273 GB/s peak (CONFIRMED); 16 B vs 4 B only 1.10× at DRAM size (FALSIFIED), 1 B loads 0.43×; launch 3.19 µs host-bound (graph cost unmeasured: INCONCLUSIVE) | done | see §0b.1 |
| G2 | GB10 (ran) | repo superoptimiser, mode=cuda, DRAM shapes, measured vs analytic | **result:** ρ 0.57 / −0.34 / 0.39 / 0.00 ⇒ analytic model FALSIFIED as ranker; picks within 1–12 %; live winner ≥ 1.2× only for fp8 GEMV (1.49–1.55×) | done | see §0b.2 |
| G3 | GB10 (ran ×3) | Voronoi vs int8-LUT E8 GEMV, B = 1..8 | **result:** exact parity (0.0); 1.91–1.98× (B=1, bar 2.0× narrowly missed), 3.5× (B=2), 4.8× (B=4), **5.7× (B=8)**; baseline at 6 % of peak ⇒ ALU-bound CONFIRMED | done | see §0b.3 |
| G4 | GB10 (ran) | 2,129 measured genome→latency samples | **result:** fitted GBDT/KRR/ridge: held-out ρ 0.61–0.91 vs analytic −0.28–0.43; target 0.85 met on 1/4 kernels; no cross-kernel transfer; ~100 samples/kernel suffice | done | see §0b.5 |
| P1 | 5090 after benchmark | `blackwell_profile_guided_cubin_autotuner` (GP-EI/CMA-ES) live on grouped MoE + deltanet kernels at real shapes | real-silicon schedules for the byte-dominant kernels | 1–2 h, VRAM < 1 GiB | ≥ 1.15× median over default on ≥ 2 kernels with FP64 parity |
| P2 | 5090 after benchmark | graph-node census + per-node timing of one live decode step (`profile_decode_ops` + CUPTI/graph node timestamps) | converts "13–18 % of roofline" into a ms/layer breakdown; picks the next bet with data | 30 min, needs server paused | top-5 kernels explain ≥ 70 % of the 9.2 ms; launch gaps measured |
| P3 | 5090 after benchmark | `meta_iq_evolver` with **real Fisher sensitivities** on attention/lm_head/shared weights | feeds Bet 2 (which 8-bit tensors can go to 2–3 bit) | 2–4 h | allocation with ≤ 1.5 GB/token and held-out KL within the current E8 model's KL |

---

## Part C — Innovation (re-ranked 2026-12-11 with the GB10 evidence)

Ranking = (expected gain × confidence) / (effort × risk). Tags: **M** measured, **P** projection (model on measured inputs), **H** hypothesis. Changes since the first version: LUT decode moved from "static + CPU-parity" to **measured on silicon**; the learned cost model was **demoted** (small decision value, §0b.5); two bets were **falsified** (entropy-coding the cold tier; "vectorise loads for 1.5×"); a *measurement* bet (routing histograms) was promoted because it gates the size of the LUT prize.

**Answer to "does B = 8 make LUT decode inside speculative tree-verify the #1 bet?"** Yes for the *direction*, with a sequencing correction. The 5.7× at B = 8 only exists when 8 tokens share the same expert weights inside one kernel. The runtime's batched kernels put the *experts* on grid axis 1 (`pid_k`, each with its own activation), so plain decode has B = 1 per expert (LUT v1 ≈ 1.95×) and tree-verify only profits if (token, expert) pairs are regrouped by expert (the repo already has a coalescer: `blackwell_batched_moe_expert_coalescer_cubin`). With T = 8–16 verified tokens × top-8 of 256 experts and skewed routing I expect ≈ 1.5–3 tokens per touched expert [H] ⇒ effective B ≈ 2–3 ⇒ 3.5–4.8× measured on GB10 at that B. So: **#1 = LUT decode, in two steps — v1 drop-in (bit-exact, ≈ 2×, immediate) then expert-grouped verify (×1.8–2.5 on top)**. Both need the routing-overlap histogram (#2) to size the prize.

| rank | bet | evidence now | expected gain | effort | risk | cheapest falsifier / next experiment |
|---|---|---|---|---|---|---|
| 1 | **E8 LUT decode** — replace the Voronoi snap in the six runtime E8-2bit kernels by a 65,536×8 int8 table (4-line, bit-exact diff per kernel, behind an opt-in flag); then regroup verify tokens by expert | **M:** exact parity (0.0, GB10 ×3, + CPU interpreter + new unit test); 1.91–1.98× (B=1) … 5.7× (B=8); baseline 6 % of BW peak | **P:** +6–11 % tok/s for c = 0.25–0.4 at ≈ 2× (cold share unknown); up to +32 % if all routed weights were cold; verify step ×3.5–4.8 on the decode part | 2–4 days to flag-gated integration (`docs/E8_LUT_DECODE_PLAN.md`) | low (exact; 512 KiB table) | run `g3_e8_decode_bench.py` on the 5090 after the benchmark (30 s); then bit-exact A/B on 3 real layers |
| 2 | **Measure the routing histogram** (per-layer expert ids for the official-benchmark transcript; cold share *c*, hot-set coverage, tokens-per-expert overlap in verify) | gates the size of #1 and the tier sizes (`top_m_hero 16 / warm 48`); currently unmeasured | decides between "+6 %" and "+30 %" | 0.5 day (hook the router, count) | none | log top-8 ids per layer for 2,000 tokens; compute c and overlap |
| 3 | **LUT v2: wide gather + int8 dot** — GB10 shows LUT v1 at only 19 % of its static ALU ceiling and 12 % of DRAM peak (byte gathers); load each code's 8 coefficient bytes as one 64-bit word (or 4 bit-packed in 32), `dp4a`/IMMA against int8-quantised activations, fp32 scale | **M:** headroom measured (LUT v1 gather-bound) | **H:** another 2–4× on the cold GEMV (P: LUT v2 4× ⇒ +10–17 % at c = 0.25–0.4) | 1 week | medium (activation int8 quantisation changes numerics ⇒ not bit-exact; gate by KL) | GB10 micro-kernel in PTX/Triton: ≥ 1.5× over LUT v1 at B = 1 (compile-only first: instr/weight) **[G5 2026-12-11: PASS at tile 128 — v2b 1.64× over v1 (B=1), 1.94× (B=8), 3.26× / 12.3× over the Voronoi baseline; 3.88 instr/weight; max rel. error 0.35–0.63 %; KL gate still required; production-shape derating = G6; see §0c.3]** **[G6: PASS on production shapes — v2b 3.82× / 3.29× (gate_up / down) at B=1 and 18.1× / 16.3× at B=8 over the runtime kernel; g8s 4.32× / 3.46× and 20.7× / 22.5×; see §0d.1]** |
| 3b | **Coalesced cold-code layout** (tile-major repack of `cold_e8_codes` so each lane reads 16 B and a warp 512 contiguous bytes) | **M (G5c):** row-strided code reads cap at 123–132 GB/s = 0.53 of the 245 GB/s coalesced peak, width-independent | **P:** cold-GEMV floor 0.258 → 0.137 ms per 32 MiB, up to 1.9× once decode is cheap; bit-exact (permutation only) | 2–3 days | low | CPU permutation round-trip + interpreter equality now; **G6** on GB10: v2b with the new layout ≥ 1.3× over strided at B = 1 (see §0c.7) **[G6 2026-12-11: FALSIFIED for now — tile-major vs strided 0.93–1.07× in all 12 cells, outputs identical; the kernels are latency-bound at 44–60 GB/s of codes, far below the 130 GB/s strided cap; revisit at ≳ 4× faster kernels; see §0d.2]** |
| 3c | **Exact SMEM/L1-resident decode of the 16-bit codebook** (block-product factorisation, renumbered codes, 42,978 B) | **M (G8):** the gather is the limiter (12-bit table 1.68× / 2.44× over 16-bit g8s in plain Triton; SMEM net 0.37× / 0.19×); **M (CPU, §0g):** exact decode proven on all 65,536 codes and 226 M real codes, no extra bits | ideal ≤ 1.87× per layer on top of g8s (≈ +2-3 points tok/s on the 5090 model, if the ratio transfers) | 1-2 weeks (persistent SMEM kernel + load-boundary permutation) | decode adds ≈ 4.6 instr/weight and 5 SMEM loads per code; table fill; renumbering touches digit-based consumers | **G9 (§0g.4):** ≥ 1.3× over g8s at B = 1 on both shapes with bit-exact decode; falsified < 1.05× **[G9-lite 2026-12-11: GPU-exact; decode-only 3.45× over the 16-bit gather, 95 % of the 12-bit table; see §0h]** **[G9 2026-12-11: bit-identical to g8s in the full dot kernel; 1.24× / 1.69× over g8s at B = 1, 1.00× / 1.17× at B = 8 = WORTH_IT (bar 1.4× missed on gate_up); see §0i]** |
| 4 | **Re-quantise the non-expert 66–88 % of bytes** (attention, shared expert, lm_head) with a LUT-decoded 2–3-bit lattice code; MCKP bit budget from measured Fisher | **M:** G1 shows 0.91 of DRAM peak is reachable ⇒ bytes are the real floor once decode is cheap; 8-bit assumption unverified; cold codes are incompressible (15.15/16 b) so *bytes can only fall by lower-rate codes, not entropy coding* | bytes/token 2.5 → 1.0–1.3 GB ⇒ up to 1.9–2.4× on the roofline | 1–2 weeks | **IQ risk, high** (manifest: synthetic Gaussian calibration, cold-swiglu cosine 0.85) | P3: per-tensor output cosine + held-out KL on real text |
| 5 | **Token loop inside the CUDA graph** (conditional WHILE node, device-side sampling, zero D2H for K tokens) + persistent layer megakernel | G1: host submit 3.19 µs/launch (host-bound); graph-node cost **not measured** | **H:** 5–25 % | 2–4 weeks | medium | **G5** on the Spark: graph of 1,000 empty kernel nodes with/without a 100-iteration conditional loop; compare µs/node to 3.19 µs **[G5: PROMOTED to #4 — node 0.408 µs vs 3.22 µs stream launch (7.9×), dependent-kernel gap 0.4 µs, conditional WHILE works (2.81 µs + 0.406 µs/node); upside bounded ≈ 4 % node floor + host round-trip because decode is already graph-captured; see §0c.1–0c.2, 0c.8]** |
| 6 | **Cost model as pre-filter, not decider** — per-kernel/per-arch ridge+GBDT replace the hand tables (§0b.5) | **M:** ρ 0.61–0.91 vs analytic −0.28–0.43; 80–160 samples/kernel; no cross-kernel transfer; pick-quality gain ≤ 1–10 % | small absolute | 1–2 days | low | nightly: model prunes 10,800 → 20, live-confirm top 5; success = same winner as exhaustive live in ≥ 90 % of kernel×arch cells |
| 7 | **One IR** (SIGIL as surface/container over HLX v5; typed PTX builder) | unchanged | maintainability; makes #1/#3 kernels single definitions | 4–8 weeks | medium | port `resid_rmsnorm`, `fp8_gemv`, `swiglu_lut2`; require ≤ ptxas stats and parity |
| 8 | **Capacity bet: demote the VRAM promotions once cold decode is cheap** (`promote_hero_fp8`, `promote_warm_fp8`, `cold_decode_cache_slots` exist to dodge exactly this ALU cost; 26.6 GiB reserved) | new from the data: if LUT-decoded E8 is near NVFP4 speed, the promotions are paying VRAM for nothing | free several GiB for 1M-token KV / bigger models (Inkling, DeepSeek-V4.1-Flash residents) at equal tok/s | 1 day after #1 | low | with LUT on: tok/s with promotions off ≥ 0.9× of promotions on |
| 9 | **Expert-usage-specialised tiers** (re-pick hero/warm sets, inline per-group constants) | needs #2 | tok/s ∝ share of activations on the slow path | 1 week | low | after #2: coverage of top-16/48 vs actual hits |
| 10 | **Skip stages** (router-confidence top-k, conformal early exit, hc-stream skipping) | unchanged (H) | −25–40 % bytes on easy tokens | 1–2 weeks each | IQ risk | measure top-4 mass ≥ 0.9 fraction + KL on held-out text |
| 11 | **Arch-specialised kernel families per silicon** (needs the typed PTX builder of #7) | G2/G4: GB10 winners differ from the repo's 5090 defaults only for fp8 GEMV (vec/threads); others are flat | low (flat landscapes) | 2–3 weeks | low | only worth it for fp8 GEMV + MoE kernels; measure on 5090 |

**Struck / falsified:** (a) *entropy-coding the cold tier* — 15.15 of 16 bits/code, ≤ 5.3 % bytes (§0b.4); (b) *"vectorise all loads"* — 1.10× at DRAM size for ≥ 4 B loads (§0b.1; real only for 1 B and L2-resident); (c) *own SASS assembler* — still not recommended: schedule search gains are ≤ 1.1× on 3/4 kernels and ptxas already yields 0 spills for hand PTX; (d) *general cross-kernel cost model* — no transfer; (e) *T-MAC-style activation-side LUT for the linear part* (old #7) is superseded by LUT v2 (same idea, weight-side table, already exact).

### Wild bets suggested by the data (new)

* **W1 — "Decode in the integer domain": LUT v2 + int8 tensor-core dot.** G3's LUT kernel sits at 19 % of its ALU ceiling and 12 % of DRAM peak: it is limited by byte-granular gathers, not math. E8 half-unit coordinates fit in int4 (`2·v ∈ [−8, 7]`), so a code's 8 coefficients are one 32-bit word. Gather that word (one load per 8 weights), quantise the rotated activations to int8 per 8-block (the FWHT-rotated x is already near-Gaussian), and do the block dot with `dp4a`/IMMA, applying fp32 scales per row. Static instr/weight could drop from 23 to < 6 and the kernel could finally become DRAM-bound (≈ 8× over the baseline). *Cheapest falsifier (GB10, 1 h):* PTX micro-kernel on G3's 32 MiB code set; success = ≥ 1.5× over LUT v1 at B = 1 and ≥ 60 % of DRAM peak at B = 8; first gate is compile-only (`sigil_codegen_audit.py` instr/weight < 8). The numerical gate is the KL of int8-quantised activations, not bit-exactness. **[G5: PASS — see §0c.3]**
* **W2 — "Spend the freed VRAM": cold-only serving.** 75 % of experts are E8 and promoted copies in VRAM (26.6 GiB reserved) exist only because decoding them is slow. If LUT decode brings cold experts to NVFP4-class speed, the 5090 could serve the same model with materially less reserved VRAM (the packed checkpoint is 31.5 GB; the amount actually freed is what the A/B measures) and spend it on **long-context KV or a second resident specialist model**, or host Inkling-2-Mini / DeepSeek-V4.1-Flash fully VRAM-resident. *Cheapest falsifier (5090, after the benchmark, 20 min):* A/B with `promote_hero_fp8=False, promote_warm_fp8=False, cold_decode_cache_slots=0` with LUT on vs the current config; success = ≥ 0.9× tok/s with ≥ 6 GiB lower reserved VRAM.
* **W3 — "Self-calibrating static linter": a compile-time roofline gate, validated on silicon.** The static PTX-instruction model predicted the baseline's ALU ceiling within 35 % (G3) and flagged ALU-bound correctly (16.4 GB/s vs 273); it also *failed* correctly informatively on the LUT kernel (5× over-optimistic ⇒ gather-bound). Turn it into a CI gate: every decode/GEMV kernel emits `instr/weight`, `bytes/weight`, a predicted bound (ALU vs BW vs gather) and its ceiling; a kernel whose predicted ALU ceiling is < 50 % of the DRAM roofline fails the build unless waived. It would have caught the Voronoi kernel on day one and costs no GPU. *Cheapest falsifier (no GPU, 1 day):* apply it to the NVFP4, FP8 and 1.6-bit kernels already in the repo; success = the predicted bound class matches the measured one on 3 of 3 kernels in one GB10 run (add to G5), failure = any mismatch ⇒ refine the gather/occupancy terms.

### What to do next (sequence)

1. **Tonight (done / in hand):** G1–G4 results folded in; cost-model fit; LUT plan + CPU parity test (`tests/test_e8_lut_decode_parity.py`).
2. **G5 on the Spark (≈ 30 min):** graph-node launch cost (#5), LUT v2 micro-kernel (W1), 2 B load variant (closes G1's gap), static-linter check on NVFP4/FP8 kernels (W3).
3. **When the benchmark ends (5090 free):** (i) `g3_e8_decode_bench.py` on the 5090 (30 s); (ii) routing-histogram capture (#2); (iii) P2 graph census; then LUT v1 behind the flag with the bit-exact A/B (plan §5).
4. **Learner housekeeping:** adopt the fitted per-kernel model for the CPU modes and stop printing `speedup_x` from analytic runs; make DRAM-sized fixtures (≥ 4× L2) and L2-flush the default in `superoptimize`.
5. Stop advertising: SIGIL op-chain fusion, `|` barrier, "sealed MTP/lm_head kernels"; make `compile_sigil_to_ptx` raise on chains without a template.

---

## 7. Who did what and how I verified it

* **Haiku #1 (tests):** ran 33 learner/language test files serially (CPU only). *Verification:* I re-ran 4 of them (38 pass/4 skip identical; skip reasons: live CUDA, scipy absent). Result file `learner_test_results.md`.
* **Haiku #2 (AST emitter inventory):** 43 emitter files, engine-import/ptxas-duplication tables, IR class lists. *Verification:* my own sweep found the same 33 emitter modules/72 kernels; its ptxas-duplicate finding (`sigil_lang_runtime`) matches source I read; I corrected its "feature counts" use (literal substring counts include Python/comments — I used compiled-PTX counts instead).
* **Haiku #3 (learner inventory):** 32 modules. *Verification:* I read `estimate_blackwell_analytical_latency_us`, `_analytical_roofline_latency_us`, `evolve_recipe`, and the superopt fixtures myself (the ANALYTIC/MIXED verdicts hold); several UNCLEAR entries were left UNCLEAR.
* **Local-model interns:** 3 requests (`--intern`, brainstorm prompts) all returned empty (`stop_reason=max_tokens`: the thinking model spends the whole 1,024/2,048-token budget reasoning). Nothing from interns is used; recommend ≥ 4,096 tokens or `--show-thinking` for future use.
* **Limits:** PTX-level only (no SASS); no GPU timing anywhere on the PC; GB10 pack validated only by ptxas (G1 PTX ×8 for sm_90/120a/121a), CPU interpreter (G3 parity) and analytic dry-run (G2); the ctypes launch code in G1 and all CUDA timing paths are **unexecuted** until the Spark run.


* **2026-12-11 follow-up:** G1–G4 executed by Spark-ops from `gb10_runbook.md` (their numbers re-derived by me from the raw JSON: G2/G4 per-kernel statistics, G3 speedups, G1 bandwidth ratios). The cost-model fit, transfer/learning-curve tests, entropy measurement, runtime-kernel static analysis and the new parity test were done by me on CPU; no juniors or interns were used. sklearn/lightgbm are not installed on this PC, so the GBDT/KRR/ridge implementations are mine (numpy, `costmodel\fit_cost_model.py`); the held-out protocol is grouped by genome plus an external-seed split.