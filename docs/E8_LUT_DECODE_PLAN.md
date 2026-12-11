# E8 2-bit LUT decode — integration plan (design only; no runtime edits tonight)

**Status:** design. Evidence: `docs/LANGUAGE_AND_LEARNERS_AUDIT.md` §0b (GB10 run G3) and §A.4. The 5090 runtime is busy with the official benchmark, so nothing here touches `qwen4_e8_native_runtime.py`. The only code added is `tests/test_e8_lut_decode_parity.py` (CPU, Triton interpreter, not wired).

## 1. What we are replacing and why

Every E8-2bit kernel in the runtime recomputes, per 8-weight block, a Conway-Sloane Voronoi projection (`_triton_e8_voronoi_snap_inline`: D8 snap with `argmax`+parity fix, two snaps, a distance compare) from the 16-bit code. The decode is a **pure function of the code** (plus a per-expert additive `shift_val`; no cubic blend is used in the runtime kernels), so it can be tabulated once: `LUT[code] = 2·snap(code)` as int8 (65,536 × 8, values in [−8, 7], i.e. even int4).

Measured [GB10 G3, parity 0.0 at B = 1, 2, 4, 8; CPU interpreter: all 65,536 entries exact and distinct]:

| | baseline (Voronoi) | LUT v1 |
|---|---|---|
| static cost | 143–154 PTX instr/weight (runtime kernels), 154 regs @ `BLOCK_M=16`, spills at `BLOCK_M ≥ 32` | 23 instr/weight (B = 1), 25–40 regs |
| GB10 speed, B = 1 / 2 / 4 / 8 | 2.05 / 4.08 / 8.08 / 16.09 ms | 1.04 / 1.16 / 1.69 / 2.82 ms (**1.91–1.98× / 3.5× / 4.8× / 5.7×**) |
| codes read | 16.4 GB/s (6 % of the 273 GB/s peak) | 32 GB/s (gather-bound, not ALU-bound) |

## 2. Exact replacement sites (working tree at 2026-12-11; line numbers drift — other agents edit this file)

All in `qwen_learning/qwen4_e8_native_runtime.py` inside `_build_fast_triton_kernels()` (kernels), plus call sites:

| kernel (registry key) | def | role | launch (call site) | notes |
|---|---|---|---|---|
| `_triton_batched_cold_e8_2bit_gemv_kernel` (`batched_cold_e8_2bit_gemv`) | L1331 | **cold tier** per-expert GEMV (K experts on grid axis 1) | `_run_cold_batched_proj` ≈ L6900 (`BLOCK_V=16`, `num_warps=4`, `BLOCK_M = 16 if m ≤ 4096 else 32`) | the main target: cold = 192 of 256 experts |
| `_triton_fused_batched_e8_2bit_cold_gate_up_silu_kernel` (`fused_batched_cold_e8_2bit_gate_up_silu`) | L1424 | cold gate+up+SiLU fused (2 decodes per iteration) | `_run_cold_batched_fused_gate_up_silu_triton` ≈ L6917 | ~2/3 of expert weights are gate+up |
| `_triton_batched_e8_2bit_gemv_kernel` (`batched_e8_2bit_gemv`) | L957 | "warm E8" tables + SVD tower | `_run_warm_batched_proj` ≈ L7049 | used by checkpoints whose warm tier is E8 (this one's warm is NVFP4) |
| `_triton_fused_batched_e8_2bit_warm_gate_up_silu_kernel` | L1199 | warm fused | `_run_warm_batched_fused_gate_up_silu_triton` ≈ L7057 | same |
| `_triton_fast_vec_e8_2bit_gemv_kernel` (`e8_2bit_vec_gemv`) | L648 | single-expert / dense E8 linears | launch ≈ L6714 (`_fast_kernels["e8_2bit_vec_gemv"]`) | same decode |
| `_triton_dequant_e8_2bit_kernel` (`dequant_e8_2bit`) | L1836 | dequant to bf16/fp8 for prefill, promotion, cold-decode cache fill | launch ≈ L8609 (+ other `fused_batched_*_gate_up_silu` launches ≈ L6972, L7124, L8159, L8366) | benefits prefill and the promotion paths |
| `live_e8_cuda_graph_speculative_decoder._triton_fused_batched_e8_2bit_gate_up_silu_kernel` | L1268 | tree-verify / speculative path | that module | where the B>1 gain matters |
| (non-Triton) `hlx_blackwell_cubin_engine.emit_e8_2bit_voronoi_dot_ptx`, `blackwell_iqhq_to_speedpack_compiler.emit_e8_2bit_dequant_ptx` | — | PTX variants | optional, phase 3 | |
| (not E8 weight decode) PLE rows `_decode_ple_e8_2bit_rows` | L10833 | embedding rows | out of scope | |

Minimal change per kernel (the shape of `c_vor_2d` is unchanged, so **everything downstream — reduction order, tower epilogue, scales — is untouched, which is why the result is bit-exact**):

```python
# + new args: lut_ptr (int8 [65536, 8]; dummy when disabled), USE_LUT: tl.constexpr
if USE_LUT:
    c_vor_2d = tl.load(lut_ptr + code16_1d[:, None] * 8 + o8).to(tl.float32) * 0.5 + shift_val
else:
    k_cur = ...; k_next = ...; k7 = ...; z = ...            # existing lines, unchanged
    c_vor_2d = _triton_e8_voronoi_snap_inline(z, offs_8, 0.25, 4.0) + shift_val
```
(`lut*0.5` equals the snap value exactly, `+ shift_val` is the same fp32 add as today.) One source, two behaviours, selected by a constexpr ⇒ no code duplication; with `USE_LUT=False` the compiled kernel is the current one.

## 3. Opt-in flag, table lifecycle

* **Flag:** `"e8_lut_decode": False` in both `HARDWARE_PROFILES` entries (the dict at the top of the runtime, which already carries ~61 booleans), forced `False` for non-CUDA devices exactly like the other flags in `resolve_hardware_profile`; env override `HELIX_E8_LUT_DECODE=1|0` for A/B without code edits.
* **Table:** `_get_e8_voronoi_lut(device)` next to `_get_base3_lut` (same cache-by-device pattern). Build **from the live kernel** (unit-vector probes: 65,536 rows × 8 launches, milliseconds on GPU), assert half-integer exactness and `[−128, 127]`, then **self-check 4,096 random codes against the live kernel at load and abort-to-off on any mismatch** (also protects against a future Triton snap tie-break change). Cache the table on disk keyed by the sha256 of the snap kernel source.
* **Memory:** 65,536 × 8 B = **512 KiB** int8 (or 256 KiB packed int4 at ≈ +6 ALU ops/weight) per device — 0.002 % of the 26.6 GiB reserved VRAM; 0.5 % of the 5090's 96 MB L2. GB10 ran it in a 24 MiB L2 while streaming 32 MiB of codes without a pin, so no L2-persistence window is required; adding `cudaAccessPolicyWindow` on the table is an optional experiment.
* **CUDA graphs:** the table pointer is static; capture-safe (no allocation in the replay path).

## 4. Side effects to exploit (not required for correctness)

* Registers drop from 154 to ≈ 25–40, so occupancy rises from ~25 % to ~100 %, **and `BLOCK_M=32/64` stop spilling** (today: 16 B / 672–800 B spills) — retune `BLOCK_M` after the swap (expect better SM fill: production grids are only `512/16 × 8 = 256` CTAs for gate/up on a 170-SM part).
* The cold-decode cache / VRAM promotions (`cold_decode_cache_slots`, `promote_hero_fp8`, `promote_warm_fp8`) exist to avoid this ALU cost; re-test them off (audit Part C, wild bet W2).
* Tree-verify: regroup (token, expert) pairs by expert so that tokens sharing an expert go through one kernel call with `BATCH = tokens_per_expert` (the GB10 B-scaling 3.5 / 4.8 / 5.7× applies only there). The repo's `blackwell_batched_moe_expert_coalescer_cubin` already builds such groups; a Triton `BATCH` axis version is the LUT kernel in `tests/test_e8_lut_decode_parity.py`.

## 5. Parity and accuracy plan (gates, in order; each gate must pass before the next)

| gate | what | status / how | pass criterion |
|---|---|---|---|
| L0 | table exactness | **done**: full 65,536 entries via the live kernel in the Triton CPU interpreter (`HELIX_E8_LUT_FULL=1`, ≈ 5 min); GB10 G3 parity 0.0 | half-integer exact, 65,536 distinct, `2·v ∈ [−8, 7]` |
| L1 | kernel equivalence with `shift ≠ 0`, B = 1..4 | **done**: `tests/test_e8_lut_decode_parity.py` (CPU, needs a Python with torch+triton: `HELIX_TEST_TRITON_PYTHON`) | rel. err < 1e-6 (observed 0 in the GB10 runs) |
| L2 | **real checkpoint codes, runtime kernels** | per layer 0–39 × {gate, up, down} × 4 random cold experts (`cold_e8_codes` tensors are `[192, 131072] uint16`): old vs new runtime kernel, same inputs, GPU | `torch.equal` (bitwise) on `y`; 480 cases |
| L3 | end-to-end determinism | 32 fixed prompts × 128 greedy tokens (temperature 0), flag off vs on, CUDA graphs on and off, tree-verify on and off | identical token ids; `torch.equal` on the first 8 steps' logits |
| L4 | statistical gate (only needed if any later variant is not bit-exact — LUT v2 int8 activations, packed int4) | mean KL(top-20) < 1e-4, top-1 agreement ≥ 99.9 % on 2,000 held-out positions; then an **official-suite subset** (`scripts/run_official_qwen4_benchmarks.py --limit N`: GPQA-Diamond, MATH-500, HumanEval, MMLU-Pro, IFEval, ≥ 100 items each) | each |Δaccuracy| ≤ 1.0 pt (McNemar p > 0.3); no regression on IFEval format checks |
| L5 | CUDA-graph capture/replay with the flag on (all buckets 512/2048/4096/8192) | capture, replay 1,000×, compare to eager | no capture error, bitwise-identical outputs |
| L6 | performance A/B (only after the benchmark finishes) | `g3_e8_decode_bench.py` on the 5090; then full decode tok/s at 512 / 4096 context, 3 runs, flag off/on; tree-verify on/off | ≥ 1.05× tok/s (single-stream) **or** ≥ 1.0× with ≥ 6 GiB lower VRAM (promotions off); no regression on prefill |

L0–L1 are what we can prove tonight on CPU; L2–L3 are bitwise and therefore *accuracy-free*: the LUT decode is a re-expression of the same arithmetic, so the IQ risk is nil by construction and the accuracy gate L4 exists only for follow-ups.

## 6. Risks

| risk | likelihood | mitigation |
|---|---|---|
| LUT kernel is gather-bound and gains less than 2× on the 5090 (it scales with L2/LSU, not ALU) | medium | L6 measures; the swap is flag-gated and reversible; LUT v2 (wide gather + int8 dot) is the follow-up |
| Triton compiles the byte gather differently on Windows/Triton 3.x of the 5090 venv (vs the Spark's) | medium | L2 compile + bitwise check first; fall back to the `USE_LUT=False` branch automatically if compile fails |
| Table built from a snap kernel whose tie-break (`eps`) later changes | low | self-check at load; table keyed to the kernel-source hash |
| Cold-path share *c* is small (cold experts are rarely routed) ⇒ end-to-end gain ≈ +3–6 % | **unknown** | measure the routing histogram first (audit Part C #2) |
| Register/occupancy change alters CUDA-graph memory or the `_StaticCUDAGraphState` assumptions | low | L5 |
| More compiled variants (constexpr) lengthen cold start (Triton JIT 0.15–0.5 s per specialization) | low | cache dir already used; 6 kernels × 2 flag values |
| Interaction with unmerged work in this file (other agents edit it; the file is 29 k lines) | medium | land as one small PR touching only the six kernel bodies, the table builder and four call sites; no refactor |
| Spark (GB10): LUT v1 only halves an all-cold E8 token (15.4 ms → ~7.9 ms at B = 1) — still far from the 273 GB/s roofline | known | on GB10 prefer NVFP4 for the cold tier or LUT v2 |

## 7. 5090-specific hypothesis (testable in 30 s once the GPU is free)

The 5090 has ≈ 1.9× more DRAM bandwidth per ALU instruction than GB10 (0.034 vs 0.018 B/instr), so the Voronoi decode is relatively *more* ALU-bound there (projected ≈ 32× below the DRAM roofline vs 16.6× measured on GB10) and the LUT win should be at least GB10's (≥ 2× at B = 1, ≥ 5× at B = 8). Counter-hypothesis: the LUT kernel is gather/LSU-bound, whose throughput scales with SM count × clock (3.5× × ~1×), the same factor as the ALU, so the ratio stays ≈ 2×. **Experiment:** copy `gb10_pack\g3_e8_decode_bench.py` (self-contained; needs torch + triton; 40 MiB; ~30 s) and run `python -B g3_e8_decode_bench.py --out g3_5090.json --rows 65536 --bper 256` with the GPU free. Falsifier: speedup at B = 1 < 1.5× ⇒ re-plan around LUT v2; > 2.5× ⇒ promote to P0.

Projected end-to-end (labelled projection; GB10-calibrated ALU efficiency 0.65, production kernel 154 instr/weight): routed-expert decode would be 4.6 ms of the 9.18 ms token if every routed weight were cold; with cold share *c* = 0.25 / 0.40 the swap at 1.95× yields **116 / 121 tok/s (+6 % / +11 %)** from 108.9; at 4× (LUT v2 or tree-verify amortisation) 120 / 128 tok/s. These move to measured only after the routing histogram and L6.

## 8. Work breakdown (when the 5090 frees up)

1. (½ day) routing-histogram hook + capture on the official-benchmark transcript → *c*, tokens-per-expert overlap.
2. (½ day) `g3_e8_decode_bench.py` on the 5090; decision gate on §7.
3. (1–2 days) the six kernel diffs + table builder + flag + L2/L3 harness (`scripts/` or `tests/gpu/`), default off.
4. (1 day) A/B L6, retune `BLOCK_M`, test promotions-off (W2).
5. (later) expert-grouped verify (LUT `BATCH` axis) and LUT v2.
Rollback: flag off (default) restores today's kernels bit-for-bit.
