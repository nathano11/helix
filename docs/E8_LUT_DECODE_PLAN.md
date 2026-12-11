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

## 9. v2b addendum (2026-12-11, after GB10 G5; layout stage after the CPU proof) — supersedes the "v2 = follow-up" remarks above

**Measured (GB10, G5b, 65,536-row matrix, 32 MiB of codes; audit §0c.3).** v2b = one 64-bit gather per code + 2×`dp4a` against int8-quantised activations (per-8-block scale):

| B | Voronoi baseline | v1 (best tile) | v2b (best tile 128) | v2b ÷ v1 | v2b ÷ baseline | v2b max / RMS rel. error vs fp32 |
|---|---|---|---|---|---|---|
| 1 | 2.038 ms | 1.029 ms | 0.626 ms | 1.64× | **3.26×** | 0.35 % / 0.38 % |
| 8 | 16.088 ms | 2.539 ms | 1.307 ms | 1.94× | **12.3×** | 0.45 % / 0.40 % |

Static cost 3.88 instr/weight at tile 128 (7.75 at tile 64; 15.5 at tile 32, where v2b is *slower* than v1: 0.86×). v2a (64-bit gather, fp32) is bit-identical to the baseline decode. Unfused activation quantiser: 0.06 ms (~10 % of v2b at B = 1) — it must fold into the existing blocked-FWHT/rotation kernel (`batched_blocked_fwht`, which already writes `x_rot`); then it adds no launch.

**Modes (replaces the single flag of §3):** `e8_lut_decode ∈ {0, 1, 2}` — `0` = today's Voronoi kernels; `1` = v1/v2a (**bit-exact**: L0–L3 gates, accuracy-free); `2` = v2b dp4a (**not bit-exact**). Mode 2 requires the **KL gate (L4) before it can be enabled anywhere**: mean KL(top-20) < 1e-4, top-1 agreement ≥ 99.9 % on ≥ 2,000 held-out positions, then the official-suite subset (≥ 100 items per suite, |Δaccuracy| ≤ 1.0 pt, McNemar p > 0.3) with temperature 0 token-by-token comparison reported. Expectation (hypothesis): activation noise 0.4 % max-rel is ~100× below the cold tier's own weight-quantisation error (layer-output cosine 0.85–0.94), so KL should be negligible, but that is exactly what the gate checks. Keep mode 1 as the safe fallback and as the reference for L2/L3 in mode 2 tests (compare v2b against v2a, not only against Voronoi).

**Tile / grid requirements (G5b-era text; the production-shape numbers and the final tile guidance are in §9.1 below).**
* v2b needs **tile ≥ 64 rows (≥ 128 preferred)** — at tile 32 Triton replicates the per-row work across the 128 threads (15.5 instr/weight) and the kernel loses to v1. 
* Production expert matrices are only **512 rows (gate/up) and 2,048 rows (down)**, with K = 8 experts on grid axis 1: tile 128 gives **32 / 128 CTAs per launch** (48 SMs on GB10, 170 on the 5090). The 3.26× is therefore an upper bound until G6 reports production-shape speed-ups (runbook `gb10_runbook_g6.md`). If tile 128 under-fills, the fix options are (i) tile 64 (64 / 256 CTAs), (ii) split the 256 K-blocks across CTAs and reduce (2-stage or `atomic_add`), (iii) several experts' rows per CTA, (iv) for tree-verify, put tokens-per-expert on the batch axis (B) as measured (B = 8: 12.3×).
* Register budget: v2b g8 variants reach ~128 regs at B = 8 / tile 128 (ptxas, 0 spills) — watch occupancy; tile 64 uses 72.
* All three modes share the same table (`lut64` = 65,536 × int64 = 512 KiB; mode 1's byte table is a view of it): no additional memory.

**DROPPED stage (measured in G6: no gain, 0.93–1.07×; see §9.1) — coalesced (tile-major) cold-code layout.** G5c: a row-strided read of the codes (lanes one 512-byte row apart) caps at **123–132 GB/s = 0.53 of the 245 GB/s coalesced peak**, independent of load width; v2b at B = 1 only moves ~54 GB/s of codes today, so the cap binds only once decode gets faster (floor 0.258 ms vs 0.137 ms per 32 MiB). The repack is a pure permutation, implemented and proven on the PC in `qwen_learning/e8_code_layout.py` (`repack_tile_major` / `unpack_tile_major` / `tile_major_flat_index`) with `tests/test_e8_coalesced_layout.py`: **bit-exact round trip on 3 real cold tensors from `Qwen4-35B-A3B-E8-IQHQ`** (layer 3 gate, 20 down, 37 up; `[192, rows·bper] uint16`), zero padding because 512 / 2,048 rows and 256 / 64 blocks are multiples of the tile (128) and group (8). Layout: `[row_tile][block_group of 8][row_in_tile][8 codes]` ⇒ each lane owns 16 contiguous bytes, a warp reads 512 contiguous bytes (sector efficiency 1.0 vs 0.5 strided). Integration notes:
1. Do it **once at load** (or at compress time) inside the cold-pool construction that already copies codes into the slot pool; `slot_stride` is unchanged (same element count). Keep **one** copy of the codes: the old row-major copy is dropped.
2. The tile height must equal the kernel's `BLOCK_M`; choose it together with the production tile (64 or 128); the pool records `(tile_m, group)` so kernels and the repack agree.
3. Every consumer of the cold codes must use the new index: the cold GEMV kernels (change `offs_m*bper + v` to `((tile*n_groups + g)*T + r)*8 + c`), the fused gate-up-SiLU kernels, **the prefill/promotion dequant kernel** (`dequant_e8_2bit`), and any cold-decode cache fill. The PLE E8 rows (`ple_e8_2bit`) are a different tensor family — leave them alone.
4. Gate: kernel-level output must be **bit-identical** to the same kernel on the row-major layout (it is a permutation; proven in the interpreter for the LUT kernels, `tm ≡ g8s`). Performance gate = G6(b): ≥ 1.3× at B = 1 (best-over-best), otherwise do not ship the repack.
5. Risk: a half-migrated pool (some kernels reading the old layout) silently produces wrong activations — mitigate with a layout tag in the pool object and an assertion in every launcher; add a one-time self-check at load (decode 4,096 random (row, block) positions through both index formulas).

**Where this leaves the plan (G5-era; superseded by §9.1):** ship order = (1) mode 1 (bit-exact, tile ≥ 64 retune, expect ≈ 2× on the decode kernel) → (2) G6 production-shape numbers decide whether mode 2 is worth its KL gate and which grid fix is needed → (3) layout repack only if G6(b) passes. The projection in the audit (§0c.6: +8–16 % tok/s at cold share 0.25–0.40) remains a projection until the routing histogram and the 5090 runs.

### 9.1 Update after GB10 G6 (production shapes; 2026-12-11) — current guidance, supersedes the ship order above

**Measured (GB10, audit §0d; K = 8 experts per launch from a 192-expert pool, 48 cycled launches per CUDA graph; baseline = the runtime's own `_triton_batched_cold_e8_2bit_gemv_kernel`):**

| kernel (best tile) | gate_up B=1 / 8 | down B=1 / 8 | numerics vs runtime kernel |
|---|---|---|---|
| v1 | 1.55× / 4.69× | 2.11× / 5.61× | ≤ 7.6e-7 rel (fp32 order) |
| v2a | 2.03× / 2.85× | 2.77× / 5.13× | ≤ 7.6e-7 rel |
| v2b (dp4a) | **3.82× / 18.05×** | **3.29× / 16.25×** | ≤ 0.47 % max rel |
| **v2b_g8s (8 codes = 16 B per lane per iteration)** | **4.32× / 20.67×** | **3.46× / 22.46×** | ≤ 0.47 % max rel |

Absolute: gate_up B=1 172.0 µs → 39.8 µs (g8s); down 129.9 → 37.6 µs; per layer (gate + up + down) 473.9 → 117.2 µs. v2b does not derate versus the 65,536-row matrix (0.99–1.22×); v1/v2a derate on gate_up (0.45–0.78×). All LUT kernels read ≈ 2 MiB of codes per launch in 38–48 µs at every B (44–56 GB/s): bytes-in-flight/latency-bound.

**Decisions:**
1. **Preferred v2b variant = `g8s`** (8 consecutive blocks per iteration, 16 B code load per lane): 1.01–1.38× over plain v2b on production shapes (up to 1.66× on the big matrix), same numerics.
2. **Tile guidance.** `g8s`: **tile 32** on production shapes (best in 7 of 8 production cells; tile 64 on the 65,536-row matrix). Plain v2b: tile **128 at B = 1**, 64 at B = 2, **32 at B ≥ 4**. v1/v2a: tile 32–64 (128 occasionally at B ≥ 4). So either one adaptive choice keyed on `(B, rows)` — `g8s` at tile 32 is within 6.8 % of the best g8s tile at every production cell (exactly the best in 7 of 8) and needs no switching — or a single compiled variant. Do **not** use v2b at tile 32 with one block per iteration and B = 1 (slower than v1 in G5b).
3. **Layout repack: removed from the ship order.** Measured 0.93–1.07× (tile-major vs strided, identical outputs, 12 cells; audit §0d.2): the kernels are latency-bound at 44–60 GB/s, far below the 130 GB/s row-strided cap. `qwen_learning/e8_code_layout.py` and its tests stay as a ready option; reconsider only if a later kernel exceeds ≈ 130 GB/s of codes (the "LUT v3" prefetch that was meant to get there measured null, §9.2).
4. **Ship order now:** (1) mode 1 (v1/v2a, bit-exact, ≈ 1.7–2.2× per layer at B = 1) with the L0–L3 gates; (2) mode 2 = `g8s` (v2b numerics) after the KL gate L4; (3) expert-grouped verify (tokens sharing an expert on the batch axis: 6–22× per launch at B = 2–8) — gated by the routing-histogram overlap; (4) ~~LUT v3 (software-pipelined prefetch)~~ — **dropped: measured null in G7 (§9.2)**; the follow-up is amortising the per-launch floor instead (parallel gate/up graph branches, fused gate+up, more experts per launch).
5. **5090 gate (new, cheap):** run `g6_prod_shapes_bench.py` once on the 5090 after the benchmark (≈ 133 s, ≈ 1 GiB; 83 °C peak was seen on GB10) *before* committing to mode 2 — the 4× ratio may not transfer from a 48-SM part to 170 SMs (the Voronoi kernel's throughput scales with SM count, the latency-bound LUT kernels with bytes in flight per SM). Projection (audit §0d.6): +10–18 % tok/s at cold share 0.25–0.40 with g8s if the ratio transfers (+6–13 % at half the ratio); +5–9 % for the bit-exact v1.

### 9.2 Update after GB10 G7 (LUT v3 prefetch; per-launch floor) — 2026-12-11

* **Measured (audit §0e):** software-pipelining the code loads on top of `g8s` (2-stage `pf1`, 3-stage `pf2`; outputs bit-identical, 72/72 checks) gave **1.06–1.07× (gate_up) and 1.02× / 0.91× (down) at B = 1**, 0.88–1.12× over all 8 production cells; the `num_stages = 3` control is 1.00×. Code throughput 54 → 57 GB/s. **LUT v3 is dropped from the ship order** (and from the "follow-up" list of §9).
* **Per-launch floor:** the g8s kernels take **38–49 µs per launch (8 experts, 1,048,576 codes) almost independently of B** (B = 8 ÷ B = 1 = 1.26× gate_up, 1.15× down; the runtime kernel: 6.7–7.6×) and of shape. Consequences for the integration: (a) **tokens-per-expert > 1 is nearly free** — expert-grouped verify (§4) is where the LUT path pays most (22× per launch over the runtime kernel at B = 8); (b) plain B = 1 decode is bounded by the floor × (launches per layer): today gate, up and down are three launches ≈ 117 µs per layer on GB10.
* **Fusion direction (replaces LUT v3) — SUPERSEDED by §9.3 (G8): the floor is mostly the gather, parallel gate ‖ up branches are slower than serial:** amortise the floor by giving each launch more work — (1) capture gate and up as **parallel graph branches** (independent; ≈ 128 CTAs each), (2) a **fused gate+up launch** (two code pools, one grid), (3) the **union of experts of all verify tokens** per launch (K up to 8 × tokens), and only later a persistent gate/up → SiLU·mul → down kernel behind a grid barrier. Gate on G8 (audit §0e.4: table-size sweep, K-scaling, two-branch graph): the floor's cause is unresolved — a gather-throughput bound (≈ 0.86 TB/s of 32-byte L2 sectors per launch, ~75 % of the measured L2 stream) would make K-scaling linear and fusion useless, a latency/ramp floor would make fusion nearly free.
* **5090 caveat:** a floor that does not shrink with B or bytes may not shrink with SM count either; plain B = 1 gains on the 5090 could fall toward 1× while verify (B ≥ 2) gains stay large. The one-off 133 s run of `g6_prod_shapes_bench.py` on the 5090 stays the gate before committing to mode 2 for B = 1.

### 9.3 Update after GB10 G8 (what limits g8s) — 2026-12-11: **the direction is "shrink the gather"**

* **Measured (audit §0f):** the ~40 µs per production launch is mostly the 16-bit table gather. Masking the codes to ≤ 12 bits (a 32 KiB, L1-resident table) takes gate_up B = 1 from 38.0 to 22.6 µs and down from 36.4 to 14.9 µs (**1.68× / 2.44×** in plain Triton); 14 bits (128 KiB) already loses most of the gain. K-scaling is linear (T(16)/T(8) = 1.9; fit 15.1 + 3.52·K µs gate_up, 2.4 + 4.30·K µs down); **gate ‖ up as parallel graph branches is slower than serial** (1.56× one gate at B = 1, 1.98× at B = 8; the layer gets slower) — a shared L2/LSU gather resource. A hand-written SMEM kernel with a 12-bit table reaches 19.7 / 14.1 µs gross (1.93× / 2.58× over g8s-16), 13.9 / 7.0 µs net of the table fill; the fill (5.8–6.2 µs per 32 KiB at 128 threads per CTA) means the kernel must be persistent.
* **Ship order unchanged for v1/v2a/g8s** (the gates of §5/§9.1 stand). **New stage after g8s: exact SMEM/L1-resident decode of the 16-bit codebook** — audit §0g: a block-product factorisation of the codebook (1,004 distinct 4-vector halves, 158 groups of left halves with identical right-half sets) decodes all 65,536 codes **bit-exactly** from **42,978 B** of tables (32,243 B with 10-bit lists) after a fixed bijective renumbering of the 16-bit codes (no extra stored bits); module `qwen_learning/e8_factored_decode.py`, tests `tests/test_e8_factored_decode.py` (also 226 M real cold codes of layers 0–2). Cost estimate [D]: ≈ 32 ALU + 5 SMEM loads per code (+ ≈ 4.6 instr/weight). **Falsifier G9** (audit §0g.4): ≥ 1.3× over g8s at B = 1 on both shapes, else drop.
* **Integration notes for the renumbering:** apply the permutation (128 KB table) once at checkpoint-compile or load time; keep the old numbering for everything that reads a code as eight 2-bit digits (healers, flip proposals); the checkpoint bytes do not change. Fusion (gate+up in one launch, more experts per launch) moves behind this stage and should be re-tested once the gather is small.
* **Ideal bound [D]:** with a ≤ 12-bit-equivalent gather the layer (gate + up + down, B = 1) would be 60.1 µs instead of 112.4 µs (1.87×); on the 5090 token model that is +12 % / +21 % tok/s at cold share 0.25 / 0.40 (g8s-16: +10 % / +18 %) *if the GB10 ratio transfers* — the 5090 run of `g6_prod_shapes_bench.py` is still the gate.

### 9.4 Update after GB10 G9-lite (factored decode on the GPU) — 2026-12-11: **the factored decode becomes the preferred exact path (pending G9)**

* **Measured (audit §0h):** the factored decode of §9.3 is **GPU-exact** (0 mismatching codes on all 65,536 codes and on 2 × 4,194,304 random codes; sm_121, tables in global memory) and, decode-only (no dot, uniform random codes, 2^25 codes per launch), runs at **116.6–121.9 Gcodes/s versus 35.3 for the 16-bit gather (3.45×)**, 95 % of the 12-bit-masked control (127–128) and 93 % of the code-streaming ceiling (126–131). A 43 KB table in plain global memory is enough; **hand-written SMEM staging is no longer part of the plan.**
* **Ship order (supersedes §9.1 items 2–3 once G9 passes):** (1) mode 1 (v1/v2a, bit-exact) with the L0–L3 gates; (2) **mode 2 = `g8s` math with the factored decode instead of the 16-bit gather** (same int8 `dp4a` numerics as g8s, bit-identical outputs; KL gate L4 unchanged); (3) expert-grouped verify; (4) fusion re-tests. If G9 fails, mode 2 stays `g8s` with the 16-bit table.
* **What is still open:** the full kernel with the dot (G8's 12-bit control bounds the gain at 1.68× / 2.44× over g8s-16, not 3.4×; the decode adds ≈ 44 PTX instructions per code to g8s's ≈ 29, which may compete for issue slots); B = 2…8; the 5090. **Gate: G9** (`gb10_runbook_g9.md`): `g8s-factored` ≥ 1.4× over g8s at B = 1 on both production shapes with outputs bit-identical to g8s on the same logical codes.
* **Integration prerequisites (unchanged from §9.3):** the 128 KB renumbering permutation applied once at compile/load; a new checkpoint tensor or an `fd1` flag; digit-based consumers keep the old numbering; tables (42,978 B, built from the numpy module or shipped) are shared by all experts and layers.

### 9.5 Ship recommendation after GB10 G9 (factored decode in the dot kernel) — 2026-12-11

* **Measured (audit §0i):** `g8f` (g8s with the exact factored decode on renumbered codes, 42,978 B of tables in global memory) is **bit-identical to g8s** (24 cell/tile checks + the all-65,536-codes case) and **WORTH_IT, not a pass of the 1.4× bar**: over g8s 1.24× (gate_up) / 1.69× (down) at B = 1, 1.11× / 1.58× at B = 2, 0.99× / 1.25× at B = 4, 1.00× / 1.17× at B = 8 (per layer 1.36× / 1.23× / 1.06× / 1.05×); over the runtime cold kernel 4.5× / 5.9× at B = 1 and 19.7× / 25.2× at B = 8 (per layer 4.84× at B = 1, 21.3× at B = 8). It captures 45 % / 65 % of the 12-bit control's gain at B = 1. Tile 32 is the right tile (tile 128 loses: 0.68×).
* **Recommended order (supersedes §9.4's "preferred path pending G9"):** (1) **mode 1 = v1/v2a** (bit-exact fp, ≤ 7.6e-7 vs the runtime kernel, no KL gate; ≈ 1.7–2.2× per layer at B = 1, ≈ 3.4–5.0× at B = 8) with the L0–L3 gates — unchanged; (2) **mode 2 = `g8s`** (int8 `dp4a`, 16-bit table, tile 32; ≤ 0.48 % max relative error, **KL gate L4 mandatory**; 3.6× per layer at B = 1, 20× at B = 8) — the simple first int8 step, no renumbering; (3) **mode 2b = `g8f`** as a flag-gated upgrade of mode 2 **only after** (a) the 5090 run of the g8f/g8s bench confirms ≥ 1.2× at B = 1 on both shapes (the GB10 gain is 1.24× / 1.69×; L1/SMEM/L2 differ on the 5090), and (b) the renumbering is in the checkpoint-compile/load path. Both modes produce identical outputs, so switching between them needs no extra quality gate.
* **No per-shape/per-B dispatch:** `g8f` is ≥ 0.988× of `g8s` in every one of the 8 cells (worst: gate_up B = 4), so "g8f everywhere" costs ≤ 1.2 % against an ideal dispatch (≈ 1 % per layer at B = 4). If a dispatch is ever wanted, `g8s` runs on the *renumbered* codes with a permuted 16-bit table (`lut16_new[c] = lut[inv_perm[c]]`), so no second copy of the codes is needed.
* **What the gain is worth:** token-level (PROJECTION, §0d.6 model, this run's per-layer ratios): plain decode at cold share 0.25 / 0.40: g8s +9.8 % / +16.7 %, g8f +10.9 % / +18.7 % — **g8f adds ≈ 1–2 points over g8s**; for verify batches (B ≥ 4) it adds ≤ 6 % per layer. So g8f is a secondary optimisation; the large wins are mode 1/2 versus the runtime kernel and expert-grouped verify.
* **Next GB10 round (not yet run; audit §0i.4):** L2 trim the decode (target ≥ 1.4× on gate_up at B = 1; discriminators: 8 warps, tile 16) and L4 exact-fp `v1f` (factored decode in the bit-exact path, ≥ 1.3× over v1 at B = 1). If L2 reaches the bar, mode 2b becomes the default int8 kernel.
* **Prerequisites unchanged:** routing histogram (cold share, tokens per expert), KL gate L4, bench on the 5090 (the benchmark must be finished), renumbering permutation (128 KB) applied at compile/load with digit-based consumers kept on the old numbering.
