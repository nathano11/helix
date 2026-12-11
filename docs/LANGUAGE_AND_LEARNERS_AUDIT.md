# HELIX / SIGIL / HLX / TAURUS — languages, compilers and learners audit

**Date:** 2026-12-10/11 · **Author:** Sonnet audit lead (subagents: 3 Haiku juniors; local-model interns tried, unusable — see §7) · **Mode:** compile-only. `CUDA_VISIBLE_DEVICES=-1` for every Python process; no GPU kernel was launched on the PC or the Spark; no live-service traffic; no git writes.
**Regenerate the measurements:** `python -B scripts/sigil_codegen_audit.py --section all --out <dir>` (new script, stdlib + repo modules; Triton part auto-respawns in `~\.venvs\helix-blackwell`). Raw artifacts from this run: `C:\Users\natha\AppData\Local\Temp\opencode\` (`audit_full\sigil_codegen_audit.json`, `ptx_superopt_results.json`, `evolve_roofline.json`, `proto_e8_results.json`, `lut_build_cpu.json`, `learner_test_results.md`, `emitter_inventory.md`, `learner_inventory.md`, `gb10_runbook.md`, `gb10_pack\`).

Every claim is tagged **[M] measured** (a command I ran, output seen), **[D] derived** (arithmetic on measured/config numbers; assumptions stated), or **[H] hypothesis** (not measured; the falsifiable experiment is given).

## 0. Executive summary

1. **SIGIL is not (yet) a compiler; it is a template selector + sealed packaging format.** 14 different op chains compile to **5** distinct PTX bodies; 8 completely different chains (`*>*>*`, `@>@>@`, `$>$>$`, `^>^>^`, `~8>*>%z`, `*>%z`, `@>*`, `?k>s*>*>+`) compile to the byte-identical kernel [M]. The "any chain without `|` fuses into one persistent megakernel" guarantee is not implemented: `|` is not an opcode, and the generic fallback emits a fixed elementwise template that ignores the chain [M]. The E-graph "optimizer" bridge (`optimize_sigil_with_egraph`, 7 peephole rules, no e-graph) is not called by the compile path [M]. `native/taurus_sgl.c` executes three prebuilt kernels from a `.sgb`, it does not interpret op chains [M/read]. The three "SIGIL kernel programs" the handoff calls "sealed" (`mtp_draft_step`, `bnb_lmhead_sampler`, `taurus_kv_dma_pager`) are SHA-256-hashed *text*; the runtime parser rejects all three [M].
2. **The ecosystem has 7 program IRs, 3 e-graph implementations, ≥4 rewrite-rule registries, 43 PTX-emitter files (6.3 MB) and 2 ptxas discoverers**; only ptxas/driver glue is shared; there is no shared PTX builder, which is why load widths, packing and arch handling are inconsistent (§A.1).
3. **Codegen quality [M, static]:** all 72 distinct emitter kernels assemble for `sm_120a` and `sm_121a` with **0 spills** (144/144). But: `sm_120a` and `sm_121a` code is **identical** (regs, instruction count) in all 72 — "dual-silicon" specialisation is cosmetic; **0** kernels use packed `f16x2/bf16x2` math (10,293 scalar fp32 math instrs vs 0 packed); **0** use `ld.global.nc`; 21 % of all static global loads are ≤ 2 B and only 12 % are ≥ 16 B (the grouped MoE kernels: 51–56 % narrow, 1–4 wide loads out of 83–125).
4. **The live E8 2-bit GEMV (Triton, the decode hot spot for cold experts) costs ≈ 152 PTX instructions per weight** vs a budget of ≈ 7.3 to sit at the HBM roofline — ≈ 21× over; an exact 65 536 × 8 int8 LUT decode (verified bit-exact against the repo kernel in the Triton CPU interpreter) cuts the static loop cost to 23 (B = 1) → 9.9 instr/weight/token (B = 8) [M static; runtime effect = H]. The live kernel also re-decodes every weight once per speculative token (grid axis `pid_b`) [M by reading].
5. **Whole-token roofline [D]:** from `config.json` + manifest, active bytes/token ≈ 2.2–2.9 GB (non-expert weights — attention, shared expert, lm_head — are 66–88 % of that, routed experts only 12–34 %). At 1.79 TB/s that is 1.2–1.6 ms/token (620–850 tok/s); measured live decode is 108.9 tok/s (9.2 ms) ⇒ **13–18 % of the memory roofline**. The gap is *not* explained by Python (≈ few % [H]) or by schedule tuning (§A.5); it is decode ALU + launch/sync structure [H until profiled].
6. **The "self-optimising" CPU learner modes are circular [M].** `ptxas_roofline` (HLX supercompiler) and the PTX superoptimiser's analytical mode rank schedules with hand-typed efficiency tables (`vec_eff {1:.62,2:.84,4:1.0}`, `cop_eff`, `l2_eff` …); the only real measurement fed in is the register count. Running them tonight gave "speedups" of 1.09–3.42× that are the tables' priors; the real ptxas metrics of the winners are 2.0–7.0× **more** PTX instructions and 1.14–1.7× more registers than baseline (0 spills). Evidence the model matches silicon: none. A GB10 falsification run (G2) is in the runbook.
7. **Learners:** 33/33 learner/compiler test files pass (412 passed, 15 skipped, 0 failed; I re-ran 4 files: 38 passed/4 skipped, identical) [M], but tests encode template behaviour, not performance. Of 32 learner modules inventoried, only 7 have a MEASURED_REAL objective (and 3 of those need a GPU by default); 3 have no production importer; the combo/chain/strategy learners optimise *dispatch ordering*, never kernels or weights.
8. **Top bets** (§C): (1) LUT / batch-amortised E8 decode; (2) re-quantise the non-expert 66–88 % of bytes; (3) replace the hand roofline with a **measured** cost model (data set = GB10 run G4); (4) token loop *inside* one CUDA graph (conditional WHILE node) + persistent layer megakernel; (5) one IR (SIGIL as surface syntax over HLX v5) so a single codegen carries the above.
9. **GB10 overnight runbook is ready:** `C:\Users\natha\AppData\Local\Temp\opencode\gb10_runbook.md` (+ pack `gb10_pack\`): G1 bandwidth/launch calibration, G2 model-vs-silicon falsification, G3 E8 Voronoi-vs-LUT, G4 cost-model dataset; ≈ 1 h 45 min GPU, memory watchdog at MemAvailable < 8 GiB.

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
| 2 | E8 2-bit Voronoi decode ALU-bound: 152 instr/weight vs 7.3 budget; plus re-decode per speculative token | §A.4 | cold-tier GEMV 2–6× faster (LUT + amortise); tok/s gain = fraction of routed activations on cold tier × that — **unknown without expert-usage histograms**; plausible +5–25 % | M static / H runtime |
| 3 | Non-expert weights = 66–88 % of bytes/token at 8-bit (attention 1.28 B, lm_head 0.51 B, shared 0.13 B) | §A.5 | 8→~3 bit on these = −1.1–1.5 GB/token ≈ 1.8–2.2× fewer bytes (IQ risk) | D / H |
| 4 | Unpruned lm_head traffic 0.51 GB (≈ 17–23 % of bytes) when `precond_lmhead_bnb` not active; MTP head extracted but drafter unwired (P0 in handoff) | handoff §3 + grep | +20 % bytes; MTP ×1.5–2.5 tokens/step | D / H |
| 5 | MoE kernels dominated by ≤ 2 B loads (56 %/51 % of static loads), 1–4 16 B loads | §A.4 | MoE is the largest byte stream when experts are cold/warm; 1.2–2× on those kernels if bandwidth-limited | M static / H |
| 6 | Zero packed f16x2/bf16x2 math, 2,762 cvt vs 10,293 fp32 ops: dequant→fp32 per element | §A.4 | matters only where ALU-bound (#2); 1.3–1.8× on dequant epilogues | M static / H |
| 7 | `sm_120a` ≡ `sm_121a` codegen: no GB10-specific schedule although the Spark has 6.6× less bandwidth, 3.5× fewer SMs | §A.4 | tile/occupancy re-tune on GB10: 1.1–1.5× (llama-server replacement target) | M / H |
| 8 | CPU "learner" modes are circular (hand efficiency tables); tuned fixtures < 8 MB are L2-resident | §B.3 | schedule search results may *regress* real DRAM-bound latency; we do not know | M (circularity), H (regress) |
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
| G1 | GB10 tonight (10 min) | stream-read GB/s by load width/qualifier at 8/64/512 MiB; empty-launch cost | calibrates every roofline in this doc; quantifies #5 and the launch-overhead bet | trivial | 16 B loads ≥ 1.5× 4 B at 512 MiB (else vectorisation claim dies); best ≥ 0.75× 273 GB/s; empty launch ≥ 2 µs (else megakernel bet is weak) |
| G2 | GB10 tonight (30 min) | repo's own superoptimiser in `mode=cuda`, DRAM-sized shapes, measured vs analytic | tells us whether any CPU-mode learner output can be trusted; yields real winners | ~0.4 GiB | per kernel ρ(measured, analytic) ≥ 0.7 and model pick within 10 % of best measured; **expected: fails** |
| G3 | GB10 tonight (15 min) | Voronoi vs int8-LUT E8 GEMV for B = 1..8 on 32 MiB codes | confirms/kills the #2 bet before any production change | ~40 MiB | parity ok; LUT ≥ 2× at B=1, ≥ 3× at B=8; baseline already ≥ 0.6× DDR peak ⇒ hypothesis falsified |
| G4 | GB10 tonight (50 min) | ≥ 600 measured (genome → latency) samples | training set for a measured cost model (Bet 3) | same as G2 | offline fit gives held-out ρ ≥ analytic ρ + 0.15 |
| P1 | 5090 after benchmark | `blackwell_profile_guided_cubin_autotuner` (GP-EI/CMA-ES) live on grouped MoE + deltanet kernels at real shapes | real-silicon schedules for the byte-dominant kernels | 1–2 h, VRAM < 1 GiB | ≥ 1.15× median over default on ≥ 2 kernels with FP64 parity |
| P2 | 5090 after benchmark | graph-node census + per-node timing of one live decode step (`profile_decode_ops` + CUPTI/graph node timestamps) | converts "13–18 % of roofline" into a ms/layer breakdown; picks the next bet with data | 30 min, needs server paused | top-5 kernels explain ≥ 70 % of the 9.2 ms; launch gaps measured |
| P3 | 5090 after benchmark | `meta_iq_evolver` with **real Fisher sensitivities** on attention/lm_head/shared weights | feeds Bet 2 (which 8-bit tensors can go to 2–3 bit) | 2–4 h | allocation with ≤ 1.5 GB/token and held-out KL within the current E8 model's KL |

---

## Part C — Innovation (ranked)

Ranking by (expected gain × confidence) / (effort × risk). "First experiment" is the cheapest falsifier; where it fits tonight it is in the GB10 runbook.

| rank | bet | expected gain | effort | risk | first falsifiable experiment | status |
|---|---|---|---|---|---|---|
| 1 | **E8 decode → LUT + batch-amortised decode** (65 536×8 int4/int8 table in L2/L1, decode once, FMA across the B speculative tokens; `#`-pin the table) | cold-tier GEMV 2–6× (static 152→23→9.9 instr/w); end-to-end +5–25 % [H] | 2–3 days (Triton first, then PTX) | low: exact (bit-identical decode); table 256–512 KiB | **G3** (GB10): LUT ≥ 2× (B=1), ≥ 3× (B=8), parity ok | static + CPU parity **measured**; GPU **pending G3** |
| 2 | **Re-quantise the non-expert 66–88 % of bytes** (attention q/k/v/o, shared expert, lm_head) with E8/NVFP4 + LUT decode, bit budget by a *measured-sensitivity* MCKP (`meta_iq_evolver` with real Fisher) | bytes/token 2.5 → ~1.0–1.3 GB ⇒ up to 1.9–2.4× on the roofline | 1–2 weeks (needs calibration data; compression manifest used *synthetic Gaussian* calibration, `cold_swiglu_oos_min_cosine = 0.85`, `min_layer_output_cosine = 0.94`) | **IQ risk, high** | per-tensor output-cosine + held-out KL vs current 8-bit on a real-text calibration set (P3) | H |
| 3 | **Measured cost model replaces hand roofline** (G4 dataset → ridge/GBDT on genome + ptxas regs + static instrs/byte; use as the e-graph extraction cost and the schedule-search objective; online RLS refresh from live timings) | turns every learner from circular to calibrated; unknown real gain on schedules (G2 tells us how wrong the model is) | 1 week | low | held-out ρ ≥ analytic + 0.15 (G4 → offline fit) | H; data collection in runbook |
| 4 | **Token loop inside the CUDA graph**: conditional WHILE node (CUDA ≥ 12.4) + device-side sampling/stop check + persistent per-layer megakernel / PDL chain; zero D2H per token for K tokens | removes ≥ 1 sync/token + launch gaps; 5–25 % [H] (G1 gives µs/launch) | 2–4 weeks | medium (graph/driver features, Windows WDDM) | micro-bench: 1,000-node graph with vs without a 100-iteration conditional loop; compare µs/iter to G1 launch cost | H |
| 5 | **One IR**: SIGIL becomes the *surface syntax + sealed container* of HLX v5 (one-char aliases for HLX ops; `.sgb` carries IR + per-arch cubins), one e-graph, one emitter DSL (typed PTX builder that makes vector width/cache qualifier/packed math explicit); retire IRs #4–#8 | −30–60 kLOC; each new kernel is 1 definition; fusion becomes real (HLX-IR already has parity-checked rules) | 4–8 weeks | medium | port the 3 smallest templates (`resid_rmsnorm`, `fp8_gemv`, `swiglu_lut2`) to the builder; require byte-identical or better ptxas stats and parity | H |
| 6 | **Specialise on real expert-usage histograms**: tier assignment (hero/warm/cold) and *inlined* per-expert-group constants from logged routing counts; promote/demote nightly; the 3-tier split is currently static (`top_m_hero 16, warm 48`) | tok/s ∝ fraction of activations that hit the cold ALU path (#2); bytes ↓ | 1 week + logging | low | log routing top-8 per layer for the full official benchmark transcript (post-run) → histogram: fraction of activations in cold tier, hot-set coverage vs `top_m` | H (needs benchmark traces) |
| 7 | **Wild: activation-side LUT (T-MAC style) for the linear part of E8** — `w = k·G − 4Φ(…)`: `k·G·x = k·(Gᵀx)`: precompute `x' = Gᵀx` once per token (shared by all rows), build 256-entry partial-sum tables per 4-coord group; only the Voronoi correction needs the 64 K weight-side LUT | decode becomes 2 table gathers + 1 add per 8 weights; could beat bandwidth-bound dequant entirely | 3 weeks | medium–high (numerics of split) | CPU numpy: verify `k·x'` decomposition reproduces the repo kernel to 1e-5, count lookups/weight | H |
| 8 | **Wild: expert deltas** — store `W_e − W̄_layer` (shared basis already exists: `stack_shared_basis=True`, OT alignment) and E8-quantise the residual at 1 bit; hot experts reconstructed by LUT ⊕ shared | −30–50 % expert bytes (cold/warm) | 2 weeks research | high (IQ) | offline: residual energy ratio and 1-bit E8 SQNR on 3 layers | H |
| 9 | **Skip stages**: (a) router-confidence top-k adaptation (top-8 → top-4 when top-4 mass ≥ 0.9); (b) conformal early-exit on the 30 DeltaNet layers; (c) drop the `hc_count=4` hyper-connection streams for easy tokens | −25–40 % bytes on easy tokens | 1–2 weeks each | IQ risk, needs calibration | measure on held-out text: fraction of tokens with top-4 mass ≥ 0.9 and KL if truncated | H |
| 10 | **Wild: arch-specialised, learner-built kernel *families* per silicon** (GB10 vs 5090): the same IR lowered with different tile/prefetch/occupancy from a measured cost model; plus a GB10 persistent kernel that keeps the 24 MB L2 resident with the LUT + KV | GB10 serving 1.2–1.5× | 2–3 weeks | low | G2/G4-derived per-silicon winners differ and beat each other's on the other chip | H |
| 11 | **Wild (low rank for now): own SASS assembler** (handoff C.2) — ptxas already yields 0 spills and 20–446 ms builds; the measurable losses are algorithmic (#1–#3), SASS encodings for sm_120/121 are undocumented | unclear | months | very high | first compare ptxas SASS instruction count vs PTX on the E8 kernel (needs `cuobjdump`; unavailable here) | not recommended before #1–#4 |

### What to do next (sequence)

1. **Tonight:** hand `gb10_runbook.md` to the Spark-ops lead (G1 → G2 → G3 → G4).
2. **When the benchmark finishes (5090 free):** P2 (graph census + per-node timings) — it decides between Bets 1, 4 and 6.
3. Fix the learner objective ([B.2](#b2-what-i-deployed-now-cpuptxas-only--12-s-each)): add static instr/byte + DRAM fixtures; mark analytic runs `speedup_x: null`.
4. Stop advertising: SIGIL op-chain fusion, `|` barrier, "sealed MTP/lm_head kernels" — until a template-free lowering exists. Make `compile_sigil_to_ptx` **raise** on chains with no matching template instead of returning the generic kernel (1-line change, prevents silent wrong semantics).

---

## 7. Who did what and how I verified it

* **Haiku #1 (tests):** ran 33 learner/language test files serially (CPU only). *Verification:* I re-ran 4 of them (38 pass/4 skip identical; skip reasons: live CUDA, scipy absent). Result file `learner_test_results.md`.
* **Haiku #2 (AST emitter inventory):** 43 emitter files, engine-import/ptxas-duplication tables, IR class lists. *Verification:* my own sweep found the same 33 emitter modules/72 kernels; its ptxas-duplicate finding (`sigil_lang_runtime`) matches source I read; I corrected its "feature counts" use (literal substring counts include Python/comments — I used compiled-PTX counts instead).
* **Haiku #3 (learner inventory):** 32 modules. *Verification:* I read `estimate_blackwell_analytical_latency_us`, `_analytical_roofline_latency_us`, `evolve_recipe`, and the superopt fixtures myself (the ANALYTIC/MIXED verdicts hold); several UNCLEAR entries were left UNCLEAR.
* **Local-model interns:** 3 requests (`--intern`, brainstorm prompts) all returned empty (`stop_reason=max_tokens`: the thinking model spends the whole 1,024/2,048-token budget reasoning). Nothing from interns is used; recommend ≥ 4,096 tokens or `--show-thinking` for future use.
* **Limits:** PTX-level only (no SASS); no GPU timing anywhere on the PC; GB10 pack validated only by ptxas (G1 PTX ×8 for sm_90/120a/121a), CPU interpreter (G3 parity) and analytic dry-run (G2); the ctypes launch code in G1 and all CUDA timing paths are **unexecuted** until the Spark run.
