# IQ-loss lab: partial handoff (Sonnet dev lead, 2026-12-11)

Status: **forensics DONE (one open item), meter IN-PROGRESS (design only, no code), bake-off NOT-STARTED, Inkling recompression NOT-STARTED.**
Tags: **[M]** I read or ran it, **[J]** a Haiku junior produced it (not re-checked by me), **[H]** hypothesis, **UNVERIFIED** = no source opened.
All work was CPU-only, read-only. **No repo file other than this doc was created or edited.** Scratch is in `C:\Users\natha\AppData\Local\Temp\opencode\iqlab\`.

## 1. Forensics: how `state/compressed/Qwen4-35B-A3B-E8-IQHQ` was made

* **[M] Producer:** `scripts/stream_compress_hf_model.py` v2.7.2 (the file's last commit is `6f48565`, 12-10 04:05). Shards were written 12-10 06:09-06:14 and `elapsed_ms` = 7,359,028 (2.04 h), so the run started ~04:10. The exact command line is **not in the repo, docs or notebook** (UNVERIFIED). The flags below are reconstructed from `helix_compression_manifest.json['config']`.
* **[M] What the manifest says was ON:** `cold_codec=e8_2bit` (2.0425 bpw), `warm_codec=nvfp4_lorc` (rank-16 low-rank "tower"), hero 16 / warm 48 / cold 192 experts per layer, `stack_shared_basis`, `ot_align` (streaming_hungarian, 0.2 % variance reduction), `voronoi_heal` (zero_byte, 2 passes, turbo CUDA).
* **[M] What was OFF:** `iq_hq=False`, `safe_iq_preset=False`, `use_ldlq=None` (manifest `uses_ldlq=False`), `use_full_hessian=False`, `error_feedback=False` (no cascade, `cascade_final_heldout_*` = null), `cal_tokens=256`, `heldout_eval_tokens=64`.
* **The "IQHQ" directory name does not match the `iq_hq` flag.** The run used none of the "IQ-HQ" machinery (LDLQ, error-feedback cascade, safe preset). `--iq-hq` exists in the CLI (`stream_compress_hf_model.py:8324-8352` turns on ot_align, error feedback, ple_e8_2bit and the LDLQ guard).
* **[M] Calibration is synthetic, never real text.** Real activations enter only through the **Python-API argument** `calibration_activations` (`:8278`, `:8531`); it is not in the CLI parser, so it needs a wrapper script. If supplied it is one matrix shared by all layers.
* **[J, late correction] The probes were not iid Gaussian.** The manifest label `synthetic_gaussian_clamped` is misleading: it is set only from `max_col_scale_ratio` (`:9112-9116`). With `voronoi_heal` on and no external data, probes (256×2048 cal, 64×2048 eval) are sampled from the covariance of `embed_tokens` (`_extract_embedding_subspace_factor` / `_sample_subspace_probes`, `:8548-8549`, `:5211-5261`). That is the input-embedding subspace, not the per-layer hidden-state distribution (no outlier channels, no depth propagation). Source embed dtype UNVERIFIED. Full report: `...\iqlab\J1_layer_pipeline.md`.
* **[J] Cold expert representation:** shared NVFP4 mean + shared rank-16 U/V + per-expert diagonal core + **E8-2bit residual**, quantised by plain weight-space MSE (no Hessian, `use_ldlq=False` hard-coded at `:2101`). Hero and warm are the same codec (activation-weighted SVD tower + NVFP4 residual; `warm_tower_rank` is unused there). `--cold-e8-mode e8_1p6bit`, `--ldlq`, `--max-col-scale-ratio` are inert for this config.
* **[J] Healer:** objective = match original expert SwiGLU outputs on the probes, with a per-expert gate and a layer gate on the 64 eval probes, rollback on failure (`:6263-6296`). 11/40 layers rolled back (`heldout_oos_not_improved`). The +0.00024 gain is selection-biased (gate and metric use the same 64 probes). No PPL or task measurement exists (`ppl_ratio` null).
* **[J] Off knobs with a CLI flag:** `--error-feedback` (+gain/ridge), `--full-hessian`, `--cal-tokens`, `--heldout-eval-tokens`, `--cold-shared-rank`, `--cold-core-mode tucker`, `--cold-codec e8_tans_ldlq`, `--voronoi-heal-passes`, `--iq-hq`.
* **[M] Manifest quality numbers (all measured on synthetic probes, not real text):**
  * cold weight-space cosine 0.948 (min 0.9478);
  * cold SwiGLU out-of-sample cosine min **0.851** (layer 0: 0.877);
  * min layer-output cosine 0.9428;
  * hero/warm cosines ≥ 0.999;
  * Voronoi heal: oos cos 0.960536 → 0.960776 (**+0.00024**), 1.49 M flips accepted, 11 layers rolled back.
* **[J] Byte inventory** (`J2_tensor_inventory.md`, safetensors headers only; payload 32.42 GB, plus lm_head 0.51 GB as a separate `.hlx_lmhead` file):

  | category | share of bytes |
  |---|---|
  | warm low-rank BF16 `lr_a/lr_b` | 23.3 % |
  | cold E8 codes + row scales | 18.8 % |
  | PLE | 16.9 % |
  | warm NVFP4 | 10.5 % |
  | hero low-rank BF16 | 7.8 % |
  | DeltaNet linear-attn | 6.0 % |
  | hero NVFP4 | 3.5 % |
  | lm_head BF16 | 3.1 % |
  | embeddings BF16 | 3.1 % |
  | MTP | 2.8 % |

  Router gates are BF16. Attention, DeltaNet and shared-expert tensors are stored as NVFP4 + BF16 low-rank ("hero" path, cos ≥ 0.999). The cold tier is only 19 % of bytes but 75 % of experts.
* **[J] Config vs tensors mismatch:** the manifest says low-rank "tower" rank 16, but the stored `lr_a/lr_b` factors are rank **256** BF16 (`[256,512]`). Hero and warm are NVFP4 (~4.5 bpw) **plus** ~10 bpw of BF16 low-rank, ≈14.5 bpw per hero/warm expert, so ~31 % of the file buys 64 of 256 experts. This is a big bits-reallocation target for the bake-off. The cold tier is exactly 2.0 bpw codes (+ ~0.04 for scales and shared basis). Layer 1 is 6 GB because it holds the PLE n-gram table. `signs_bits` layout UNVERIFIED.
* **Open items (UNVERIFIED, J1 §8):** source embed dtype, healer internals (does it read `heal_mode`), exact cold bpw composition, `backbone_matrices` counts, role of `lm_head_rtx5090_sm120a.hlx_lmhead`. J1 findings were not re-checked by me beyond the manifest.
* **[J] The old sibling** `Qwen4-35B-A3B-E8` was v2.2.0, `e8_tans_ldlq`, `cal_tokens=16`, so even older.

### Ranked IQ-loss suspects (Qwen4 IQHQ)
1. **Cold tier at 2.04 bpw with a weight-space MSE objective and no activation weighting** [M for the config, H for the cause]. Cold SwiGLU cosine is 0.85-0.88 even on synthetic probes. A 0.85 expert output is a large error on any expert that gets traffic. Expected to dominate the GPQA gap (72.7 % vs a 86.9 % card number, not like-for-like).
2. **Calibration probes come from the embedding subspace, not real hidden states** [M/J]. Real activations have massive outlier channels and depth-dependent anisotropy. The healer and its accept gates optimise the wrong distribution; its gain (+0.00024, selection-biased) shows it was effectively inert.
3. **No error compensation** [M]: LDLQ off, error-feedback cascade off. Per-layer errors are not corrected downstream.
4. **No usage awareness** [M]: hero/warm/cold sets were chosen before any routing histogram (tier sizes 16/48/192 are fixed). If hot experts sit in the cold tier, loss is amplified. The 5090 lab histogram settles it.
5. **PLE at ~2.1 bpw, cos ≥ 0.9496** [M] (16.9 % of bytes). It is a dense per-token path, so loss applies to every token.
6. **Fail-closed gates are loose:** cold cosine floor 0.935, layer output 0.935 (config). The gate passed at 0.943.
7. Untested: RTN-style NVFP4 error on warm/hero is small (0.999) and unlikely to matter.

## 2. Inkling-2-Mini facts (target of the final recompression) [M unless noted]
* Weights are **already on the PC:** `C:\code\Inkling\model` (19.5 GB, one safetensors + `mtp.safetensors`).
* Arch `inkling2_loop`: 24 layers, hidden 2304, **128 routed experts, top-8, no shared expert**, expert intermediate 1152, 20 local + 4 global attention layers, vocab 201,024.
* **Looped core: layers 6-18 run 3 passes** (`loop_config`), so the same weights are applied 3×. Quantisation error compounds across passes, so the core deserves more bits. This is a wild bet, **[H]**.
* **The source is not BF16.** The experts are NVFP4 (`weight_block_shape [1,16]`, e4m3 block scales, per-expert `w13_weight_amax`, `outer_scale_denominator` = 2688 = 6×448). Four tensors (`quant_config`) are MXFP8. Attention, gate, embed and unembed are BF16. There is no higher-precision reference. The **dequantised NVFP4 is the reference**, and E8 recompression starts from a 16-level grid. Exact dequant formula **UNVERIFIED**: probably `fp4 × s_e4m3 × amax/2688`. Check that block maxima reproduce `amax`.
* Spark has the same model (HANDOFF says "downloading"). No Inkling forward pass or activations exist anywhere yet.

## 3. The IQ-loss meter (design only; **no code written**)
Proposed new files: `scripts/iq_loss_meter.py`, `tests/test_iq_loss_meter.py` (stdlib + torch, CPU).
* **(a) Per-layer, real activations.** Inputs: a reference weight source (BF16 safetensors, or the Inkling dequant), a candidate source (the compressed dir, decoded via the repo's existing loaders, e.g. `PackedE8Weight` / `ActivationWeightedE8Compressor.dequantize` in `qwen_learning/e8_lattice_compressor.py:1045-1467`), and activations X per layer from `state/calib/qwen4_2026-12-11/` (the 5090 lab; format not seen). For each expert: relative MSE and cosine of `down(silu(gate x) * up x)` over the tokens routed to it. Aggregate with routing-frequency weights, per layer, plus a router-weighted layer-output error. Output JSON, one row per (layer, expert, tier).
* **(b) End-to-end:** `scripts/backend_parity.py` with logprobs. Reference is Spark llama-server Q8_K_XL via `127.0.0.1:18091` (one request at a time, the UI shares it). Candidate is `:8000` only after the benchmark and the 5090 lab finish. Report top-1 agreement and KL over ≥ 20 fixed prompts.
* **(c) Final gate:** GPQA-50 + MATH-100, greedy, fixed prompts, run through the existing official runner after `:8000` is free.
* Tests: synthetic tensors; identity gives error 0 and cosine 1; a known perturbation gives the analytic relative error; routing weights sum to 1.

## 4. Exact BF16 request for Spark-ops
The PC has **no BF16 Qwen4**. The HF cache `models--unsloth--Qwen4-35B-A3B` is a stub (config + index only, 0 weight bytes). Please copy from `/home/nollspark/models/Qwen4-35B-A3B-HF` (read-only copy, ~1.7 GB BF16 per MoE layer by manifest `orig_bf16_bytes` for layer 0):
* **Layers 3 (full attention), 20 and 37 (linear attention): all 256 experts (gate/up/down) + router `mlp.gate` + attention/DeltaNet projections + shared expert + norms.** About 5.1 GB total (3 × ~1.7 GB).
* Minimum fallback: layer 20 only (~1.7 GB); that is enough for the cold-tier bake-off.
* Also the safetensors index and `config.json`. Target dir: `C:\code\HELIX-v0.3\state\iq_lab_bf16\` (new; I did not create it). Verify with sha256 on the Spark and the PC.

## 5. Bake-off plan (NOT started), all at matched effective bits/weight
Use J3's inventory (`...\iqlab\J3_tower_lift_inventory.md`). Candidates and where they live:
1. **Current method:** `ActivationWeightedE8Compressor.compress(mode=e8_2bit, tower_rank=0)` with FWHT rotation and row scales. Baseline.
2. **Hessian-aware E8 + LDLQ:** `quality_boost_compression.py:1085/1229` (`ldlq_e8_quantize*`). Use real X, full Hessian, damping 0.01-0.1.
3. **Residual tower:** the activation-weighted SVD tower inside `compress(tower_rank=r)` (`e8_lattice_compressor.py:1108-1121`) and `ActivationWeightedHessianSVDTower` (`adaptive_moe_efficiency.py:552`; J says its "closed form" is really alternating randomized SVD). Sweep r and count the BF16 bytes against the bits budget.
4. **Cross-layer error feedback ("lift"):** the inline cascade in `stream_compress_hf_model.py:6534/8565` (**different code** from `cross_layer_error_feedback_cascade.py:843`, which wants square stacks).
5. **Voronoi healer:** `blackwell_turbo_voronoi_healer.py:1653/2693`. Fed with **real X**; the baseline run shows what Gaussian X gave (+0.00024).
6. **Rotations:** Hadamard (already default), SO(8) / Spin(8) rotors (`e8_lattice_compressor.py:288/434`), cubic compand, `dual_lattice_mode` two-stage.
7. **Usage-aware bits:** allocate by the routing histogram (hot experts at e1p6→e2bit→NVFP4; dead experts pruned or merged).
8. **Educated-guess reconstruction:** shared-basis / neighbour prediction of the residual (cold `stack_shared_basis` core), plus a low-rank or **Woodbury** correction fitted on calibration activations (closed form `ΔW = (Y−ŴX)Xᵀ(XXᵀ+λI)⁻¹` restricted to rank r). `frontier_sorcery.WoodburyFastWeightMemory` (`:245`) is a memory, not a compressor, but the maths is reusable. Lifting wavelets (`wavelet_haar_activation_codec.py`) are activation-side: low priority.
9. **Expert skipping:** dead-expert pruning, router-confidence-gated top-k. Measure the quality/speed trade with the same meter. Use the 5090 lab's per-expert usefulness stats.
* **Inkling-first shortcut:** Inkling weights exist on the PC now. A bake-off on **one Inkling layer's dequantised NVFP4 experts** (CPU, ~1.0 GB per layer in BF16) is possible today with a *labelled-proxy* anisotropic X, then rerun with real X. Real Inkling activations need a forward pass (Spark or the 5090 lab).
* Output: Pareto table (effective bpw vs level-(a) error), then level-(b) KL for the best 3-4.

## 6. Next steps for the next agent
1. Wait for/point at `state/calib/qwen4_2026-12-11/`; read its format; get the routing histogram.
2. Ask the coordinator to have Spark-ops copy the §4 tensors. (In the meantime, start on the Inkling layer.)
3. Write `scripts/iq_loss_meter.py` + tests (level (a) first) and the bake-off driver as **new files**.
4. Verify the NVFP4 dequant formula on Inkling layer 9 (block maxima vs `amax`); write the loader.
5. Spot-check J1's claims (§1) against `_compress_single_layer_streaming` (`:6359`) before relying on them.
6. Run the bake-off, pick the method, then write the proposal for the recompression pipeline. **No edits to existing compression modules until reviewed.**
7. Do NOT recompress Inkling until the bake-off shows parity or better on level (a) and (b).

## 7. Files created
* Repo: **only this doc.** Nothing needs committing besides it.
* Temp (not for commit): `J2_inventory.py`, `J2_tensor_inventory.{md,json}`, `J3_tower_lift_inventory.md`, and the probe scripts under `...\Temp\opencode\iqlab\`.
* Juniors: J2 and J3 finished. J1 (layer-pipeline trace) reported after I wrote the first draft; its findings are folded into §1 and tagged [J] (full file: `J1_layer_pipeline.md`).
