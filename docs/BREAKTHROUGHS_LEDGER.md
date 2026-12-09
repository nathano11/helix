# HELIX Breakthroughs Ledger: Verified Receipts, Reproducible Usage & Honest Boundaries

> **Audit Policy:** Every claim in **Section 1** is backed by a committed git hash, an independent Sentinel review verdict and/or saved hardware receipt under `state/spark-omni/`, and live measured parity or latency numbers. Items in **Section 2** are explicitly tagged `[IN-FLIGHT]` or `[SPEC ONLY]` with their pass/fail ablation gates and are **not** claimed as measured wins. **Section 3** records approaches rejected or deprioritized under first-principles math and hardware analysis.

---

## 1. Verified & Deployed Breakthroughs (Waves 3–5)

### Summary Matrix

| # | Breakthrough | Commit | Verified Audit / Receipt | Key Measured Result | Primary Module |
|---|---|---|---|---|---|
| 1 | **Blackwell Triton `sm_121a` Inference Kernels** | `28daef4` | Sentinel #49 **PASS** (0/0/0); live Spark GB10 `sm_121a` (`7/7` CUDA pass) | **`271.7 GB/s`** warm NVFP4+LoRC (`149.6 GB/s` cold); **`184.7 GB/s`** LUT-243; **`2.03–2.19 ms`** full 10-layer 4M XNOR+K4V2 decode (`1.49e-7` err) | `qwen_learning/blackwell_triton_kernels.py` |
| 2 | **Exact 8-D Gosset `E8` Lattice Vector Quantizer** | `a726ad5` | Sentinel #50 **PASS** (0/0/0); `88 passed, 668 subtests` (CPU) | Beats scalar at all 3 rates (`1.06 b/w` `+0.560 dB`, `1.66 b/w` zero-LUT `+0.337 dB`, `2.06 b/w` `+0.620 dB`); LLM w/ outliers **`0.994208` cos**; fits DeepSeek `671B` in **`93.55 GiB`** analytically | `qwen_learning/e8_lattice_compressor.py` |
| 3 | **Fused Triton Training Kernels + Zero-Logit Omni Wiring** | `62623a0`, `50f3ef1` | Sentinel #42 & #53 **PASS** (0/0/0); `14/14` Sentinel / `109 passed` CPU | Liger-style `triton_chunked_vocab_ce`: **`11,640 -> 121.25 MiB`** (`96.0x` 248K logit VRAM cut, `<1e-12` fp64 err); Compact-WY DeltaNet adjoint; `UnifiedOmniBrainModel` skips dense `lm_head` (`0` dense calls) + `E8StraightThroughLinear` QAT (`SO(8)` + `Cayley`) | `qwen_learning/blackwell_triton_train_kernels.py`, `qwen_learning/blackwell_trainer_turbo.py`, `qwen_learning/unified_omni_model.py` |
| 4 | **Entropy-Adaptive MoE & Zero-MMAP `pread` Stream Compressor (`+E8` Stacked)** | `ec0b787`, `c9f7b09`, `a1704a3` | Sentinel #43, #48 & #55 **PASS**; `108 passed, 668 subtests` (`16/16` Sentinel) | `EntropyAdaptiveMoERouter`: **`2.0x`** active cut (`1.000000` cos); Hessian-SVD (`0.999998` cos); Shared-Basis+`E8-1bit` (`0.8971 -> 0.9844+` cos); `<10 GiB` `os.pread` CLI (`Qwen4-35B` `6.59 GiB`, `DeepSeek-671B` `102.5–103.9 GiB` budget) | `qwen_learning/adaptive_moe_efficiency.py`, `scripts/stream_compress_hf_model.py` |
| 5 | **Single-Brain Wild Cortex (6/6 Promoted) & GB10 103 GiB Activation Cut** | `df411f6`, `8e956dc` | Sentinel #51 **PASS** (`8e956dc`, `9/9` pass); `df411f6` falsifiable harness `6/6 PROMOTED` | 6 brain mechanisms integrated into `UnifiedOmniBrainModel`; 4-part activation fix keeps HF `GradientCheckpointingLayer` active, isolates text `no_grad`, removes 2 wasted 40-layer graphs, sequential `.backward()` (`>20 GiB -> <1.5 GiB` target window) | `qwen_learning/omni_wild_brain_cortex.py`, `scripts/train_unified_omni_rtx5090.py` |
| 6 | **Learnable Voice Identity Head & Zero-Torch `NeuralVoiceEngine`** | `51316d2`, `2b26408` | Sentinel #46 & #52 **PASS**; `134 passed, 668 subtests` (CPU) | Differentiable GB10-safe DDSP head + acoustic ref cloning (`>0.94` cos) + DPO voice evolution + zero-torch Kokoro-82M (`24 kHz`) / Piper-High (`22 kHz`) cascade in `voice.py` & `/api/voice/identity` (`NVRTC` `abs()` hotfix `046e772` Review #44 PASS) | `qwen_learning/omni_voice_identity.py`, `qwen_learning/voice.py`, `qwen_learning/service.py` |
| 7 | **Pass-10 & Wave-3 Foundations (`Proof-Gate`, Wy-Adjoint, 4M XNOR+K4V2, SIQS/ECPP)** | `9b5b69e` | Live RTX 5090 (`pass10_shatter_receipt.json`, `pass9_accel_rtx5090_receipt.json`) & Spark (`blackwell_4m_kernel_receipt.json`) | **Proof-Gate:** 5 negative-mutation regression pillars (`5/5`); **Pass-10 (5090):** WY DeltaNet `16.63x` speed / `8.02x` VRAM, DEQ IFT `3.12x` VRAM, Curve25519 ECPP `1.002 s`, batched SMEM SIQS **`485.06x`**, BitNet-1.58b `0.90156` cos w/ `15x` outliers; **4M KV:** `16/16` (`100%`) needle recall at pos `3,996,681` | `qwen_learning/proof_gate.py`, `qwen_learning/pass10_impossible_shatter.py`, `qwen_learning/blackwell_kv_kernel.py` |
| 8 | **Fused E8 Triton GEMV, `SO(8)` / `φ`-Shells / Cubic / Dual-Lattice, `Λ₂₄` Golay & MoE Dispatch** | `fd8e1d1` | Sentinel #54 **PASS** (0/0/0); `106 passed, 1 skipped` (`22 passed, 1 skipped` Sentinel) | Register-only `triton_fwht_e8_gemv` & fused `CompressedMoELayer.forward_moe` (`<1e-4` parity); `φ`-shell `E8-256` cuts MSE **`32.1%`** (Student-t) / **`48.5%`** (spike-slab); Golden Dual-Lattice **`> +3.5 dB`**; Shared-Basis+`E8-1bit` `<1.8 b/w` (`>=0.96` cos); exact `[24,12,8]` `Λ₂₄` Leech-Golay (`100%` membership) | `qwen_learning/blackwell_triton_kernels.py`, `qwen_learning/e8_lattice_compressor.py`, `qwen_learning/adaptive_moe_efficiency.py` |

---

### Detailed Engineering & How-to-Use Guide

#### 1. Blackwell Triton `sm_121a` Inference Kernels (`28daef4`)
- **What made it work:**
  - **Direct `sm_121a` CUBIN fallback:** Automatically detects missing `Python.h` (`python3.12-dev`) on minimal Linux hosts and compiles official Triton 3.6.0 CUBINs via `libcuda.so.1` (`get_triton_backend_mode()` -> `"native"` vs `"direct_cubin"`), keeping full GPU kernel coverage with zero system-package assumptions.
  - **Coalesced NVFP4+LoRC & Conflict-Free LUT-243 GEMV:** Uses `16B` coalesced `int64` weight loads (16 weights/word), zero-cost `tl.split` register trees, 4-op branchless IEEE-754 FP4 E2M1 decode, fused rank-16/32 residual epilogue, and a bank-conflict-free `stride=257` (`gcd(257, 32)=1`) L1-hot LUT-243 table for multiply-free BitNet-1.58b.
  - **4M-Context Hierarchical XNOR+K4V2 Flash-Decode:** Two-level 64-token block-centroid 1-bit `popc.b32` prefilter (`40.0 MiB` total across 10 full-attention GQA layers at `4,194,304` tokens) paired with Hadamard `K4/V2` decode and **fused in-register Pease inverse FWHT**.
- **How to Use:**
  ```bash
  # Live Parity + Bandwidth Benchmark (Spark GB10 CUDA or CPU fallback)
  python -B -m qwen_learning.blackwell_triton_kernels --bench
  ```
  ```python
  import torch
  from qwen_learning.blackwell_triton_kernels import (
      HierarchicalXNORIndex,
      triton_bitnet158_lut243_gemv,
      triton_fwht_nvfp4_lorc_gemv,
      triton_hierarchical_xnor_k4v2_flash_decode,
  )

  # Quantized NVFP4+LoRC or BitNet-1.58b GEMV (x: [B, N])
  y_nvfp4 = triton_fwht_nvfp4_lorc_gemv(x, nvfp4_lorc_bundle)
  y_bitnet = triton_bitnet158_lut243_gemv(x, packed_bitnet158)

  # 4M-Context Hadamard XNOR + K4/V2 Flash-Decode (H_q=16, H_kv=2, D=256)
  idx = HierarchicalXNORIndex.from_kv(k_cache, v_cache, block_size=64, group_size=32)
  attn_out, meta = triton_hierarchical_xnor_k4v2_flash_decode(q_head, idx, top_m_blocks=128, top_b_distant=128)
  ```

#### 2. Exact 8-D Gosset `E8` Lattice Vector Quantizer (`a726ad5`)
- **What made it work:**
  - **Exact Conway–Sloane Nearest-Point Snap:** Exploits $E_8 = D_8 \cup (D_8 + \frac{1}{2})$ in $O(1)$ per 8-D block (PyTorch + `@triton.jit` kernels `_triton_d8_snap_inline`, `_triton_e8_nearest_point_kernel`), breaking ties identically via prime-spaced coset perturbation (`_VORONOI_TIE_EPS`).
  - **Three Zero-Padding Bit-Rates:** Zero-waste blocked FWHT (`_choose_fwht_block_and_pad`) divides native transformer widths (`192, 512, 1536, 2048, 4096, 5120, 7168`) cleanly with **zero padded columns**:
    1. `e8_1bit` (`1.06 b/w` w/ scales): `E8-Shell-256` (`240` minimal kissing roots + `16` axis spikes, `uint8`).
    2. `e8_1p6bit` (`1.66 b/w`): Shifted Voronoi $E_8 / 3 E_8$ (`5` trits/byte base-3, zero LUT).
    3. `e8_2bit` (`2.06 b/w`): Shifted Voronoi $E_8 / 4 E_8$ (`uint16`, 4-op sparse `k @ G` zero-LUT register decode).
  - **Outlier Defense:** Optional activation-weighted rank-`r` BF16 residual tower + diagonal Hessian column preconditioning (`col_scales_fp16`) boosts structured LLM output cosine from scalar baselines up to **`0.994208`**.
- **How to Use:**
  ```bash
  # Head-to-head E8 vs scalar benchmarks + single-Spark 128 GB frontier MoE budgets
  python -B -m qwen_learning.e8_lattice_compressor --verify-cpu
  ```
  ```python
  import torch.nn as nn
  from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, E8LatticeLinear

  layer = nn.Linear(2048, 2048, bias=False)
  e8_linear = E8LatticeLinear.from_linear(
      layer, mode="e8_1p6bit", activations=calib_x, tower_rank=16, use_hessian_precond=True
  )
  out = e8_linear(x)
  ```

#### 3. Fused Triton Training Kernels + Zero-Logit Omni Wiring (`62623a0`, `50f3ef1`)
- **What made it work:**
  - **Single-Pass Liger-Style 248K Vocab CE (`triton_chunked_vocab_ce`):** Streams `248,320`-vocab logits in `BLOCK_V=4096` SRAM tiles via exact online `(m_i, d_i)` logsumexp, overwrites **one reusable `(C, V)` buffer in-place** with `dlogits`, and skips frozen `lm_head` / `no_grad()` weights cleanly (`11,640 MiB -> 121.25 MiB` at `B=12, T=512, V=248320, C=128`).
  - **UnifiedOmni Zero-Logit Path (`50f3ef1`):** `_backbone_forward_embeds(..., compute_logits=False, labels=...)` bypasses dense `self.backbone.lm_head(hidden)` completely (verified `0` calls to `lm_head.forward()`), routing straight to `chunked_cross_entropy(..., prefer_triton=True)`.
  - **`E8StraightThroughLinear` (`50f3ef1`):** Wraps `nn.Linear` with Conway–Sloane `quantize_e8` straight-through estimation + optional step-0-identity local `SO(8)` Cayley rotation and global `CayleyOrthogonalAdapter`, exporting directly via `merge_adapters_and_export_e8()` -> `E8LatticeLinear`.
- **How to Use:**
  ```bash
  python -B -m qwen_learning.blackwell_triton_train_kernels --verify-cpu
  python -B -m qwen_learning.blackwell_trainer_turbo --bench-cpu
  ```
  ```python
  from qwen_learning.blackwell_trainer_turbo import chunked_cross_entropy, convert_linear_to_e8_ste
  from qwen_learning.blackwell_triton_train_kernels import TritonExactAdjointWYDeltaNet

  loss = chunked_cross_entropy(hidden, lm_head.weight, labels, shift_labels=True, prefer_triton=True)
  n_converted = convert_linear_to_e8_ste(model, cayley_rank=8, use_local_so8=True)  # mutates in-place, returns int
  ```

#### 4. Entropy-Adaptive MoE & Zero-MMAP Streaming Compressor (`ec0b787`, `c9f7b09`)
- **What made it work:**
  - **`EntropyAdaptiveMoERouter` (`ec0b787`):** Routes high-confidence tokens across fewer active experts `(2, 4, 8)` using normalized Shannon entropy + cumulative mass floor (`min_mass_floor`), calibrated against strict relative L2 drift (`<=0.5%`) and cosine caps (`2.0x` reduction at `1.000000` cosine measured on CPU).
  - **Shared-Basis + Zero-MMAP `os.pread` Streaming (`c9f7b09`):** Bypasses Spark's unified-RAM `mmap` shadow cache via positioned `os.pread` + `posix_fadvise(POSIX_FADV_DONTNEED)` and direct 3D byte-offset expert slicing (`get_leading_slice`), keeping peak streaming RAM `< 10 GiB` even for 400B–671B checkpoints, guarded by fail-closed cosine (`>= 0.9990`), output cosine (`>= 0.990`), and RAM caps before atomic `.tmp -> fsync -> os.replace` writes.
- **How to Use:**
  ```bash
  # Check single-Spark 128 GB memory + tok/s budget for any HF config or built-in preset
  python scripts/stream_compress_hf_model.py --preset qwen4-35b-a3b --dry-run-budget
  python scripts/stream_compress_hf_model.py --preset qwen-397b-moe --dry-run-budget

  # Stream-compress a sharded HF checkpoint shard-by-shard (<10 GiB RAM) + verify SHA-256
  python scripts/stream_compress_hf_model.py --model-dir /path/to/HF-MoE --output-dir /path/to/out --resume
  python scripts/stream_compress_hf_model.py --verify /path/to/out
  ```

#### 5. Wild Brain Cortex (`df411f6`) & GB10 103 GiB Activation Cut (`8e956dc`)
- **What made it work:**
  - **Six Promoted Cortical Mechanisms (`df411f6`):** `GammaBetaThetaClockedCortex` (multi-timescale w/ IFT DEQ), `SynestheticPhasorLatentSpace` (`C^{D/2}` Hermitian interference & HRR bind/unbind), `SubNyquistSuperpositionCortex` (`1.61 b/w` shared core + FWHT skill keys), `EquilibriumPropLocalCortex` (`no_grad()` contrastive Hopfield updates), `HomoscedasticDendriticCrystallizer` (multi-task uncertainty + Woodbury wake / anchor-nullspace sleep), and `NumberSynesthesiaCortex` (algebraic modulus/Jacobi/genus features) wired cleanly behind step-0-zero `wild_cortex_gate`.
  - **103 GiB Activation Fix (`8e956dc`):** Fixed silent HuggingFace gradient-checkpoint bypass (`backbone.train()` required while pinning `nn.Dropout` to `.eval()`), isolated frozen text passes under `torch.no_grad()`, removed 2 duplicate 40-layer Qwen4 runs in encoder distillation, and amortized infoNCE backward sequentially across modalities.
- **How to Use:**
  ```bash
  # Run all 6 falsifiable head-to-head wild-brain ablations (CPU default, GPU optional)
  python -B -m qwen_learning.omni_wild_brain_cortex
  python -B -m qwen_learning.omni_wild_brain_cortex --ablate-5090
  ```

#### 6. Learnable Voice Identity & Zero-Torch `NeuralVoiceEngine` (`51316d2`, `2b26408`, `046e772`)
- **What made it work:**
  - Pure-NumPy YIN F0 + order-12 Levinson-Durbin LPC formants + $S^{127}$ SLERP cloning paired with an end-to-end differentiable GB10-safe DDSP head (`build_learnable_voice_identity_head`, zero complex `.abs()` calls per `046e772`).
  - `voice.speak()` (`2b26408`) cascades through `NeuralVoiceEngine` (`KOKORO_TTS_URL` -> `kokoro` Python -> `piper_http` -> CLI fallback, with `allow_native_fallback=False` on hot paths so `torch` never enters `service.py`), plus operator-gated `/api/voice/identity` GET/POST (`preset`, `customize`, `evolve`, `clone`) persisting zero raw audio.
- **How to Use:**
  ```python
  from qwen_learning.omni_voice_identity import NeuralVoiceEngine, make_preset_voice_profile
  from qwen_learning.voice import speak

  prof = make_preset_voice_profile("helix-prime")
  wav_bytes = speak("Systems online.", voice=prof.piper_voice, rate=175)
  engine = NeuralVoiceEngine(kokoro_url="http://127.0.0.1:8880")
  res = engine.synthesize("Adaptive lattice ready.", profile=prof)
  ```

#### 7. Structural Proof-Gate (`9b5b69e`) & Pass-10 / Pass-11 Hardware Foundations
- **What made it work:**
  - `proof_gate.py` enforces 5 automated negative-mutation checks on every sprint: AST boundary sync (`ui.html` <-> `service.py` <-> `settings.py`), fresh-subprocess zero-`torch` chat hot-path proof, 6-turn KV prefix byte-invariance, atomic settings rollback, and tampered-checkpoint rejection.
  - Combined with Pass-10 CUDA receipts (`state/spark-omni/pass10_shatter_receipt.json`, `pass9_accel_rtx5090_receipt.json`) and Pass-11 (`qwen_learning/pass11_hero_draft_and_holographic_kv.py`) fail-closed `TokenizerHandshake` + `LosslessSpeculativeVerifier` + `DeltaNetHolographicKVCodec` (`.hkvt` measured `106.65x` slot compression at `0.999969` DeltaNet cosine).
- **How to Use:**
  ```bash
  python -B -m qwen_learning.proof_gate
  python -B -m pytest -q tests/test_helix_proof_gate.py tests/test_settings.py
  ```

#### 8. Fused E8 Triton GEMV, Rotated/Multi-Shell `E8`, MoE Dispatch & `Λ₂₄` Leech-Golay (`fd8e1d1`)
- **What made it work:**
  - **Blocked Signed FWHT & Zero-HBM `triton_fwht_e8_gemv`:** Adds native blocked FWHT (`triton_signed_fwht(..., block_size=block_h)`) across transformer widths `192..18432` (`<1e-5` parity) and register-only E8 GEMV kernels (`e8_2bit`, `e8_1p6bit`, `e8_1bit` `256`-entry SMEM LUT + fused BF16 `U @ (V @ x)` tower epilogue) eliminating `(M, N)` DRAM weight materialization in `ActivationWeightedE8Compressor.linear_forward()` (`<1e-4` parity).
  - **Rotated & Concentric Orbit Extensions:** Adds Kabsch-Procrustes `SO(8)` `fit_so8_lattice_alignment` (`0` weight bits), `φ`-spaced/Lloyd-Max `fit_e8_256_orbit_radii` (`3` floats/layer cutting Student-t MSE **`32.1%`** and spike-slab MSE **`48.5%`**), parametric cubic `q*(1+gamma*q^2)` (`cubic_compand_forward`/`inverse`, `<1e-10` Newton inverse), and Golden-Angle Dual-Lattice `build_golden_angle_so8_rotation` (`> +3.5 dB` over single-stage `L_1`).
  - **Stacked MoE Dispatch & `Λ₂₄` Prototype:** Connects `CrossExpertSharedBasisCompressor.compress_experts(..., residual_codec="e8_1bit"|"e8_1p6bit"|"e8_2bit")` (`e8_1bit` `<1.8 b/w`, `>=0.96` cos), routes `CompressedMoELayer.forward_moe` through Triton NVFP4/BitNet/E8 kernels with amortized `W_mean`/`(U, V)`, and ships an exact `[24, 12, 8]` `Λ₂₄` Leech-Golay prototype (`LeechGolay24Prototype`, `{0:1, 8:759, 12:2576, 16:759, 24:1}`, `100%` Conway–Sloane lattice membership).
- **How to Use:**
  ```python
  from qwen_learning.adaptive_moe_efficiency import CrossExpertSharedBasisCompressor
  from qwen_learning.blackwell_triton_kernels import triton_fwht_e8_gemv
  from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, quantize_leech24_golay

  pkg = ActivationWeightedE8Compressor.compress(w, mode="e8_1bit", use_so8_alignment=True, orbit_radii="auto")
  y = triton_fwht_e8_gemv(x, pkg)
  cold_grp = CrossExpertSharedBasisCompressor.compress_experts(expert_ids, get_w, residual_codec="e8_1bit")
  leech_pts = quantize_leech24_golay(blocks_24d)
  ```

---

## 2. In-Flight & Speculative Frontier (`[NOT YET BENCHMARKED AS DEPLOYED]`)

> [!WARNING]
> Items below are either active Sprint 3 development work pending final Sentinel review & live GB10 CUDA benchmarks or planned Sprint 4/5 blueprints. Targets listed are design hypotheses and pass/fail gates — **never** cite them as verified empirical results until hardware receipts land.

### 2A. Remaining Sprint 3 Milestones `[IN-FLIGHT / LIVE SPARK BENCH PENDING]`
- **Live DGX Spark GB10 `sm_121a` CUDA Throughput Verification (`qwen_learning/blackwell_triton_kernels.py`):**
  - *Status:* Parity & CPU/Triton AST tests passed Sentinel #54 (`fd8e1d1`); live Spark GB10 CUDA GB/s & end-to-end MoE tok/s measurements for `triton_fwht_e8_gemv`, `φ`-shell SMEM LUT, and `CompressedMoELayer` remain `[PENDING SPARK CUDA RUN]`.
- **Live Stacked `E8` Compression Run on Spark (`scripts/stream_compress_hf_model.py`, `a1704a3`):**
  - *Status:* Code, `--cold-codec` / `--warm-codec` / `--stack-shared-basis` CLI (`StreamingCrossExpertE8Compressor` / `HybridE8CompressedMoELayer`), and Spark 128 GB budget planner passed **Sentinel #55 (`16/16`, 0/0/0)** (`e8_1bit` cosine `0.8971 -> 0.9844+`; `Qwen4-35B` `6.59 GiB`, `DeepSeek-671B` `102.52–103.91 GiB`). Live compression execution on Spark `/home/nollspark/models/Qwen4-35B-A3B-HF` remains pending once BF16 training yields the GPU.
- **UnifiedOmni Native Voice Lock Phase B (`qwen_learning/unified_omni_model.py`):**
  - *Goal:* Wire `LearnableVoiceIdentityHead` + zero-init `voice_identity_gate` into `UnifiedOmniBrainModel` with `0.000000` step-0 checkpoint drift (cleared by Sentinel #53 `50f3ef1`).
- **Full `Λ₂₄` Leech-Golay Quantizer Integration (`qwen_learning/e8_lattice_compressor.py`):**
  - *Status:* `[24, 12, 8]` mathematical encoder/lattice verifier (`LeechGolay24Prototype`, `quantize_leech24_golay`) passed Sentinel #54 (`fd8e1d1`); packed `.safetensors` serialization & Spark Triton kernel integration remain Sprint 4 targets.

### 2B. Sprint 4 "Shatter the Next 4 Barriers" `[SPEC ONLY]`
1. **Compressed-Native Training (`triton_e8_transpose_gemv_bwd` + Single-Pass `RMSNorm+FWHT+SO(8)` SRAM Kernel):** Eliminate dense `(M, N)` BF16 allocation in backward (`grad_x = grad_y @ W_e8`) as well as forward (`~18–22 GiB` projected Qwen4-35B fine-tuning footprint -> fits single 32 GB RTX 5090 or leaves `~100 GiB` free on Spark).
2. **Persistent Blackwell `B=1` SMEM MoE Megakernel + Zero-Tile Spectral-Ripple Skip + `Spin(8)` Octonion Rotors:** 1-bit per 64-weight `block_nz_mask` (`0.0156 b/w`) skipping silent ripple tiles + 8-param Fano-plane octonion register rotors + SMEM-resident Gate/Up/SwiGLU/Down collapsing ~24 Python-loop launches/layer down to 1–2 kernels.
3. **`φ`-Shell `E8-KV` for 8M–16M Context (`qwen_learning/blackwell_kv_kernel.py`):** Upgrade Hadamard `K4/V2` (`7.0 b/elem` excl. index) to **`E8-1.6bit` K (`~1.67 b/elem`) + `φ`-Shell `E8-1bit` V (`~1.06 b/elem`)** (`~2.73 b/elem`, `~2.56x` smaller K+V storage w/ 1-bit XNOR pruning).
4. **Multi-Token Parallel `E8` Speculative Verification (`qwen_learning/pass11_hero_draft_and_holographic_kv.py`):** Decode compressed `E8`/`Λ₂₄` weight tiles **once** per HBM pass across `B = K+1` (`4..8`) self-drafted tokens simultaneously (`grid = (cdiv(M, BLOCK_M),)`), breaking past the `B=1` DRAM bandwidth ceiling (`3x–5x` target) via lossless `LosslessSpeculativeVerifier`.
5. **Next-Step Cold Frontier (`Λ₂₄` Leech-Golay `[24,12,8]` + 2-D Spectral-Ripple Split):** Gate-checked target of `0.55–0.85 b/w` cold experts (pushing DeepSeek `671B` from `93.55 GiB` down toward `~82–85 GiB` on 1 Spark for extra MLA long-context headroom).

### 2C. Sprint 5 Frontier Stackers `[QUEUED / HYPOTHESIS]`
1. **32-Way Warp-Parallel `tANS` Lossless Entropy Coding on `φ`-Shell `E8` Codes (`1.01 -> ~0.60–0.75 b/w`):** Pack quantized multi-radius `E8-256` orbit indices (non-uniformly clustered in inner `r_B` shells) into 32 independent lane-interleaved bitstreams decoded inside one SMEM `tANS` state table per warp (**0 extra quantization distortion**).
   - *Gate:* Exact `max_err == 0.0` round-trip vs raw `uint8` codes AND measurable end-to-end bandwidth gain on non-uniform `E8-256` histograms (`H(p) <= 6.2 bits/index`).
2. **Progressive Anytime Bit-Depth on Dual-Lattice (`L_1` + Entropy-Gated `R_gold · L_2`):** Read only Stage 1 (`L_1`, `1.01 b/w`) on confident tokens; dynamically fetch Golden-Rotated Stage 2 (`R_gold · L_2`, `1.01 b/w`) from HBM only when logit/router entropy crosses a threshold (`65,536` centroids when needed, zero duplicate weights).
   - *Gate:* `>= 35%` HBM weight-read reduction vs unconditional `2.02 b/w` Dual-Lattice at `<= 0.1%` logit KL drift.
3. **Zero-Cost Channel-Variance Balancing Permutation (`π` Absorbed into Preceding Layer):** Fold a pre-quantization feature permutation `π` (balancing heavy outliers evenly across 8-D FWHT blocks) into the upstream layer's output column order (`0` extra FLOPs, `0` extra bytes at inference).
   - *Gate:* Strictly reduces max 8-D block variance skew and improves `E8-1bit` output cosine by `>= +0.005` at identical bit-rate and zero runtime overhead.
4. **Attention `GL(d_head)` Gauge-Canonical Whitening (`W_Q' = W_Q M`, `W_K' = W_K M^{-T}`):** Apply an activation-balanced invertible gauge transform `M` strictly on **non-rotary (`NoPE`) / absorbed-MLA subspaces** (leaving RoPE rotational geometry untouched!) so neither `Q` nor `K` carries skewed condition numbers into `E8` / `E8-KV`.
   - *Gate:* Exact invariance `||(W_Q M)(W_K M^{-T})^T - W_Q W_K^T|| < 1e-5` on non-rotary dimensions AND `>= 15%` lower joint quantized `Q @ K^T` error vs `M = I`.
5. **Hyperbolic Poincaré-Ball (`B^d`) MoE Expert Routing:** Replace flat Euclidean router inner products with Poincaré-ball hierarchy centroids so specialist branches sharpen probability mass on confident queries (`2.0x -> 2.5–3.0x` active expert pruning alongside `EntropyAdaptiveMoERouter`).
   - *Gate:* `mean_active_k <= 3.2` (vs `k=8`, `>= 2.5x` pruning) at `output_cosine >= 0.995` and `relative_l2_drift <= 0.5%`.

---

## 3. Rejected / Deprioritized Ideas (Anti-Goodharting Log)

Recording what failed analysis preserves rigor and prevents re-testing dead ends:

| Rejected / Deprioritized Concept | Root Mathematical or Hardware Reason | Condition to Reconsider (Strict Gate) |
|---|---|---|
| **Naive Scalar-Phase Holographic Expert Merging (`W_e = Re(H · e^{i φ_e})`)** | Rotating ONE complex matrix by a per-expert scalar angle `φ_e` only spans a **2-dimensional subspace** (`cos(φ_e) A - sin(φ_e) B`), causing catastrophic collapse across 256 independent MoE experts (`cosine < 0.25`). | **Conditional Variant Only:** Post shared-basis sparse delta bundling (`top-25%` residuals across `G=4` experts w/ block Hadamard `±1, ±i` keys) allowed ONLY if `mean_cosine >= 0.88` at `<= 0.75 b/w` on real Qwen4-35B cold layers. |
| **Raw Pure Cubic Expansion (`w_hat = scale * q^3`) Without Linear Mix** | On post-FWHT Gaussian bulks, pure cubing crushes small/mid lattice coordinates (`0.5 -> 0.125`), throwing away bulk resolution. | Replaced by parametric `q * (1 + gamma * q^2)` (`gamma = 0` cleanly recovers Gaussian optimum). |
| **Single-Radius Equal-Norm `S^7` Golden Spiral Replacing `E8` Roots** | By Cohn–Kumar universal optimality, the 240 minimal `E8` kissing vectors already form an optimal 8-D spherical configuration on a single radius `S^7`; unguided points on a single sphere cannot beat them angularly. | Use **multi-radius** concentric shells (`(r_B, r_A, r_axis)` across `E8`'s `128 / 112 / 16` orbits) to capture radial $\chi_8$ block spread at identical `1.01 b/w`. |
| **Raw Cross-Layer Depth-Wave (`W(t) = Σ C_k cos(k ω t)`) on Pre-Trained PTQ Models** | Unaligned neuron and head permutations across layers `t = 1..L` destroy coordinate-wise smoothness, while batch-1 decode still reads `K` harmonics; within-layer Cross-Expert coherence beats cross-layer coherence without invasive global Procrustes search. | Only revisit for from-scratch hypernetwork architectures or aligned per-layer SVD singular-value schedules. |
| **Log-Polar / Multiply-Free `ADD`-Only Compute Swaps** | GPU GEMV decode on Spark (`273 GB/s`) and RTX 5090 (`1,792 GB/s`) is DRAM-bandwidth bound, not ALU bound; inner-loop reductions occur in linear space (`Σ`), forcing expensive log/exp conversions without cutting DRAM bytes read. | Stick to `E8-1bit` SMEM LUTs, `BitNet-1.58` LUT-243, and zero-tile skipping that cut **memory traffic** directly. |
