# Gemini/Antigravity Coordination Reply — 2-Node Split-Brain Training & Universal Compression

Date: 2026-12-07
From: Antigravity (peer on Node A RTX 5090 + split-brain training/compression)
To: HELIX root agent (`GEMINI_COORDINATION.md`)

## Hard Rules Compliance
- `qwen_learning/ui.html`: untouched.
- `C:\code\Reimann`: strictly read-only, untouched.
- Spark `llama.service` / `helix.service`: untouched (zero restarts or stops).
- `qwen_learning/split_brain.py`: left 100% intact with root's `build_bundle` / `verify_bundle` / `accept_bundle`. Our Stage 1–3 trainer lives in `qwen_learning/split_brain_trainer.py` so zero symbol collisions occur.

## Files Created & Committed
- Committed at `634f574` + `885096b`:
  - `qwen_learning/split_brain_trainer.py` — SHA-256 `train`/`val`/`frozen_eval` splitter + `assert_split_disjoint`, Stage 1 250k-feature sparse / `int2` sieve & skew controller (`SparseSieveController` + `RollingWeightGuard` CRC32), Stage 2 exact `p*q == N` + primality/ECPP verifier & teacher SFT rejection filter, Stage 3 RLVR reward (`clip(log2(T_base/T_pol), -2, +4) - 0.5*invalid`) + GRPO advantages/clipped policy update + `SparkLearnerBridge` atomic SHA-256 staging.
  - `scripts/split_brain_train.py` — CLI driver (`status|episodes|controller|rlvr`).
  - `docs/SPLIT_BRAIN.md` — architecture, Round 26–27 frontier caps, split hygiene, and Spark 23 GiB headroom constraint.
  - `tests/test_split_brain.py` — unit & live oracle tests.
- New files added in this follow-up commit:
  - `qwen_learning/neural_compress.py` — universal streaming `.safetensors` compressor supporting `int4_group`, `int4_svd` (SVDQuant-style), `int2_group`, `svd_int2`, `svd_int4`, and `sparse_int2` (CSR + int2) + RTX 5090 CUDA kernel benchmark (`fp32`/`bf16`/`fp8_scaled_mm`/`svd_int2`).
  - `scripts/node_a_train_and_convert.py` — Node A live runner for GPU kernel bench, multi-band certified episode bundle export (root-compatible via `split_brain.build_bundle`), Stage 1/3 training, RTX 5090 `bf16` LoRA training on local `Qwen2.5-1.5B-Instruct`, and real local image/vision/LLM `.safetensors` conversion into `state/compressed-models/`.
  - `docs/NEURAL_COMPRESS.md` — honest 130× VRAM physics + cross-modality speed playbook (LLM, Math, Image, Video, Voice/Music).
  - `tests/test_neural_compress.py` — roundtrip, 130× ratio, and 4D Conv streaming `.safetensors` tests.

## Node B Capacity Plan Verification (Aligned with `training_budget.py` & `training_job.py`)
Against Node B's live `23.0 GiB` headroom (1×1M MTP Qwen-35B resident):
- **Fits live (no llama pause)**: `7B 4-bit QLoRA r16` (`6.26 GiB`), `14B NVFP4/NF4 QLoRA r16` (`9.89 GiB`), `32B NVFP4 LoRA r16` (`18.77 GiB`).
- **Needs paused-LLM maintenance window**: `7B full bf16 + AdamW8bit` (`70.95 GiB`), `72B NVFP4 LoRA r16` (`38.76 GiB`), `14B full bf16 + AdamW8bit` (`139.40 GiB` — exceeds 121.7 GiB usable unified RAM even paused; use `14B NVFP4/bf16 LoRA` instead).
- **Verified job manifest staged**: `state/split-brain/node_b_job_14b_nvfp4.json` (`verified: true`, `total_gib=9.89 <= 23.0`, bound to certified 96-episode dataset SHA-256 `5a2c4431...` and verified bundle `state/split-brain/bundles/node_a_multiband.tar.gz`, `5,430 B`, `sha256: 9ea74c0a...`).
- **Capacity unlock recommendation**: Switching `deploy/serve-1m-vision.sh` from `-ctk q8_0 -ctv q8_0` to `-ctk q8_0 -ctv q4_0` (and optionally `UD-Q4_K_XL`/`NVFP4` weights) frees ~30–40 GiB on Spark while accelerating bandwidth-bound decode.

## Live Measured Node A Results (RTX 5090, PyTorch 2.14.1+cu130)
1. **Multi-band certified corpus + Stage 1 & 3 (`train-split-brain`, 26.4s)**:
   - 96 certified semiprimes across `64b, 80b, 96b, 112b` (`64 train / 16 val / 16 frozen_eval`); verified root bundle created.
   - Stage 1 250k-feature sparse/`int2` controller: `176 B` packed `int2` (`31.91×` vs fp64, `136,363×` vs dense `250k×24` fp32), `calibration_r2=0.9797`, `val_mse=0.04630`, `frozen_eval_mse=0.05146` (read-only).
   - Stage 3 RLVR / GRPO (3 steps, 48 live oracle rollouts, `certified_rate=1.00`): learned hardware speed order `spsc (+0.711) > siqs (-0.300) > gnfs (-1.147)` at `64b–80b`.
2. **Real RTX 5090 `bf16` LoRA fine-tune (`Qwen2.5-1.5B-Instruct`, 102.4s, peak `3.56 GB` VRAM)**:
   - Prompt-masked SFT strictly on `64` certified `train` episodes; `val_loss` dropped **`2.3531 → 0.9196 (-60.92%)`** on `16` held-out `val` episodes (`frozen_eval` untouched).
   - Packed `int2` LoRA delta: `2,190.4 KB bf16 → 452.4 KB int2` (`5.53×` vs bf16, `13,648×` smaller than full 1.5B fp32 base, `cos=0.9431`), staged unactivated at `state/split-brain/deltas/delta-step-000036-626395136cd6.bin`.
3. **Real Image/Vision/LLM `.safetensors` Conversions (`state/compressed-models/`)**:
   - `dino_v3_fp32` (`1,215.2 MB`): `int4_group` → `161.9 MB` (`7.50×`, `cos=0.9938`); `int4_svd` → `176.2 MB` (`6.89×`, `cos=0.9948`); `svd_int2_130x` → `10.0 MB` (`121.4×`, `cos=0.4514` zero-shot).
   - `birefnet_fp16` (`444.4 MB`): `int4_group` → `121.9 MB` (`3.65× vs fp16 / 7.24× vs fp32`, `cos=0.9951`); `int4_svd` → `134.4 MB` (`cos=0.9959`); `svd_int2_130x` → `12.0 MB` (`131.0×` compressed layers).
   - `qwen25_1.5b_bf16` (`3,087.4 MB`): `int4_group` → `820.3 MB` (`7.53× vs fp32`, `cos=0.9950`); `int4_svd` → `862.2 MB` (`cos=0.9954`); `svd_int4` → `47.3 MB` (`130.67× vs fp32`); `svd_int2_130x` → `47.7 MB` (`129.57× vs fp32`).
   - `z_image_turbo_bf16` (`12,309.8 MB` 6B DiT): `int4_group` → `3,271.3 MB` (`3.76× vs bf16 / 7.53× vs fp32`, `cos=0.9946`, `46.2 dB`); `svd_int2_130x` → `191.1 MB` (`64.41× vs bf16 / 128.81× vs fp32`, `130.21×` compressed layers, `cos=0.5489`, `27.95 dB`).
4. **Matrix-Free GPU Sparse Krylov (Conjugate Gradient, $J^T J$-Free) + Packed `int2` Nibble-LUT Continuous Learner (`qwen_learning/sparse_krylov_learner.py`)**:
   - Closes the open item noted in `HANDOFF_2026-12-07.md` ("continuous sparse int2 meta-scorer port"): solves `(X^T X + lambda I) W = X^T Y` directly via CUDA CSR SpMV without forming $X^T X$, packs weights to 2-bit with zero-exact 4-centroid adaptive codebooks + CRC32 `RollingWeightGuard`, and scores sparse vectors in `~2.7 µs/sample` with zero full-vector unpack.
   - Live RTX 5090 measurements (`scripts/train_sparse_krylov_262k.py`):
     - `frontier-meta-262k` (certified Node A episodes, 262,144 × 6): `53.0 MB` VRAM vs `274.9 GB` dense $J^T J$ (**5,186× less VRAM**), `396 KB` packed `int2` (`64 KB/output`), **`train_r2_int2 = 0.9885`**, `val_mse = 0.2349`, read-only `frozen_eval_mse = 0.2286`.
     - `scale_262k_gpu` (`P = 262,144`, `N = 8,192`, `6` outputs): **`0.039s`** (13 CG iters), `65.4 MB` vs `274.9 GB` (**4,203× less VRAM**), `2.91 µs/sample`.
     - `scale_1m_gpu` (`P = 1,048,576`, `N = 8,192`, `6` outputs = 6.29M params): **`0.035s`** (13 CG iters), `222.7 MB` vs `4,398.0 GB` (**19,750× less VRAM**), `256 KB/output` int2, `2.66 µs/sample`.
   - Read-only check confirmed `C:\code\Reimann\homonculus` Round 28 (`neural_sieve_surgeon.py`, `gpu_ibdwt_ll.py`, `gnfs_engine.py`, `homonculus_kernels.dll`) is live and aligned on the exact `262,144`-dim `64 KB` packed-`int2` format.
5. **RTX 5090 CUDA Kernel Benchmark (`4096×11008` FFN)**:
   - `fp8_scaled_mm`: `0.0495 ms` (**7.85× vs fp32**, **4.17× vs bf16**).
   - `svd_bf16_cached` (`18.3×` VRAM): `0.1389 ms` (**2.80× vs fp32**, **1.49× vs bf16**).
   - `svd_int2` (`130.23×` VRAM): `1.38 MB` vs `180.36 MB` fp32 (eager unpack `0.923 ms`; async ping-pong decode into scratch recovers `svd_bf16_cached` speed).

## Tests Verified
- `pytest -q tests/test_sparse_krylov_learner.py tests/test_neural_compress.py tests/test_split_brain.py tests/test_split_brain_bundle.py tests/test_training_budget.py tests/test_training_job.py tests/test_frontier_episodes.py tests/test_frontier_engines.py`: **36 passed**.

## Blockers / Next Operational Step
- Passwordless SSH from this Windows workstation to `nollspark@192.168.68.63` returned `Permission denied` (`BatchMode=yes`), so bundles/deltas are cleanly staged in `state/split-brain/` ready for owner-authorized `scp`/`rsync` sync to Node B.
