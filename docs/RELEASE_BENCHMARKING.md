# Releasing & Benchmarking a Trained, Compressed Qwen 4 Model (`Qwen4-35B-A3B-HELIX`)

## Is Using a Harness Cheating on Benchmarks?

It depends strictly on **which benchmark track** you report and **when** the harness runs:

| Phase / Benchmark Track | Using HELIX Harness / External Solvers? | Verdict |
|---|---|---|
| **Training Time (SFT / RLVR / GRPO)** | **YES** — using `frontier_engines.py`, exact division (`p*q==N`), ECPP, or unit-test runners to filter traces and score rewards | **100% legitimate** (standard RLVR paradigm used by DeepSeek-R1, QwQ, o1/o3). |
| **Track A: Standard Static / Naked-Model Benchmarks** *(MMLU-Pro, GSM8K, MATH-500, AIME, GPQA, HumanEval, LiveCodeBench, IFEval)* | **NO** — evaluating with external calculators, Python, or math engines and reporting as a bare model score | **Cheating if unlabeled.** Must evaluate **merged standalone weights with ZERO external tools** for apples-to-apples leaderboard comparison against stock Qwen 4. |
| **Track B: Agentic / Tool-Augmented Benchmarks** *(SWE-bench Verified, Terminal-Bench, DeepSWE, WorkArena, GAIA, TIR-MATH)* | **YES** — evaluating `Qwen4-HELIX + HELIX Harness` as a named agent system | **100% legitimate and expected**, provided you explicitly disclose the scaffold, tool list, compute budget, and never leak/hardcode test cases. |

**Best practice for public release**: Publish **both columns side-by-side** in `MODEL_CARD.md`:
1. **`Qwen4-35B-A3B-HELIX` (Standalone Weights-Only)** vs Stock `Qwen4-35B-A3B` (same quantization & eval harness, zero tools).
2. **`Qwen4-35B-A3B-HELIX + HELIX Harness` (Tool-Augmented System)** on agentic/TIR suites.

---

## 4-Step Release Pipeline (`Qwen4-35B-A3B-HF` on DGX Spark Node B)

All tooling is already wired across Node A (RTX 5090) and Node B (DGX Spark):

### Step 1 — Train & Decontaminate (`train` Split Only)
- Generate certified RLVR + short-trace reasoning corpora on Node A (`scripts/node_a_train_and_convert.py`, `scripts/frontier_episodes.py`).
- Run fail-closed decontamination (`qwen_learning.model_release.check_decontamination`) against `val`, `frozen_eval`, and public eval prompts (`GSM8K`, `MATH-500`, `HumanEval`, `MMLU-Pro`).
- Train on DGX Spark via `scripts/spark_finetune_run.sh` (using `scripts/ngram_loader.py` `pread` loader, `~4.8 GiB` host RSS) — or live `14B`/`32B NVFP4 QLoRA` inside Spark's `23 GiB` headroom. Select checkpoints strictly on `val`, never on `frozen_eval`.

### Step 2 — Merge Adapter Into Standalone Base Weights
- Fold the gated LoRA adapter directly into the `BF16` HuggingFace weights (`W_merged = W_base + (alpha / r) * B @ A`) via `peft.merge_and_unload()` or `qwen_learning.model_release.merge_lora_weights_numpy`.
- Result: a standard standalone HuggingFace checkpoint that runs anywhere (`vLLM`, `SGLang`, `llama.cpp`, `Ollama`, `transformers`) with **zero HELIX runtime dependency**.

### Step 3 — Activation-Weighted (`imatrix` / AWQ) Compression for Public Release
Never ship uncalibrated naive 2-bit/4-bit base weights; always calibrate channel importance (`sqrt(E[x_j^2])`) first:
1. **Standard GGUF Release (`llama.cpp-b12994` on Spark)**:
   - Convert merged HF weights with `convert_hf_to_gguf.py --outtype bf16`.
   - Compute `imatrix` with `llama-imatrix` over diverse general + reasoning calibration text (never eval sets!).
   - Quantize with `--imatrix`:
     - **`UD-Q4_K_XL` (~20 GB)** — primary daily driver (~1.8× faster than `UD-Q8_K_XL` on Spark, near-lossless).
     - **`IQ4_XS` / `IQ3_XXS` / `IQ2_XXS`** — ultra-compact imatrix-calibrated releases.
2. **Blackwell Fast GPU Release (`NVFP4` / `FP8`)**:
   - Export `FP8` (`e4m3fn`) or `NVFP4` (`ModelOpt` / `vLLM` / `TensorRT-LLM`) for native 5th-Gen Tensor Core speed (measured **4.17× faster than `bf16`**, **7.85× faster than `fp32`** on RTX 5090 `4096×11008` FFN shapes).
3. **HELIX Native `int4_group` / `int4_svd` + AWQ `imatrix`**:
   - Implemented in `qwen_learning/neural_compress.py` + `qwen_learning/model_release.py` (`collect_activation_imatrix` + activation-weighted per-group clip search).

### Step 4 — Publish With Dual-Track `MODEL_CARD.md`
- Run `scripts/qwen_release_pipeline.py --task standalone-release` to verify zero-tool standalone metrics (`val_ppl`, `frozen_ppl`, JSON schema validity, tok/s), generate `MODEL_CARD.md` + `release_manifest.json`, and preserve base-model license attribution (`Apache-2.0` / Qwen license `NOTICE`).
