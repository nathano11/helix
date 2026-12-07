# HELIX Universal Neural & Media Compression (`neural_compress.py`)

Applies HELIX's sparse-structure + low-rank SVD + packed `int2`/`int4` compression across **Image Diffusion (DiT / UNet / VAE)**, **Video (Wan2.1)**, **Voice & Audio (Piper VITS / Whisper / MusicGen)**, **Vision (DINOv3 / BiRefNet)**, **LLMs (Qwen)**, and **LoRA / Sieve Controllers**.

## Honest Physics of 130× VRAM Reduction

Round 27 GPU Block Lanczos achieved **132× (~130×) exact VRAM reduction** (`14.9 GB` dense bitmatrix → `112.8 MB` CSR) via **99.988% algebraic sparsity**. For neural weights, pure dense quantization alone caps at `~7.5×` (`fp32 → int4`) or `~14×` (`fp32 → int2`). Reaching **32×–130×+** on neural weights requires **compounding orthogonal axes**:

| Compression Tier | Profile | VRAM Reduction vs FP32 | Typical Cosine Similarity | Best Use Case |
|---|---|---:|---:|---|
| **Tier 1 (Drop-in Base Fidelity)** | `int4_group` / `int4_svd` | **6.6× – 7.5×** (~3.5× vs bf16) | **0.9938 – 0.9960+** | Full Image/Video/Voice/LLM base weights (Z-Image-Turbo, SD1.5, Wan2.1, MusicGen, DINOv3, Qwen) |
| **Tier 2 (Compact Dense)** | `int2_group` | **11× – 14×** (~5.5× vs bf16) | **0.92 – 0.95** | Trained LoRA deltas, draft heads, aggressive edge weights |
| **Tier 3 (130× Compounded SVD + Packed Quant)** | `svd_int2` / `svd_int4` | **73× – 131×+** | **>0.99** on low-rank adapters; **0.37 – 0.48** zero-shot on full-rank base weights (requires distillation/QAT) | LoRA/ControlNet/voice-clone adapters, 250k sparse controllers, distilled student layers |
| **Tier 4 (CSR Sparse + `int2`)** | `sparse_int2` | **20× – 130×+** (sparsity-dependent) | Task-dependent | Pruned FFN gates & high-dimensional sparse controllers |

**Key empirical rate-distortion finding (measured on RTX 5090):**
- On **low-rank adapters / LoRAs / sparse heads** (steep singular spectrum), spending the 130× byte budget on `svd_int4` (half the rank, 4 bits/weight) achieves **>0.99 cosine** vs `0.888` for `svd_int2` (25× lower MSE and 2× fewer FLOPs).
- On **full-rank pretrained foundation weights** (flat singular spectrum like DINOv3 / BiRefNet / Qwen base), `svd_int2` preserves 2× more singular modes and outperforms `svd_int4` at 130× (`0.451` vs `0.408` on DINOv3), while **drop-in production quality** requires Tier 1 (`int4_group` / `int4_svd` / Blackwell `NVFP4`, `>0.994` cosine).

## Streaming Conversion CLI (Zero Source Mutation, < 2 GB Peak VRAM)

```bash
# Benchmark fp32 vs bf16 vs fp8 vs 130x svd_int2 on RTX 5090
python scripts/node_a_train_and_convert.py --task gpu-bench

# Convert local image/vision/LLM checkpoints into state/compressed-models/
python scripts/node_a_train_and_convert.py --task convert-media --profiles int4_group int4_svd svd_int2 --target-ratio 130

# Train Stage 1 (250k int2 controller) + Stage 2 (certified multi-band bundle) + Stage 3 (live RLVR/GRPO)
python scripts/node_a_train_and_convert.py --task train-split-brain --per-band 16

# Train RTX 5090 bf16 LoRA on cached Qwen2.5-1.5B-Instruct + compress to int2 delta
python scripts/node_a_train_and_convert.py --task train-lora-gpu --lora-steps 36
```

## Maximum-Speed Playbook Across Every Modality (RTX 5090 + DGX Spark)

1. **LLM Serving on DGX Spark (`deploy/serve-1m-vision.sh`)**:
   - **KV Cache `q8_0/q4_0`**: Switching `-ctk q8_0 -ctv q8_0` → `-ctk q8_0 -ctv q4_0` (or `q4_0/q4_0`) frees **15–25 GiB** on 1M context and speeds up long-context decode **1.4×–1.8×** (bandwidth-bound on 273 GB/s LPDDR5x).
   - **Weights `UD-Q8_K_XL` → `UD-Q4_K_XL` / `NVFP4`**: Frees another **16–19 GiB** and boosts Spark decode **~1.7×–2.0×** (`48 → 80+ t/s`), allowing **2-slot 1M + ComfyUI + 14B NVFP4 QLoRA learner** to co-reside safely.
   - **MTP + N-gram / Prompt Lookup Speculation**: Combine `--spec-type draft-mtp --spec-draft-n-max 2` with prompt lookup for code/editing/tool-loop turns (**2×–3×** decode on repetitive JSON/code).
2. **Blackwell Matmul & Ping-Pong Dequant (`RTX 5090` / `GB10`)**:
   - **FP8 `torch._scaled_mm` / NVFP4 Tensor Cores**: Measured **7.85× faster than fp32** (**4.17× faster than bf16**) on `4096×11008` FFN shapes on RTX 5090 (`0.0495 ms` vs `0.2067 ms` bf16).
   - **Async Ping-Pong Decode Stream**: Keep all model layers stored in `int4`/`svd_int2` in VRAM, and decode layer $k+1$ into a tiny 2-slot `bf16`/`fp8` scratch buffer on CUDA stream 1 while stream 0 runs Tensor Core GEMM on layer $k$ — avoiding eager per-op unpack launch overhead while preserving peak VRAM reduction.
   - **Blackwell 2:4 Structured Sparsity (`torch.sparse.to_sparse_semi_structured`)**: Native 2× Tensor Core throughput boost on sm_120 / GB10 on top of FP8/NVFP4.
3. **Image Diffusion (Z-Image-Turbo 6B / Qwen-Image 20B / SD1.5 / Flux)**:
   - **SVDQuant / Nunchaku (`NVFP4 + rank-32 fp16 branch`)**: **3.6×–4× VRAM reduction** vs bf16 with **2.5×–3.5× faster** Blackwell inference and near-lossless FID.
   - **TeaCache / First-Block Cache + 4–8 step distillation (Turbo / Hyper / LCM)**: Cuts NFEs **2.5×–5×**; combined with `FP8`/`NVFP4` + `SageAttention` (INT8 QK) + `torch.compile(mode="max-autotune")` delivers **6×–15×** end-to-end speedup.
   - **CPU-offload Text Encoders (`qwen_3_4b`, `qwen_2.5_vl_7b`)**: Text encoding runs once per image; keeping it off GPU immediately recovers **8–9.4 GB VRAM** on RTX 5090 / Spark.
4. **Video Diffusion (Wan2.1 1.3B / 14B)**:
   - Move `umt5_xxl` (`6.74 GB`) to `device="cpu"`, quantize `wan2.1_t2v` to `NVFP4`/`int4_svd` (`2.84 GB → 0.78 GB`), add **CausVid / LightX2V 4-step distilled LoRA (CFG=1)** (`20×2 → 4×1` = **10× fewer passes!**) + **SageAttention** + **Tiled 3D VAE** → drops peak VRAM from **~12 GB → ~2 GB** (fits live Spark alongside `llama-server`!) and renders **8×–15× faster**.
5. **Voice & Music (Piper TTS / Whisper STT / MusicGen-small)**:
   - **MusicGen-small (`deploy/comfyui/music/music_server.py`)**: Currently loads **`torch.float32` (`2.36 GB`)** and falls back to **107.6s CPU** when GPU headroom < 3.2 GB. Converting to `bf16` + `int4_group` (`~350–600 MB`) + static KV cache + `torch.compile` runs on GPU in **~2–4s (25×–50× faster!)** inside Spark's live 1.1 GB ComfyUI headroom.
   - **Piper TTS (`scripts/tts_piper.sh`)**: Replace per-utterance subprocess cold-start (`python3` + 61 MB ONNX reload) with a persistent ONNXRuntime **INT8 dynamic-quantized** daemon (`61 MB → ~16 MB`, streaming chunks) → drops TTFA from **~500 ms → < 40 ms (12×+ faster)**.
   - **Whisper STT (`:18030`)**: Switch to **`faster-whisper` (CTranslate2 INT8) + Silero VAD + `distil-whisper-large-v3`** → **4×–6× faster** transcription at **< 1 GB VRAM**.
6. **2-Node Split-Brain Math + RLVR Training**:
   - **Node A (RTX 5090)**: Runs fast `G=8..16` parallel rollouts on a `NVFP4`/`FP8` actor + live `frontier_engines.py` (GPU+22t CPU SIQS, 28t wave-parallel GNFS, zero-transpose IBDWT, 113 MB Sparse Block Lanczos), emitting verified SHA-256 bundles (`< 5 MB`) and `int2`-compressed LoRA deltas (`452 KB`!).
   - **Node B (DGX Spark 128 GB)**: Runs `14B NVFP4 QLoRA` (`9.89 GiB`, fits live `23 GiB` headroom!) or `32B NVFP4 LoRA` (`18.77 GiB`, fits live `23 GiB` headroom!) — and during a scheduled paused-LLM maintenance window runs `70B NVFP4` Teacher distillation or full-param `7B` bf16 (`70.95 GiB`).
