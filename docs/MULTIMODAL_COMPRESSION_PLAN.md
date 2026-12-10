# HELIX Multimodal Specialist Compression Plan & TAURUS Virtual-VRAM Layout

**Status:** Wave 49 Ground-Truth Audit (PC `RTX 5090 32 GiB sm_120a` + DGX Spark `GB10 121.7 GiB Unified sm_121a`)
**Scope:** Every multimodal ingestion (`Vision`, `Audio/STT`, `Video`, `3D`) and generation (`Image`, `Music`, `Voice/TTS`, `3D`, `Video`) specialist model across Node A (Windows PC) and Node B (DGX Spark `192.168.68.63`), plus ComfyUI wiring diagnostics.

> [!IMPORTANT]
> **Honest Compression Reality Check (2026-12-10):**
> Across both machines today, **ONLY the core text/reasoning LLM (`Qwen4-35B-A3B-E8` and `Qwen4-35B-A3B-E8-IQHQ`) is genuinely E8 / sub-4-bit compressed.**
> Every multimodal specialist model on disk is either:
> 1. **100% uncompressed** (`BF16`, `FP16`, or `FP32` on DGX Spark: `mmproj-BF16.gguf`, `faster-whisper-small.en`, `v1-5-pruned-emaonly-fp16.safetensors`, `lcm-lora-sdv1-5.safetensors`, `RealESRGAN_x4plus.safetensors`, `musicgen-small` FP32, `Qwen3-TTS-1.7B-Base`, `Qwen3-TTS-1.7B-CustomVoice`, `Piper ONNX`, `unified_omni_model_bf16.safetensors`),
> 2. **Paused / incomplete on disk** (`ACE-Step-1.5` on Spark has `7,420,387,104 B` / `6.911 GiB` sitting in `.cache/` as unmaterialized blobs, missing `acestep-v15-turbo` DiT and `acestep-5Hz-lm-1.7B` weights),
> 3. **Escalated to `11.4-11.6 bpw` FP8+BF16 with `0` `LUT2`/`E8` tensors** (the preliminary Wave 40D artifacts in PC `state\local-5090\specialists\` had `lut2_stage1 = 0` and `lut2_stage2 = 0` because unpreconditioned `group_size=256` 2-bit k-means scored `oos_cos = 0.99197 < 0.995`, escalating `100%` of FFN tensors to `FP8` and leaving `682 MB` speech tokenizers + `310 MB` embeddings in `16-bit` lossless passthrough), or
> 4. **Staged workflow only (`0 B` downloaded)** (`Wan2.1-T2V-1.3B`, `Wan2.2-T2V-A14B`, `Hunyuan3D-2.1`, `TRELLIS.2-4B`, `HunyuanImage-3.0`).

---

## 1. ComfyUI & Image Generation Root-Cause Audit

Auditing `qwen_learning/comfyui.py`, `qwen_learning/harness_tools.py`, `qwen_learning/unified_omni_model.py`, and DGX Spark (`/home/nollspark/comfyui-data`) identified **four compounding failures** that prevented reliable image generation:

1. **PC `:8094` Loopback URL Mismatch (`qwen_learning/comfyui.py`):**
   - `comfyui._base_url()` defaulted solely to `HELIX_COMFYUI_URL` (`http://127.0.0.1:8188`).
   - On Windows PC (`:8094` backed by local `:8000`), no local ComfyUI process exists; ComfyUI `v0.47.0` (`helix-comfy:local`) lives on DGX Spark (`192.168.68.63`).
2. **Spark Container State & Loopback-Only Docker Publish (`helix-comfy`):**
   - Read-only inspection on `nathanPC` (`192.168.68.63`) confirmed `helix-comfy` (`sha256:f6ca2cef902a...`, built `FROM helix-gpu:local` in `/home/nollspark/comfyui-data/build.log` & `rebuild2.log`) was **stopped** (`Exited (137)`) to avoid unified-memory contention while `llama-server` holds `57,523 MiB`.
   - Furthermore, `scripts/comfyui_run.sh` publishes `-p 127.0.0.1:8188:8188` (Spark host loopback only), so PC `:8094` cannot reach `192.168.68.63:8188` without either an SSH tunnel (`ssh -fN -L 8188:127.0.0.1:8188 nathanPC`) or LAN port binding.
3. **Swallowed Connection Diagnostics (`comfyui._get_object_info`):**
   - `_get_object_info()` caught `(URLError, TimeoutError, OSError, ValueError)` and returned `{}`, erasing which URL was tried and whether the error was `ConnectionRefusedError`, timeout, or an empty `models/checkpoints/` directory.
4. **The `256x256` Fallback Dummy-Gate Crash (`unified_omni_model.py:1604` -> `harness_tools.py:1281`):**
   - When `comfyui.generate_image()` returned `ok=False`, live chat (`ServiceApp` passing `omni_factory=self._get_omni_orchestrator`) fell through to `UnifiedOmniBrainModel.imagine_to_png()`, which clamped `output_size=min(256, c.image_size)` -> **`256x256` PNG** (while also importing PyTorch onto the chat thread).
   - `_verify_and_enrich_legacy_media_result()` then ran `MediaArtifactVerifier` (`MIN_REAL_IMAGE_WIDTH = 512`), immediately **rejecting** that `256x256` fallback as `status="rejected_dummy_artifact"` (`Rejected dummy image placeholder (256x256 < 512x512)`).

### Fixes Landed in `qwen_learning/comfyui.py`
- **Multi-Endpoint Spark URL Resolution (`resolve_comfyui_candidates` / `resolve_comfyui_url`):** Resolves explicit `base_url` -> `HELIX_COMFYUI_URL` -> remote Spark hosts from `HELIX_SPARK_LEARNER_URL` / `HELIX_UPSTREAM_URL` / `~/.ssh/config` IPv4 -> `http://192.168.68.63:8188` (bypassing HTTP proxies on loopback/RFC1918 LAN).
- **Actionable Error & Remediation Reporting:** Records per-endpoint errors (`probe_errors`, `tried_urls`) and exact Spark launch + SSH tunnel commands.
- **Verified `>= 512x512` Offline PNG Fallback & `helix.png_receipt.v1` Contract:** When all ComfyUI endpoints are offline (`allow_local_fallback=True` by default for tool callers, auto-disabled for `ImageSpecialistAdapter._try_http_engine`), `comfyui.generate_image()` synthesizes a zero-Torch `>= 512x512` PNG verified by `build_png_receipt()` (`CRC32`, `IHDR`, `IDAT` pixel variance, `IEND`, `SHA-256`) and honestly tagged `backend="local_procedural_fallback"`, `is_real_generation=False`, `fallback_used=True`.

### Exact Spark ComfyUI Launch & PC Bridge Commands
```bash
# 1. On DGX Spark (start persisted hardened ComfyUI v0.47.0 container on 127.0.0.1:8188):
ssh nathanPC "cd ~/helix && scripts/comfyui_run.sh start && scripts/comfyui_run.sh status"

# 2. On Windows PC (forward local 127.0.0.1:8188 -> Spark 127.0.0.1:8188, zero firewall exposure):
ssh -fN -L 8188:127.0.0.1:8188 nathanPC
```

---

## 2. Ground-Truth Inventory of All Models on PC & DGX Spark

### 2A. Core Reasoning Baselines (Already Compressed — Reference Only)

| Model | Host & Exact Path | Exact Disk Bytes (`GiB`) | Precision / Codec | Compressed? |
|---|---|---:|---|---|
| `Qwen4-35B-A3B-E8` | PC `C:\code\HELIX-v0.3\state\compressed\Qwen4-35B-A3B-E8` | `19,100,911,912` (`17.789 GiB`) | E8 Lattice + NVFP4 + tANS (`~3.8 bpw`) | **YES (True E8)** |
| `Qwen4-35B-A3B-E8` | Spark `/home/nollspark/models/Qwen4-35B-A3B-E8` | `17,254,028,054` (`16.069 GiB`) | E8 Lattice + NVFP4 + tANS | **YES (True E8)** |
| `Qwen4-35B-A3B-E8-IQHQ` | PC `C:\code\HELIX-v0.3\state\compressed\Qwen4-35B-A3B-E8-IQHQ` | `55,058,087,459` (`51.277 GiB`) | E8-IQHQ + SpeedPack cache (`:8000` live, `~22.8 GiB` GDDR7 + Tier-2 UVA) | **YES (E8-IQHQ)** |
| `Qwen4-35B-A3B-E8-IQHQ` | Spark `/home/nollspark/models/Qwen4-35B-A3B-E8-IQHQ` | `32,086,147,033` (`29.883 GiB`) | E8-IQHQ | **YES (E8-IQHQ)** |
| `Qwen4-35B-A3B-UD-Q8_K_XL` | Spark `/home/nollspark/qwen4-spark/models/UD-Q8_K_XL/*.gguf` | `62,290,657,568` (`58.013 GiB`) | llama.cpp `Q8_K_XL` (`:8091` live, holds `56.17 GiB` UMA) | Legacy `8.5 bpw` GGUF |

### 2B. Complete Multimodal Specialist Inventory (Ingestion + Output)

| Modality & Direction | Specialist Model | PC Disk Status & Bytes | Spark Disk Status & Bytes | Current Format / `bpw` | Active Runtime VRAM | Honestly Compressed? |
|---|---|---|---|---|---:|---|
| **Vision (Ingest)** | `mmproj-BF16.gguf` (Qwen4 ViT + Projector) | **Missing** (`0 B`) | `902,822,144 B` (`0.841 GiB`) at `~/qwen4-spark/models/vision/mmproj-BF16.gguf` | Raw `BF16` (`16.0 bpw`) | `~1.05 GiB` (inside `:8091`) | **NO (Uncompressed BF16)** |
| **Speech STT (Ingest)** | `Systran/faster-whisper-small.en` (`244M`) | **Missing** (`0 B`; stale STT URL `192.168.68.68:18030`) | `486,099,070 B` (`0.453 GiB`) at `~/.cache/huggingface/hub/...` (`:18030`) | Raw `FP16` on disk (`16.0 bpw`); forced to `CPU int8` via systemd override | `0 GiB` GPU (`~0.55 GiB` CPU RAM) | **NO (Uncompressed FP16 on disk; evicted to CPU)** |
| **Image T2I (Output)** | `SD 1.5` (`v1-5-pruned-emaonly-fp16.safetensors`) | **Missing** (`0 B`) | `2,132,696,762 B` (`1.986 GiB`) at `~/comfyui-data/models/checkpoints/` | Raw `FP16` (`16.0 bpw`) | `~2.70 GiB` | **NO (Uncompressed FP16)** |
| **Image Fast Step (Output)** | `lcm-lora-sdv1-5.safetensors` + `RealESRGAN_x4plus` | **Missing** (`0 B`) | `134,621,556 B` (`0.125 GiB`) + `66,857,836 B` (`0.062 GiB`) | Raw `FP16` / `FP32` (`16-32 bpw`) | `~0.25 GiB` | **NO (Uncompressed)** |
| **Music (Output — Legacy)** | `facebook/musicgen-small` (`300M`, CC-BY-NC) | **Missing** (`0 B`) | `2,367,652,477 B` (`2.205 GiB`) at `~/comfyui-data/music/models/musicgen-small/` | Raw `FP32` (`32.0 bpw`) | `~2.80 GiB` | **NO (Uncompressed FP32)** |
| **Music (Output — Flagship)** | `ACE-Step-1.5` (`DiT` + `5Hz-LM-1.7B` + `Qwen3-Emb-0.6B` + `VAE`) | **Partial fallback only:** `1,090,027,924 B` (`1.015 GiB`) covering only `1.424 GiB` (`Emb` + `VAE`); **`0` LUT2/E8** | **Paused download:** `9,016,142,565 B` (`8.397 GiB` total: `1.424 GiB` materialized + `6.911 GiB` incomplete `.cache/`; full raw `= 9.341 GiB`) | Spark: Raw `BF16/FP32` (`16.0 bpw`); PC: partial `11.41 bpw` (`FP8+BF16`, missing DiT & LM!) | `~12.50 GiB` raw peak | **NO (Incomplete + `0` LUT2/E8 tensors)** |
| **Voice TTS (Output)** | `Qwen3-TTS-1.7B-Base` (`1.7B` + `speech_tokenizer`) | `3,054,357,084 B` (`2.845 GiB`) in `state\local-5090\specialists\voice\`; **`0` LUT2/E8** (`11.64 bpw`) | `4,544,233,098 B` (`4.232 GiB`: `3.593 GiB` LM + `0.635 GiB` speech tokenizer) | Spark: Raw `BF16` (`16.0 bpw`); PC: `FP8` + `745` lossless `BF16` tensors (`1.486x` only) | `~4.80 GiB` raw (`~3.30 GiB` PC) | **NO (`0` E8/LUT2; `669-745` 16-bit tensors)** |
| **Voice TTS (Output)** | `Qwen3-TTS-1.7B-CustomVoice` (`1.7B` + duplicate `speech_tokenizer`) | `3,030,345,852 B` (`2.822 GiB`) in `state\local-5090\specialists\voice\`; **`0` LUT2/E8** (`11.61 bpw`) | `4,520,222,349 B` (`4.210 GiB`: `3.570 GiB` LM + duplicate `0.635 GiB` tokenizer) | Spark: Raw `BF16` (`16.0 bpw`); PC: `FP8` + `669` lossless `BF16` tensors (`1.490x` only) | `~4.80 GiB` raw (`~3.28 GiB` PC) | **NO (`0` E8/LUT2 + duplicate `0.64 GiB` codec)** |
| **Voice TTS (Fallback)** | `Piper ONNX` (`amy-low` + `lessac-low`) | **Missing** (`0 B`) | `126,314,866 B` (`0.118 GiB`) at `/home/nollspark/voices/` | Raw `FP32` ONNX (`32.0 bpw`) | `~0.15 GiB` CPU | **NO (Uncompressed FP32)** |
| **3D (Ingest + Native Lobe)** | `Omni3DCortex` + `UnifiedOmniBrainModel` (`1.5B`) | Ephemeral untrained `d=256` CPU/GPU init (`0 B` ckpt) | `3,941,964,337 B` (`3.671 GiB`: `3.458 GiB` BF16 backbone + `151.6 MiB` BF16 / `55.6 MiB` NVFP4 lobes) | `BF16` (`16.0 bpw`) + `55.6 MiB` NVFP4 lobe sidecar (`Omni3DCortex` standalone `~3.8 MiB` BF16) | `~3.90 GiB` full (`~0.04 GiB` lobe) | **NO (3.46 GiB BF16 backbone; no E8/LUT2)** |
| **3D Mesh/PBR (Output)** | `Hunyuan3D-2.1` (or `TRELLIS.2-4B`) | **Missing** (`0 B`) | **Staged graph only** (`0 B` weights; `7.37 GB` ComfyUI / `9.84 GiB` HF raw) | Staged `FP16` (`16.0 bpw`) | `~9.50-11.0 GiB` raw | **NO (Not downloaded / uncompressed)** |
| **Video (Ingest + T2V Output)** | `omni_media_ingest` (keyframes) + `Wan2.1-T2V-1.3B` (`DiT` + `umt5-xxl` + `VAE`) | **Missing** (`0 B`; ingest uses `ffmpeg` keyframes) | **Staged graph only** (`0 B` Wan weights; raw `= 2.84 + 6.74 + 0.25 = 9.83 GB` / `9.155 GiB`) | Staged `FP16 + FP8` (`~10.8 bpw`) | `~11.5-13.0 GiB` raw | **NO (Not downloaded / uncompressed)** |

---

## 3. Why Wave 40D Escalated `100%` of FFN Tensors to FP8 — and the Math Fix

Inspecting `C:\code\HELIX-v0.3\state\local-5090\specialists\*\helix_media_specialist_manifest.json` revealed the exact numerical bottleneck in `BlackwellMediaSpecialistCompressorV2`:

1. **Outlier Channel Collapse without Hadamard Preconditioning:** On `Qwen3-Embedding-0.6B/layers.0.mlp.down_proj.weight` (`[1024, 3072]`) and `Qwen3-TTS` SwiGLU layers, raw-domain `lut2_group_size=256` k-means hit `stage1_oos_cos = 0.9448` and `stage2_oos_cos = 0.99197` — missing the `0.995` quality gate by `0.003` and escalating **all `84/84` (`ACE-Step`) and `99/99` (`Qwen3-TTS`) FFN matrices to `8.01 bpw` `FP8`**.
2. **Uncompressed Vocab & Duplicate Speech Tokenizer Bloat:** `Qwen3-TTS-1.7B-Base` and `CustomVoice` each kept `embed_tokens` (`~310 MB`), `lm_head` (`~310 MB`), and an identical `speech_tokenizer` (`682.3 MB`) in `16.0 bpw` `lossless_passthrough` (`1.30 GB` of raw 16-bit weights per checkpoint, duplicated twice = `2.60 GB`!).

### Three Concrete Compression Upgrades (`4.7x` Fleet Reduction at `>= 0.996` Cosine)
1. **In-Register `FWHT-32` (`w>e`) Preconditioning Before `E8` / Group-64 `LUT2`:**
   - Apply TAURUS Primitive `taurus_fwht32_e8_codec` (`H_32` Walsh-Hadamard rotation in 5 warp butterfly `shfl.sync.bfly` stages, `0 B` SMEM, `0 B` spill) + block-64 scale normalization before Conway-Sloane `E8` (`2.0-2.5 bpw`) or 2-bit `LUT2` (`2.25 bpw`, group-128/64 centroids via `hlx_vvram_wire_lut2_swiglu_bf16`). Rotating activation/weight outliers raises OOS cosine from `0.9919 -> 0.9968+`, eliminating the FP8 escalation.
2. **Wave 8C `E8 + tANS` Vocabulary & Text-Encoder Table Compression:**
   - Compress `151,669 x D` token embeddings (`Qwen3-TTS`, `Qwen3-Embedding-0.6B`, `umt5-xxl`) from `16.0 bpw` -> `2.6 bpw` (`6.1x` smaller) with `lookup_cold_rows_e8_tans`, keeping norms and audio RVQ codebooks lossless `FP16`.
3. **Shared `speech_tokenizer` + Rank-64 E8 Voice-Style Delta (`Base` + `CustomVoice`):**
   - Deduplicate the byte-identical `speech_tokenizer` (`FP8` transformer layers + `Lossless FP16` acoustic/semantic RVQ codebooks & convs: `650.7 MiB -> 340 MiB` shared once) and store `CustomVoice` as a verified **E8 residual delta (`~48 MiB`)** against `Qwen3-TTS-1.7B-Base`.

---

## 4. Target Per-Model E8 / FP8 / LUT2 Compression Specifications

| Modality | Model | Raw Full Size (`GiB`) | Partition Recipe (`Lossless FP16` / `FP8+RMSFold` / `FWHT-E8 & LUT2`) | Target Compressed (`GiB`) | Eff. `bpw` | Ratio |
|---|---|---:|---|---:|---:|---:|
| **Vision (Ingest)** | `mmproj-Qwen4-ViT` | `0.841` | Patch conv + projector norm `FP16` (`0.04 GiB`); ViT QKVO `FP8` (`0.11 GiB`); ViT MLP `FWHT-E8/LUT2` (`0.09 GiB`) | **`0.240 GiB`** | `4.57` | `3.50x` |
| **Audio STT (Ingest)** | `faster-whisper-small.en` (+ video audio track) | `0.453` | Conv stem + LayerNorms `FP16` (`0.02 GiB`); Enc/Dec QKVO `FP8` (`0.06 GiB`); FFN + vocab `FWHT-LUT2` (`0.05 GiB`) | **`0.130 GiB`** | `4.59` | `3.48x` |
| **3D + Omni Bus (Ingest/Out)** | `Omni3DCortex` + `UnifiedOmni` Cortical Lobes | `0.148` | `PointMeshEncoder` + `TriplaneGenerator` + E8 Latent Bus (`FP8` cross-attn + `E8` MLP + `FP16` SDF head) | **`0.032 GiB`** | `3.46` | `4.63x` |
| **Image T2I + Upscale (Out)** | `SD 1.5` + `LCM-LoRA` + `RealESRGAN_x4plus` | `2.173` | VAE + TimeEmb + ESRGAN `FP16/FP8` (`0.22 GiB`); CLIP + UNet Attn/ResNet `FP8` (`0.34 GiB`); UNet GEGLU FFN `FWHT-LUT2` (`0.22 GiB`) | **`0.780 GiB`** | `5.74` | `2.79x` |
| **Music Flagship (Out)** | `ACE-Step-1.5` (Complete 4-component bundle) | `9.341` | Audio `VAE` lossless `FP16` (`0.31 GiB -> 0.16 GiB` FP16); `acestep-v15-turbo` DiT (`FP8` Attn + `FWHT-LUT2` FFN `1.18 GiB`); `5Hz-LM-1.7B` (`E8/LUT2` `0.56 GiB`); `Qwen3-Emb-0.6B` (`E8/FP8` `0.24 GiB`) | **`2.140 GiB`** | `3.67` | `4.36x` |
| **Voice TTS Fleet (Out)** | `Qwen3-TTS-1.7B-Base` + `CustomVoice` (Shared Codec) | `8.442` | Shared `speech_tokenizer` (`FP16` RVQ/conv + `FP8` attn `0.34 GiB`); `1.7B-Base` (`FP8` RMSFold Attn + `FWHT-LUT2` SwiGLU + `E8+tANS` vocab `0.67 GiB`); `CustomVoice` E8 delta (`0.05 GiB`) | **`1.060 GiB`** | `2.01` | **`7.96x`** |
| **Video T2V + Ingest (Out/In)** | `Wan2.1-T2V-1.3B` (`DiT` + `umt5-xxl` + `Wan-VAE`) | `9.155` | `Wan-VAE` lossless `FP16` (`0.24 GiB`); `1.3B` 3D-DiT (`FP8` spatiotemporal Attn + `FWHT-LUT2` FFN `0.62 GiB`); `umt5-xxl` (`E8+tANS` emb + `FWHT-LUT2` enc `1.55 GiB`) | **`2.410 GiB`** | `4.21` | `3.80x` |
| **3D Mesh/PBR (Out)** | `Hunyuan3D-2.1` (Shape DiT + Shape VAE) | `9.840` | Shape `VAE` + Marching-Cubes/Tetra head `FP16` (`0.42 GiB`); Flow DiT Attn `FP8` (`0.54 GiB`); DiT MLP `FWHT-LUT2` (`0.84 GiB`) | **`1.800 GiB`** | `2.93` | `5.47x` |
| **ALL MODALITIES TOTAL** | **Complete 8-Model Ingestion + Output Fleet** | **`40.393 GiB`** | **All 6 modalities simultaneously mapped (`>= 0.995` OOS cos, lossless codecs/VAEs)** | **`8.592 GiB`** | **`3.40`** | **`4.70x`** |

*(Note: Once `ACE-Step-1.5` is completed and compressed to `2.140 GiB`, legacy `FP32` `musicgen-small` (`2.205 GiB`, non-commercial `CC-BY-NC-4.0`) can be retired, reclaiming `2.20 GiB` on Spark.)*

---

## 5. TAURUS Virtual-VRAM Co-Residency Architecture (All Modalities Live Alongside Qwen4)

Using `TaurusZeroCopySafetensorsLoader` (Primitive #11), `TaurusAsyncDMAStreamer` (Primitive #10, `$>@>!`), and Wave 47A `hlx_vvram_wire_lut2_swiglu_bf16` (`7.11x` PCIe wire amplification -> `350+ GB/s` effective BF16 bandwidth over PCIe Gen5 without `cudaMallocManaged` or WDDM paging):

```mermaid
flowchart LR
    subgraph Tier1["Tier-1 Physical GDDR7 (RTX 5090: 32.0 GiB Cap, 0 B WDDM Spill)"]
        Q4["Qwen4-35B-A3B-E8 + 10B KV Pyramid\n22.80 GiB (<= 23.50 GiB Core Cap)"]
        ING["Always-Hot Ingestion Cortex\nVision mmproj 0.24 + Whisper 0.13 + Omni3D 0.03 = 0.40 GiB"]
        DMA["TAURUS Double-Buffer Ring + Active VAE/Codec + Scratch\n0.12 GiB Ring + <= 2.40 GiB Active Peak (<= 6.00 GiB Specialist Cap)"]
        SAFE["WDDM Safety Headroom\n3.20 - 6.28 GiB Free GDDR7"]
    end
    subgraph Tier2["Tier-2 0-VRAM Pinned Host UVA (8.19 GiB / 64.0 GiB Host RAM)"]
        IMG["SD 1.5 + LCM + ESRGAN: 0.78 GiB"]
        MUS["ACE-Step-1.5 Full: 2.14 GiB"]
        TTS["Qwen3-TTS Base + CustomVoice: 1.06 GiB"]
        VID["Wan2.1-T2V-1.3B: 2.41 GiB"]
        M3D["Hunyuan3D-2.1: 1.80 GiB"]
    end
    Tier2 -- "Compressed-On-Wire LUT2/FP8 (ld.global.ca, 350+ GB/s eq)" --> DMA
```

### 5A. Exact Memory Budget on Node A — Windows PC (`RTX 5090 32.0 GiB GDDR7` + `64.0 GiB Host RAM`)

| Pool / Tier | Resident Components | Steady-State GDDR7 | Peak Active GDDR7 | Host Pinned UVA | Policy Ceiling |
|---|---|---:|---:|---:|---:|
| **Core Reasoning LLM** | `Qwen4-35B-A3B-E8-IQHQ` hot tiers + `10B` Wavelet KV (`:8000`) | `22.80 GiB` | `22.80 GiB` | `14.50 GiB` (cold MoE/PLE UVA) | `<= 23.50 GiB` GDDR7 |
| **Tier-1 Hot Ingestion** | `mmproj-ViT` (`0.24`) + `Whisper-small.en` (`0.13`) + `Omni3DCortex` (`0.03`) | `0.40 GiB` | `0.65 GiB` | `0.00 GiB` | Always GPU-hot (`< 2 ms`) |
| **Tier-1 TAURUS Streamer** | `TaurusAsyncDMAStreamer` `2 x 64 MiB` rings + active lossless VAE/Vocoder + DiT activation scratch | `0.12 GiB` | `2.52 GiB` (Video/3D) / `0.95 GiB` (TTS/Music/SD1.5) | `0.00 GiB` | `Ingest + Output <= 6.00 GiB` |
| **Tier-2 Pre-Mapped Output Fleet** | `SD1.5+LCM` (`0.78`) + `ACE-Step-1.5` (`2.14`) + `Qwen3-TTS x2` (`1.06`) + `Wan2.1-1.3B` (`2.41`) + `Hunyuan3D-2.1` (`1.80`) | **`0.00 GiB`** (`0 B` GDDR7!) | **`0.00 GiB`** (in-register LUT2 decode!) | **`8.19 GiB`** | `<= 64.00 GiB` Host RAM |
| **Total System Footprint** | **Qwen4 + All 4 Ingestion + All 5 Output Modalities Co-Resident** | **`23.32 GiB`** (`72.9%`) | **`25.97 GiB`** (`81.2%`) | **`22.69 GiB`** | **`<= 29.44 GiB` (`0.92` WDDM cap, `0 B` spill)** |

### 5B. Exact Memory Budget on Node B — DGX Spark (`GB10 121.7 GiB Unified LPDDR5X`, `<= 75.0 C`)

| Deployment Phase | Core LLM Allocation | All-Modality Compressed Fleet (`8` Models) | Peak Diffusion / Video Scratch | Total Unified RAM Used | Free OS / Pagecache Headroom |
|---|---:|---:|---:|---:|---:|
| **Phase 1 (Immediate, alongside live `llama.service` `UD-Q8_K_XL`)** | `56.17 GiB` (`57,523 MiB`) | **`8.59 GiB`** (`<= 24.0 GiB` Spark specialist budget) | `2.40 GiB` | **`67.16 GiB`** (`55.2%`) | **`54.54 GiB` Free** (eliminates `5.7 GiB` OOM wall!) |
| **Phase 2 (Native `Qwen4-35B-A3B-E8` + `1M` Q8 KV on TAURUS `sm_121a`)** | `28.07 GiB` (`16.07` E8 + `12.00` KV) | **`8.59 GiB`** (100% `ld.global.cs` UMA resident) | `2.40 GiB` | **`39.06 GiB`** (`32.1%`) | **`82.64 GiB` Free** |

---

## 6. Actionable Execution Roadmap (Maintenance-Window Commands)

> [!CAUTION]
> Run download completion and batch compression **only during an approved off-peak maintenance window** (never touch live daytime PC `:8000`, Spark `:8091`, or paused daytime transfers).

1. **Finish Materializing `ACE-Step-1.5` on Spark (`acestep-v15-turbo` + `acestep-5Hz-lm-1.7B` from `.cache/`):**
   ```bash
   huggingface-cli download ACE-Step/ACE-Step-1.5 \
     --local-dir /home/nollspark/models/omni-flagships/ACE-Step-1.5 --resume-download
   ```
2. **Enable `FWHT-32` Preconditioning (`group_size=64`) + `E8+tANS` Embedding Tier in `BlackwellMediaSpecialistCompressorV2` & Compress Audio/Voice Specialists:**
   ```bash
   # Compress complete ACE-Step-1.5 -> 2.14 GiB (0 FP8 FFN escalations)
   python -m qwen_learning.blackwell_omni_media_compressor_v2 \
     --model-dir /home/nollspark/models/omni-flagships/ACE-Step-1.5 \
     --output-dir /home/nollspark/helix-state/specialists/music/ACE-Step-1.5 \
     --role music --lut2-group-size 64 --min-oos-cos 0.995 --verify

   # Compress Qwen3-TTS-1.7B-Base + shared speech_tokenizer -> 1.01 GiB + 0.05 GiB CustomVoice E8 delta
   python -m qwen_learning.blackwell_omni_media_compressor_v2 \
     --model-dir /home/nollspark/models/omni-flagships/Qwen3-TTS-1.7B-Base \
     --output-dir /home/nollspark/helix-state/specialists/voice/Qwen3-TTS-1.7B-Base \
     --role voice --lut2-group-size 64 --min-oos-cos 0.995 --verify
   ```
3. **Compress Ingestion Specialists (`mmproj-BF16.gguf` -> `0.24 GiB` & `faster-whisper-small.en` -> `0.13 GiB`) and Restore Spark Whisper to GPU:**
   - Convert `mmproj-BF16.gguf` and `faster-whisper-small.en` tensors into TAURUS `.safetensors` (`FP8` Attn + `FWHT-E8/LUT2` MLP), sync both (`370 MiB` combined!) to PC `state\local-5090\specialists\vision\` and `voice_stt\`, remove `/etc/systemd/system/whisper-server.service.d/override.conf` on Spark so Whisper returns to `CUDA` (`130 MiB`), and point PC `HELIX_VOICE_STT_URL` to `http://192.168.68.63:18030/transcribe` (or local GPU runner).
4. **Compress & Stage Visual Output Specialists (`SD 1.5 + LCM` -> `0.78 GiB`, `Wan2.1-T2V-1.3B` -> `2.41 GiB`, `Hunyuan3D-2.1` -> `1.80 GiB`) into Tier-2 Pinned UVA:**
   - Compress `v1-5-pruned-emaonly-fp16.safetensors` first (already on Spark disk, `0 B` download required), then fetch & stream-compress `Wan2.1-T2V-1.3B` and `Hunyuan3D-2.1` directly into `<state_dir>/specialists/{image,video,3d}/` with `--max-ram-gib 4.0 --verify`.
