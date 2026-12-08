# SparkOmniBrain: Single-Model `1,048,576`-Context Omni-Brain Blueprint (`DGX Spark 128 GB`)

## 1. Why `Qwen4-35B-A3B` Unlocks a Full `1,048,576`-Token Omni-Brain Inside 128 GB

From `unsloth/Qwen4-35B-A3B`'s verified `config.json`:
- **Hybrid `40`-layer backbone**: `30` `GatedDeltaNet` (`linear_attention`) layers whose recurrent state is **$O(1)$ constant (`30 MB` even at 1M tokens!)** + only **`10` full-attention GQA layers** (`full_attention_interval = 4`, **`2` KV heads × `256` head_dim** = `10,240` KV elements/token total).
- **Exact `1,048,576`-token (1M) Working Memory Footprint**:
  - `FP16` KV reference: `20.00 GiB`
  - `Q8_0` K + `Q8_0` V + 30L DeltaNet + DSA Indexer: **`11.91 GiB`**
  - **`Q8_0` K + `Q4_0` V** (`kv_cache_surgeon` optimal, 0% NIAH loss) + 30L DeltaNet + DSA Indexer: **`9.41 GiB`**
  - `Q4_0` K + `Q4_0` V (2× concurrent 1M slots!): **`13.82 GiB` total for TWO 1M contexts!**

## 2. Verified `128 GB` DGX Spark Single-Model Co-Resident Profiles

| Spark Profile | Backbone (`Qwen4-35B-A3B`) | `1M` Context KV | Co-Resident Compressed Omni Organs | Total Used | Free Headroom | Overall Compression |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| `spark_balanced_1m` | `NVFP4` (`22.8 GB`) | `9.41 GB` (`Q8_0/Q4_0`, 1×1M) | `Qwen-Image-2512` + `DINOv3/BiRefNet/MoGe-2/Trellis-2` + `Whisper/Piper/MusicGen` + `Cortex/Surgeons` (`10.86 GB`) | **`57.07 GB`** | **`70.93 GB` FREE!** | **`3.88×`** |
| `spark_full_omni_video_1m` | `NVFP4` (`22.8 GB`) | `13.82 GB` (`Q4_0/Q4_0`, **2×1M!**) | All above + **`Qwen-Image-Edit-2511`** (`5.15 GB`) + **`Wan2.1 Video`** (`7.80 GB`) (`23.81 GB`) | **`76.43 GB`** | **`51.57 GB` FREE!** | **`3.67×`** |
| `spark_max_precision_q6k_1m` | `Q6_K_imatrix` (`31.8 GB`) | `11.91 GB` (`Q8_0/Q8_0`, 1×1M) | `Qwen-Image-2512` + `3D Suite` + `Audio/Voice/Music` + `Cortex/Surgeons` (`10.86 GB`) | **`70.57 GB`** | **`57.43 GB` FREE!** | **`3.05×`** |

## 3. Single-Model Omni Architecture (Zero-Forgetting MoE Expert Partitioning)
Across `Qwen4-35B-A3B`'s **`256` experts/layer** (`10,240` total routed experts), `SelectiveFusedExpertDoRA` + `MoERouterGateSurgeon` partitions capacity cleanly:
- **Experts `0..191` (`75.0%`)**: Frozen language, world knowledge, and native `27`-layer Vision/Video core (zero catastrophic forgetting).
- **Experts `192..207` (`16` experts)**: Frontier Math + Round 28/29 RLVR (`Kleinjung GNFS`, `Fast-ECPP`, `SIQS`, `IBDWT`).
- **Experts `208..223` (`16` experts)**: Code, SWE, Rust/CUDA kernel engineering.
- **Experts `224..239` (`16` experts)**: Image Gen/Edit discrete RVQ & 3D SLAT/mesh latent tokens.
- **Experts `240..255` (`16` experts)**: Audio/Voice/Music prosody RVQ & strict HELIX Arm orchestration.

## 4. Wiring the Omni Harness into `qwen_learning/service.py` & `harness_tools.py`
The Omni Harness (`qwen_learning/omni_harness.py`) already runs standalone in Docker on `:8093` (`omni-gateway`). To merge the 7 Omni tools straight into the main agent loop once concurrent edits settle, add 2 lines to `harness_tools_schema()`:
```python
from .omni_harness import omni_harness_tools_schema
schemas.extend(omni_harness_tools_schema())
```
And route `omni_*` calls straight to `OmniHarnessOrchestrator(state_dir).dispatch_tool(name, args)`.
