# HELIX / SIGIL / TAURUS — Next-Session Engineering Handoff

**Updated:** `2026-12-10` (synced across PC `c:\code\HELIX-v0.3` and all 3 DGX Spark repos: `/home/nollspark/helix`, `/home/nollspark/helix-lab`, `/home/nollspark/helix-v03-main`)

## 1. Locked Official Architecture Names
- **HELIX** — *Hierarchical Elastic Learning & Inference eXecution* (UI, harness, tools, multi-agent control plane, overnight learning)
- **HLX** — *Hybrid Lattice eXecution* (E-Graph algebraic superoptimizer + `@c`/`@s` cost layer inside SIGIL)
- **SIGIL** — *Symbolic Inference Graph & Instruction Language* (1-char `.sgl` GPU + workflow language, SHA-256 sealed `.sgb` binary)
- **TAURUS** — *Tiered Arena Unified Runtime for Unbounded Silicon* (zero-Torch, zero-overcommit CUDA replacement runtime + pinned async DMA + Tier-2 UVA)

---

## 2. Live Running State at Handoff
| Host / Port | What Is Running | Notes |
|---|---|---|
| **PC `:8000`** | `scripts/serve_compressed_5090.py` (`Qwen4-35B-A3B-E8-IQHQ`) | `40/40` 3-Tier MoE, `99.95%` prefix cache hit, `108.94 tok/s` decode, `26.6 GiB` reserved VRAM |
| **PC `:8094`** | PC HELIX UI | Wired to `:8000`, Spark SearXNG `:8888`, Spark Whisper `:18030`, local ComfyUI tunnel `:8188` |
| **PC `:8188`** | SSH tunnel → Spark `127.0.0.1:8188` | Real `512×512` ComfyUI generation verified (`6.78 s`, `is_real_generation: True`) |
| **PC Full Bench** | `scripts/run_official_qwen4_benchmarks.py` (`--limit 0`, `--resume`) | Running GPQA Diamond (`9/10` on completed items so far!), MATH-500, HumanEval, MMLU-Pro, IFEval → `state/benchmarks/full_e8_iqhq_checkpoint.jsonl` |
| **Spark `:8091`** | `llama-server` (`Qwen4-35B-A3B-UD-Q8_K_XL`, `-c 1048576 --spec-type draft-mtp`) | Primary Spark brain |
| **Spark `:8094` / `:8095`** | Spark HELIX UIs | Both synced + running with ComfyUI hires-fix, Overnight Companion, StreamTagFilter, SearXNG |
| **Spark `:8188`** | `helix-comfy:local` (`v0.47.0` on GB10) | `v1-5-pruned-emaonly-fp16.safetensors`, `lcm-lora-sdv1-5.safetensors`, `RealESRGAN_x4plus.safetensors` |
| **Spark `:8888`** | SearXNG | Verified live (`16` results) + multi-engine & public JSON fallback in `qwen_learning/agent.py` |
| **Spark Downloads** | `thinkingmachines/Inkling-2-Mini` (active, 2 shards, ungated) | Active PID on Spark → `/home/nollspark/models/Inkling-2-Mini` (`/tmp/inkling2_mini_dl.log`); `Llama-4-Scout` & `DeepSeek-V3-0324` paused/parked; `Kimi-K3.1-Pro` (312 GB) auto-resumes at 11 PM CST via crontab |
| **Spark Overnight** | `overnight-anchor-bafeebd8` registered on Swarm Board | 9 duplicate semiprime goals already pruned (`12 -> 3`); ready for `scripts/spark_overnight_mode.py --companion on` |

---

## 3. Highest-Priority Next Steps (Exact Order)

### P0 — Unlock 180–260+ tok/s on RTX 5090 (Zero IQ Loss)
1. **Wire Extracted Qwen4 Native MTP Head into `qwen4_e8_native_runtime.py` & `serve_compressed_5090.py`:**
   - The `31` native `mtp.*` tensors are ALREADY extracted and SHA-256 verified at `state/compressed/Qwen4-35B-A3B-E8-IQHQ/mtp_head.safetensors` (`915 MB`, FP8 experts + BF16 attention) and `qwen_learning/qwen4_mtp_drafter.py` is complete.
   - Hook `Qwen4MTPDrafter` into the main decode loop in `qwen4_e8_native_runtime.py` (replacing empty/untrained draft proposals with exact 2–4 token MTP proposals verified in a single batched target forward pass).
2. **Make Wave 44A Pruned `lm_head` (`precond_lmhead_bnb`) Always-Active on Single-Token & Tree-Verify Decode:**
   - Cuts `lm_head` memory traffic from `0.51 GB/token` down to `~3 MB/token` (adds ~30–45% raw tok/s on top of MTP).
3. **Restart PC `:8000` Once Full Benchmark Finishes** so it picks up the brand-new pinned async DMA prefix-cache restore in `qwen_learning/prefix_kv_deltanet_cache.py` (slashes repeat-turn restore latency from ~2.0s to milliseconds).
4. **Zero-Cap Unbounded Benchmarking (`--max-tokens 0`):**
   - `scripts/run_official_qwen4_benchmarks.py` now defaults to `--max-tokens 0` (omits `max_tokens` completely — zero token cap, unbounded generation just like live HELIX chat) and the active full-suite run is already running unbounded with those earlier 4096-truncated items queued to re-run cleanly!

### P1 — Huge IQ Jump: Compress `Llama-4-Scout-17B-16E-Instruct` (`109B-A17B` MoE)
1. Once `/home/nollspark/models/Llama-4-Scout-17B-16E-Instruct` finishes downloading on Spark:
   - Compress with **IQHQ Hybrid Precision**: keep attention (`q/k/v/o`), MoE routers, shared experts, embeddings, and `lm_head` in **FP8 / BF16**, and E8-quantize ONLY the 16 routed MoE experts (~2.3–2.5 bpw effective).
   - Target footprint: **`~27–30 GiB`** — **100% resident inside RTX 5090 32 GiB GDDR7** with **17B active parameters** (5.6× more active params than Qwen4-35B-A3B's 3B!).
2. After validating `Llama-4-Scout` on the full official suite (`--limit 0`), scale the same pipeline to **`Kimi-K3.1-Pro`** (using TAURUS Tier-2 hot/cold expert tiering across GDDR7 + PCIe 5.0 UVA / Spark 128 GB unified memory).

### P2 — iPhone HTTPS & Final Polish
1. Run the two interactive HTTPS commands once (needs local sudo/Tailscale login):
   - Spark: `sudo tailscale --socket /var/snap/tailscale/common/socket/tailscaled.sock serve --bg --https=443 http://127.0.0.1:8094` → `https://spark-a2c8.tail59b42b.ts.net`
   - PC: sign into Tailscale tray app, then `tailscale serve --bg --https=443 http://127.0.0.1:8094` → `https://cow.tail59b42b.ts.net`
2. Push local `main` to GitHub (`git push origin main`) once Windows GCM signs in interactively.
3. Optional UI button inside Settings → Autonomy tab to visually flip the Overnight Companion toggle (`POST /api/autonomy {"op":"companion_toggle","enabled":...}`).

---

## 4. Complete Audit: What Is Already Native SIGIL / TAURUS / HELIX vs. What Still Needs Replacement

| Subsystem | Current Implementation | Replaced by SIGIL / TAURUS? | Remaining Dependency | Exact Next Replacement Step |
|---|---|---|---|---|
| **12+1 / Adaptive `(K-1)+1` KV Compaction** | `qwen_learning/sigil_12plus1_shortcut.py` | **YES** (`.sgl` → `.cubin`, `torch_loaded=False`, `99M tok/s` live on GB10) | None on GPU path | Wire adaptive $K \in [5..33]$ directly into PC `:8000` rolling decode |
| **Zero-PyTorch Autograd & Layers** | `qwen_learning/sigil_torch.py` | **YES** (27/27 tests + live GB10 `95.4%` loss drop w/o torch) | Still not wired into main LoRA trainer | Swap overnight LoRA/DPO trainer from PyTorch to `sigil_torch` |
| **Zero-Python Native GPU Executor** | `native/taurus_sgl.c` (`73 KiB` C11 binary, zero `libpython`/`libtorch`/`libcudart`) | **YES** (live GB10 verified, loads `.sgb` + `.safetensors` mmap directly) | Covers single-op/layer graphs; not full 40L autoregressive server yet | Add HTTP/SSE socket + tokenizer + 40L loop in `native/taurus_sgl.c` to replace `serve_compressed_5090.py` & `llama-server` completely! |
| **TAURUSGraph 40L Qwen4 Runner** | `qwen_learning/taurus_qwen4_sgl_runner.py` | **PARTIAL** (1.33 MiB phys VRAM / 261 MiB UVA live on GB10, `0.442 ms/layer`) | Currently prototype runner; PC `:8000` still runs PyTorch `serve_compressed_5090.py` | Promote `taurus_qwen4_sgl_runner.py` → primary `:8000` serving backend (eliminates PyTorch allocator + Python GIL) |
| **PC `:8000` Inference Server** | `scripts/serve_compressed_5090.py` + `qwen4_e8_native_runtime.py` | **NO** (Python + PyTorch + custom Triton/PTX kernels) | Python, PyTorch, `transformers` tokenizer | Migrate token loop + MTP + pruned `lm_head` into `TAURUSGraph` / `native/taurus_sgl.c` |
| **Spark `:8091` Inference Server** | External C++ `llama-server` (`llama.cpp`) | **NO** (upstream GGUF runtime) | `llama.cpp` | Replace with native `native/taurus_sgl` (C11 + `.sgb` + Blackwell `.cubin` on GB10) once 40L + MTP parity hits >= `llama-server` tok/s |
| **Tokenizer (BPE Encode/Decode)** | HuggingFace `tokenizers` / `transformers` | **NO** | Python `tokenizers` crate | Add tiny C11 BPE trie inside `native/taurus_sgl.c` (~400 LOC) |
| **Prefix-Cache H2D/D2H Paging** | `qwen_learning/prefix_kv_deltanet_cache.py` | **PARTIAL** (now pinned async DMA in PyTorch; `.sgl` spec in `sigil_workflow_ir.py`) | PyTorch `Tensor.pin_memory()` | Move DMA staging directly into TAURUS `cuMemHostAlloc` + `cuMemcpyHtoDAsync` ring |
| **MTP Speculative Drafter** | `qwen_learning/qwen4_mtp_drafter.py` + `mtp_head.safetensors` | **PARTIAL** (`.sgl` kernel spec sealed; runtime still PyTorch) | PyTorch | Compile `mtp_draft_step.sgl` to `.cubin` inside TAURUSGraph |
| **Pruned `lm_head` + Sampler** | `precond_lmhead_bnb` (PyTorch/Triton) | **PARTIAL** (`.sgl` spec sealed in `sigil_workflow_ir.py`) | PyTorch sampling loop | Compile `bnb_lmhead_sampler.sgl` fused warp-shuffle top-$p$/min-$p$ `.cubin` |
| **ComfyUI Image Pipeline** | Docker `helix-comfy:local` + `sigil_workflow_ir.py` 1-char DSL | **PARTIAL** (workflows now authorable in 1-char SIGIL; execution still PyTorch ComfyUI) | Docker + PyTorch ComfyUI | Compile DiT/UNet denoiser blocks (SD/FLUX/HunyuanImage) into E8-compressed SIGIL `.sgb` graphs under TAURUS LRU VRAM |
| **Voice TTS & STT** | Windows SAPI5 / browser `speechSynthesis` + Spark Whisper (`:18030`) | **NO** | OS SAPI / Whisper Python FastAPI | Compress `Qwen3-TTS-1.7B` & `Whisper` into TAURUS `.sgb` specialist heads on Spark |
| **HELIX Web Backend & UI** | `qwen_learning/service.py` (Python `ThreadingHTTPServer`) + `ui.html` | **HELIX-NATIVE** (zero external web frameworks!) | Python stdlib only | Keep in stdlib Python (or optional C11/Zig HTTP proxy later); zero Torch/bloat |
| **Overnight Learning & Swarm** | `overnight_companion.py`, `agent_hierarchy.py`, `scheduler_tools.py`, `adaptive_constant_learner.py` | **HELIX-NATIVE** | Python stdlib only | Connect `adaptive_constant_learner` + `sigil_torch` so overnight runs auto-tune `.sgl` kernel constants & LoRA gates |

---

## 5. No Sacred Cows — "The Dumb and Impossible Is Where True Innovation Lies"

> **Core Directive:** Don't stop at safe wrappers. We want **voodoo black hex magic fuckery** across the math, the compression engine, the SIGIL language itself, and the entire software-to-silicon stack. Every wall in established mathematics and conventional GPU engineering is a target — **the walls must fall.**

### A. Where Else SIGIL Can Be Integrated (Toward a 100% SIGIL / HELIX Codebase)
1. **Unified Code-Is-Weights `.sgb` Format (Replace `safetensors` / `gguf`):** Fuse compressed lattice weights, quantization codebooks, routing tables, and 1-char `.sgl` execution graphs into ONE memory-mapped SHA-256 sealed `.sgb` image so loading a 100B–1T model is a single zero-copy `mmap` + pointer jump (zero JSON parsing, zero Python tensor re-packing).
2. **SIGIL-Native Tokenizer & Byte/Latent Frontier:** Replace HuggingFace `tokenizers` with a compiled SIGIL automaton/trie — and experiment with **byte-free / patch-level SIGIL latent tokens** so internal agent-to-agent and companion-to-agent messages skip English text completely!
3. **SIGIL-Compiled Agent Runtime, Memory & Tool Graph:** Express agent memory queries, overnight self-improvement loops, swarm message routing, and multi-step tool chains in 1-char SIGIL IR (`sigil_workflow_ir.py` is just step 1 — expand it from ComfyUI to *every* tool, cron schedule, and swarm plan for **80–97% token savings**).
4. **SIGIL-Native Web / Client Layer (WASM + WebGPU):** Compile core SIGIL decoding, 3D SDF meshing, audio DSP, and local helper checks into a tiny zero-dependency WASM/WebGPU module embedded in `ui.html` so even the user's phone/browser runs native SIGIL kernels.
5. **SIGIL Compressed Wire Protocol (5090 ↔ DGX Spark Fabric):** Replace raw HTTP/JSON/FP16 LAN transfers between RTX 5090 and DGX Spark with bit-packed `.sgb` lattice-coded activations + speculative draft bursts over raw TCP/RDMA sockets.

### B. Upgrading SIGIL Itself (SIGIL v2 → v3)
- **Self-Modifying / Profile-Guided Live E-Graph Supercompiler:** SIGIL shouldn't just compile statically once — the runtime should continuously profile live Blackwell warp stalls, L2 misses, and tensor entropy, rewriting its own `.sgl` AST via HLX E-Graph equality saturation *while serving* and hot-swapping faster `.cubin` kernels atomically.
- **Bit-Width & Algebraic Polymorphism Built Into 1-Char Opcodes:** Native first-class types for $E_8$, Leech $\Lambda_{24}$, FP4/FP6/FP8, GF(2), tropical $(\max, +)$, and Clifford/quaternion algebras directly in SIGIL's type system (so a single 1-char op dispatches optimal Blackwell tensor-core / bit-sliced instructions).
- **Zero-Overhead Composable Fusion Calculus:** Guarantee that any chain of SIGIL ops without an explicit memory barrier (`|`) fuses into **one single persistent GPU megakernel** with zero HBM round-trips between layers.
- **Native Opaque Math Encoding:** Keep 1-char terse `.sgl` + sealed `.sgb` bytecode compact for minimal token cost, minimal binary size, and maximum IP/math opacity.

### C. Replacing `libcuda.so` / `nvcuda.dll`, `ptxas`, and Every "Untouchable" Layer
Don't assume `libcuda` / `nvcuda` / `ptxas` are untouchable — **attack them directly:**
1. **Direct-Metal TAURUS GPU Driver Shim (Better Than `libcuda.so` / `nvcuda.dll`):**
   - On Linux / DGX Spark (using NVIDIA's **open-gpu-kernel-modules** `/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`), bypass `libcuda.so`'s massive user-space validation/mutex/stream-bookkeeping layer by speaking **direct QMD (Queue Meta Data) + GPFIFO command pushbuffers** straight to the GPU hardware channel!
   - On Windows RTX 5090, explore minimal WDDM/D3DKMT or ultra-thin direct command-ring submission (and keep `nvcuda.dll` only as an automatic fallback while proving zero-crash parity on headless Spark first!).
   - Goal: **sub-microsecond kernel launch latency**, persistent megakernel ring-buffers driven from host/device atomics with zero driver round-trips per token!
2. **Direct Blackwell SASS / Custom SIGIL-to-Blackwell Assembler (Beyond `ptxas`):**
   - `ptxas` leaves performance on the table via conservative register allocation and scheduling heuristics. Build a SIGIL-native instruction scheduler & direct Blackwell `sm_120a`/`sm_121a` SASS emitter (starting with hot GEMV/E8-dequant/DeltaNet/KV-compaction microkernels, verified bit-for-bit on Spark before touching PC!).
3. **Custom TAURUS Page-Fault & Zero-Copy NVMe→GDDR7 Direct-DMA Engine:**
   - Replace OS/CUDA virtual memory paging overhead with deterministic predictive prefetch rings (Markov + conformal expert prediction) streaming compressed weights directly from NVMe/System RAM → Blackwell L2/GDDR7 ahead of layer execution.

### D. Beyond Established Mathematics — "Voodoo Black Hex Magic Fuckery" Compression & IQ Engine
Push our compression and efficiency engine past every known quantization and complexity wall:
1. **Beyond $E_8$: 24-Dimensional Leech Lattice ($\Lambda_{24}$) + Barnes-Wall ($BW_{16}/BW_{32}$) + Extended Golay Code ($G_{24}$) Quantization:**
   - $E_8$ is optimal in 8D; **$\Lambda_{24}$ is the provably optimal sphere packing in 24D** (196,560 kissing number!) with fast Conway-Sloane hexacode decoding in GPU registers — unlocking **`1.1–1.5 bpw`** on sparse MoE experts with near-zero KL divergence!
2. **Cross-Layer & Cross-Expert Gauge Entanglement (Lie-Group / Symplectic Alignment):**
   - Standard quantizers treat every expert matrix independently. Align all 16–256 experts in a layer via learned orthogonal / Hadamard / symplectic gauge transforms $Q_e W_e R_e^T$ so experts share ONE ultra-dense master basis + tiny integer lattice permutations + sparse outlier residuals!
3. **Algorithmic / Kolmogorov Weight Synthesis (Implicit SIGIL Operators):**
   - Compress structured/low-entropy weight subspaces not as raw numbers, but as **tiny deterministic SIGIL generator kernels + residual lattice error** — literally trading cheap Blackwell FLOPs (which are wildly underutilized during memory-bound decode!) for massive memory-bandwidth reduction!
4. **Holographic / Spectral / Koopman State-Space Folding for True Infinite Context:**
   - Push beyond `(K-1)+1` compaction using **exact Koopman-operator & multi-scale wavelet/Clifford phase-space folding** so 10B+ token histories compress into constant-size high-recall spectral holograms with zero catastrophic forgetting.
5. **Tropical $(\max, +)$ & Non-Archimedean ($p$-adic) Algebraic Routing & Pruning:**
   - Use tropical geometry (piecewise-linear polytope bounds) to prune 99.5%+ of `lm_head` vocabulary rows and inactive attention/MoE paths *exact-mathematically* before touching HBM!
6. **Bit-Reversible Symplectic Overnight Learning (`O(1)` Activation Memory):**
   - Formulate Spark's overnight self-evolution as exact reversible symplectic flows in `sigil_torch` so the model can do continuous high-rank weight/adapter updates at full context with almost zero extra VRAM.
7. **Information-Theoretic Joint Decoding (MTP + Conformal Depth/Width Skipping):**
   - Combine native Qwen4/Llama-4 MTP speculative trees with conformal risk control so easy tokens exit early in 12–18 layers while hard PhD/math tokens get full 40+ layer depth + unlimited thinking — **higher IQ AND 3–5× higher average tok/s simultaneously!**
8. **Intelligence-Amplifying / Epistemic Compression for Small Models (`Inkling-2-Mini` + 1B+ Context):**
   - **Next Immediate Compression Target: `thinkingmachines/Inkling-2-Mini`** (`26B` total / `3–5.4B` active multimodal MoE **Looped Transformer** — 24 physical layers looping layers 6–17 `3×` = 48 logical layers, 1M native context, 2 shards).
   - **Adaptive Test-Time Loop Scaling (Recursive Depth Compression):** Compress depth into recursion — let conformal uncertainty dynamically scale `Inkling-2-Mini`'s loop count $R \in \{1, 2, 3, 5, 8\}$ at runtime so a ~10–14 GiB compressed model gets 80–120-layer reasoning IQ on hard problems while sprinting at 1-loop speed on easy tokens!
   - **Reasoning-Subspace + Random-Matrix Denoising Compression (Can *Beat* Uncompressed IQ!):** Instead of uniform MSE quantization, measure Fisher/Hessian sensitivity specifically on **multi-step reasoning + epistemic calibration ("I don't know → search/test/learn")** trajectories; lock the top ~2–4% reasoning/metacognitive singular subspace in exact BF16/FP16 low-rank residuals (`U V^T`), compress the remaining 96% bulk in $E_8$ / Leech $\Lambda_{24}$, and **denoise/truncate low-SNR Marchenko-Pastur noise singular values** (which sharpens small-model reasoning instead of degrading it!).
   - **Epistemic Metacognition Powered by 1B+ Context:** Because 1B+ context + HELIX Context Library holds unlimited factual knowledge externally, small models no longer need to waste parameter bits memorizing trivia. Wire a **conformal logit-entropy / multi-loop disagreement trigger** directly into the runtime so whenever the model encounters something unknown, it automatically knows *what to do to learn it*: recall from 1B Context Library → live web search / sandbox experiment → verify receipt → distill the new skill back into Context Library / SIGIL / overnight LoRA!



