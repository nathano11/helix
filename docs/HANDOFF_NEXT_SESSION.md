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
| **Spark Downloads** | `unsloth/Llama-4-Scout-17B-16E-Instruct` (50 shards, ungated) | Active PID on Spark → `/home/nollspark/models/Llama-4-Scout-17B-16E-Instruct` (`/tmp/llama4_scout_dl.log`); `Kimi-K3.1-Pro` (312 GB) auto-resumes at 11 PM CST via crontab |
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

## 5. Pragmatic "Replace Everything with SIGIL / HELIX — Unless It's Dumb" Rule

### Worth Replacing with Pure SIGIL (`.sgl`/`.sgb`) + TAURUS + HELIX (High Speed, Token & Sovereignty Win)
1. **ALL neural inference math & KV/MoE routing** → `.sgl` graphs compiled to `.sgb` + Blackwell `.cubin` executed by `native/taurus_sgl.c` (replaces PyTorch, Triton, `llama.cpp`, and Python decode loops).
2. **ALL training / overnight LoRA / DPO micro-updates** → `sigil_torch` + `.sgl` backward kernels (zero PyTorch memory overhead).
3. **ALL agent workflows, ComfyUI pipelines, tool chains & schedules** → 1-char SIGIL IR (`qwen_learning/sigil_workflow_ir.py`) — cuts LLM prompt/tool tokens by **~80–97%** and keeps math/workflows compact & opaque.
4. **ALL media specialists (Image / Video / Music / Voice / 3D)** → E8-compressed weights run as `.sgb` graphs under TAURUS LRU VRAM (replaces Docker ComfyUI + Whisper FastAPI + external TTS CLIs).
5. **BPE Tokenizer + OpenAI-compatible HTTP/SSE serving loop** → ~600 LOC inside `native/taurus_sgl` (zero Python GIL on the serving path).

### Genuinely Dumb to Rewrite (Keep Thin System Boundaries)
1. **GPU Driver API (`libcuda.so` / `nvcuda.dll`) & `ptxas`:** Keep calling NVIDIA's driver + `ptxas` as the bottom hardware boundary — reverse-engineering Blackwell SASS microcode by hand risks hardware crashes for zero benefit over PTX → `.cubin`.
2. **Browser HTML/CSS/JS Runtime (`ui.html`):** Browsers only execute HTML/CSS/JS (or WASM) — keep `ui.html` as a single self-contained zero-dependency file (no React/npm/webpack bloat), or optionally compile tiny SIGIL helpers to WASM later.
3. **OS Networking / TLS / Tailscale:** Never hand-roll TLS/crypto or VPN tunnels — keep Tailscale HTTPS termination and OS sockets.
4. **Standard Checkpoint Serialization (`safetensors` / `gguf` readers):** Keep reading HuggingFace `safetensors` directly via `mmap` (as `native/taurus_sgl.c` already does) so any newly released model compresses straight into `.sgb` with zero conversion friction.

