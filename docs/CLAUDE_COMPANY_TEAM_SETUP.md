# Running a Claude-API Company-Style Agent Team (Delegating Haiku/Workers to Your Local RTX 5090 + DGX Spark!)

You now have a **drop-in hybrid Claude API architecture** where:
- **Executive / Architect Tier (`claude-opus-*` / `claude-sonnet-*`):** Uses the real Anthropic API for high-level planning, frontier math proofs, architecture reviews, and tricky debugging (minimal token spend).
- **Engineering Fleet / Haiku Tier (`claude-haiku-*`, `helix-*`, `local-*`):** **Automatically routed to your own RTX 5090 (`:8000`) + DGX Spark (`:8091`) at `$0.00 / token`** via full Anthropic `/v1/messages` translation (including `thinking`, `tool_use`/`tool_result`, Qwen4 inline `<tool_call>` recovery, and SSE streaming)!

---

## Quick Start (3 Steps)

### 1. Start the Hybrid Claude-Company Router
```powershell
# On PC (uses both RTX 5090 :8000 + Spark :8091 round-robin with automatic failover!)
python scripts/claude_company_router.py --host 127.0.0.1 --port 8787 `
  --local-backends http://127.0.0.1:8000,http://192.168.68.63:8091 `
  --local-model qwen4-35b-a3b
```
(Add `--route-all-local` for 100% offline/zero-spend runs where even Opus/Sonnet calls hit your local Blackwell silicon.)

### 2. Point Claude Code / Your Company Agent Framework at the Router
```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8787"
$env:ANTHROPIC_API_KEY  = "sk-ant-..."   # Real key used ONLY for Opus/Sonnet!
```
Now whenever your Claude company orchestrator delegates sub-tasks to `claude-haiku-4-5` (or `claude-3-5-haiku-*`), **every single worker call runs on your own Blackwell GPUs for free**!

### 3. Direct HELIX `/v1/messages` Endpoint (Zero Proxy Needed)
Both PC HELIX (`:8094`) and Spark HELIX (`:8094`/`:8095`) now also speak native Anthropic `POST /v1/messages` directly (auth via `x-api-key: $HELIX_INFERENCE_API_KEY` or `Authorization: Bearer ...`).

Check live offload & savings telemetry anytime:
```powershell
Invoke-RestMethod http://127.0.0.1:8787/router/stats
```

---

## Recommended Company Org Chart (Minimal Spend, Maximum Velocity)
| Role | Model Tier | Where It Runs | Cost |
|---|---|---|---|
| **CTO / Lead Mathematician** | `claude-opus-*` | Anthropic API | Low (plans, math proofs, code reviews only) |
| **Lead Systems Engineer** | `claude-sonnet-*` | Anthropic API (or local Llama-4-Scout once compressed!) | Low |
| **SIGIL Kernel Sweeper Fleet (×4–8)** | `claude-haiku-*` | **Local RTX 5090 + DGX Spark** | **$0.00** |
| **Compression / Lattice Search Workers** | `claude-haiku-*` | **Local RTX 5090 + DGX Spark** | **$0.00** |
| **Test / Benchmark / Refactor / UI Workers** | `claude-haiku-*` | **Local RTX 5090 + DGX Spark** | **$0.00** |
| **Overnight Anti-Drift Companion** | `overnight-anchor` | **Local Spark (`scripts/spark_overnight_mode.py`)** | **$0.00** |

---

## Final Frontier Brainstorm (Feed Straight to Your Claude Company CTO!)
1. **Self-Compiling Recursive Loop:** Have the Claude Opus CTO spec a Leech $\Lambda_{24}$ / direct-QMD kernel theorem, delegate 20 parallel candidate `.sgl` / PTX mutations to your **$0 local Haiku fleet** on Spark `/home/nollspark/helix-lab`, verify exact bit-parity + latency automatically, and commit ONLY strict winners!
2. **Heterogeneous Speculative Tandem (Claude Opus/Sonnet Verifies Local Drafts, OR Local 35B Drafts for Local 109B/Kimi):** Run `Qwen4-35B-A3B` on RTX 5090 as a blazing-fast drafter for `Llama-4-Scout-109B` / `Kimi-K3.1-Pro` on DGX Spark over SIGIL compressed wire!
3. **Self-Funding Token Arbitrage:** Once `Llama-4-Scout-17B-16E-Instruct` is compressed into `~28 GiB` VRAM-resident on RTX 5090, promote it to handle **both Haiku AND Sonnet tiers locally** — leaving Opus exclusively for 1% frontier breakthroughs!
4. **Latent-Space Company Comms (Zero English Overhead):** Instead of subagents sending 2,000-token Markdown memos to each other, have local-to-local Haiku workers exchange compact 1-char SIGIL IR (`sigil_workflow_ir.py`) + SHA-256 receipts, reserving prose only for the human dashboard and Opus reviews.
5. **Evolutionary Compression Search ("Black Hex Auto-Quant"):** Run an overnight Spark evolutionary search over per-layer quantization geometry ($E_8$ vs. Leech $\Lambda_{24}$ vs. FP4 vs. mixed-gauge Hadamard rotations) guided by live KL divergence on GPQA/MATH prompts — discovering non-uniform bit allocations no human paper has published yet!
