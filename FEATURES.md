# HELIX feature map

Every feature a serious harness needs, with its status.

## Remote & interface
- [x] Minimalist dashboard (single file, dark, token-embedded)
- [x] REST API + API.md reference + bench client (local or remote)
- [x] Remote bind (0.0.0.0 + pre-shared token) - deployed on the Spark
- [x] Telegram bot (pure-stdlib long-polling, threaded into the serve)
- [ ] Webhooks for external notification
- [x] Streaming (SSE) chat with live tokens-per-second (real upstream
      token stream; /api/chat-stream; honest single-reply fallback flag)

## Observation & operations
- [x] Receipts with independent verification, HMAC-sealed
- [x] Action log (agent-actions.jsonl - nothing silent)
- [x] Prometheus /metrics endpoint (token-gated)
- [x] Backup/restore of the state dir (zip with a pre-restore keeper)
- [x] Rate limiting per token (token bucket, env-tunable, 429 on
      exhaustion, 0 disables)
- [ ] Audit trail of policy changes

## The organism's learning
- [x] Constants study, contribution study, router, episode priors
- [x] Gene memory, chain evolution, combo/omni with meta-weights
- [x] Cross-validation gate, int8 decision-invariant quantization
- [x] Weight-write gate for model proposals
- [x] Learn from agent actions (action-priors.json from verified outcomes)
- [x] Live A/B of policies on incoming jobs (ab.py engine + service
      routing via HELIX_AB_EXPERIMENT; verified receipts score 1.0)

## Agent capabilities
- [x] Long-term goals (create/list/advance/complete)
- [x] Actions: http, browse, make_file (xlsx/pdf/docx), env (WSL/bash)
- [x] Search through SearXNG (agent action + /search command; a real
      searxng/searxng container now runs on the Spark at :8888 with
      formats html+json — end-to-end verified through /api/agent/action;
      the earlier "8080 is SearXNG" note was open-webui, corrected)
- [x] Scheduled jobs (interval/daily/weekly, exact due stamps)
- [x] Game episodes: the learners play bounded deterministic games with
      exact verified scores (the learn-to-play path)
- [x] Vision: images server-side (/api/vision, OpenAI-style parts);
      PDFs extract text honestly via pypdf (limitations reported, never
      faked); upstream vision-model support required
- [ ] Multi-model routing (the Spark runs several models)

## The math (done or costed)
- [x] 136-bit verified receipts, ECPP, BLS75 T1/T2/T3, tower, SAT,
      Coppersmith, smoothness, double-large-prime
- [x] SIQS past 136: 144-bit band with verified receipt (62s measured
      locally, exact factors, independent verification); packed-GF(2)
      numpy kernel with the same gcd gate and pure-kernel fallback
- [x] ECPP h>1: class polynomials computed and re-verified for
      D=-15,-20,-24,-35,-40 (h=2); 66-bit certificate through H(-20)
- [x] GPU sieving measured on the Spark's Blackwell: cupy installs
      cleanly on aarch64, scatter_add loses ~14x to CPU bincount at
      harness sieve granularity (transfers dominate) - same honest
      verdict as the RTX 5090; the probe stays for grid-scale work

## New this wave
- [x] 1M-context budget: HELIX_MODEL_MAX_CONTEXT_TOKENS widens chat caps
      (64 messages, tokens*3.5 chars) and the neverending rolling window
      (budget-aware: fill first, archive only when full). LIVE on the
      Spark: Qwen4-35B-A3B (llama.cpp, n_ctx=1048576) on :8091, HELIX
      systemd on :8094, measured budget reports slot_tokens 1048576
- [x] Voice: STT through the Spark's whisper (verified live,
      0.0.0.0:18030, raw-audio POST) + TTS via env command
- [x] MCP server (stdlib stdio JSON-RPC, all 7 verified tool kinds) plus
      an HTTP bridge endpoint
- [x] Auto-flow commands: /api/auto executes the safe learning/inspection
      commands the model emits; world-mutating ones refused
- [x] Fine-tune pipeline: guarded LoRA script + honest FINETUNE_PLAN.md
      (nothing trained on this box; the Spark path is documented)
- [x] pyproject.toml (helix-qwen-harness 2.1.0, pip installable, gmpy2/
      pycosat as optional extras) + GitHub Actions CI (Windows + Linux)
- [x] Service metrics counters (requests, streams, failures, receipts,
      jobs) on /metrics and /api/metrics
- [x] TLS deployment notes (nginx/certbot, cloudflared) in docs/TLS.md
- [ ] Multi-model routing (the Spark runs several models)
- [ ] Webhooks for external notification
- [ ] Audit trail of policy changes
- [ ] GPU sieving at grid scale (probe exists; kernel engineering open)
