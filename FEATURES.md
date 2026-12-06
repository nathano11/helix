# HELIX feature map

Every feature a serious harness needs, with its status.

## Remote & interface
- [x] Minimalist dashboard (single file, dark, token-embedded)
- [x] REST API + API.md reference + bench client (local or remote)
- [x] Remote bind (0.0.0.0 + pre-shared token) - deployed on the Spark
- [x] Telegram bot (pure-stdlib long-polling, threaded into the serve)
- [x] Webhooks (env HELIX_WEBHOOK_URLS; recursively sanitized, one retry, never raises)
- [x] Streaming (SSE) chat with live tokens-per-second (real upstream
      token stream; /api/chat-stream; honest single-reply fallback flag)

## Observation & operations
- [x] Receipts with independent verification, HMAC-sealed
- [x] Action log (agent-actions.jsonl - nothing silent)
- [x] Prometheus /metrics endpoint (token-gated)
- [x] Backup/restore of the state dir (zip with a pre-restore keeper)
- [x] Rate limiting per token (token bucket, env-tunable, 429 on
      exhaustion, 0 disables)
- [x] Audit trail of policy changes (policy-audit.jsonl; GET /api/audit)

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
- [x] Multi-model routing (HELIX_MODEL_ROUTES kind/model rules; strict local validation)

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

## Learnability wave (2026-12-05)
- [x] Fire default system prompt (qwen_learning/prompts.py): honesty
      contract + context discipline ride on every tool call and the
      neverending mode
- [x] Tool docs on demand: one-line catalog in the prompt discipline
      (/tools, /api/tools) and deep per-kind docs only when asked
      (/tool KIND, /api/tool-doc) - the novel tools (tower Theorems A-I,
      Coppersmith partial factor, SAT re-check contract, pattern-fit
      held-out rules, the certification ladder) are documented deeply
      but never pre-loaded into context
- [x] Learnable memory: /memory pick ID confirms the right hit, /memory
      propose {overlap, recency} is replayed against confirmed picks and
      accepted ONLY on strict measured improvement - the verified gate
      for the memory system itself
- [x] Meta-router experiment (env-gated, OFF by default):
      HELIX_META_ROUTER_STATE=<dir> observes verified receipts only
      (Welford cost/win stats per context+strategy), recommend() refuses
      until every candidate is trained, and suggest_switch() flips only
      on a strict replay win - the same measure-first philosophy as the
      rest of the stack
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
- [x] GPU measured and WON at batch scale: fused ECM kernel 3.4-7.9x Blackwell / 6.5-12.1x RTX 5090, bit-identical, env-gated hook; per-polynomial sieving stays a measured loser

## Close-all-doors wave (2026-12-05)
- [x] Multi-model routing, webhooks, audit trail - env-gated, audited, off by default
- [x] Failure-adaptive SIQS params, proposal-budget guidance, prompt A/B, neverending note-policy learner
- [x] The quantum wing (/quantum): honest Shor cost model, exact classical period factoring, LLL-verified small SIS attacks
- [x] GPU ECM integration (fused kernel, env-gated hook, exact checker unchanged)
- [x] Self-proposed prompt deltas through the measured gate (/prompt)
- [x] Job-progress SSE (/api/job-stream) + /api/audit
- [x] The organism with eyes (observe action -> camera frame -> vision)
- [x] Options, curriculum study, calibration learner, meta-router, portfolio - measured gates, off by default
- [x] PyPI packaging verified (build + twine + venv smoke; upload = owner token, docs/PYPI.md)

## Self-tuning wave (2026-12-06)
- [x] self_tune.py: every default becomes a named, bounded knob
      (siqs.max_a/factor_base, ecm.b1_divisor, prompt guidance,
      finetune.max_steps/learning_rate, memory.overlap/recency,
      portfolio.floor) with per-(kind, band) learned values
- [x] Its own grading learns too: /grade labels outcomes, learn_grades()
      coordinate-ascends the grade weights (verified/cost/latency) on
      strict improvement only
- [x] Wired env-gated into arms (SIQS band), workflow (prompt guidance),
      the fine-tune pipeline, and /tune /grade chat commands - OFF by
      default, ties never apply, bounded lattice steps
- [x] Vision projector LIVE on the Spark (serve-1m-vision.sh): red test
      image answered "Red."; the camera chain described the live wyze
      frame end-to-end

## Torch/CUDA optimization wave (2026-12-06)
- [x] Five new bounded knobs in the self-tuning registry:
      finetune.grad_accum (1-8), finetune.seq_len (64-1024, step 64),
      torch.threads (1-32), cuda.matmul_precision (1-3),
      cuda.cudnn_benchmark (0/1) - per-(kind, band) learned values,
      strict-replay application, OFF by default
- [x] qwen_learning/torch_bench.py: a measured matmul sweep (512-4096,
      float32/bfloat16/float16, eager vs torch.compile) - real timed
      numbers only, feeding the same strict self-tuning gate
- [x] Verified available: torch 2.7.1+cu128 cp312 aarch64 wheels
      (2.83 GB) for the Spark
- [ ] Honest note: the HF LFS CDN is unresolvable from both networks;
      the weights grind via hf-mirror.com in the background (resumable)
