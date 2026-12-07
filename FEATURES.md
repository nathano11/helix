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

## Frontier engines (optional)
- [x] HELIX_FRONTIER_ROOT bridge to the homonculus checkout: 242-discriminant Weber ECPP (Round 19: unstructured 1,280-bit / 386-digit proven), exact Mersenne Lucas-Lehmer (Round 19: M1,257,787 / 378,632 digits), Rust-AVX2 SIQS (Round 19: 315-bit / 95-digit); harness tool harness_frontier + CLI frontier; honest abstention when absent
- [x] Portable int2 learner artifact export with measured loss metrics + rolling-CRC32 fail-closed artifact guard (learner_artifacts, harness_learner_artifacts)
- [x] NATIVE exact Mersenne IBDWT Lucas-Lehmer engine with dual-radix verification (mersenne_ll, CLI mersenne, harness_mersenne)
- [x] NATIVE 4-centroid packed int2 MLP export (61 B for 6-24-3, explicitly lossy) + RollingWeightGuard weight checkpoints
- [x] GPU/torch tuning lab: version-pinned NGC CUDA container (deploy/gpu), fixed matmul/compile/bf16/TF32 suite with correctness + speedup receipts, GPU telemetry and append-only history
- [x] Autonomous sandboxed GPU autotune: explore/exploit config search, correctness-gated, advisory plan only; systemd 2h timer with idle gate and container isolation (no network, read-only, cap-drop, memory/CPU/PID caps)
- [x] Recursive self-improvement: meta-policy adaptation within hard bounds, per-domain exploit/explore/hold modes (voice, tool_policy, memory, math, gpu, prompts, routing, autonomy, ui, security), preserved learning branches, hourly timer; engine fingerprint tracks improvements to the improvement code itself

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
- [x] Gene memory, chain evolution, combo/omni with meta-weights (the
      combo policy orders the organism's exploration inside combo/omni
      runs; ordinary job dispatch never reads it)
- [x] Cross-validation gate (the router is adopted only when the held-out
      fifth is no worse than always picking odd_trial) and int8
      decision-invariant quantization of the four combo weights - the
      .int8.json artifact is write-only report data (no dispatch reader;
      absent from state-live)
- [x] Weight-write gate for model proposals: a bounded delta (|delta| <=
      0.5) to one existing combo layer is accepted only when the four layer
      weights keep every stored per-bucket strategy ordering identical (the
      same decision-invariance contract quantize.py uses) and every
      caller-supplied verify job still verifies; an accepted change is
      persisted atomically to combo-policy.json (previous copy kept as
      combo-policy.json.prev), audited, and undone by /policy rollback or
      POST /api/policy {op: rollback}. OFF unless serve
      --allow-model-weight-writes is set; it proves decision invariance,
      not an improvement it cannot measure
- [ ] Learn from agent actions: action_learning.py folds
      agent-actions.jsonl into an action-priors.json summary, but nothing
      outside its test calls it and live state has no action-priors.json -
      library code, not a runtime learning loop
- [x] Live A/B engine (ab.py) and service routing under
      HELIX_AB_EXPERIMENT: a policy label is assigned per job, recorded on
      the result and scored (a verified receipt scores 1.0), but the label
      changes no model/prompt/arm behavior, so the win rates cannot
      attribute outcomes to a policy; live ab-policy.json has "policies": {}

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
- [x] Fine-tune pipeline: guarded LoRA script + honest FINETUNE_PLAN.md.
      A REAL 20-step LoRA run completed on the Spark (2026-12-06):
      train_loss 5.812, eval_loss 3.729, 1.02M trainable params, adapter
      saved at ~/helix/finetune-out/adapter_model.safetensors, peak process
      RSS 4.8 GiB. Operator-manual only (spark_finetune_run.sh; nothing in
      the service/UI/auto flow calls it); the adapter is NOT converted,
      registered or activated, and no finetune-out artifact is in the
      checkout. See docs/FINETUNE_PLAN.md for the loader fixes (safetensors
      pread backend, streaming fused embedding, warmup disabled)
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
- [x] Self-proposed prompt deltas through the measured gate (/prompt) -
      candidates are recorded and a "promoted" status is stored, but
      nothing applies a promoted delta to the live system prompt
- [x] Job-progress SSE (/api/job-stream) + /api/audit
- [x] The organism with eyes (observe action -> camera frame -> vision)
- [x] Meta-router observation and portfolio budget split - env-gated
      (HELIX_META_ROUTER_STATE), OFF by default; the router only observes
      verified receipts, the portfolio split dispatches trained strategies
      when at least two exist
- [ ] Options, curriculum study, calibration learner - scaffolding only:
      options.py and calibration.py are imported by their tests only,
      curriculum.py is a simulation-only study, and none is wired into
      dispatch or a chat/CLI command
- [x] PyPI packaging verified (build + twine + venv smoke; upload = owner token, docs/PYPI.md)

## Self-tuning wave (2026-12-06)
- [x] self_tune.py: every default becomes a named, bounded knob
      (siqs.max_a/factor_base, ecm.b1_divisor, prompt guidance,
      finetune.max_steps/learning_rate, memory.overlap/recency,
      portfolio.floor) with per-(kind, band) learned values
- [x] Its own grading learns too: /grade labels outcomes, learn_grades()
      coordinate-ascends the grade weights (verified/cost/latency) on
      strict improvement only
- [x] /tune apply is a real measured gate: replay_grade is
      value-sensitive (it compares only measurements taken AT the exact
      current and candidate values, at least 8 each) and a candidate is
      applied only on a strictly better mean grade - missing evidence,
      ties and regressions never apply, and an applied value appends a
      self_tune_applied audit event. The evidence feed is an explicit
      hook (record_measurement(...) or observe(..., values={...})), not an
      automatic loop: arms only read current(), so a sweep or operator
      trial has to record the measurements
- [x] Wired env-gated into arms (SIQS band), workflow (prompt guidance),
      the fine-tune pipeline, and /tune /grade chat commands - OFF by
      default, bounded lattice steps; /tune apply and the tune_apply
      harness tool now fail honestly when the evidence is missing instead
      of comparing a value against itself
- [x] Vision projector LIVE on the Spark (serve-1m-vision.sh): red test
      image answered "Red."; the camera chain described the live wyze
      frame end-to-end

## Torch/CUDA optimization wave (2026-12-06)
- [x] Five new bounded knobs in the self-tuning registry:
      finetune.grad_accum (1-8), finetune.seq_len (64-1024, step 64),
      torch.threads (1-32), cuda.matmul_precision (1-3),
      cuda.cudnn_benchmark (0/1) - per-(kind, band) learned values, applied
      only through the measured, value-sensitive gate above; OFF by
      default and fed only by explicit measurements
- [x] qwen_learning/torch_bench.py: a measured matmul sweep (512-4096,
      float32/bfloat16/float16, eager vs torch.compile) - real timed
      numbers only. Measurement scaffolding: nothing in production calls
      it (only its test imports it), and apply_measured_winner writes the
      benchmark winner straight into the self-tuning store with the replay
      gate explicitly skipped ("measurement, not proposal")
- [x] Verified available: torch 2.7.1+cu128 cp312 aarch64 wheels
      (2.83 GB) for the Spark
- [ ] Honest note: the HF LFS CDN is unresolvable from both networks;
      the weights grind via hf-mirror.com in the background (resumable)

## Multi-user, company and self-direction wave (2026-12-06)
- [x] Local multi-user accounts: PBKDF2-HMAC-SHA256 (240k iterations, per-account
      salt) operator/member roles, last-operator protection, opaque session
      tokens stored only as digests (12 h TTL, prune/revoke), CLI bootstrap
      (users add|list|passwd|delete) and a dashboard login card. Local
      attribution, not internet auth - the serve token still gates transport.
- [x] Per-user saved chats: every chat turn (and streamed reply) persists to
      state/users/<name>/chats/ with bounded sizes; Chat tab lists, reopens and
      deletes chats; commands/context are per-user; `multiuser` setting turns
      the account requirement off (legacy shared-token operator path).
- [x] Named raw instances: optional/auto-generated readable names
      (adjective-noun-NN), raw/unlearned marker, parent/tier/create provenance;
      operator API + CLI + agent harness_instance_create with the same naming
      option.
- [x] Company mode (default on, togglable off -> flat peers): boss + bounded
      distributed hierarchy (<=3 tiers, <=8 members), spawn named raw workers,
      bounded task assignment through instance mailboxes, tick/progress, audits;
      /api/company, company CLI, harness_company_* tools.
- [x] Full self-directed autonomy (default): the driver lets the model choose
      the most useful next action with the whole harness each cycle, may
      delegate through company tools when company mode is on, cycles 0 =
      unlimited; autonomy_enabled/mode/cycles/sleep are runtime settings; the
      old rotating-menu mode remains selectable (autonomy_mode=menu).
- [x] Central settings registry: 47 switches (every HELIX_* env read) with
      override > env > default precedence, validated/atomic/audited runtime
      toggles, redacted secrets, in-process apply, CLI + /api/settings + Settings
      tab. docs/SETTINGS.md is the single table.
- [x] Learned tool-selection policy: deterministic intent buckets collect
      measured outcomes (verified/useful/error/denied) per (bucket, tool) with
      decay; a bounded measured-preference hint rides the harness loop only with
      >=4 observations and a margin; advisory, never a gate; togglable.
- [x] Self-tune evidence feed: verified 133-144-bit factorization receipts feed
      the knob values actually used into SelfTune.observe(values=...), so the
      strict value-sensitive apply gate has real per-candidate measurements;
      receipt["tuned"] carries the attribution inside the sealed receipt.
- [x] Learned-artifact ledger now also reports the tool-selection policy.
- [x] Mailbox ordering fix: newest-first within one-second ties (a stable sort
      on whole-second timestamps could drop the newest messages under the
      limit); regression tests added.

## Adapter lifecycle and real workers wave (2026-12-06)
- [x] GGUF LoRA adapter registry: sha-pinned artifact registry, per-artifact
      bounded evaluation-report store (envelopes, deployed=false enforced),
      activation/rollback history that records only observed evidence; atomic,
      audited, tolerant; `python -m qwen_learning adapter
      list|status|register|record-report|evaluate|mark-activated|mark-rolledback`.
- [x] Full-scale paired adapter evaluation: per-request baseline scale 0.0 vs
      candidate scales (default 0.5 and 1.0), two-case calibration selects one
      scale, one frozen benchmark suite is gated once by PromotionGate;
      evaluation-only (never deploys), blocked/rejected outcomes recorded.
- [x] Operator-run lifecycle shell: convert with the pinned llama.cpp
      convert_lora_to_gguf.py, stage as a scale-0.0 `--lora-scaled` preload
      (base behaviour), evaluate live, apply the measured scale through
      llama.cpp's /lora-adapters after a pass, post-activation confirmation,
      recorded rollback, unstage; missing preload file falls back to base.
- [x] Activated-scale re-apply: llama.service ExecStartPost runs
      scripts/apply_activated_lora.sh after a restart (best effort, no-op when
      inactive, never fails the unit).
- [x] Read-only adapter surfaces: GET /api/adapters, harness_adapters tool,
      dashboard Adapters card; no mutation API/tool for the model.
- [x] Real company workers: each worker-role member runs as
      helix-worker@<name>.service (template unit), claims one assignment per
      cycle, does bounded model+harness-tool work, replies tagged
      `[assignment-id] done: ...`; completion requires that tagged mailbox
      evidence; failures release the claim and stay retryable.
- [x] Worker reconcile: scripts/company_reconcile.py converges systemd to the
      company roster (bounded, dry-run, injectable runner, honest sudo/systemd
      errors); the autonomy driver reconciles each cycle and logs a bounded
      company_workers summary; settings company_workers/rounds/sleep/max
      cycles; NOPASSWD rules for helix-worker@* units.
- [x] Verified-response fine-tune path: scripts/export_verified_responses.py
      generates exact Python-verifiable direct-answer records (chat messages)
      with the frozen benchmark suite explicitly held out; the pipeline renders
      chat messages through the base chat template and supports
      FINETUNE_OUT_DIR/FINETUNE_DATASET plus dataset sha256 +
      activation=not_activated in summary.json.
- [x] Learned ledger now inventories adapter registry report envelopes and
      finetune-<variant> summaries (new layout, bounded reads).
- [x] Live evidence: two real adapters were converted, registered, staged and
      measured on the Spark; both were rejected by the gate, so no activation
      was recorded. Routing adapter: quality tie, median cost ratio 1.027.
      Response adapter (96 exact records, 80 steps, eval_loss 7.635): 2.54x
      faster at scale 1.0 but failed a frozen exact-answer case; scale 0.25
      preserved answers with no cost gain. The server was returned to base
      behaviour; docs/ADAPTERS.md and docs/HANDOFF.md carry the details.

## Measurement and hardening wave (2026-12-06, wave 4)
- [x] Tool-selection-policy A/B: `scripts/tool_policy_ab.py` +
      `python -m qwen_learning tool-policy ab` measures the advisory hint ON vs
      OFF on a fixed prompt set against one frozen policy snapshot, in isolated
      scratch runs with the A/B's own observation hooks disabled; bounded
      artifact, dry-run, blocked/disabled/no_evidence statuses, tests. Live
      pilot (3 prompts, 600-token cap): artifact completed, hint target
      harness_exec adoption delta 0.0%; full 10-prompt run supported but slow
      on this 32k-token-per-call model (honest limit recorded).
- [x] Multi-user hardening: per-identity token-bucket chat rate limit
      (chat_rate_limit_per_min 1..600, 429 + Retry-After on /api/chat and
      /api/chat-stream, legacy per-IP fallback), bounded sign-in audit
      (0600 JSONL, 1024 newest, no credentials, operator-only
      GET /api/user/audit + `users audit` CLI + dashboard card), documented
      password reset; live temp-state HTTP proof (member 403s, operator audit
      200, chat 200 then 429 with Retry-After).
- [x] Company tick timer: helix-company-tick.service/.timer (oneshot every
      5 min, Persistent, no model/sudo/network) + scripts/company_tick.py
      gated wrapper; deploy installs/enables/restarts the timer; live fire at
      17:25:03 with a bounded JSON summary and next elapse 17:30.
- [x] Prompt-masked SFT + tunable LR/rank: FINETUNE_MASK_PROMPTS (prompt labels
      -100, fallbacks on mismatch), FINETUNE_LEARNING_RATE (1e-6..1e-2),
      FINETUNE_LORA_RANK (1..64), summary records all three; FINETUNE_MAX_STEPS
      now honored.
- [x] Measured adapter frontier: four real GGUF artifacts, nine evaluation
      reports, zero candidates and zero active - routing tie (ratio 1.027),
      responses-96 2.54x faster but wrong on a frozen arithmetic case, masked
      lr 5e-5 correct but 6% slower, masked lr 2e-4 2.54x faster with the same
      arithmetic regression; server returned to base. The gate refused every
      faster-but-wrong and correct-but-no-gain candidate, and the next training
      target (short complete reasoning traces + carry coverage) is documented.
- [x] Settings registry 48 entries; docs USERS/SETTINGS/TOOL_POLICY/COMPANY/
      ADAPTERS/FINETUNE_PLAN/HANDOFF updated; full suite 1187 passed,
      12 skipped, 2202 subtests.
