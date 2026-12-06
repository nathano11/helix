# HANDOFF — session state (2026-12-06 ~13:40 America/Chicago)

Wave 1 (zero-caveat Spark ops, wallet operator surface, self-extension for
tools/skills/UI panels, real 20-step LoRA run) is committed and deployed as
described below. Wave 2 adds local accounts + saved chats, named raw instances,
company-mode coordination, full self-directed autonomy, a central settings
registry and a learned tool-selection policy. Everything here is committed,
pushed, deployed and verified live unless explicitly marked as a next step.

## Wave 2 — what landed (commit b61ab17 + this handoff commit)

### Local accounts and per-user saved chats
- `qwen_learning/users.py`: PBKDF2-HMAC-SHA256 (240k iterations, per-account
  salt; only the digest is stored), operator/member roles, last-operator
  protection, idempotent `ensure_operator` bootstrap, 64-account cap; opaque
  session tokens stored as sha256 only (12 h TTL, prune-on-access, 8/user +
  64 global, revoked on password change/delete). Passwords never stored,
  logged, audited or echoed; failed logins are generic.
- Saved chats: bounded per-chat JSON files under `<state>/users/<name>/chats/`
  (200 chats, 200 turns, 32 KiB/turn), 60-char title, a per-user state dir so
  `commands.load_context/append_turn` and /clear etc. work per user.
- Service: `POST /api/user/login|logout`, `GET /api/user/me`, `GET /api/chats`,
  `POST /api/chats` (list/new/get/delete); `/api/chat` and
  `/api/chat-stream` accept `chat_id` and persist the turn to the calling
  user's history (SSE start/stats carry chat_id/user). 401 when a login is
  required (accounts exist + multiuser on), 403 for member mutations; the
  legacy shared-token "operator" path keeps working until accounts exist.
- CLI: `python -m qwen_learning users add|list|passwd|delete` (hidden prompt
  or `--password-stdin`; operator add is create-or-keep).
- Dashboard: login card (session token in sessionStorage; X-Qwen-User/
  X-Qwen-Session added by the existing api() helper and stream fetch),
  identity + Logout, saved-chats side list (new/open/delete, textContent only),
  Settings tab, Company tab, optional project name with an auto-name hint.
- `docs/USERS.md` documents the local-only threat model: this is per-user
  attribution and chat storage, NOT internet auth; the serve session token
  still gates transport; TLS notes in docs/TLS.md.

### Named raw instances, company structure, full autonomy
- `instances.py`: `create_instance(name=None, ...)` auto-generates unique
  readable names (adjective-noun-NN, 64 random attempts then a deterministic
  sweep), marks `raw`/`parent`/`tier`/`created_by`, keeps the old registry
  format readable; `name_suggestion()` for the UI; the operator API/CLI and
  the agent (`harness_instance_create`) share the same naming option.
- `qwen_learning/company.py`: togglable company mode (default ON; off forces
  flat peers), boss + bounded distributed hierarchy (<=3 tiers, <=8 members),
  `configure`, `spawn_worker` (named raw worker), `assign` (bounded task
  delivered through the instance mailbox), `tick` (delivery/completion
  evidence, never raises), `status`; atomic `state/company.json` + audits;
  `company_mode` setting is the precedence switch.
- `scripts/night_autonomy.py` rewritten: every cycle applies settings, then
  **full self-directed mode by default** (the model decides the most useful
  next action with the whole harness, may delegate through company tools when
  company mode is on, keeps working; company contract in the prompt); cycles 0
  = unlimited, sleep bounded 10-3600 s; crash-proof per-cycle JSONL with
  `mode`, `harness_rounds`, `receipt_status`, `company_action`; old rotating
  `menu` mode remains selectable. Managed by `helix-autonomy.service`.

### Central settings registry (every switch toggleable)
- `qwen_learning/settings.py`: 39 entries covering every HELIX_* read in
  qwen_learning/, scripts/ and the units; kinds/bounds/choices validated;
  secrets persistable=False and only reported set/unset. Effective value =
  `<state>/settings.json` override > environment > registry default;
  `set/reset/toggle` are atomic + audited and call `apply_to_environ` (which
  remembers pre-override values so reset restores them, and removes the
  variable for presence-read gates when set off). Applied at CLI/serve startup
  and on each mutation. Surfaces: `settings list|set|reset|toggle` CLI,
  `GET/POST /api/settings`, dashboard Settings tab. `docs/SETTINGS.md` is the
  single table (company_mode, autonomy_enabled/mode/cycles/sleep, tool_policy,
  multiuser, extensions, and every pre-existing gate).

### Learned tool selection + self-tune evidence feed
- `qwen_learning/tool_policy.py`: deterministic prompt-intent buckets
  (search_web, memory, tuning, grading, quantum, goals, exec, http/browse,
  docs, learned, extensions, math_factor, vision, none); per-(bucket, tool)
  evidence `{observations, score}` with decay, updated only from measured
  outcomes (verified +2, useful +1, error -0.5, denied/refused 0); `choose`
  requires >=4 observations and a clear margin; a bounded one-line measured
  preference rides the harness loop's own system message; advisory, never a
  gate; `tool_policy` setting / HELIX_TOOL_POLICY toggles it; summary/health/
  reset + `GET/POST /api/tool-policy` + `tool-policy summary|reset` CLI.
  `docs/TOOL_POLICY.md` documents evidence rules and honest limits.
- Self-tune feed: verified 133-144-bit factorization receipts observe the knob
  values actually used (`arms.py` seals them as bounded `receipt["tuned"]`
  inside the receipt MAC) into `SelfTune.observe(..., values=...)`, so the
  strict value-sensitive apply gate has real per-candidate measurements.
  Unverified/holdout/disarmed runs are never observed.

### Other fixes this wave
- Learned-artifact ledger reports the tool-selection policy (16 artifacts).
- Mailbox ordering fix: newest-first inside whole-second timestamp ties (the
  old stable sort could drop the newest messages under the limit) + regression
  tests.
- CLI additions: company, instances, tool-policy, autonomy; API.md rows for
  every new endpoint; README/FEATURES/DEPLOY updated.

## Live Spark state (verified 2026-12-06 ~13:30 after deploy of b61ab17)
- Units: `llama.service`, `helix.service`, `helix-autonomy.service` all active
  (all `Restart=always`, enabled at boot; HELIX after llama; NOPASSWD drop-in
  for stop/start/restart/is-active of the three).
- HELIX 8094 /health 200; llama 8091 /health 200, n_ctx 1048576.
- Settings registry: 39 entries, 0 overrides. Toggle/reset verified live
  (source "override" then back to default).
- Company: mode company, boss helix. A demo raw worker **spark-worker**
  (tier 1) was spawned through the CLI and given the assignment
  "Review the learned-artifact ledger and report one artifact"; `tick`
  reports assignment=1, delivered=1.
- Autonomy: new full-mode driver verified in the log — cycle 1
  `mode=full, status=tool_driven, tools=6` (it already ran harness tools on its
  own). Old cycles 12/13 (pre-deploy) had no mode field.
- Tool policy: already has live evidence from the autonomy cycles
  (observations 6, 1 bucket) — the learning loop is wired into production.
- Accounts/chat flow proven end-to-end against the deployed code on a
  **temporary state dir** (so the live state keeps the legacy operator path
  until the owner registers): operator login -> me -> member settings 403,
  operator 200, real model chat persisted with chat_id, saved chat listed with
  2 turns and the title from the first message. The temporary state was
  removed; the live `users.json` is absent, so chat works without a login
  until the owner creates accounts.
- Deployed page: login card (10 matches), saved-chat mounts (7), Company tab
  (12), no `__TOKEN__` placeholder left.
- Fine-tune artifacts still present: `~/helix/finetune-out/summary.json`
  (20-step run, eval_loss 3.729) and `adapter_model.safetensors`; NOT activated.
- Transport/llama measurements from wave 1 still hold: HTTP/1.1 keep-alive +
  TCP_NODELAY (reused-connection /api/status 0.18 ms vs 1.20 ms), llama
  `-b 4096 -ub 1024` (2638 vs 2501 prompt t/s).

## Wave 1 recap (still current)
- Wallet bech32/BIP350 fixed + `docs/WALLET.md`; wallet operator API/CLI.
- Computer-use activity indicator wired end-to-end (status, exec bridge,
  agent actions, dashboard row).
- Weight-write gate real (decision-invariance + persist + rollback); self-tune
  apply gate value-sensitive; learned-artifact ledger + `/api/learned`.
- Agent self-extension: tools composed of gated calls, skills, dashboard
  panels (`docs/EXTENSIONS.md`), one demo `ops` panel seeded in live state.
- Real 20-step LoRA fine-tune (train_loss 5.812, eval_loss 3.729, 1.02M params,
  peak RSS 4.8 GiB); root cause fixed: safetensors' mmap reader leaked
  checkpoint pages as host anon on H2D copy -> forced pread backend + streaming
  fused embedding + warmup disabled (`docs/FINETUNE_PLAN.md`).
- One-command deploy `scripts/spark_deploy.sh` / `spark_deploy.ps1`.

## Operations
- Update/deploy: `bash ~/helix/scripts/spark_deploy.sh` (or
  `./scripts/spark_deploy.ps1`); `--model` also reinstalls/restarts llama.
  sudo password via `HELIX_SUDO_PASS` or the prompt; never stored in the repo.
- Accounts: `python -m qwen_learning --state ~/helix-state users add NAME --role
  operator` (then the dashboard login is required for chat); `users list`.
- Switches: `settings list|set|reset|toggle`; autonomy: `autonomy status|set`.
- Company: `company status|spawn|assign|tick|set-mode|configure`;
  instances: `instances create|list`; tool policy: `tool-policy summary|reset`.
- Fine-tune: `bash ~/helix/scripts/spark_finetune_run.sh` (stops both units,
  trains, restores both on every exit; FINETUNE_PHASE/limits env).
- Health: `systemctl status llama.service helix.service helix-autonomy.service`;
  `curl 127.0.0.1:8094/health`; `curl 127.0.0.1:8091/health`.

## Next steps (priority, honest)
1. **Adapter conversion/activation (R4-R6).** The trained peft adapter exists;
   convert it to a llama.cpp LoRA GGUF, register it, evaluate it behind the
   existing PromotionGate, stage activation and keep rollback. Nothing changes
   the serving model until this gate passes.
2. **Workers that actually work.** Company assignments are delivered and
   tick-verified, but workers are not yet autonomous processes. Next: a
   systemd template unit (or per-instance driver) that runs an autonomy loop for
   a named worker instance, pulls its mailbox, works, and replies tagged with
   the assignment id so `tick` can observe completion; then boss planning can
   be model-driven end to end.
3. **Multi-user hardening.** Per-user rate limits/quotas on chat, login audit
   surfacing in the UI, optional per-user settings scopes, and a documented
   password-reset path (the CLI is the current one). TLS remains docs/TLS.md.
4. **Tool-policy measurement.** The hint is advisory; measure whether it
   changes tool choice/receipts on the same prompts (A/B the hint on/off), and
   feed the outcome back as evidence. Consider per-user or per-model policy
   scoping and a UI card.
5. **Learning wiring, remaining consumers (R7-R9).** Quantization/distillation/
   pruning experiment on the frozen weights; learned router directions from
   verified evidence; dead-module triage (calibration/curriculum/options).
   Broaden the self-tune feed beyond the 133-144-bit siqs band (e.g. ecm/finer
   bands) once those knobs are read through the same receipt attribution.
6. **Extensions polish.** Curated default skills/panels, a UI editor for agent
   panels, and pulling relevant skills into prompt context (text, never
   evidence).
7. **Optimization follow-ups.** A/B the llama prompt hint and cache settings on
   a repetitive multi-turn workload; a systemd timer for company `tick` so
   completion evidence advances without the service; keep the full suite fast.

## Environment gotchas (hard-won)
- **Multi-user is local-only.** Creating any account turns on the login
  requirement for chat (multiuser default on): the legacy token-only operator
  path ends. Verify auth flows on a TEMP state dir, or create the first operator
  deliberately; the CLI is the bootstrap.
- settings "off" removes the env var for presence-read expert gates
  (harness_tools/guided_budgets/prompt_ab) because any non-empty value arms
  them; `reset` restores the remembered pre-override value.
- The autonomy driver applies settings each cycle; its systemd command line is
  only a fallback (cycles/sleep come from settings, 0 = unlimited).
- **safetensors mmap on this GB10 leaks host anon on H2D copy** - use
  `backend="pread"` for big checkpoint loads (fixed in scripts/ngram_loader.py).
- `systemctl start` on an active unit is a no-op - the deploy restarts.
- Run python/pytest ONLY via tools.pwsh on the Windows box; shell scripts for
  the Spark MUST be LF (base64 push, bash -n); scp stalls when DNS flaps.
- Never commit the sudo password; pass via `HELIX_SUDO_PASS` or stdin.
- NEVER touch psychbot/hermes; nathan-llm stays disabled; one model at a time
  (fine-tune pauses llama + autonomy).
- `instances-dir/`, `runs/`, `finetune-out/` are gitignored working artifacts.

## Live endpoints
- LAN http://192.168.68.63:8094/ - Tailscale http://100.75.213.125:8094/
  (token spark-helix-token embedded in the served page; login tab for accounts)
- llama 8091 (qwen4-35b-a3b, 1M ctx, vision) - SearXNG 8888 - whisper 18030.
- Seeded live artifacts: `ops` demo dashboard panel, `spark-worker` company
  member, tool-policy evidence from autonomy cycles, learned-artifact ledger
  including the fine-tune output and the tool-selection policy.
