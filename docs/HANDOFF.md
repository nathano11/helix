# HANDOFF — session state (2026-12-06 ~16:25 America/Chicago)

Wave 3 closes the fine-tune adapter loop's missing middle (convert -> register ->
staged evaluate -> measured gate -> instant activation/rollback with recorded
evidence) and makes company workers real supervised processes. It builds on the
deployed wave 2 (accounts/saved chats, company mode, full autonomy, settings,
learned tool selection). Everything below is committed, pushed, deployed and
verified live unless explicitly marked as a next step.

## Wave 3 — what landed (commit f8671b4 + fixes ed50172, 9a85361, 3814355)

### Adapter lifecycle R4-R6
- `qwen_learning/adapters.py`: persistent sha-pinned GGUF LoRA registry
  (`<state>/adapters/registry.json`, 64 artifacts), bounded evaluation-report
  envelopes (`reports/<artifact>/<id>.json`, deployed=false enforced, 16 per
  artifact), activation/rollback history (`activation.json`, last 16 records).
  Activation refuses unless the latest stored report is
  candidate_for_staged_retest with a promoted gate, identity/path/digest match,
  the supplied report id matches and the applied scale was selected by a stored
  evaluation. Atomic writes, tolerant reads, policy-audit events.
- `adapter_trial.py` full-scale staged-activation mode: per-request baseline
  scale 0.0 vs candidate scales (default 0.5 and 1.0; explicit --scales wins),
  two-case calibration selects one scale, one frozen benchmark suite is gated
  once by PromotionGate. Evaluation-only; blocked/rejected outcomes recorded.
- `client.py`: per-request native adapter scale bound widened to [-1.0, 1.0]
  including the 0.0 baseline; global adapter changes (POST /lora-adapters)
  remain refused by the harness client (the operator shell script owns them).
- Operator CLI: `python -m qwen_learning --state DIR adapter
  list|status|register|record-report|evaluate|mark-activated|mark-rolledback`.
  Read-only surface: GET /api/adapters, `harness_adapters` model tool, dashboard
  Adapters card. No mutation API/tool exists for the model. docs/ADAPTERS.md.
- `scripts/adapter_lifecycle.sh`: operator-run convert (pinned
  llama.cpp-b12994 convert_lora_to_gguf.py, f16), stage (writes
  `~/qwen4-spark/preload-lora.txt`; serve script launches with
  `--lora-scaled <gguf>:0.0`, base behaviour), evaluate (paired live suite),
  activate (POST /lora-adapters with the measured scale - instant, no restart,
  then a post-activation confirmation at that same scale), rollback (scale 0.0
  + frozen benchmark evidence + recorded rollback), unstage (base server),
  apply (boot re-apply), status. sudo path is `sudo -n` (NOPASSWD drop-in); it
  never reads a password from stdin.
- `deploy/serve-1m-vision.sh` preloads `preload-lora.txt` at scale 0.0; a
  missing/unsafe file falls back to the base model (no crash-loop).
  `deploy/llama.service` gained ExecStartPost ->
  `scripts/apply_activated_lora.sh` (best effort, re-applies the recorded scale,
  never fails the unit).
- Live measurements (details in docs/ADAPTERS.md): routing adapter rejected
  (quality tie, median cost ratio 1.027); response-style adapter 80 steps
  (train_loss 7.981, eval_loss 7.635) rejected at scale 1.0 (2.54x faster but
  failed frozen_short_arithmetic) and scale 0.25 (identical quality, no cost
  gain). No activation was recorded; server returned to base (unstage).

### Real company workers
- `qwen_learning/worker.py`: named worker driver
  (`python -m qwen_learning.worker --state DIR --instance NAME [--once|--loop]`):
  claim one assignment per cycle, bounded model + harness-tool rounds
  (company_worker_rounds 1..12, default 4), tagged mailbox reply
  `[assignment-id] done: ...`, completion only from that evidence, retryable
  failures (no done reply, claim released), crash-safe JSONL in
  `<state>/workers/<instance>/actions.jsonl` (512-line cap), SIGTERM clean.
- `company.py`: claim_work / complete_assignment / release_claim /
  worker_status / worker_members / desired_worker_units; claimed status +
  audits; completion requires the tagged reply.
- `scripts/company_reconcile.py`: roster -> systemd `helix-worker@<name>.service`
  units (bounded, dry-run, injectable runner, no shell, honest sudo/systemd
  errors). `deploy/helix-worker@.service` template unit (literal paths; deploy
  installs, never auto-enables/start-all). NOPASSWD rules for worker units.
- `scripts/night_autonomy.py`: reconciles workers each cycle (subprocess, 30 s
  hard timeout, never fatal) and logs a bounded `company_workers` summary in
  every cycle entry.
- Settings: company_workers, company_worker_rounds, company_worker_sleep,
  company_worker_max_cycles (registry now 47 entries).
- Live: template installed; `helix-worker@spark-worker.service` active;
  reconcile desired=active=1, no errors; assignment `74bd4598910b45e1` claimed,
  worked in 2 harness rounds (used `harness_learned`), tagged reply delivered to
  the boss inbox, company tick completed=1 delivered=1, assignment status
  completed with bounded reply. Autonomy cycle log carries
  company_workers {desired:1, active:1, ok:true}.

### Response-capability fine-tune path
- `scripts/export_verified_responses.py`: 96 records whose answers are computed
  by Python (arithmetic, exhaustive minimization, literal squares), rendered as
  chat messages; the frozen benchmark suite is explicitly held out.
- `scripts/finetune_pipeline.py`: chat-template rendering for `messages` records,
  `FINETUNE_OUT_DIR` support, dataset sha256/record counts and
  activation=not_activated in summary.json; `_self_tuned()` now honors
  FINETUNE_MAX_STEPS (it silently used 20 steps before the fix).
- `scripts/spark_finetune_run.sh`: FINETUNE_DATASET / FINETUNE_OUT_DIR
  overrides; `unit_active` matches the exact sudoers argument list (the
  `--quiet` variant made a live llama.service look inactive and killed it
  mid-training once; fixed).

### Other fixes
- Learned ledger: inventories the new adapter registry envelopes and
  finetune-<variant> summaries; tolerates decayed float observation counts in
  the live tool-policy store (previously made the entry unreadable). Live ledger
  now reports adapter_reports present (6 reports), finetune_output present
  (finetune-responses, 77 train records) and tool_selection_policy present.
- test_adapter_lifecycle_scripts.py static contracts for shell/unit/deploy glue.

## Live Spark state (verified 2026-12-06 ~16:20 after deploy of 3814355)
- Units: llama.service, helix.service, helix-autonomy.service,
  helix-worker@spark-worker.service all active (Restart=always; NOPASSWD
  drop-in for the three base units + helix-worker@*).
- HELIX 8094 /health 200; llama 8091 /health 200, n_ctx 1048576;
  /lora-adapters [] (base behaviour, unstaged).
- Adapter registry: 2 artifacts (routing `lora-ea45be5d565f9372`, responses
  `lora-e8795ea4c1344918`), 6 reports, 0 candidates, 0 active.
- Learned ledger: 6 adapter reports, finetune_output finetune-responses
  (77 train records), tool_selection_policy present.
- Settings registry: 47 entries; toggle/reset verified in wave 2.
- Autonomy cycle 3 log: company_action status, company_workers reconcile
  {desired:1, active:1, ok:true}, harness_rounds present.
- Fine-tune artifacts: finetune-out (routing 20-step, eval_loss 3.729)
  untouched; finetune-responses (80-step, eval_loss 7.635) present.
- Worker evidence: actions.jsonl claimed+completed, mailbox tagged reply,
  tick completed=1.

## Wave 2 recap (still current)
- Local accounts + saved chats (PBKDF2-HMAC-SHA256 240k, operator/member,
  session tokens stored as digests, per-user chat files; dashboard login +
  saved-chat list). Creating any account turns the login requirement on;
  bootstrap with `python -m qwen_learning --state ~/helix-state users add NAME
  --role operator`.
- Named raw instances; company mode default on (togglable flat); full
  self-directed autonomy default (autonomy_enabled/mode/cycles/sleep);
  central settings registry (override > env > default); learned tool-selection
  policy (advisory hint only); self-tune evidence feed.
- Weight-write gate persists + decision-invariance gated + rollback; learned
  artifact ledger + /api/learned; agent self-extension (tools/skills/panels).

## Operations
- Update/deploy: `bash ~/helix/scripts/spark_deploy.sh` (or
  `./scripts/spark_deploy.ps1`); `--model` reinstalls/restarts the model
  server. Non-interactive from Windows: pipe the sudo password to
  `ssh nathanPC 'cd ~/helix && git pull --ff-only && bash scripts/spark_deploy.sh'`
  (the PowerShell wrapper's stdin path has failed intermittently; the direct
  pipe is reliable).
- Adapter lifecycle: `bash scripts/adapter_lifecycle.sh
  convert|stage|evaluate|activate|rollback|unstage|apply|status` (operator only).
- Workers: `python -m qwen_learning.worker --state ~/helix-state --instance NAME
  --once` for one debug cycle; `python scripts/company_reconcile.py --state
  ~/helix-state [--dry-run]`; `journalctl -u helix-worker@NAME -n 50`.
- Fine-tune: `FINETUNE_DATASET=... FINETUNE_OUT_DIR=... FINETUNE_MAX_STEPS=...
  bash scripts/spark_finetune_run.sh` (stops both memory-heavy units, restores
  on every exit path).
- Accounts/settings/company/autonomy/tool-policy: as in wave 2 (CLI + HTTP +
  dashboard).
- Health: `systemctl status llama.service helix.service helix-autonomy.service
  'helix-worker@*'`; curl 8094/health and 8091/health.

## Next steps (priority, honest)
1. **A candidate that passes the gate.** Target: preserve every frozen/protected
   case while winning the paired wall-time majority. The response adapter proves
   the speed signal is reachable (2.54x) but changes exact answers at scale 1.0;
   try lower-rank / lower-LR / fewer-step adapters, or a loss that includes the
   frozen answer format, and evaluate with `--scales`.
2. **Exercise live mark-activated + rollback** once a candidate passes:
   stage -> evaluate (candidate) -> activate (post-activation confirmation at
   the same scale) -> mark-activated -> rollback -> mark-rolledback -> base
   verification. The code and CLI e2e (fake server) already cover it; only the
   live pass is missing because no candidate qualified.
3. **Worker isolation polish.** The demo worker's per-instance state directory
   is fresh, so its ledger/memory views are empty and its memory note-back
   reported unavailable; decide whether worker tools should read a shared
   read-only view or stay strictly instance-local (currently strictly local and
   honestly reported).
4. **Multi-user hardening.** Per-user rate limits/quotas, login audit surfacing,
   per-user settings scopes, documented password reset (CLI is current).
5. **Tool-policy measurement.** A/B the advisory hint on/off on the same
   prompts and feed the outcome back as evidence; optional per-user scoping/UI.
6. **Learning wiring R7-R9.** One measured frozen-weight efficiency experiment
   (quantization or a passing adapter), learned router directions from verified
   evidence, dead-module triage (calibration/curriculum/options).
7. **Extensions polish.** Curated default skills/panels, panel editor, pulling
   relevant skills into prompt context (text, never evidence).
8. **Optimization follow-ups.** A/B llama prompt hint/cache settings on a
   repetitive workload; a systemd timer for company tick so completion evidence
   advances without a newer-code restart; keep the suite fast.

## Environment gotchas (hard-won)
- **System-unit %h is /root, not the service user's home.** Use literal
  /home/nollspark/... in unit files (the worker template restart-looped 35
  times with CHDIR permission denied before this was fixed).
- **sudoers matches the exact argument list.** `systemctl is-active --quiet
  llama.service` is NOT covered by an `is-active llama.service` rule; the
  fine-tune runner silently treated the live model as inactive and killed it
  mid-training. Use the exact args, and test with `sudo -n -l`.
- **Never read a password from stdin in an SSH-invoked script** unless you know
  stdin closes; it blocked a lifecycle stage forever. Use `sudo -n` on the
  Spark (NOPASSWD drop-in) or HELIX_SUDO_PASS.
- Port 8092 on the Spark belongs to an unrelated local app (psychbot/hermes
  surface): never use it for model experiments; pick an unused port and verify
  the `Server: llama.cpp` header.
- One model at a time: the HF fine-tune needs llama.service paused; the runner
  does that through systemd and restores on every exit path.
- safetensors mmap on this GB10 leaks host anon on H2D copy - always
  backend="pread" for big checkpoint loads (scripts/ngram_loader.py).
- The lifecycle lock (`<state>/adapters/.lifecycle.lock`) can be left behind by
  a killed process; remove it only when no lifecycle command is running.
- Creating any local account turns on the login requirement for chat
  (multiuser default on): verify auth flows on a TEMP state dir, or create the
  first operator deliberately.
- settings "off" removes the env var for presence-read gates; reset restores
  the remembered pre-override value. Autonomy cycles/sleep come from settings
  (0 cycles = unlimited).
- Never touch psychbot/hermes; nathan-llm stays disabled.
- Run python/pytest ONLY via tools.pwsh on the Windows box; Spark shell
  scripts must be LF (base64 push, bash -n); scp can stall on DNS flaps.
- Never commit the sudo password; pass via HELIX_SUDO_PASS or stdin.
- `instances-dir/`, `runs/`, `finetune-out/`, `finetune-responses/` are
  gitignored working artifacts.

## Live endpoints
- LAN http://192.168.68.63:8094/ - Tailscale http://100.75.213.125:8094/
  (token spark-helix-token embedded in the served page; login tab for accounts)
- llama 8091 (qwen4-35b-a3b, 1M ctx, vision) - SearXNG 8888 - whisper 18030.
- Live artifacts: 2 rejected adapter artifacts + 6 reports in
  ~/helix-state/adapters, worker spark-worker with completed assignment,
  tool-policy evidence, learned ledger with adapter reports/finetune output.

## Tests
- Full suite at the wave-3 commit: **1110 passed, 11 skipped, 2148 subtests**
  (`python -m pytest -q`, 537 s). Static shell/unit/deploy contract tests are in
  `tests/test_adapter_lifecycle_scripts.py`; worker/company/settings suites are
  deterministic with injected fake clients and runners (no network, no real
  systemd/sudo).
