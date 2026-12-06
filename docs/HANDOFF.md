# HANDOFF — session state (2026-12-06 ~12:40 America/Chicago)

Goal this session: a zero-caveat, easy-to-operate Spark deployment plus an agent
that can extend its own tools, skills, notes and dashboard. Everything below is
committed, pushed, deployed and verified unless explicitly marked otherwise.

## What landed

### 1. Spark operations (caveat removed: no manual process, no sudo dance)
- Three systemd units, all `Restart=always` and enabled at boot:
  `llama.service` (model server, Nice=-5, 600 s start), `helix.service` (8094,
  after llama), `helix-autonomy.service` (the night autonomy driver: one
  model-driven verified harness task every 180 s, `HELIX_HARNESS_TOOLS=on`,
  `HELIX_SELF_TUNE=on`).
- `deploy/helix-sudoers` (installed to `/etc/sudoers.d/helix-services`) grants
  NOPASSWD stop/start/restart/is-active for exactly those three units, so the
  fine-tune runner can pause/resume the model unattended.
- One-command deploy: `bash scripts/spark_deploy.sh` on the Spark or
  `./scripts/spark_deploy.ps1` from Windows (prompts once; password goes over ssh
  stdin and is never stored). `--model` also installs/restarts the model server.
  It fast-forwards, installs changed units, installs the validated sudoers
  drop-in, restarts services, waits for health and prints DEPLOY_OK/FAIL.
- Model launch script is versioned as `deploy/serve-1m-vision.sh`.

### 2. Measured serving optimizations
- llama.cpp flags adopted after an A/B (3 fresh 7000-token prompts/config,
  medians): `-b 4096 -ub 1024` processes prompts at **2638 t/s vs 2501 t/s**
  stock (+5.5%); generation stays **~39 t/s** (bandwidth-bound by the Q8
  weights); a repeated prompt is a ~0.25 s KV-cache hit either way.
- HELIX HTTP transport: `protocol_version = "HTTP/1.1"` (keep-alive; every
  non-stream response already sets Content-Length, streams force close) plus
  TCP_NODELAY. Measured on /api/status: fresh connection 2.33 -> **1.08 ms**,
  reused connection 1.20 -> **0.18 ms** (6.7x) before/after.

### 3. Fine-tune: REAL RUN COMPLETED (caveat removed)
- Root cause of the loader OOM: transformers 5.26 reads shards through
  safetensors' **mmap** backend, and on this GB10/ext4 kernel the H2D copy of a
  mmap-backed tensor leaves the source pages resident as ANONYMOUS host memory
  permanently (measured: 6 x 320 MiB slices -> +1.82 GiB host anon that no gc /
  empty_cache frees; the same slices via **pread** -> no growth). Host anon grew
  ~1:1 with checkpoint bytes read, overlapping the 105.8 GiB GPU copy.
- `scripts/ngram_loader.py` now forces the reader to **pread**, streams the
  fused PLE n-gram embedding straight from the checkpoint (one 320 MiB host
  tensor at a time, worker materialisations cancelled), disables transformers'
  throw-away warmup allocation (~105.8 GiB), and verifies the fused embedding
  bit-identical against re-read shards (NGRAM_VERIFY_OK).
- Proof: load **109.1 s**, peak process RSS **4.8 GiB**; `FINETUNE_PHASE=step`
  -> STEP_LOSS 5.392791; full run **20/20 steps in 169.5 s** (train_loss
  **5.812**, eval_loss **3.729**, 1,024,000 trainable params), adapter written
  to `~/helix/finetune-out/adapter_model.safetensors` (+ adapter_config.json,
  checkpoint-20, summary.json with dataset sha256 ea5147de...).
- **Not converted, registered or activated** - the serving model is unchanged.
  Next link: docs/LEARNERS_AUDIT.md R4-R6 (peft -> llama.cpp LoRA GGUF,
  registration, PromotionGate evaluation, staged activation, rollback).

### 4. Agent self-extension (new capability)
- `qwen_learning/extensions.py`: bounded, audited registry under
  `<state>/extensions/` for
  - **tools** composed only of existing gated harness calls + a read-only
    command allowlist (max 16 tools, <=4 steps, no recursion, recipes cannot
    mutate the registry; exposed to the model as `ext_<name>`),
  - **skills** (named procedural text mirrored into memory as an untrusted
    note; context, never evidence),
  - **dashboard panels** (allowlisted read-only GET endpoints + dotted JSON
    extraction, rendered textContent-only).
  Data only: no import/eval/exec/subprocess anywhere; atomic writes; policy
  audit events for every mutation; `docs/EXTENSIONS.md` has the full contract.
- New harness tools: `harness_tool_define/remove/list`,
  `harness_skill_save/list/get`, `harness_ui_panel_define/remove/list`;
  `harness_tools_schema(state_dir)` appends `ext_*`; workflow passes state_dir.
- Service: `GET /api/extensions` (registry summary), `GET /api/ui-extensions`
  (sanitized panels). Dashboard has an "Agent extensions" card that renders the
  declared panels (textContent only, bounded refresh).
- Notes already existed (memory notes, mailbox, `harness_memory_remember`);
  `docs/EXTENSIONS.md` documents all three new surfaces plus notes.

### 5. Autonomy and harness-tool evidence
- `workflow.py` computed harness_* tool rounds but dropped them from every
  result path, so the autonomy log always said `tools: 0`. Results now carry
  `harness_rounds` (bounded tool/arguments/result), and a workflow test pins a
  scripted two-round harness loop. Verified live: the managed driver logs
  cycles with `tools: 4` after the deploy.
- Deploy bug fixed: `systemctl start` on an already-active autonomy unit was a
  no-op that left old code running; the deploy now always restarts it.

### 6. Other fixes this session
- Wallet bech32/BIP350 fix + docs/WALLET.md + ecdsa dependency (earlier commit).
- Wallet now has a token-gated operator surface: `GET/POST /api/wallet`
  (status/balance/pending/request/approve) and
  `python -m qwen_learning wallet ...`; still operator-only (no model-facing
  tool/chat command), OFF by default, ask mode.
- Computer-use activity indicator actually works end-to-end (status endpoint,
  exec-bridge handoff/result lifecycle, agent actions, dashboard row).
- Projects tab in the dashboard; exec bridge documented in README/API.md.
- Weight-write gate made real (decision-invariance + atomic persist + rollback)
  and self-tune replay made value-sensitive (audit R1/R2); learned-artifact
  ledger + `/api/learned` + `harness_learned` (R3); docs honesty pass.
- Fixed `omni.run_omni` returning a tuple instead of its report dict.

## Spark live state (verified)
- `llama.service` active, 8091 `/health` 200, `/props` n_ctx 1048576 with the
  measured flags; `helix.service` active, 8094 `/health` 200,
  `/api/learned` 200, `/api/extensions`/`/api/ui-extensions` available;
  `helix-autonomy.service` active and logging harness tool rounds.
- `~/helix` at the final commit of this session (check `git log -1`).
- Fine-tune artifacts: `~/helix/finetune-out/` (see above; not activated).
- NOPASSWD: `sudo -n systemctl stop|start|restart|is-active
  llama|helix|helix-autonomy.service`.

## Reproduction / operations
- Update everything: `bash ~/helix/scripts/spark_deploy.sh --model` (or from
  Windows: `./scripts/spark_deploy.ps1 -Model`); sudo password from
  `HELIX_SUDO_PASS` or the prompt.
- Fine-tune: `bash ~/helix/scripts/spark_finetune_run.sh` (stops both units,
  waits for memory, trains under timeout, restores both on any exit and
  self-verifies health). `FINETUNE_PHASE=load|step|full`,
  `FINETUNE_MAX_STEPS`, `FINETUNE_LOG`, `FINETUNE_TIMEOUT`.
- Health snapshot: `systemctl status llama.service helix.service
  helix-autonomy.service`; `curl 127.0.0.1:8094/health`;
  `curl 127.0.0.1:8091/health`.

## Remaining roadmap (honest, not caveats)
1. Adapter conversion/registration/staged activation/rollback (R4-R6) - the
   trained adapter now exists, so this is the next real step.
2. Self-tune evidence feed: wire `SelfTune.observe(..., values=...)` /
   `record_measurement` into dispatch and/or a measured sweep (R2 follow-up).
3. R7 frozen-weight efficiency experiment; R8 learn router directions from
   verified evidence; R9 dead-module triage.
4. Projects delete endpoint/UI; wallet mainnet testing remains an operator
   decision (only testnet is exercised).
5. Extension layer is new: one demo dashboard panel (`ops`) is seeded in the
   Spark state through the registry (verified live in /api/ui-extensions and
   rendered by the "Agent extensions" card); tools and skills are empty until
   the agent declares them (harness_tool_define / harness_skill_save).

## Environment gotchas (hard-won)
- **safetensors mmap on this GB10 leaks host anon on H2D copy** - use
  `backend="pread"` for any big checkpoint load (the fix exists in
  scripts/ngram_loader.py).
- A systemd unit that is already active ignores `systemctl start`; use
  `restart` to deploy new code (the deploy script does).
- Logs from python through a pipe can sit in block buffers; the units set
  PYTHONUNBUFFERED=1, and the fine-tune uses a tee'd log.
- Run python/pytest ONLY via tools.pwsh on the Windows box. PowerShell mangles
  native stderr; use files or cmd /c redirection.
- The Windows worktree is CRLF (git autocrlf); shell scripts for the Spark must
  be LF - push with base64 or `tr -d '\r'`, verify with bash -n.
- scp stalls when DNS flaps; ssh alias `nathanPC` may need
  `nollspark@192.168.68.63`.
- Never commit the sudo password: pass it via `HELIX_SUDO_PASS` or the deploy
  prompt/stdin path.
- NEVER touch psychbot/hermes; nathan-llm.service stays disabled; one model at
  a time (fine-tune pauses llama + autonomy).

## Live endpoints
- LAN http://192.168.68.63:8094/ - Tailscale http://100.75.213.125:8094/
  (token spark-helix-token, embedded in the served page).
- llama 8091 (qwen4-35b-a3b, 1M ctx, vision) - SearXNG 8888 - whisper 18030.
- `~/` (literal tilde dir) is gitignored; `runs/` and `finetune-out/` are
  gitignored working artifacts.