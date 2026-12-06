# HANDOFF — session state (2026-12-06 ~10:35 America/Chicago)

This file is the current delta. DOT_HANDOFF.md is the old 0.3 release note;
the previous handoff (git 7b124c9) is superseded by this one.

## Shipped this session (one commit on top of 7b124c9)

- **Wallet bech32 fixed for real.** `qwen_learning/wallet.py` now has a
  two-layer codec: raw BIP173 (bech32) / BIP350 (bech32m) encode+decode
  (`_bech32_encode_generic`/`_bech32_decode_generic`), and the wallet gate
  `bech32_encode`/`bech32_decode` (v0 -> bech32, 20/32 bytes; v1-v16 ->
  bech32m, 2-40 bytes; reference `_convertbits` rejects invalid padding;
  BC/TB HRPs only). The old tests' expected program bytes were fabricated
  (no decode+encode round trip could satisfy them); they were replaced with
  the BIP173/BIP350 vectors parsed from the BIP text. `ecdsa` is now a
  declared dependency (CI installs it; the wallet is its only user).
  `docs/WALLET.md` documents the safety contract, the fix, limits and the
  "not wired into chat/API" status. Tests: 20 passed / 77 subtests.
- **Computer-use activity indicator works end to end.** It was dead:
  `/api/status.activity` was an `if "activity" in dir()` lambda that always
  returned idle, the UI never rendered it, and the exec bridge never marked
  it. Now `service._activity_snapshot()` reads the real ledger, agent
  actions and `/api/exec` handoff/result mark active/idle (with expiry of a
  dead bridge's in-flight request after `IN_FLIGHT_TIMEOUT`), the dashboard
  shows a `computer` row, and `tests/test_computer.py` covers it.
- **Projects tab** in the dashboard (`ui.html`): list/create/select named
  instances via the existing `/api/projects` API, active-instance display,
  error surfaces. No delete (the HTTP API has no delete op).
- **Exec bridge documented** in README (security model, start commands,
  limits, honest gaps) and API.md (three endpoints + security bullet).
- **Weight-write door made real (audit R1).** `weight_gate.py` had a stub
  gate: chat always failed validation, the API "accepted" without
  persisting, and the gate never tested the proposed weights. Now a bounded
  delta is accepted only when the four combo weights keep every stored
  per-bucket strategy ordering identical (decision invariance, the int8
  quantizer's contract) and any caller-supplied verify jobs still verify;
  accepted changes persist atomically to `combo-policy.json` (previous copy
  kept as `.prev`), are audited, and roll back via `/policy rollback` or
  `POST /api/policy {"op":"rollback"}`. `python -m qwen_learning serve
  --allow-model-weight-writes` finally wires the flag.
- **Self-tune replay gate made value-sensitive (audit R2).**
  `SelfTune.replay_grade` ignored the candidate value, so `apply` compared
  a value with itself and could never apply. Now per-value measurements are
  recorded explicitly (`record_measurement(name, kind, band, value, grade)`
  or `observe(..., values={name: value})`), `apply` compares the measured
  means at the current and candidate values and refuses honestly when
  either side has fewer than `MIN_EVIDENCE` measurements; accepted moves
  append a `self_tune_applied` audit event. Remaining gap: automatic
  per-dispatch observation/trial is not wired yet, so measurements are an
  explicit hook.
- **Learned-artifact ledger (audit R3).** `qwen_learning/learned.py` +
  `GET /api/learned` + the `harness_learned` harness tool + a "Learned
  artifacts" dashboard card: 15 fixed artifacts (strategy policy, memory
  policy, residue policy, priors, chains, combo policy, int8 artifact,
  adaptive params, self-tune store, prompt-gate candidates, dataset,
  receipts, finetune output, adapter reports, brain report) with status,
  gate, bounded summary; read-only, never raises.
- **Audit delivered**: `docs/LEARNERS_AUDIT.md` answers the "learners as
  editable weights / learners on the frozen model" question with a
  status table (implemented/partial/missing + file:line), the two learning
  loops, docs-vs-code claim checks and ranked recommendations R1-R9. R1/R2/R3
  of those recommendations are implemented this session; R4-R9 remain.
- **Docs honesty pass**: README/FEATURES/WILD_IDEAS claims corrected where
  the code disagreed (brain.json/combo/int8 are report artifacts, not a
  consumed weight store; live A/B records a label but changes no behavior;
  action_learning/torch_bench/options/curriculum/calibration are scaffolding
  without a runtime caller; prompt promotion is inert; the weight-gate and
  self-tune bullets now describe the real contracts; broken
  HARNESS_REPORT.md / runs/acceptance links replaced with LIVE_ACCEPTANCE.md).
- **Spark fine-tune runner hardened** (`scripts/spark_finetune_run.sh`,
  `scripts/finetune_pipeline.py`): rootless CPython headers for Triton
  (~/python-dev, three include roots), TRITON_CACHE_DIR, llama resumes on
  ANY catchable exit (EXIT trap + `trap 'exit 143' TERM INT HUP`; verified
  twice on real failures), health/n_ctx wait, timeout 2400, stray
  llama-server cleanup, device_map streaming attempt.

## Spark (ssh nathanPC; fallback nollspark@192.168.68.63)

- llama vision server: **healthy on 8091** (`/health` 200, `/props`
  n_ctx 1048576), single llama-server process. HELIX systemd on 8094 active
  (token spark-helix-token); SearXNG 8888; whisper 18030.
- **Fine-tune is NOT training — honest blocker, two layers fixed, one
  remains.** Progress this session: (1) the Python.h/Triton crash is fixed
  rootlessly; (2) a new `scripts/ngram_loader.py` (imported by
  `scripts/finetune_pipeline.py` before `from_pretrained`) monkeypatches
  the transformers 5.26 loader for only the fused PLE n-gram embedding: the
  38.15 GiB `(160003584, 128)` bf16 tensor is allocated once directly on
  cuda:0 and the 128 checkpoint shards are copied into row slices and
  freed (peak transient = one 320 MiB shard instead of a ~76 GiB CPU
  concat), and `caching_allocator_warmup` (a throw-away ~105.8 GiB
  pre-reservation that instantly OOMs this unified-memory box) is
  disabled. That moved the load from OOM at 58/975 tensors in ~30 s to
  409/975 (~42% of params) in ~6 min.
  **Remaining blocker (measured):** the transformers sync loader grows
  *host anon* memory ~1:1 with the GPU allocation on this box (trace:
  n=10 anon 2.8 GiB vs gpu_alloc 1.9; n=50 anon 5.9 vs 5.1; OOM at anon
  52 GiB with ~66 GiB device-side, journal `oom-kill ... task=python
  pid=3214542 ... anon-rss:54246852kB` at 10:38:44 plus `NVRM
  NV_ERR_NO_MEMORY`). With 105.8 GiB of weights that is ~2x physical, so
  the load cannot finish as-is. **Next step:** eliminate that host-anon
  shadow (load params device-side without host materialisation, or find
  why the `.to("cuda")` from safetensors views retains host memory on
  GB10), then run `FINETUNE_PHASE=load` -> `step` -> `full`.
  No training step has ever run, no `finetune-out/summary.json` exists;
  nothing is claimed. The pipeline now supports FINETUNE_PHASE,
  FINETUNE_NGRAM_MODE, FINETUNE_DISABLE_ALLOC_WARMUP, FINETUNE_MIN_AVAIL_GIB,
  FINETUNE_LOG/TIMEOUT and an env-gated FINETUNE_TRACE_LOAD diagnostic;
  final script hashes are recorded in the commit message/audit trail.
- Local runner scripts were mirrored to the Spark byte-identically (LF,
  `bash -n`/`py_compile` verified); Spark `~/helix` has local
  modifications in scripts/ only, so the next `git pull --ff-only` needs
  `git checkout -- scripts/` first (or commit the same changes, which this
  commit does).
- **UPDATE APPLIED (2026-12-06 ~10:56):** `~/helix` is at
  `cd46db9` (fast-forward from the old `fa9cf97`) and HELIX 8094 is
  running the new code. Verified live over the LAN/tailnet token:
  `/health` 200; `/api/status` returns `activity: {"active": false}`
  (the fixed computer-use indicator), correct model/upstream and 7
  capabilities; `/api/projects` works; `/api/learned` returns 15
  artifacts (4 present: strategy policy, self-tune store, dataset,
  receipts; 11 absent); llama 8091 health 200 with n_ctx 1048576.
  **Caveat:** sudo needs a password on the Spark, so the systemd unit could
  not be restarted normally. Stopping its process via SIGTERM did NOT
  trigger `Restart=on-failure` (systemd treats its own stop signal as a
  clean exit), so HELIX is currently a manual `setsid nohup` process
  (log `~/helix-manual.log`) and the unit shows `inactive`. To hand it
  back to systemd next time an operator with sudo is on the box:
  `pkill -f "qwen_learning.*8094"` then
  `sudo systemctl start helix.service` (or reboot, which starts the unit
  normally).
- Night autonomy: driver pid in `helix-state/night-autonomy.pid` is on
  cycles ~102/118; some cycles errored with connection-refused during the
  fine-tune attempts (llama paused), and right after the llama restart one
  long request occupied the single model slot, so the first chat calls can
  queue for a while. That is live state, not a deployment failure.
- NEVER touch psychbot/hermes; nathan-llm.service stays disabled.

## Open items (priority order)

1. ~~Spark pull + HELIX restart~~ **DONE** (see Spark: `cd46db9` deployed,
   HELIX reloaded with the new code; hand the manual process back to
   systemd when sudo is available).
2. **Fine-tune: finish the loader** (above): remove the host-anon shadow so
   the 105.8 GiB model loads device-side, then `FINETUNE_PHASE=load` ->
   `step` -> `full` -> dataset hash/eval_loss summary -> adapter
   conversion/registration/activation (audit R4-R6). R7 (one measured
   frozen-weight efficiency experiment) and R8 (learn router directions from
   verified evidence) follow R6.
3. **R2 evidence feed**: wire `SelfTune.observe(..., values=...)` /
   `record_measurement` into the dispatch path and a measured sweep so the
   (now real) gate accumulates evidence automatically.
4. **R1 follow-ups**: a combo-policy version history UI beyond `.prev`, and
   `/brain` could show `weight_history`.
5. **Wallet**: still library-only by design; a token-gated `/api/wallet`
   with ask-mode operator approval is the intended next step (docs/WALLET.md).
6. **Projects**: no delete endpoint/UI; instance selection is advisory.
7. Dead-module triage (calibration/curriculum/options/action_learning/
   torch_bench) - either wire or mark removed, per audit R9.

## Long-standing gotchas

- Run python/pytest ONLY via tools.pwsh (node-spawned pythons break).
- PowerShell mangles native stderr; capture via `cmd /c "... 1> o 2> e"` or
  files.
- The Windows worktree is CRLF (git autocrlf); shell scripts for the Spark
  MUST be LF — push with base64 (`echo <b64> | ssh host "base64 -d > file"`)
  or the `Get-Content -Raw | ssh 'tr -d "\r" | bash -s'` pattern, then
  verify `bash -n`.
- scp stalls when DNS flaps; prefer the pipe/base64 path; ssh alias
  `nathanPC` may need `nollspark@192.168.68.63`.
- Forks are flaky; unique names on retry; do critical paths yourself.

## Live endpoints

- LAN: http://192.168.68.63:8094/ · Tailscale: http://100.75.213.125:8094/
  (token embedded in the served page; serve token `spark-helix-token`).
- llama: http://127.0.0.1:8091 (alias qwen4-35b-a3b, 1M context, vision
  mmproj) · SearXNG 8888 · whisper 18030.
- `~/` (literal tilde dir) is gitignored — never commit it.