# HANDOFF — session state for the next context

Written 2026-12-06 ~01:45 America/Chicago. Everything below is the durable
truth; verify against the live systems rather than assuming.

## Mission (armed goal)
goal-62ce67c5 active (shelf clean + night optimization). Principles:
measured first, gated, strict-improvement (ties never switch), OFF by
default (env-gated), everything model-editable through the gates,
no fabricated claims, full suite green before push.

## Git
- Remote: github.com/nathano11/helix, branch main.
- Latest: 0b2fca9 "Night mission: model-driven autonomy driver...".
- Push: git -c credential.helper= -c credential.helper='!gh auth git-credential' push origin main
  with -c user.name=nathano11 -c user.email=nathano11@users.noreply.github.com (no local config).
- Last full suite: 669 passed + 1462 subtests (before the torch-bench cap
  changes; rerun the full suite before the next push).

## Spark (192.168.68.63 / tailnet 100.114.103.3, ssh nathanPC)
- Model: llama.cpp serve-1m-vision.sh ON 8091 (Qwen4-35B-A3B UD-Q8_K_XL +
  mmproj-BF16.gguf, n_ctx=1048576, --embeddings CRASHES this build -
  reverted; vision VERIFIED live: red image -> "Red.", camera chain works).
- HELIX: systemd helix.service ON 8094, token spark-helix-token, env
  HELIX_MODEL_MAX_CONTEXT_TOKENS=1048576, SEARXNG=127.0.0.1:8888,
  VOICE_STT=127.0.0.1:18030/transcribe.
- SearXNG docker :8888 (settings in deploy/searxng-settings.yml).
- nathan-llm.service STOPPED+DISABLED (it was the auto-restart saboteur);
  restore script ~/restart-nathan-llm.sh. Do NOT touch psychbot/hermes.
- Second Tailscale: ts-personal + ts-forward containers (socat 8094 ->
  172.17.0.1:8094), joined the user's tailnet as spark-nathan
  (100.114.103.3). Mobile: http://100.114.103.3:8094/ (token embedded).
- Night jobs ON the Spark: night_autonomy.py (pid file
  ~/helix-state/night-autonomy.pid, log ~/helix-state/night-autonomy.log,
  jsonl ~/helix-state/night-autonomy.jsonl; cycles = model drives
  harness_tune_current/search/observe/memory/quantum/goals FIRST then
  answers); neverending mode ON (180s).
- Training stack READY: ~/ft-venv torch 2.11.0+cu128 (CUDA True), peft,
  transformers 5.26.0, accelerate. Runner: scripts/spark_finetune_run.sh
  (pauses llama, FINETUNE_BASE_MODEL=~/models/Qwen4-35B-A3B-HF,
  FINETUNE_DTYPE=bfloat16, GRAD_CHECKPOINT=1, MAX_STEPS=20,
  FINETUNE_DATASET=~/helix-state/dataset.jsonl (30 records staged)).
- Spark sudo works via the user's password (ask the user again rather
  than storing it). Update cycle: git pull; sudo cp ~/helix/helix.service
  /etc/systemd/system/; systemctl daemon-reload; restart helix.service.

## Weights grind (the ONE remaining hard blocker)
- BOTH networks cannot resolve cdn-lfs.huggingface.co -> HF LFS downloads
  stall. hf-mirror.com resolves and serves /resolve/ (~316KB/s measured).
- Durable Windows job: pwsh-b32be332a9d2457a running runs/_grind.cmd
  (curl resume loop over 33 safetensors shards + config/tokenizer files
  into runs/ft-weights). Progress was ~8.6GB / ~70GB.
- When complete: scp runs/ft-weights/* to ~/models/Qwen4-35B-A3B-HF on
  the Spark, then run scripts/spark_finetune_run.sh, record
  finetune-out/summary.json honestly, resume serve-1m-vision.sh.

## New-wave file map (all tested, env-gated unless noted)
- self_tune.py: 23 bounded knobs + expert_gate (learned activation for
  portfolio/prompt_ab/guided_budgets/gpu_ecm/adaptive_params/note_policy/
  harness_tools/live_ab) + grade + learn_grades (feedback coordinate
  ascent) + /tune /grade commands.
- harness_tools.py: 13 harness_* OpenAI tools the model loop calls in
  run_auto (gated by expert.harness_tools / HELIX_HARNESS_TOOLS); results
  ride into the math flow as untrusted context.
- torch_bench.py: measured matmul sweep + knob_winners +
  apply_measured_winner (benchmark IS the gate for torch/CUDA knobs).
- quantum.py (/quantum), gpu_ecm.py (HELIX_GPU_ECM=on), portfolio.py,
  meta_router.py (HELIX_META_ROUTER_STATE=<dir>), options.py,
  curriculum.py, calibration.py, prompt_gate.py (/prompt), audit.py
  (/api/audit), model_router.py (HELIX_MODEL_ROUTES), webhooks.py
  (HELIX_WEBHOOK_URLS), neural_embeddings.py (provider; Spark blocked by
  the llama --embeddings crash), adaptive_params.py.
- commands: /clear /compact /learn /policy /brain /status /bench /dataset
  /goals /act /search /tools /tool /memory /quantum /prompt /tune /grade
  /help. AUTO_SAFE includes the learning/inspection/gated set.
- service.py: SSE chat-stream, /api/job-stream, vision (source chain),
  MCP bridge, voice, audit, tools/tool-doc, rate limit, metrics, busy
  lock held for streams.

## Environment gotchas (hard-won)
- run_code Node spawns python with an EMPTY env -> user-site resolves to
  a literal ~ dir relative to cwd. ALWAYS run python/pytest via the
  tools.pwsh tool.
- PowerShell mangles native stderr; capture via cmd /c "python ... 1> out
  2> err".
- Repo files are CRLF in the worktree; use tools.edit (preserves) or
  normalize when scripting; test scripts written with LF.
- Forks are flaky at scale (mass failures, name collisions on retry) -
  retry with fresh unique names; critical paths: do it yourself.
- torch aarch64 cu128 wheels: torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_aarch64.whl
  verified (2.83GB); Spark ended with torch 2.11.0+cu128 instead (fine).
- /~ is gitignored; never commit the tilde dir. GPU tests run in
  subprocesses and skip honestly when CUDA is unstable.

## Next steps (priority order)
1. Monitor the grind (job pwsh-b32be332a9d2457a / runs/ft-weights bytes).
2. Verify night autonomy cycles show tools: > 0 (sharpened prompts
   shipped; restart happened ~01:45).
3. Rerun the FULL local suite after the torch-bench cap changes; fix,
   commit, push, Spark pull+restart.
4. When weights land: scp -> spark_finetune_run.sh -> record -> resume.
5. Keep slicing per FEATURES.md / IDEAS_BEYOND.md (the gap map).
