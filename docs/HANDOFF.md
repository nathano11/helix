# HANDOFF — session state (2026-12-06 ~09:30 America/Chicago)

The previous handoff (docs/HANDOFF.md) still stands for the pre-dawn
state; THIS file is the current delta and the immediate next steps.

## Immediate status
- Git: remote github.com/nathano11/helix, branch main, HEAD f78bd37
  ("Full autonomy kit..."). Push identity:
  git -c user.name=nathano11 -c user.email=nathano11@users.noreply.github.com
  commit/push; credential helper: -c credential.helper=
  -c credential.helper='!gh auth git-credential'.
- Full suite was green (696 passed / 9 skipped / 1490 subtests) before the
  autonomy-kit wave; the new files (instances, mailbox, wallet, computer,
  remote_exec, harness doc/http/browse/exec, service exec endpoints) have
  their own green subsets. RERUN THE FULL SUITE before the next push.

## Spark (ssh nathanPC, or nollspark@192.168.68.63 when DNS flaps)
- llama vision server on 8091 (serve-1m-vision.sh); HELIX systemd 8094
  (token spark-helix-token); SearXNG 8888; whisper 18030; ts-personal
  tailscale (100.114.103.3).
- FINETUNE IS RUNNING: ~/helix/scripts/spark_finetune_run.sh launched
  (log ~/finetune-launch.log). Pipeline fixed and pushed: configs split
  (LORA_CONFIG vs TINY_CONFIG), manual tokenize for the tiktoken-backed
  Qwen4 tokenizer, datasets.Dataset wrapping, TRITON_CACHE_DIR=~/ft-triton-cache,
  official model.safetensors.index.json fetched from hf-mirror and pushed.
  Weights: ~/models/Qwen4-35B-A3B-HF (33 shards, 116GB) + tokenizer files
  (tokenization_qwen4.py, qwen4_detector.py, processor configs,
  tiktoken.model) + tiktoken/xgrammar installed in ~/ft-venv
  (torch 2.11.0+cu128 CUDA, peft, transformers 5.26.0, accelerate, datasets).
  NEXT: watch ~/finetune-launch.log for the training steps and
  finetune-out/summary.json; on success llama auto-resumes (the runner
  does it). On failure, restore llama manually: cd ~/qwen4-spark &&
  setsid nohup bash ./serve-1m-vision.sh > server-vision.log 2>&1 &
- Night autonomy: driver pid file ~/helix-state/night-autonomy.pid,
  log ~/helix-state/night-autonomy.jsonl (73+ cycles; some cycles show
  tools: >0 after the required-tool + thinking-off fixes).
- NEVER touch psychbot/hermes; nathan-llm.service stays disabled.

## Pending fixes (by priority)
1. qwen_learning/wallet.py bech32_decode has a REAL BUG: the abcdef
   BIP173 vector returns wrong program bytes and A12UEL5L (empty program)
   is rejected. The convertbits round trip is CORRECT; the bug is in
   bech32_decode (the len(witprog) < 2 guard rejects valid empty programs
   for v0, and something around the payload slice mis-returns the raw
   5-bit groups as bytes for the abcdef case - fix and re-run
   tests/test_wallet.py, 6 tests currently fail). docs/WALLET.md still
   missing - write it.
2. Forge-wallet ran out of context mid-build; wallet.py is ~95% there.
3. The wallet/instances/mailbox/computer/remote_exec wave needs a full
   suite run + commit + Spark pull + restart.

## Environment gotchas (from docs/HANDOFF.md, still true)
- run python/pytest ONLY via tools.pwsh (node-spawned pythons break).
- PowerShell mangles native stderr; capture via cmd /c "python ... 1> o 2> e".
- Repo worktree is CRLF; shell scripts for the Spark MUST be LF (a CRLF
  runner broke bash's set -o pipefail).
- Push files to the Spark via: Get-Content -Raw <file> | ssh nathanPC
  'cat > <remote>' (scp stalls when DNS flaps).
- Forks are flaky: unique names on retry; do critical paths yourself.
- /~ is gitignored; never commit it.

## What the user wants next (their words)
- Fix any inefficiencies or bugs found in the audit; use the live
  organism/model to help (it can read docs via harness_doc and deploy
  arms via the solve_* tools).
- Fully autonomous mode exists and works (night_autonomy + neverending +
  harness tools); keep improving it.
- Projects tab UI (instances API exists; ui.html tab NOT built yet -
  forge-ui was never launched).
- The agent can run terminal commands on the operator's machine via
  scripts/ui_exec_agent.py (bridge), with ask-mode approval; document
  how to start it in README.
