# Spark / GB10 status (handoff snapshot, 2026-12-11 ~12:00 UTC)

Read-only snapshot by the Spark-ops lead. No secrets in this file. Host: DGX Spark `nollspark@192.168.68.63`.

## Inkling-2-Mini (compression target)
- Spark `/home/nollspark/models/Inkling-2-Mini`: 19 GB, COMPLETE (0 `.incomplete`; 15 zero-byte `.lock` files are normal leftovers; download process gone).
  `check_model_dir_runnable` (Spark ~/helix copy) = `(True, 'ok')`. Files: `model-00001-of-00001.safetensors` 19,526,019,168 B + `mtp.safetensors` 635,801,416 B.
- PC `C:\code\Inkling\model`: 18.80 GiB, complete. Weights IDENTICAL to Spark (HF etags = SHA-256 equal for shard, mtp, tokenizer, config); only `README.md` differs (HF revisions c9d02830 vs fcd43a42).
- Config: `Inkling2LoopForConditionalGeneration`, 24 layers, hidden 2304, 24 heads / 8 KV (head_dim 128), vocab 201,024, ctx 1,048,576, Apache-2.0.
  MoE: 128 routed experts, top-8, expert intermediate 1152, no shared experts. LOOPED: layers 6-18 run 3 passes (48 layer applications). README: 26.4B total, 3.4B active (5.4B effective).
  Vision tower 23 layers (hidden 1024); NO audio tower; separate MTP head (3 layers). Tokenizer is REAL: BPE 199,998 vocab + 60 added tokens, plus tiktoken `tokenizer.model`.
- ALREADY QUANTISED: experts NVFP4 (layers 0-19, `U8` packed + `F8_E4M3` 16-blocks) and MXFP8 (layers 20-23); experts = 15.67 GB (80% of the shard). Attention, router, embed and `unembed` (untied, 0.93 GB each) are BF16; router bias / attn-residual queries FP32.
  Compression means beating NVFP4/MXFP8 experts, not BF16. Plan around embeddings/attention (BF16, ~3.8 GB) and the looped-core reuse.
- Resources: Spark disk 2.2 TB free (of 3.7 TB), MemAvailable ~18 GiB (llama holds the rest). PC: C: 218 GiB free (G: 90, E: 86, F: 111), RAM 63.6 GiB (20 GiB free), `state/compressed` 69.9 GiB used (+5.5 GiB compressed-models).
  PC RTX 5090 is ~31 of 32.6 GB busy with the :8000 server/benchmark: no free VRAM for PC compression runs until it stops.

## Other downloads (Spark, `/home/nollspark/models`)
- DeepSeek-V4.1-Flash-1017: IN PROGRESS, ~121 GB, 16 of 48 shards final, 12 `.incomplete`, no index yet; runnable = `incomplete_download`. Runs via `/tmp/inkling_then_ds41.sh` chain, hitting read timeouts and auto-resuming.
- Kimi-K3.1-Pro: IN PROGRESS, ~327 GB, 18 shards final, 8 `.incomplete`; `incomplete_download`. Throttled to 0 MB/s by day mode; cron (`helix_dl_schedule.sh`) opens it at 23:00 (800 Mbps) and closes at 07:00.
- Also downloading: omni-flagships (TRELLIS.2-4B). Qwen4 dirs + omni-flagships report runnable `ok`.

## Spark services
- `helix.service`: crash loop FIXED. Cause was a manual HELIX holding :8094 (8,500+ restarts, Errno 98). Stray killed; unit now installed with `RestartSteps=8`, `RestartMaxDelaySec=120`, `omni.env`; repo `19b6de4` deployed. NRestarts=0, :8094 health 200. Old unit saved at `/tmp/helix.service.pre-2026-12-10`.
- `llama.service`: untouched, MainPID 1732972, :8091 (127.0.0.1 only) health 200, ~62 tok/s.
- :8095: MANUAL HELIX (PID 3031282, not systemd) still running. Learner `helix-split-brain-learner` is on OLD code (needs sudo restart). `helix-autonomy` inactive since 12-08; omni gateway not installed.
- `serve()` now exits 75 with one clear line on a port conflict (commit 19b6de4).

## GB10 runs (all evidence kept, nothing deleted)
- Spark `/home/nollspark/helix-runs/2026-12-11/`: g0-g9lite, `pack*`, `results/*.tgz`, `run_one.sh`, `run_one_g7.sh` (82 C abort). 1.6 GB, no pycache.
- PC copies + summaries: `C:\Users\natha\AppData\Local\Temp\opencode\gb10_results\` (volatile temp dir: copy anything you need into the repo).
- Latest verdicts: G9-lite GO (factored E8 decode = 3.45x the 16-bit gather, exact); G9 WORTH_IT (g8f/g8s 1.24x gate_up, 1.69x down at B=1; bit-identical).

## Intern tunnel (PC -> Spark llama)
- ssh PID 54988 forwards `127.0.0.1:18091` -> Spark `127.0.0.1:8091`. Stop: `Stop-Process -Id 54988`. NO auto-reconnect. It was started with password auth, so the credential lives in that process environment while it runs.
- Recommend: SSH key auth + a reconnect loop, then ROTATE the Spark password (it was used in this session). A hard-coded UI-token default was found in git history (already in origin/main); treat it as burned.

## Open items
1. Decide the :8095 manual instance (turn it into a unit, or stop it).
2. `scripts/spark_deploy.sh --no-pull` STARTS inactive units (autonomy, omni gateway) and enables timers; change it to restart only active units before anyone runs it. The narrow path used: bundle deploy + `sudo install` of `helix.service` only.
3. Unexplained PC-side `ssh nathanPC bash -s` session (PID 49016, since 12-10 21:11); also an `8188` forward (PID 53464). Not mine; identify owners.
4. README/doc token scrub done; rotate the leaked UI token and scrub `start-helix.sh` usage (now `HELIX_UI_TOKEN`).

## Next steps for the next agent
- Compress Inkling from the PC or Spark copy (identical): decide target (beat NVFP4 experts; BF16 parts first), use `check_model_dir_runnable` before any load.
- Wait for DeepSeek/Kimi to finish (check `.incomplete` count and index) before using them.
- If rerunning GB10 jobs: reuse `run_one_g7.sh` (llama health gate, 82 C abort), start below 70 C, keep llama MainPID 1732972 healthy.
