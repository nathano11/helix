# Spark deployment (live, verified 2026-12-05)

One model only: Qwen4-35B-A3B. The Intel/Qwen3.5-122B vLLM was stopped
per owner decision ("we only need the qwen"); its restore command is
kept in ~/restart-nathan-llm.sh on the Spark.

## What runs

| Port | Process | Notes |
|---|---|---|
| 8091 | llama-server, Qwen4-35B-A3B-UD-Q8_K_XL gguf | ~/qwen4-spark/serve-1m-vision.sh (versioned: deploy/serve-1m-vision.sh): -c 1048576, KV q8_0, vision mmproj, --cache-reuse 256, alias qwen4-35b-a3b |
| 8094 | HELIX organism harness (systemd helix.service) | token spark-helix-token, 0.0.0.0 |
| 8888 | searxng/searxng container | formats html+json, settings in ~/searxng/settings.yml (repo: deploy/searxng-settings.yml) |
| 18030 | whisper_server (faster-whisper uvicorn) | raw-audio POST /transcribe |
| 8080 | open-webui (owner's) | NOT SearXNG — do not point HELIX_SEARXNG_URL here |

HELIX environment (in /etc/systemd/system/helix.service, source:
helix.service in this repo):
HELIX_MODEL_MAX_CONTEXT_TOKENS=1048576
HELIX_SEARXNG_URL=http://127.0.0.1:8888
HELIX_VOICE_STT_URL=http://127.0.0.1:18030/transcribe

## One-command update (recommended)

    bash ~/helix/scripts/spark_deploy.sh           # pull + unit install + restart + verify
    bash ~/helix/scripts/spark_deploy.sh --model   # ... and restart the model server too
    bash ~/helix/scripts/spark_deploy.sh --no-pull # deploy the checkout as-is

The script pulls a fast-forward, installs `helix.service` from the repo when
it changed, `daemon-reload`s, restarts HELIX under systemd, waits for
`/health`, and prints the health/learned/llama status lines (a final
`DEPLOY_OK` / `DEPLOY_FAIL`). It reads the sudo password from
`HELIX_SUDO_PASS` if set (never stored in the repo) or lets sudo prompt.

The unit uses `Restart=always`, so a plain `kill` of the HELIX process is
recovered automatically without sudo - that is the deliberate reload path
for boxes where the operator does not have the password to hand. A manual
process left behind by an older fallback is killed by the deploy script
before the unit starts.

Manual equivalent (still valid):

    cd ~/helix && git pull --ff-only
    sudo cp ~/helix/helix.service /etc/systemd/system/helix.service
    sudo systemctl daemon-reload && sudo systemctl restart helix.service

## Model server

The launch script is versioned (`deploy/serve-1m-vision.sh`) and installed
by `scripts/spark_deploy.sh --model`, which restarts llama and waits for
health 200:

    cd ~/helix && bash scripts/spark_deploy.sh --model

Manual equivalent:

    install -m 700 ~/helix/deploy/serve-1m-vision.sh ~/qwen4-spark/serve-1m-vision.sh
    cd ~/qwen4-spark && umask 077 && setsid nohup bash ./serve-1m-vision.sh > server-vision.log 2>&1 </dev/null &
    echo $! > server.pid

Memory reality: the Q8 model + 1M KV (q8_0) takes most of the 121 GiB;
the 122B vLLM cannot coexist (it OOMs). One model at a time.

## Verified live

- /props n_ctx = 1048576; smoke test 17+25 -> 42 (model qwen4-35b-a3b)
- /api/chat-stream: real SSE deltas, stats event, budget event with
  mode "measured", slot_tokens 1048576
- /api/agent/action search: status 200, 16 results, engine 127.0.0.1:8888
- /api/voice/transcribe: 1s silent wav -> {"ok": true, "text": "", ...}
- /api/mcp tools/list: all 7 solve_* tools


## Neural memory embeddings: honest status (2026-12-05)

Attempted live: llama-server relaunched with --embeddings. The build
(llama.cpp b12994) crashed during model init with
GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of
bounds") inside the warmup decode - reproducible, and the ONLY delta
from the known-good 1M config. Reverted to the proven configuration
(n_ctx 1048576, health 200).

Verdict: the neural provider (qwen_learning/neural_embeddings.py) is
shipped, env-wired (HELIX_MEMORY_EMBEDDINGS_URL/_DIMENSIONS), and falls
back to lexical retrieval honestly. The Spark door stays blocked by the
upstream build bug with this quant; the moment a llama.cpp build serves
/embeddings with UD-Q8_K_XL, set the env and restart - no code change
needed. Same verdict for the known-good-config requirement: Qwen4 1M
takes the memory budget; nathan-llm.service is stopped and disabled
(the auto-restart culprit) and must stay down for the qwen to fit.


## Mobile access

The dashboard serves with the token embedded in the page - open the URL
and it works, desktop or mobile, no login step:

- LAN (home Wi-Fi): http://192.168.68.63:8094/ (also .71)
- Tailscale (encrypted, anywhere): http://100.75.213.125:8094/

The Tailscale path is the recommended remote route (WireGuard
encryption; plain HTTP stays inside the tailnet). Do not raw-port-forward
8094 to the internet; if a public HTTPS link is ever wanted, use the
cloudflared quick-tunnel notes in docs/TLS.md.

## Vision: LIVE (2026-12-06)

The model server now runs the vision variant (serve-1m-vision.sh: same
1M config + --mmproj models/vision/mmproj-BF16.gguf). Verified end to
end: a 64x64 red test image answered "Red."; the camera chain
POST /api/vision {prompt, source: http://127.0.0.1:18050/snapshot}
described the live wyze frame (night-vision fisheye, wall, door frame).
The organism can see. n_ctx stays 1048576.

## Fine-tune infrastructure status (2026-12-06)

- Verified dataset: 30 records staged at ~/helix-state/dataset.jsonl
  (pipeline splits 24 train / 6 val).
- Runner: scripts/spark_finetune_run.sh pauses the llama server, runs
  the guarded pipeline (bf16, gradient checkpointing, 20 steps),
  records finetune-out/summary.json, and resumes serve-1m-vision.sh.
- Torch install in flight in ~/ft-venv (torch 2.7.1+cu128 cp312 aarch64,
  2.83 GB wheel verified available); HF weights downloading via
  hf-mirror.com (the HF LFS CDN is unresolvable from both networks -
  the mirror path is resumable and running in the background).
- Nothing is trained until the weights land; no fabricated claims.