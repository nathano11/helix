# Spark deployment (live, verified 2026-12-05)

One model only: Qwen4-35B-A3B. The Intel/Qwen3.5-122B vLLM was stopped
per owner decision ("we only need the qwen"); its restore command is
kept in ~/restart-nathan-llm.sh on the Spark.

## What runs

| Port | Process | Notes |
|---|---|---|
| 8091 | llama-server, Qwen4-35B-A3B-UD-Q8_K_XL gguf | llama.service; ~/qwen4-spark/serve-1m-vision.sh (versioned: deploy/serve-1m-vision.sh): -c 1048576, KV q8_0, vision mmproj, -b 4096 -ub 1024, alias qwen4-35b-a3b; optional staged LoRA preload at scale 0.0 from ~/qwen4-spark/preload-lora.txt |
| 8094 | HELIX organism harness (systemd helix.service) | token <HELIX_UI_TOKEN> (set via HELIX_UI_TOKEN, or shown on the served page), 0.0.0.0 |
| 8888 | searxng/searxng container | formats html+json, settings in ~/searxng/settings.yml (repo: deploy/searxng-settings.yml) |
| 18030 | whisper_server (faster-whisper uvicorn) | raw-audio POST /transcribe |
| — | helix-autonomy.service | the night autonomy driver: model-driven self-directed work, full mode by default (Restart=always, ~/helix-state/night-autonomy.jsonl); each cycle reconciles the company worker roster |
| — | helix-worker@<name>.service | one supervised autonomy worker per named company worker (template unit; started/stopped by scripts/company_reconcile.py or the operator, never auto-enabled) |
| 8080 | open-webui (owner's) | NOT SearXNG — do not point HELIX_SEARXNG_URL here |

HELIX environment (in /etc/systemd/system/helix.service, source:
helix.service in this repo):
HELIX_MODEL_MAX_CONTEXT_TOKENS=1048576
HELIX_SEARXNG_URL=http://127.0.0.1:8888
HELIX_VOICE_STT_URL=http://127.0.0.1:18030/transcribe

## One-command update (recommended)

    bash ~/helix/scripts/spark_deploy.sh           # pull + units + HELIX/autonomy restart + verify
    bash ~/helix/scripts/spark_deploy.sh --model   # ... and install/restart the model server
    bash ~/helix/scripts/spark_deploy.sh --no-pull # deploy the checkout as-is

It fast-forwards the checkout, installs `helix.service`, `deploy/llama.service`
and `deploy/helix-autonomy.service` when they changed, installs the validated
`deploy/helix-sudoers` drop-in, `daemon-reload`s, restarts the services, waits
for `/health` and prints the unit/health/learned/llama lines plus a final
`DEPLOY_OK` / `DEPLOY_FAIL`. The sudo password is read from
`HELIX_SUDO_PASS` (never stored in the repo) or prompted once.

What runs under systemd (all `Restart=always`, all enabled at boot):

| Unit | Role |
| --- | --- |
| `llama.service` | the model server; `Nice=-5`, 600 s start timeout; ExecStartPost re-applies a recorded adapter activation (safe no-op when inactive) |
| `helix.service` | the harness/dashboard on 8094; starts after the model unit |
| `helix-autonomy.service` | the night autonomy driver (full self-directed mode; reconciles company workers each cycle) |
| `helix-worker@.service` | template unit for named company workers; instances are started from the roster, not enabled by deploy |

`deploy/helix-sudoers` grants the harness account NOPASSWD stop/start/
restart/is-active for exactly those units (the worker rule is a
`helix-worker@*` glob), so the fine-tune runner can pause the model for
memory, the worker reconcile can converge the roster, and the adapter
lifecycle can restart the model for staging without an operator password.
Unit installation and `daemon-reload` still require the operator password.

Manual equivalent (still valid):

    cd ~/helix && git pull --ff-only
    sudo cp ~/helix/helix.service /etc/systemd/system/helix.service
    sudo cp ~/helix/deploy/llama.service /etc/systemd/system/llama.service
    sudo cp ~/helix/deploy/helix-autonomy.service /etc/systemd/system/helix-autonomy.service
    sudo systemctl daemon-reload && sudo systemctl restart llama.service helix.service helix-autonomy.service

## HELIX inference on the Spark

The deployment creates a private, persistent inference credential in `~/.config/helix/inference.env`, loads it into the HELIX service, and checks model discovery on port 8094. A fresh deployment provisions the credential once. From the Spark account, test an actual completion with the same service and key as a benchmark client.

```sh
. "$HOME/.config/helix/inference.env"
OPENAI_API_KEY="$HELIX_INFERENCE_API_KEY" OPENAI_BASE_URL=http://127.0.0.1:8094/v1 python scripts/benchmark_smoke.py
```

A remote runner needs the same inference credential and a HELIX address reachable from its execution environment. [Benchmark runner instructions](CODING_BENCH.md)

## Model server

Managed by `llama.service`, launched from the versioned
`deploy/serve-1m-vision.sh` (installed to `~/qwen4-spark/serve-1m-vision.sh`
by `scripts/spark_deploy.sh --model`). Measured on the GB10 (medians of
three fresh 7000-token prompts):

| Flag set | prompt processing | text generation | repeated prompt |
| --- | --- | --- | --- |
| stock `-b 2048 -ub 512` | 2501 t/s | ~39 t/s | ~0.25 s (KV cache) |
| `-b 4096 -ub 1024` (adopted) | 2638 t/s (+5.5%) | ~39 t/s | ~0.25 s (KV cache) |

Prompt processing is compute-bound; generation is bandwidth-bound by the Q8
weights, so those are the honest limits of the installed build. The 1M
context is single-slot (`-np 1`): one request at a time, oldest first.

    cd ~/helix && bash scripts/spark_deploy.sh --model
    systemctl status llama.service
    curl -s http://127.0.0.1:8091/health && curl -s http://127.0.0.1:8091/props | head -c 200

Memory reality: the Q8 model + 1M KV takes most of the 121 GiB; the HF
fine-tune needs the model server paused (the runner does that through
systemd), and the 122B vLLM cannot coexist (it OOMs). One model at a time.

## Accounts, settings and company (wave 2)

Local accounts (state-scoped; the serve session token still gates transport):

    cd ~/helix
    python -m qwen_learning --state ~/helix-state users add nathan --role operator
    python -m qwen_learning --state ~/helix-state users list
    # passwd / delete are the other subcommands; the dashboard has a login card

Runtime switches (every HELIX_* gate, 47 entries; applied live):

    python -m qwen_learning --state ~/helix-state settings list
    python -m qwen_learning --state ~/helix-state settings toggle company_mode
    python -m qwen_learning --state ~/helix-state settings set autonomy_sleep 120
    python -m qwen_learning --state ~/helix-state autonomy status
    python -m qwen_learning --state ~/helix-state tool-policy summary

Company structure and named raw instances (default company mode, togglable):

    python -m qwen_learning --state ~/helix-state company status
    python -m qwen_learning --state ~/helix-state company spawn --tier 1
    python -m qwen_learning --state ~/helix-state instances create

HTTP equivalents: GET/POST /api/settings, GET/POST /api/company, GET
/api/autonomy, GET /api/tool-policy, POST /api/user/login, GET /api/user/me,
GET/POST /api/chats. The dashboard has login, saved-chat history, Settings and
Company tabs.

## Company workers (wave 3)

Workers are supervised processes, one per named worker-role company member:

    cd ~/helix
    python -m qwen_learning --state ~/helix-state company spawn --tier 1
    python scripts/company_reconcile.py --state ~/helix-state --dry-run
    python scripts/company_reconcile.py --state ~/helix-state   # start/stop to match roster
    journalctl -u helix-worker@<name>.service -n 50

The autonomy driver runs the reconcile each cycle, so a roster change converges
without manual unit work. Deploy installs the template and `daemon-reload`s;
instances are not enabled at boot - the driver's first reconcile starts them.
One assignment per cycle, bounded model/tool rounds, and completion requires a
tagged mailbox reply (`[assignment-id] done: ...`) that `company tick`
observes. Settings: `company_workers`, `company_worker_rounds`,
`company_worker_sleep`, `company_worker_max_cycles`.

Manual worker debug cycle (no systemd):

    python -m qwen_learning.worker --state ~/helix-state --instance <name> --once

## Adapter lifecycle (wave 3)

`scripts/adapter_lifecycle.sh` is operator-run only. It converts a peft
adapter with the pinned llama.cpp converter, registers the GGUF, stages it as a
scale-0.0 preload (base behaviour), evaluates it against the frozen suite with
the measured PromotionGate, and only after a pass applies the selected scale
through llama.cpp's own registry (instant, no restart), confirms it, and can
roll it back with recorded evidence:

    cd ~/helix
    bash scripts/adapter_lifecycle.sh convert
    bash scripts/adapter_lifecycle.sh stage <artifact-id>       # restart, scale 0.0
    bash scripts/adapter_lifecycle.sh evaluate <artifact-id>    # paired, gated
    bash scripts/adapter_lifecycle.sh activate <artifact-id>    # only after a pass
    bash scripts/adapter_lifecycle.sh rollback                  # scale 0.0 + evidence
    bash scripts/adapter_lifecycle.sh unstage                   # base server again

`preload-lora.txt` in ~/qwen4-spark selects the staged GGUF; a missing file
falls back to the base model. The recorded activation is re-applied after a
llama.service restart by `scripts/apply_activated_lora.sh` (ExecStartPost,
best effort, never fails the unit). Full contract and honesty limits:
[docs/ADAPTERS.md](ADAPTERS.md).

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
- Nothing is trained until the weights land; no fabricated claims/v1/completions (text completion compatibility), .