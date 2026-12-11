# Inference backend contract and parity gate

Consolidation workstream 1: **one inference-backend contract** that every engine speaks,
and **one parity harness** that proves a candidate engine matches a reference. This is the
precondition for replacing llama.cpp `llama-server` (Spark `:8091`) and the PyTorch
`scripts/serve_compressed_5090.py` (PC `:8000`) with native HELIX/TAURUS/SIGIL engines
under the rule "parity or it doesn't ship".

Files: `qwen_learning/inference_backend.py` (contract + adapters), `scripts/backend_parity.py`
(+ `scripts/backend_parity_prompts.json`), tests `tests/test_inference_backend.py`,
`tests/test_backend_parity.py` (shared fake server `tests/_fake_llm_server.py`).

## 1. The contract

```python
class InferenceBackend(Protocol):
    url: str      # stable identity (used in attempts / receipts)
    model: str
    mode: str     # "direct" (engine) | "router" (Anthropic-protocol front door)
    def chat(self, request: ChatRequest) -> ChatResponse: ...
    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]: ...   # optional: see capabilities()
    def health(self) -> HealthReport: ...
    def capabilities(self) -> dict: ...
```

| piece | what it is |
|---|---|
| `ChatRequest` | canonical request: `messages`, `system`, `model` (label), `max_tokens` (0 = unbounded, field omitted), `temperature`, `top_p`, `seed`, `stop`, `tools`, `tool_choice`, `thinking` (None/True/False), `logprobs` (top-k count, 0 = off), `extra` (verbatim OpenAI-body passthrough, e.g. `id_slot`, `cache_prompt`, `lora`, `n_predict`) |
| `ChatResponse` | `text`, `thinking`, `tool_calls[{id,name,input}]`, `stop_reason`, `input_tokens`, `output_tokens`, `message` (lossless Anthropic-shaped message), `logprobs[{token,logprob,top[...]}]`, `timings{prefill_tps,decode_tps,prefill_tokens,decode_tokens,*_ms}` |
| `Receipt` | generalised `local_agent` receipt: text, backend, mode, model, latency_s, input/output tokens, prompt/response sha256, `request_sha256`, attempts `[{url,error}]`, stop_reason, thinking (only on request), tool_calls, prefill/decode tok/s |
| `BackendPool` | ordered failover (`rotate=True` = round-robin start), `{url,error}` attempts, `AllBackendsFailed` carrying `attempts`; `chat` -> Receipt, `chat_full` -> (ChatResponse, Receipt), `stream_chat` fails over only before the first event |
| `OpenAICompatHTTPBackend` | `POST /v1/chat/completions` (llama-server, serve_compressed_5090); also streaming (SSE) and `/health` -> `/v1/models` fallback, optional `/slots` probe |
| `AnthropicMessagesHTTPBackend` | `POST /v1/messages` (HELIX router/service); sends `x-api-key` from `HELIX_INFERENCE_API_KEY` to loopback only |
| `TaurusNativeBackend` | stub, raises `NotImplementedError`; docstring lists what the native engine must implement |

### Decisions

* **Canonical shape = Anthropic Messages** (content blocks text/thinking/tool_use/tool_result,
  separate `system`). It is the lossless superset of what we carry, the router/Claude Code/
  `local_agent` already speak it, and `qwen_learning/anthropic_bridge.py` already translates it
  to and from OpenAI chat completions. Adapters *call* `anthropic_to_openai_request` /
  `openai_to_anthropic_response`; nothing is re-implemented. OpenAI-only knobs
  (seed, logprobs, `id_slot`, `cache_prompt`) are first-class fields or `extra`.
* **`max_tokens=0` = unbounded = omit the field** (repo convention). Note `LocalClient` additionally
  sends `n_predict=-1`; that is the llama-server default, so omission is equivalent, and callers
  that want it explicit pass `extra={"n_predict": -1}`.
* **`<think>` splitting** is done once, in `split_think` (closed, pre-opened `</think>`-only, and
  truncated blocks), on top of `reasoning_content`/`reasoning` from the server.
* **Local transport**: no env proxies, loopback-only API key, errors normalised to `BackendError`
  (HTTP status + 200-char body), failures recorded as `{url, error}`.
* **Capabilities are truthful**: the parity harness uses them for reporting; a gate it cannot
  evaluate is `skipped` unless `--require-logprobs`.
* **Not in the contract yet** (found while inventorying `LocalClient`): cancellable streams
  (`StreamCancel`), LoRA `adapter` selection (carried via `extra={"lora": [...]}` for now),
  `max_output`/`context_budget` measurement, `/tokenize` and `/apply-template` helpers,
  per-token `timings_per_token`. These are follow-ups for the `LocalClient` migration.

### Migrated now

* `scripts/local_agent.py` -> `ChatRequest` + `BackendPool([AnthropicMessagesHTTPBackend (unless --no-router), OpenAICompatHTTPBackend ...])`.
  CLI and exit codes unchanged; receipt gains `request_sha256`, `prefill_tps`/`decode_tps`/`tool_calls` when present.
* `scripts/claude_company_router.py` `RouterState.call_local` -> `BackendPool` with round-robin start; same stats,
  same 1800 s timeout, same `All local HELIX backends failed:` error.
* New `local_agent.py --intern` preset: no router; backends from `HELIX_INTERN_BACKENDS` (default
  `http://127.0.0.1:18091`); `--max-tokens` 2048; `--timeout` 300; cross-process OS file lock
  (`msvcrt.locking` / `fcntl.flock`, released automatically if the holder dies) in the temp dir
  (`HELIX_INTERN_LOCK` overrides) so only one intern request runs at a time; waiters wait up to
  `--timeout`, then exit 3.

## 2. Inventory of inference call sites

Method: repo-wide grep for `urlopen` / `http.client` / `requests` + `/v1/chat/completions`,
`/v1/completions`, `/v1/messages`, `/completion`, `/health`, `/slots`, `/props`, and for
`id_slot`, `cache_prompt`, `logprobs`, `reasoning_content`, `chat_template_kwargs`, then reading
each hit. (The Haiku junior assigned to this sweep failed twice at start-up with an API error,
so the lead did it; line numbers are from the working tree on 2026-12-10 and will drift.
Rows marked ~ were identified from grep context and not read in full.)

### Client side: engines call-sites

| file:line | what | protocol / endpoint | features | callers |
|---|---|---|---|---|
| `qwen_learning/client.py:181` `LocalClient` (`chat` 333, `chat_stream` 360, `request` 262, `_open_cancellable` 213, `slots_busy` 244, `context_budget` 287) | THE main wrapper: every service/worker/team/eval path | OpenAI chat completions on llama-server; also `/health /v1/models /lora-adapters /props /apply-template /tokenize /slots` (allow-list at :265) | stream (SSE, real token streaming + tool-call fragment assembly), tools/tool_choice, `reasoning` + `timings` passthrough, `cache_prompt`, `extra` (`id_slot`, `chat_template_kwargs`...), LoRA `adapter`, `max_tokens=None/<=0 -> n_predict=-1`, `context_budget`, cancel via `StreamCancel`; timeout = `max(timeout, 45 + max_tokens/60)` s (`_completion_timeout` 197), no retry/failover, `NoRedirect` opener | `workflow.py:174`, `service.py:4039,6203`, `worker.py:889`, `team_runner.py:54`, `__main__.py:616,1160`, `evaluation.py:302,306`, `adapter_trial.py:248`, `scripts/night_autonomy.py:294`, `scripts/spark_overnight_mode.py:59`, `scripts/tool_policy_ab.py:343` |
| `qwen_learning/workflow.py:553,558,566,808` `Workflow._run_model` | agent loop calling `client.chat` | via LocalClient | `cache_prompt=True`, `extra={"id_slot":0,"chat_template_kwargs":{"enable_thinking":False}}` (slot pinning for the automatic path) | `service.py` `/api/solve`,`/api/auto`; autonomy loops |
| `qwen_learning/worker.py:481,553` | background worker | via LocalClient | `cache_prompt=True`, `id_slot=0`, `ANSWER_MAX_TOKENS` | autonomy / `worker` CLI |
| `qwen_learning/team_runner.py:404,427,488` | team coordination | via LocalClient | `cache_prompt=True`, `id_slot=0`, `max_tokens=1024` | `service.py` team endpoints |
| `qwen_learning/service.py:3904` `_inference` (path check :3974, `_client_for` :4017, routed clients :4039) | OpenAI-compatible proxy `/v1/chat/completions`, `/v1/completions` onto LocalClient (other lead is editing `serve()`) | server of OpenAI API, client of LocalClient | passthrough of `top_p n_keep min_p id_slot repeat_penalty chat_template_kwargs` (:1867, :2252); `reasoning_content` (:2008, :2285); `/v1/messages` handler :3932 (anthropic bridge) | external clients, UI |
| `qwen_learning/service.py:2059` `_omni_chat_request` | omni chat | via workflow client / upstream | stream, reasoning, `cache_prompt` (:2265) | omni gateway |
| `qwen_learning/service.py:4347` `_probe_upstream_health` | upstream capability probe | GET `/health`, `/props`, `/v1/models` (:4378) | extracts context window | service start-up |
| `qwen_learning/omni_harness.py:1688` `execute_chat` (urlopen :1779, retry :1795) | omni gateway chat | `{url}/v1/chat/completions` | Bearer key (:1761), strips llama-only fields (`cache_prompt`, `n_keep`, slot_id, `min_p`) and retries once on 400/422 (:1787), timeout `timeout_s` | omni gateway / harness |
| `qwen_learning/lagged_live_checker.py:853` `make_http_helper_fn` (urlopen :894) | tiny-helper verifier | `/v1/chat/completions` | bounded timeout `min(timeout, MAX_HELPER_TIMEOUT_SECONDS)` (:862), small `max_tokens` arg | lagged live checker, tests |
| `qwen_learning/qwen_benchmarks.py:632` `call_openai_chat` (urlopen :661) | benchmark runner | `/v1/chat/completions` (or `/chat/completions` if base ends in `/v1`) | `temperature`, `max_tokens`, Bearer key, timeout 180 s, no retry | `qwen_benchmarks` CLI |
| `qwen_learning/benchmark.py:168` `_request` (:170, SETTINGS :29) | performance benchmark | `/v1/chat/completions` SSE | `stream`, `include_usage`, `timings_per_token`, `seed=42`, `cache_prompt=False`, TTFT measurement | `benchmark.py` main |
| `qwen_learning/bench.py:36` `_request` | service load bench | service API (not model) | timeout 120 | CLI |
| `qwen_learning/neural_embeddings.py:37` `embed` (:59) | memory embeddings | `/embeddings` (two dialects) | timeout `self.timeout` | memory subsystem |
| `scripts/run_official_qwen4_benchmarks.py:1721` `call_openai_chat` (urlopen :1763) | OFFICIAL benchmark runner | `/v1/chat/completions` (normalise :1627) | `seed`, `temperature`, `max_tokens`, `chat_template_kwargs` thinking (:1702), `reasoning_content`/`reasoning` split (:1775), Bearer key, `retries=1`, backoff `min(2*(n+1),5)` s | all official benchmarks, judge calls (:1564) |
| `scripts/bench_qwen4_modelcard.py:1450` `call_openai_compatible` (urlopen :1493) | model-card benchmark | `/v1/chat/completions` raw (`:8000`) and gateway (`:18080`) (:293) | `temperature`, `max_tokens`, `top_p`, `top_k`, `chat_template_kwargs`/`reasoning_effort` (:1482), `reasoning_content` (:1499), Bearer key, timeout 180 s, no retry | model-card CLI |
| `scripts/bench_long_context_niah.py:1007` `call_openai_chat_completion` (urlopen :1047) | NIAH long-context | `/v1/chat/completions` | `stream:false`, `temperature`, `max_tokens`, injectable `transport_fn`, Bearer key, timeout 120 s | NIAH CLI + tests |
| `scripts/spark_benchmark_profiles.py:88,114` `_http_json`, `_run_chat_probe` (:126; `/props` :190) | llama-server profile sweeps | `/v1/chat/completions`, `/props` | `id_slot` (0/1 parallel), `cache_prompt=False`, `enable_thinking=False`, timeout 180 s | profile sweep CLI |
| `scripts/benchmark_smoke.py:20` `request` (:24), `scripts/benchmark_exclusive.py:36` `_json` (:47) | smoke / exclusive benchmark | service API (not read in full~); `enable_thinking=False` (smoke :35) | per-call timeouts | CLI |
| `scripts/spark_preflight.py:53` | preflight | GET health (timeout 3 s) | read-only probe | spark tooling |
| `scripts/serve_compressed_5090.py:5252..5417` | self-tests | its own `/health`, `/v1/models`, `/v1/chat/completions` (SSE and not) | timeouts 15-60 s | `--selftest` flags |
| `qwen_learning/compressed_media_specialists_runtime.py:1843` `_probe_http_json` | health probe | GET | 0.8 s | media specialists |
| `qwen_learning/inference_backend.py` (NEW) | the contract | `/v1/chat/completions`, `/v1/messages`, `/health`, `/slots` | see section 1 | `scripts/local_agent.py`, `scripts/claude_company_router.py`, `scripts/backend_parity.py` |
| `scripts/local_agent.py` / `scripts/claude_company_router.py` | **MIGRATED (this workstream)** | see section 1 | stream no; failover yes | agents (Haiku via shell), Claude Code router |

Not inference (grep noise, excluded): `wallet.py`, `voice.py`, `telegram_bot.py`, `peer.py`, `agent.py` `http_request` tool, `comfyui*.py`, `split_brain_trainer.py:797` (rollout push to Spark learner, not a model call), `sleep_consolidator.py`, `ui_exec_agent.py`.

### Server side (engines the contract fronts)

| file | endpoints |
|---|---|
| `scripts/serve_compressed_5090.py` (PC :8000) | `POST /v1/chat/completions` (SSE + JSON, tools, `reasoning_content`, `chat_template_kwargs`, `reasoning_effort`), `POST /v1/completions`, `POST /v1/profile_decode` (:4601), `GET /health`, `GET /v1/models` |
| llama.cpp `llama-server` (Spark :8091) | `/v1/chat/completions`, `/completion`, `/health`, `/props`, `/slots`, `/tokenize`, `/apply-template`, `/lora-adapters`, `/v1/models`; supports `logprobs`/`top_logprobs`, `id_slot`, `cache_prompt`, `timings` |
| `qwen_learning/service.py` (HELIX service) | `/v1/chat/completions`, `/v1/completions`, `/v1/messages` |
| `scripts/claude_company_router.py` (:8787) | `/v1/messages`, `/router/stats`, `/health` |

### Feature usage across client call sites (from the table above)

* streaming: LocalClient, benchmark.py, omni (via service) - 3 families; everything else is non-stream.
* tools/tool_choice: LocalClient, service, anthropic bridge, local_agent via bridge.
* `reasoning_content`/thinking handling: LocalClient, official benchmarks, model-card, qwen_benchmarks (partial), service, omni.
* `id_slot` / `cache_prompt`: Workflow, worker, team_runner, service passthrough, spark profile sweeps, benchmark.py (`cache_prompt=False`).
* logprobs: **no existing call site** (new, only `backend_parity.py`).
* retry: only official benchmarks (`retries=1`) and omni (400/422 retry without llama-only fields); failover across backends: only local_agent and the router (now the pool).
* api-key: Bearer in benchmarks / omni; `x-api-key` in router and local_agent.

## 3. Migration plan for remaining call sites

Order is by risk-adjusted payoff. Effort in lead-hours of focused work including tests.

| # | call sites | what to do | effort |
|---|---|---|---|
| 1 | `scripts/run_official_qwen4_benchmarks.py:call_openai_chat`, `bench_qwen4_modelcard.py`, `bench_long_context_niah.py`, `qwen_benchmarks.py` | replace 4 near-duplicate `urlopen` callers by `OpenAICompatHTTPBackend.chat` (keep their `extract_response_content` reasoning logic by reading `ChatResponse.message`); add `retries` + Bearer support to the adapter (`headers=`, `BackendPool` attempt retry). Do NOT migrate while an official benchmark is running. | 3-4 h |
| 2 | `qwen_learning/omni_harness.py:execute_chat` | adapter option `strip_fields_on_4xx=("cache_prompt","n_keep","slot_id","min_p")` reproducing the 400/422 retry | 1-2 h |
| 3 | `qwen_learning/lagged_live_checker.py:make_http_helper_fn`, `scripts/spark_benchmark_profiles.py`, `benchmark_smoke.py` | straightforward `OpenAICompatHTTPBackend` users; keep timeouts | 1-2 h |
| 4 | `qwen_learning/client.py` `LocalClient` (+ `workflow.py`, `worker.py`, `team_runner.py`) | the big one: make `LocalClient` an `InferenceBackend` (thin adapter over `OpenAICompatHTTPBackend`), add the "not in the contract yet" items (cancel/`StreamCancel`, LoRA `adapter`, `max_output`/`context_budget`, tokenize/apply-template as optional `capabilities()` features), keep the existing `chat(messages, ...)` signature as a shim so the 11 callers do not change at once. Coordinate with the lead editing `service.py serve()`. | 8-12 h |
| 5 | `qwen_learning/service.py` `_inference`, `_omni_chat_request`, `/v1/messages` handler, `_probe_upstream_health` | route through the contract after #4 so a `TaurusNativeBackend` can be swapped in by config (`--backend native://...`) | 4-6 h |
| 6 | `qwen_learning/neural_embeddings.py` | add an `embed()` capability to the contract (separate method, not chat) | 1-2 h |
| 7 | one **managed backend registry** (config -> `BackendPool`): env/JSON listing named backends and kinds; replaces the scattered `HELIX_LOCAL_AGENT_BACKENDS`, `--local-backends`, `base_url` defaults | 2-3 h |

## 4. What a native TAURUS backend must satisfy to replace llama-server

A candidate is accepted only by a green `scripts/backend_parity.py` run against the reference on the
same host and same weights (no parity evidence, no ship). Run with the reference = current
llama-server (or serve_compressed_5090) and `--extra-json '{"cache_prompt": false}'`:

1. **Contract**: implements `chat`, `stream_chat`, `health`, `capabilities` truthfully; honours
   `max_tokens=0` (unbounded), `temperature=0` greedy, `seed`, `stop`, tools, `thinking` on/off, `id_slot`
   / `cache_prompt` semantics (or declares `slot_pinning=False`), and returns `usage` + `timings`.
2. **Exact output** on greedy decoding over the default prompt set (chat, code, math, tool call, 8k-token
   long context) with `--min-match-rate 1.0` (relax only with a documented reason, e.g. a quantisation
   difference, and then gate on top-1/KL instead).
3. **Distribution**: logprobs returned (`--require-logprobs`), top-1 agreement >= 0.99 and mean KL
   (top-5 estimate) <= 0.01 nats against the reference.
4. **Reliability**: error rate 0 on the set, health endpoint cheap and honest, no hangs (timeouts).
5. **Speed** (gates, not just reporting): `--min-decode-speed-ratio` and `--min-prefill-speed-ratio` >= 1.0
   (or the agreed floor) and `--max-latency-p95-ratio` <= 1.0, measured with server timings on both sides.
6. **Protocol extras that existing callers depend on** before swapping the service over: SSE streaming with
   `reasoning_content` deltas and tool-call fragments, `/props` (n_ctx, total_slots), `/slots`, LoRA adapters,
   cancellation of in-flight streams.
7. Report archived (JSON + Markdown from the harness) next to the change that enables the engine.

## 5. Parity harness reference

```
python scripts/backend_parity.py --reference http://127.0.0.1:18091 --candidate http://127.0.0.1:19000 \
    --limit 5 --max-tokens 64 --thinking off --extra-json '{"cache_prompt": false}'
```

* both sides driven through the contract, `temperature=0`, `seed=1234` (override with `--seed`).
* metrics: exact match (text + tool calls; thinking match reported separately), first divergence
  (token index with logprobs, else character index), top-1 agreement and KL(ref||cand) over the aligned
  prefix up to the first divergence (top-k union estimate, see the script docstring), prefill/decode tok/s
  (server `timings`, falling back to wall clock for decode), latency p50/p95, error rate.
* gates (defaults): match 1.0, error rate 0, top-1 >= 0.99, mean KL <= 0.01; speed/latency ratios off
  until configured (`--min-decode-speed-ratio`, `--min-prefill-speed-ratio`, `--max-latency-p95-ratio`);
  logprob gates are `skipped` when a server rejects/omits logprobs unless `--require-logprobs`.
* exit 0 = parity met, 1 = not met, 2 = usage error. Writes `<out-dir>/<name>.json` and `.md`.
* the prompt set is `scripts/backend_parity_prompts.json` (the 8k-token context is generated from a
  line template, not stored).
* Never run it against `:8000`/`:8787` while an official benchmark is running.
