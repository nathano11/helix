# HELIX Harness API

The harness serves a single self-contained HTTP API (Windows and Linux).
Bind loopback (--host 127.0.0.1, default) or --host 0.0.0.0 for remote
hosts such as the Spark node. The session token is embedded in the
served dashboard (GET /) as __TOKEN__; every API call sends it as the
X-Qwen-Token header.

## Endpoints

| Method | Path | Body | Purpose |
|---|---|---|---|
| GET | /health | — | Liveness (no token). |
| GET | / | — | The dashboard (embeds the token). |
| GET | /geometry | — | The geometry lab UI. |
| GET | /api/status | — | Learner snapshot, memory stats, capabilities. |
| GET | /api/memory/stats | — | Memory statistics. |
| POST | /api/job | {job, learn, explore, meta} | Run one exact job; the receipt is independently verified. |
| POST | /api/organism | {job, generations, branching, max_nodes, seed, timeout_ms} | One organism episode; every node carries its own verified receipt. |
| POST | /api/solve | {prompt, learn, explore, meta} | Model-proposed pattern fit with held-out verification. |
| POST | /api/auto | {prompt, ...} | Solve with memory-guided routing. |
| POST | /api/chat | {messages} | Chat through the upstream model; rollback on divergence. |
| POST | /api/rollback | {} | Roll the model back to the last verified state. |
| POST | /api/memory/search | {query, k, context} | Search the organism memory. |
| POST | /api/memory/remember | {text, context} | Store an explicit note. |
| POST | /api/memory/forget | {id} | Remove a note. |
| POST | /api/geometry | {n, moduli, rotation, projection, run, ...} | The geometry lab expansion. |
| POST | /api/compact | {keep} | Archive the oldest notes into one summary (verified records untouched). |
| POST | /api/policy | {layer, delta, verify_jobs} | Model-proposed learned-weight change through the verified gate (serve --allow-model-weight-writes to enable). |

The chat accepts commands that either the user or the model can emit
(intercepted before any upstream call): /clear, /compact, /learn,
/policy LAYER DELTA, /brain, /status, /bench, /dataset, /help. The
rolling chat context lives in chat-context.json; /clear drops it and
/compact archives it into memory.

Job kinds: integer_factorization, bounded_integer_minimization,
numeric_pattern_fit, inverse_tower, partial_factor, sat.

## Benchmark

    python -B -m qwen_learning bench --url http://HOST:8092 --token TOKEN --requests 200 --concurrency 4 --jobs health,status,factor,sat,tower

Reports min / median / p95 / max latency and requests per second per
endpoint; works against any host running the service (Windows or Linux).
The chat response carries tokens_per_second and elapsed_seconds; the
dashboard shows them live.

## Security contract

- Loopback bind accepts only local Host headers.
- 0.0.0.0 bind requires the pre-shared token on every request.
- CSRF-style Origin/Sec-Fetch-Site checks stay on in both modes.
- Chunked bodies are disabled; bodies are bounded; JSON forbids NaN,
  infinity, and duplicate keys.
- Receipts are sealed with HMAC and verified independently of the solver.
