# HELIX Harness API

The harness serves a single self-contained HTTP API (Windows and Linux).
Bind loopback (--host 127.0.0.1, default) or --host 0.0.0.0 for remote
hosts such as the Spark node. The session token is embedded in the
served dashboard (GET /). Dashboard API calls send it in X-Qwen-Token.
OpenAI-compatible clients use `Authorization: Bearer <key>` on `/v1`.
Set `HELIX_INFERENCE_API_KEY` in the HELIX server environment and supply
the same value as the runner's `OPENAI_API_KEY`. A dedicated key is required
for a network-facing bind. Loopback also accepts the dashboard token when
no dedicated key is configured, subject to the active user-session policy.

## Endpoints

| Method | Path | Body | Purpose |
|---|---|---|---|
| GET | /health | — | Liveness (no token). |
| GET | / | — | The dashboard (embeds the token). |
| GET | /geometry | — | The geometry lab UI. |
| GET | /v1/models | - | Advertises `helix` and `helix-research` to benchmark clients. |
| POST | /v1/chat/completions | {model, messages, tools?, stream?, ...} | Caller-owned conversation and function tools with OpenAI JSON or SSE responses. `helix` passes the supplied messages to the configured local model. `helix-research` can attach relevant public-source quotations from the HELIX notebook. |
| GET | /api/status | — | Learner snapshot, memory stats, capabilities. |
| GET | /api/memory/stats | — | Memory statistics. |
| POST | /api/job | {job, learn, explore, meta} | Run one exact job; the receipt is independently verified. |
| POST | /api/organism | {job, generations, branching, max_nodes, seed, timeout_ms} | One organism episode; every node carries its own verified receipt. |
| POST | /api/solve | {prompt, learn, explore, meta} | Model-proposed pattern fit with held-out verification. |
| POST | /api/auto | {prompt, ...} | Solve with memory-guided routing. |
| POST | /api/chat | {messages, model?, chat_id?, temperature?, images?, use_research?} | Send conversation history and the latest turn. Temperature ranges from 0 to 2. Supply up to four base64 PNG, JPEG or WebP attachments totaling 4 MiB for the latest turn. History stores text. Optional public notebook grounding adds relevant excerpts for this request. |
| POST | /api/chat-stream | Same as /api/chat plus optional `thinking` and `tools` booleans | SSE events carry the chat ID, the model's thinking, text deltas, any tool calls, timing and token counts (see "The chat stream"). A submitted slash command returns a single command event. |
| POST | /api/chat-stop | {stream} | Stop a reply that is streaming, including a tool call that has not started running yet. `stream` is the id from that stream's `start` event. Only the person whose reply it is, or an operator, may stop it; `{"stopped": true|false}`. Lock-free, so it answers while the reply is still streaming. |
| GET | /api/research?q=… | – | Current run state, latest cited finding and optional notebook matches. |
| POST | /api/research | {op, topic?, interval_seconds?} | Operator actions are `once`, `start` and `stop`. A seed topic is optional. Continuous runs accept a 10–86,400 second interval, default 300, and resume across process restarts. |
| POST | /api/vision | {prompt, images, source} | Multimodal chat: 1-4 base64 png/jpg/webp images + prompt as OpenAI-style content parts. The optional source URL fetches one live camera frame through the observe action (http, local/LAN hosts, 8 MiB cap) and chains it into the call automatically - observe -> vision in one command; the response carries vision_source. |
| POST | /api/mcp | {request} | HTTP bridge over the stdio MCP server (initialize / tools/list / tools/call / ping; single request or a batch of 1-16). The standard transport stays stdio: python -m qwen_learning.mcp. |
| POST | /api/voice/transcribe | {audio_base64} | Speech-to-text through the Spark's whisper server (raw-audio POST; HELIX_VOICE_STT_URL). |
| POST | /api/voice/speak | {text} | Text-to-speech via HELIX_VOICE_TTS_CMD (espeak-ng default); returns wav base64. |
| GET | /api/exec/poll?target=ui | — | Operator bridge poll: the oldest pending target=ui request (marked in-flight), or null when the queue is empty. |
| POST | /api/exec/request | {command, target, mode} | Queue one command for the operator bridge (1-2000 chars; target ui or local; mode ask or auto, default ask). The harness never executes it. |
| POST | /api/exec/result | {id, result} | The bridge posts {exit_code, stdout, stderr}; recorded in exec-results.jsonl (32k per stream). |
| GET | /api/metrics | — | Service counters (requests per endpoint, streams, failures, receipts verified, jobs by kind). |
| GET | /api/tools | — | One-line catalog of the math tool kinds, plus (under `harness`/`extensions`/`chat`) the harness and declared tools and whether the calling account's chat may use each one. |
| GET | /api/learned | — | The learned-artifact ledger: every policy/evidence/dataset/adapter artifact in the state directory with status, gate, bounded summary and counts. Read-only and tolerant (absent/corrupt files are reported, never raised). |
| GET | /api/adapters | — | Read-only LoRA adapter registry for the state directory: bounded artifacts (id, label, absolute gguf_path, gguf_sha256, size_bytes, report_count, latest_report with status, deployed:false, gate.promote, at, selected_scale, scale_policy) plus activation (active_artifact, scale, at, report_id) and counts. Same token gate and 503 contract as /api/learned. There are deliberately no adapter POST routes: evaluation needs a live server with the GGUF preloaded, and activation/rollback are operator-run llama.cpp restarts recorded by the operator CLI (python -m qwen_learning adapter mark-activated / mark-rolledback); see docs/ADAPTERS.md. |
| GET | /api/ui-extensions | — | Agent-declared dashboard panels from the bounded, audited extension registry: sanitized id/title/refresh_seconds plus items {label, endpoint, path}. Read-only and token-gated; each endpoint is one of the fixed read-only allowlist (/api/status, /api/learned, /api/projects, /api/audit, /api/memory/stats, /api/metrics), path is a dotted field extractor (e.g. counts.total; empty means the whole response), and the dashboard renders every value as text. Missing/corrupt declarations are honestly absent; a missing registry module or unexpected failure is a 503 JSON error. |
| GET | /api/extensions | — | Read-only operator summary of the extension registry: tools/skills/ui_panels counts plus tool_names, skill_names and panel_ids. Same token gate and 503 contract as /api/ui-extensions. |
| POST | /api/job-stream | {job, learn, explore, meta} | SSE progress around a job: start/heartbeats, then the full receipt as a receipt event (the busy lock is held for the whole stream). |
| GET | /api/audit?tail=N | — | The policy audit trail (weight updates, memory policy accepts, router validation); 1-1000 events, honest empty when absent. |
| POST | /api/tool-doc | {kind} | The deep documentation for one tool kind; 400 on unknown kinds. |
| POST | /api/rollback | {} | Roll the model back to the last verified state. |
| POST | /api/memory/search | {query, k, context} | Search the organism memory. |
| POST | /api/memory/remember | {text, context} | Store an explicit note. |
| POST | /api/memory/forget | {id} | Remove a note. |
| POST | /api/geometry | {n, moduli, rotation, projection, run, ...} | The geometry lab expansion. |
| POST | /api/compact | {keep} | Archive the oldest notes into one summary (verified records untouched). |
| POST | /api/policy | {op?, layer, delta, verify_jobs?} | Model-proposed learned-weight change through the decision-invariant verified gate. Accepted changes are persisted to combo-policy.json (previous copy kept), audited, and can be undone with {op:"rollback"}. Requires serve --allow-model-weight-writes; deltas that would change a stored per-bucket strategy ordering are refused. |
| POST | /api/agent/goals | {op, objective, goal_id, max_rounds, note} | Long-term goals: list, create, advance, complete. |
| POST | /api/agent/action | {action, args} | Recorded agent action: http, browse, make_file, env, search, observe. |
| POST | /api/neverending | {op, cycle_seconds} | The neverending conversation loop: on, off, step, status. |
| POST | /api/autopilot | {op, objective, job, cycle_seconds} | Goal-driven autonomous pilot: start, stop, status. |
| POST | /api/converse | {peer_url, peer_token, seed_message, max_turns} | Instance-to-instance conversation. |
| POST | /api/backup | {} | Zip the state dir with a pre-restore keeper. |
| POST | /api/restore | {archive} | Restore a backup archive. |
| POST | /api/schedule | {op, name, job, mode, seconds, at_hhmm} | Scheduled jobs: list, add. |
| POST | /api/game-study | {} | Replay the game learner strategies with exact verified scores. |
| GET | /api/wallet | — | Operator wallet status: enabled/network/address; no network call and never the WIF. Honest {"enabled": false, ...} unless HELIX_WALLET_ENABLED=on. |
| POST | /api/wallet | {op, to, satoshis, memo, request_id} | Operator-only wallet: op in status, pending, balance, request, approve. Token-gated, OFF by default, testnet by default; request is bounded by dust (546 sat) and the cap (HELIX_WALLET_MAX_SATOSHIS, default 10000); approve signs in ask mode and returns signed_hex (no broadcast unless HELIX_WALLET_AUTO_SPEND=on). No harness tool or chat command reaches it. |
| GET | /api/user/me | — | Local identity: {logged_in, name, role, legacy, email?} plus {registration_open, open_registration, magic_link, can_register} so the sign-in dialog knows what to offer. login_required when accounts exist, multiuser is on and no valid session was sent. Token-only requests are the legacy "operator" while no accounts exist. |
| POST | /api/user/login | {name, password} | Local username/password login: PBKDF2-HMAC-SHA256 verified, returns {ok, user, role, token, expires_at}. The token is sent back as X-Qwen-Session with X-Qwen-User; 401 on bad credentials. Five failed attempts for one name from one address in five minutes return 429 with retry_after. |
| POST | /api/user/register | {name, password} | Create an account (password 8–200 chars). The first account on a fresh store is the operator; later ones are members. Open to anyone when no account exists yet or `open_registration` is on, otherwise operator-only. |
| POST | /api/user/magic | {email} \| {token} | Email sign-in. {email} mails a one-time link (that adds the address to the signed-in account, when there is one) and always answers {ok, minutes} so it never reveals who has an account; {token} trades the link for a session (login's shape plus `created`). Needs an outgoing mail server; see docs/USERS.md. |
| POST | /api/mail | {op, value?, to?} | Operator-only outgoing-mail tools: `status` (setup without secrets), `password` (save or forget the mailbox password; never echoed or audited), `test` (send a test message). |
| POST | /api/user/logout | {} | Revoke the current X-Qwen-Session token. |
| GET | /api/chats?limit=N | — | The logged-in user's saved chats (newest first, 1-100, default 20); 401 when a login is required. |
| POST | /api/chats | {op, chat_id?, limit?} | op list | new | get | delete on the calling user's own chats. New chats are empty; a chat is created automatically by the first chat turn when none is supplied. |
| GET | /api/settings | — | Every runtime feature switch with effective value, source (override/env/default), kind, scope and description. Operator-only; secrets only ever show "set"/"unset". |
| POST | /api/settings | {op, name, value?} | Operator-only: op set | toggle | reset on a registered switch (validated kind/bounds, atomic <state>/settings.json, audited, applied to the running process). |
| GET | /api/company | — | Company coordination state: effective/stored mode, boss, hierarchy members (instance/role/tier/parent/raw), assignments and counts. |
| POST | /api/company | {op, ...} | Operator-only: set_mode {mode}, spawn {name?, parent?, tier?} (raw named worker instance), assign {to, task} (delivered via the mailbox), tick (advance progress). |
| GET | /api/autonomy | — | Full-autonomy status: enabled/mode/cycles/sleep from the settings registry plus the last night-autonomy log line. |
| POST | /api/autonomy | {op, enabled?, mode?, cycles?, sleep?} | Operator-only: status or set the autonomy switches (full|menu, 0 cycles = unlimited, sleep 10-3600 s). The driver reads them each cycle. |
| GET | /api/tool-policy | — | The learned tool-selection policy summary: buckets, observations and the top measured (bucket -> tool) preferences. |
| POST | /api/tool-policy | {op} | Operator-only: summary or reset of the learned tool policy. |
| GET | /metrics | — | Prometheus-style learner metrics plus the helix_service_* counters. |

The agent can declare its own tools, skills and dashboard panels through
a bounded, audited, state-scoped registry (qwen_learning/extensions.py):
names and sizes are capped, writes are atomic and policy-audited, and a
declared tool recipe can only call existing gated harness tools (the
registry never executes arbitrary code). The dashboard reads declared
panels textContent-only — never innerHTML — so declared labels and values
are displayed as text; each item's value comes from the fixed read-only
GET allowlist above (never an arbitrary URL) with a 5–600 s refresh cadence
(default 60 s) and bounded panel/item counts.

New instances are named **raw (unlearned)** organisms: the operator API
POST /api/projects with {op:"create"} accepts no name (a unique readable
name is suggested, also returned by GET /api/projects as suggested_name)
or an explicit name; the same naming option exists for the agent through
harness_instance_create and the company hierarchy through
harness_company_spawn. Multi-user accounts are local attribution, not
internet auth: the serve session token still gates transport, and
docs/USERS.md documents the threat model.

The exec trio drives scripts/ui_exec_agent.py, the operator-side terminal bridge: it runs on the operator's machine, polls /api/exec/poll?target=ui, runs each ask-mode request only after the operator's y/N (mode=auto requests run without a prompt, and the bridge's --auto flag skips the prompt for ask requests), and posts the outcome to /api/exec/result. The harness itself never runs target=ui commands and never connects to the operator machine. Model-issued auto requests are downgraded to ask unless the serve has HELIX_REMOTE_EXEC_AUTO=on; direct API callers are not downgraded.

The wallet endpoint is the one money surface: it is operator-only, OFF unless HELIX_WALLET_ENABLED=on, testnet by default, token-gated, and deliberately has no harness tool, chat command, or autocommand. Ask mode stays the default: approve returns the signed raw transaction for the operator to broadcast; only HELIX_WALLET_AUTO_SPEND=on lets the module broadcast. See docs/WALLET.md.

The chat accepts commands that either the user or the model can emit
(intercepted before any upstream call): /clear, /compact, /learn,
/policy LAYER DELTA, /brain, /status, /bench, /dataset, /goals, /act,
/search, /tools, /tool KIND, /memory policy|pick ID|propose {...}, /quantum cost N | shor N [A] | lattice {...}, /prompt propose DELTA | list | baseline W JOBS | promote ID, /help. /tune NAME KIND BAND | apply NAME KIND BAND VALUE | grades /grade ID 0|1
A message is treated as a command only when, after leading spaces, it matches
`^/[a-z]+(\s|$)` — so a file path or a fraction like `/3` goes to the model as
an ordinary message. A member may use the read-only and own-folder commands
(/help, /clear, /compact, /status, /tools, /tool, /quantum, /search, /goals,
/note, /mail, /brain, /bench); the rest answer "Only an operator can use …".
The rolling chat context lives in chat-context.json;
/clear drops it and /compact archives it into memory.

## The chat stream

`POST /api/chat-stream` returns Server-Sent Events. Every frame is additive;
a client that only reads `delta` still gets the whole answer.

| Event | Data | When |
|---|---|---|
| start | {status, chat_id, user, stream, tools, role} | First. `stream` is the id to pass to /api/chat-stop. |
| budget | {prompt_tokens, limit, …} | Once, after the prompt is measured, before generation. |
| reasoning | {text} | The model's thinking, as it is produced (shown above the answer). |
| delta | {text} \| raw text | A piece of the answer. Between two model rounds a `"\n\n"` delta separates them so saved text, page and the next request agree. |
| tool_call | {id, name, arguments} | The model asked to run a tool. |
| tool_result | {id, name, ok, preview, elapsed_ms} | That tool's outcome (the full result goes back to the model, a readable preview to the page). |
| status | {phase, elapsed, tokens} | About once a second when nothing else is flowing (reading the prompt, a tool still running), so the page knows the turn is alive. |
| stats | {tokens_per_second, elapsed_seconds, tokens, …} | Last, on success: honest totals over generation time, tool-call generation included. |
| error | {error} | The turn failed (upstream error text is surfaced, not hidden). |
| command | {command_result, status, user, chat_id} | A slash command was run instead of a completion; the only frame in that case. |

## Who may call what

The page token (`X-Qwen-Token`, embedded in the page) gates transport but is
held by everyone who can open the page, so it is not the operator boundary.
Once the first account exists and `multiuser` is on, every request passes one
gate before its handler runs:

- **Open to anyone:** GET /, /health, /geometry, GET /api/user/me and POST
  /api/user/login, /api/user/register, /api/user/logout, /api/user/magic.
- **Signed in (member or operator):** chat, /api/chat-stop, saved chats, voice,
  memory search, tool docs, the geometry lab (a member's run never teaches),
  and the read GETs status/metrics/tools/learned/adapters/ui-extensions/
  extensions/projects/company/autonomy/tool-policy/research/memory-stats.
- **Operator only:** everything else — settings, mail, memory writes, jobs,
  solve/auto, organism, the exec bridge, agent actions, policy, backup/restore,
  schedule, projects writes, the wallet, and GET /api/settings, /api/audit,
  /api/user/audit, /api/wallet, /metrics.
- **The machine itself** (loopback, no forwarding header) keeps working with
  the token alone for deploy checks, the bench and cron, except endpoints that
  always required a session (chat, saved chats).

The gate is `ServiceApp._access_denied`; the groups are `OPEN_PATHS`,
`MEMBER_GETS`, `MEMBER_POSTS`, `MEMBER_COMMANDS`. A refused request is 401
(sign in) or 403 (not an operator) and never reaches the handler or the busy
lock. docs/USERS.md has the full table and the email-sign-in setup.

Endpoints that keep their own state under their own lock (sign-in, saved
chats, settings, research, voice, media, tool docs, email, mail) answer while
a reply is streaming; the model/solver endpoints are single-flight and return
`409 {"error": "HELIX is busy with another request. Try again in a moment."}`
when one is already running.

## Context budget (the 1M window)

Chat caps are 32 messages / 600,000 characters by default. Set
HELIX_MODEL_MAX_CONTEXT_TOKENS on the serve (1048576 for the Spark's
full window) and the caps widen to 64 messages / tokens*3.5 characters.
That is a chars/4 estimate with margin — the authoritative measurement
is the model's own /tokenize budget (client.context_budget), which the
chat path already consults for output room. The neverending mode
(sentinel) turns the same env into a budget-aware rolling window: turns
accumulate until the window is actually full, and only then archive.

## Live A/B

Set HELIX_AB_EXPERIMENT=NAME and drop a matching
state-live/ab-policy.json (live-ab-v1 schema) to route incoming
/api/job and /api/solve requests through the A/B engine. Assignment is
deterministic hashing during burn-in, then epsilon-greedy with an
untried-policy floor; verified receipts score 1.0. Each response
carries ab_policy when the experiment is armed.

## The quantum wing

/quantum cost N - literature-based Shor cost (qubits/gates), labeled an
estimate, never a run. /quantum shor N [A] - the exact classical
post-processing of Shor (period via exact order computation, then
gcd(a^(r/2)+-1, n)); n=15, a=2 returns factors [3,5] with the honest
"period computed classically" note. /quantum lattice {...} - small SIS
instances through the pinned LLL, accepted only by exact modular
re-checking.

## New config envs (all OFF by default)

HELIX_MODEL_ROUTES (file), HELIX_WEBHOOK_URLS, HELIX_ADAPTIVE_PARAMS +
HELIX_ADAPTIVE_STATE, HELIX_GUIDED_BUDGETS + HELIX_META_ROUTER_STATE,
HELIX_PROMPT_AB, HELIX_NOTE_POLICY, HELIX_GPU_ECM, HELIX_VISION_SOURCE_URL,
HELIX_MEMORY_EMBEDDINGS_URL/_MODEL/_DIMENSIONS. Every one is a measured
experiment: unset means today's behavior, byte for byte.

## Self-tuned knobs (/tune)

Every default is a named, bounded knob with per-(kind, band) learned
values: siqs.max_a/factor_base, ecm.b1_divisor, prompt.max_evals_guidance,
finetune.max_steps/learning_rate/grad_accum/seq_len, memory.overlap/recency,
portfolio.floor, torch.threads, cuda.matmul_precision, cuda.cudnn_benchmark.
/tune NAME KIND BAND shows the current value and the measured proposal;
/tune apply NAME KIND BAND VALUE applies ONLY on strict replay
improvement; /tune grades learns the grading weights from /grade ID 0|1
feedback. OFF unless HELIX_SELF_TUNE=on.
experiment: unset means today's behavior, byte for byte.

## Learnable memory

Memory scoring starts as the classic similarity*decay ranking. The
model (or the user) can improve it, but only through measurement:
after /api/memory/search, the harness remembers the candidate set;
/memory pick ID confirms which hit was right; /memory propose
{"overlap": w, "recency": w} replays every confirmed pick under the
old and new scoring and is ACCEPTED ONLY on a strict improvement
(new_wins > old_wins; ties and regressions never write). The current
policy rides in /api/status under memory stats. Proposals can never
fabricate evidence: only explicit picks count.

## Tool docs on demand

Tool documentation is one line by default (/tools, /api/tools) so
context stays free. /tool KIND or POST /api/tool-doc {kind} pulls the
deep doc - factorization's certification ladder, the inverse-tower
theorems, Coppersmith's partial-factor contract, SAT re-checking,
pattern-fit hold-out rules, game scoring - only when a job needs it.

## Rate limiting

One token bucket per API token: HELIX_RATE_LIMIT_PER_MIN (60) and
HELIX_RATE_LIMIT_BURST (30); 0 disables. Exhaustion returns 429.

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
- The page token gates transport but is not the operator boundary once
  accounts exist: a signed-in member reaches only chat and the read-only
  panels, and only a caller on the machine itself keeps the token-only path
  (see "Who may call what"). A forwarding header (X-Forwarded-For and the
  like) means the request is not local, so a same-host proxy cannot turn
  visitors into local callers.
- Chunked bodies are disabled; bodies are bounded; JSON forbids NaN,
  infinity, and duplicate keys.
- Receipts are sealed with HMAC and verified independently of the solver.
- Rate limiting applies per token (429 on exhaustion; see above).
- MCP tools/call runs the same verified dispatch as the HTTP API — a
  receipt through MCP is the same receipt, sealed and independently
  checked.
- The exec endpoints only queue work for the operator-run bridge; the
  harness will not run a target=ui command on its own.
- The wallet endpoint is operator-only and off by default: it requires
  the serve token like every API route, and no harness tool or chat
  command can reach it.
