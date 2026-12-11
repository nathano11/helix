# SETTINGS - one registry for every runtime switch

**Status:** implemented and tested. **Scope:** one central registry
(qwen_learning/settings.py) that names every HELIX_* environment switch the
code reads, resolves an effective value with honest provenance, and persists
operator overrides atomically in <state_dir>/settings.json. **Not in scope:**
changing code that reads its environment at import time without a restart, and
any secret ever being persisted or echoed.

The harness had grown one env var per feature. This module puts them in one
table with the same name for the switch and the environment variable, so an
operator can see every knob, change one at runtime, and learn where the value
came from:

* **override** - an operator persisted it in <state_dir>/settings.json.
* **env** - the process environment set it (HELIX_* variable).
* **default** - the registry's current code default.

Precedence is: state override > environment > registry default.

---

## 1. The wave-2 switches

These were added with the wave that introduced company coordination, the full
autonomy driver, the learned tool policy, multi-user accounts, and the
extension layer. Each is on by default; an operator can turn any of them off
without editing code or restarting the service (see the environment bridge).

| name | default | kind | meaning |
|---|---|---|---|
| company_mode | on | bool | company structure when coordinating agents (off = flat coordination) |
| autonomy_enabled | on | bool | self-directed autonomy driver enabled (off = no autonomous cycles) |
| autonomy_mode | full | str | autonomy mode: full (the model picks its own work) or menu (rotating menu) |
| autonomy_cycles | 0 | int | autonomy cycles per run; 0 = run until stopped |
| autonomy_sleep | 180 | int | seconds slept between autonomy cycles (10-3600) |
| tool_policy | on | bool | learned tool-selection policy, armed only by measured outcomes |
| multiuser | on | bool | local multi-user accounts and per-user saved chats |
| extensions | on | bool | agent self-extension registry (declarative tools, skills, UI panels) |
| company_workers | on | bool | autonomous worker processes claim company assignments (off = no worker driver) |
| company_worker_rounds | 4 | int | bounded model+harness-tool rounds per worker assignment (1-12) |
| company_worker_sleep | 30 | int | seconds a company worker sleeps between mailbox checks (5-3600) |
| company_worker_max_cycles | 0 | int | company worker cycles per run; 0 = run until stopped (0-10000) |

The autonomy driver, the company coordinator, users.py, tool_policy.py, the
company worker driver (qwen_learning/worker.py), and the service's fallback
readers all consult the registry first and the environment only as a fallback,
so the registry wins when it is importable.

### Multi-user hardening (wave 4)

| name | default | kind | meaning |
|---|---|---|---|
| chat_rate_limit_per_min | 30 | int | per-user (per-IP for the legacy token) chat requests per minute (1-600) |

The serve reads it through qwen_learning.users on every chat request
(settings first, environment fallback, default 30) and bounds the per-identity
token bucket with it; see docs/USERS.md for the 429/retry-after and the
separate service-wide rate_limit_per_min limiter.

### Interactive chat

| name | default | kind | meaning |
|---|---|---|---|
| chat_tools | on | bool | let the chat model use tools (search, files, memory, math) while it answers |
| chat_tool_rounds | 6 | int | tool steps the chat model may take before it must answer (1-12) |
| chat_max_tokens | 0 | int | longest chat reply in tokens, thinking included; 0 = all remaining context (0-4194304) |
| chat_temperature | 0.6 | float | chat sampling temperature when the page sends none; 0 = always the likeliest word (0-2) |
| chat_priority | on | bool | background model work waits while someone is chatting, and for two minutes after |

The serve reads these on every /api/chat-stream turn, so a change applies to
the next message without a restart. chat_tools offers the model the harness
tool suite filtered by the caller's role (qwen_learning/chat_tools.py: an
operator gets every tool, a member the read-only and sandboxed ones) and adds
the chat system prompt; with it off, chat is a plain completion.
chat_priority takes the foreground lease (qwen_learning/foreground.py) for the
length of the turn plus a two-minute grace. Background model work routes
through foreground.yielding (the autonomy driver, the company workers, the
in-service research scheduler): each background model call waits for the lease
to clear before it starts, and a call already generating is cut off and
retried once a chat appears, so a person's reply is never stuck behind
background generation. The night-autonomy driver also waits up to 60 seconds
at the top of each cycle for the lease before beginning that cycle's work.
chat_temperature only supplies a default: a temperature sent with the request
always wins, and /api/chat and /v1 are unaffected.

### Sign-in by email

| name | default | kind | meaning |
|---|---|---|---|
| magic_link | on | bool | people may sign in, and sign up, with a one-time link sent to their email (needs smtp_host) |
| public_url | (empty) | str | address people use to reach this page, used in emailed links (unset = the address the request arrived on) |
| smtp_host | (empty) | str | outgoing mail server for sign-in links (unset = email sign-in is off) |
| smtp_port | 587 | int | outgoing mail server port (587 for STARTTLS, 465 for SSL) |
| smtp_security | starttls | str | how the mail connection is secured: starttls, ssl or none |
| smtp_user | (empty) | str | mailbox username for the outgoing mail server (unset = no sign-in to the mail server) |
| smtp_from | (empty) | str | address sign-in emails come from (unset = the mailbox username) |
| smtp_password | (unset) | secret | mailbox password: HELIX_SMTP_PASSWORD in the environment, or saved by an operator from the Settings page |

Email sign-in is off until smtp_host names a mail server. qwen_learning/
magic_link.py owns the links (one use, fifteen minutes, only a sha256 kept in
<state_dir>/users-magic.json) and the sending. The mailbox password follows
the secrets rule for this registry - it is never stored in settings.json and
never shown - with one addition: an operator may type it on the Settings page
(POST /api/mail), which keeps it in <state_dir>/mail-secret.json, mode 0600,
outside the registry. The environment variable wins when both exist. See
docs/USERS.md for the sign-in flow.

---

## 2. The complete registry

Generated from qwen_learning/settings.py at doc time (101 entries) and
hand-checked. "persistable" is whether an operator override may be stored in
<state_dir>/settings.json; secrets are deliberately not persistable.

| name | env | kind | default | scope | persistable | meaning |
|---|---|---|---|---|---|---|
| company_mode | HELIX_COMPANY_MODE | bool | on | feature | yes | company structure when coordinating agents (off = flat coordination) |
| autonomy_enabled | HELIX_AUTONOMY_ENABLED | bool | on | feature | yes | self-directed autonomy driver enabled (off = no autonomous cycles) |
| autonomy_mode | HELIX_AUTONOMY_MODE | str | full | feature | yes | autonomy mode: full (the model picks its own work) or menu (rotating menu) |
| autonomy_cycles | HELIX_AUTONOMY_CYCLES | int | 0 | feature | yes | autonomy cycles per run; 0 = run until stopped |
| autonomy_max_output_tokens | HELIX_AUTONOMY_MAX_OUTPUT_TOKENS | int | 2048 | feature | yes | Max output tokens for automatic/background turns (256-32768). |
| autonomy_sleep | HELIX_AUTONOMY_SLEEP | int | 180 | feature | yes | seconds slept between autonomy cycles (10-3600) |
| tool_policy | HELIX_TOOL_POLICY | bool | on | feature | yes | learned tool-selection policy, armed only by measured outcomes |
| open_registration | HELIX_OPEN_REGISTRATION | bool | off | feature | yes | Allow signed-out local users to self-register member accounts (off = operator-only). |
| multiuser | HELIX_MULTIUSER | bool | on | feature | yes | local multi-user accounts and per-user saved chats |
| extensions | HELIX_EXTENSIONS | bool | on | feature | yes | agent self-extension registry (declarative tools, skills, UI panels) |
| chat_rate_limit_per_min | HELIX_CHAT_RATE_LIMIT_PER_MIN | int | 30 | feature | yes | per-user (per-IP for the legacy token) chat requests per minute (1-600) |
| chat_tools | HELIX_CHAT_TOOLS | bool | on | feature | yes | let the chat model use tools (search, files, memory, math) while it answers |
| chat_tool_rounds | HELIX_CHAT_TOOL_ROUNDS | int | 6 | feature | yes | tool steps the chat model may take before it must answer (1-12) |
| chat_max_tokens | HELIX_CHAT_MAX_TOKENS | int | 0 | feature | yes | longest chat reply in tokens, thinking included; 0 = all remaining context (0-4194304) |
| chat_temperature | HELIX_CHAT_TEMPERATURE | float | 0.6 | feature | yes | chat sampling temperature when the page sends none; 0 = always the likeliest word (0-2) |
| chat_priority | HELIX_CHAT_PRIORITY | bool | on | feature | yes | background model work waits while someone is chatting, and for two minutes after |
| magic_link | HELIX_MAGIC_LINK | bool | on | feature | yes | people may sign in, and sign up, with a one-time link sent to their email (needs smtp_host) |
| public_url | HELIX_PUBLIC_URL | str | (empty) | endpoint | yes | address people use to reach this page, used in emailed links (unset = the address the request arrived on) |
| smtp_host | HELIX_SMTP_HOST | str | (empty) | endpoint | yes | outgoing mail server for sign-in links (unset = email sign-in is off) |
| smtp_port | HELIX_SMTP_PORT | int | 587 | endpoint | yes | outgoing mail server port (587 for STARTTLS, 465 for SSL) |
| smtp_security | HELIX_SMTP_SECURITY | str | starttls | endpoint | yes | how the mail connection is secured: starttls, ssl or none |
| smtp_user | HELIX_SMTP_USER | str | (empty) | endpoint | yes | mailbox username for the outgoing mail server (unset = no sign-in to the mail server) |
| smtp_from | HELIX_SMTP_FROM | str | (empty) | endpoint | yes | address sign-in emails come from (unset = the mailbox username) |
| smtp_password | HELIX_SMTP_PASSWORD | str | (unset) | secret | no | mailbox password for the outgoing mail server (environment, or saved from the Settings page) |
| company_workers | HELIX_COMPANY_WORKERS | bool | on | feature | yes | autonomous worker processes claim company assignments (off = no worker driver) |
| company_worker_rounds | HELIX_COMPANY_WORKER_ROUNDS | int | 4 | feature | yes | bounded model+harness-tool rounds per worker assignment (1-12) |
| company_worker_sleep | HELIX_COMPANY_WORKER_SLEEP | int | 30 | feature | yes | seconds a company worker sleeps between mailbox checks (5-3600) |
| company_worker_max_cycles | HELIX_COMPANY_WORKER_MAX_CYCLES | int | 0 | feature | yes | company worker cycles per run; 0 = run until stopped (0-10000) |
| harness_tools | HELIX_HARNESS_TOOLS | bool | off | feature | yes | model-facing harness tool rounds (self-tune learned or this override) |
| self_tune | HELIX_SELF_TUNE | bool | off | feature | yes | learned self-tuning store; proposals/applies still pass the verified gate |
| self_tune_state | HELIX_SELF_TUNE_STATE | str | (empty) | feature | yes | state directory of the self-tuning store (unset = self-tune stays inert) |
| adaptive_params | HELIX_ADAPTIVE_PARAMS | bool | off | feature | yes | failure-adaptive SIQS band parameters |
| adaptive_state | HELIX_ADAPTIVE_STATE | str | (empty) | feature | yes | state directory of the adaptive-parameters store |
| gpu_tasks | HELIX_GPU_TASKS | str | (empty) | feature | yes | Optional extra GPU autotune task keys. |
| gpu_ledger | HELIX_GPU_LEDGER | str | gpu-tuning | feature | yes | GPU autotune ledger directory name. |
| gpu_ecm | HELIX_GPU_ECM | bool | off | feature | yes | fused batch-ECM GPU kernel for the factorization arms |
| guided_budgets | HELIX_GUIDED_BUDGETS | bool | off | feature | yes | measured proposal-budget guidance for the router |
| prompt_ab | HELIX_PROMPT_AB | bool | off | feature | yes | prompt variant A/B in the automatic flow |
| note_policy | HELIX_NOTE_POLICY | bool | off | feature | yes | neverending note-policy pruning learned from results |
| meta_router_state | HELIX_META_ROUTER_STATE | str | (empty) | feature | yes | directory of the online cost/win meta-router (unset = observation off) |
| ab_experiment | HELIX_AB_EXPERIMENT | str | (empty) | feature | yes | live A/B experiment label assigned to incoming jobs (empty = off) |
| model_routes | HELIX_MODEL_ROUTES | str | (empty) | feature | yes | JSON file of multi-model routing rules (unset = single model) |
| model_max_context_tokens | HELIX_MODEL_MAX_CONTEXT_TOKENS | int | 131072 | feature | yes | model context window in tokens for widened chat caps (serve reads 0 as off) |
| rate_limit_per_min | HELIX_RATE_LIMIT_PER_MIN | int | 60 | feature | yes | per-token request rate limit per minute (0 disables the limiter) |
| rate_limit_burst | HELIX_RATE_LIMIT_BURST | int | 30 | feature | yes | per-token burst bucket capacity |
| remote_exec_auto | HELIX_REMOTE_EXEC_AUTO | bool | off | feature | yes | let model auto-mode exec requests stay auto (off = downgraded to ask) |
| instances_root | HELIX_INSTANCES_ROOT | str | (empty) | feature | yes | directory that holds named instance state directories |
| memory_embeddings_url | HELIX_MEMORY_EMBEDDINGS_URL | str | (empty) | endpoint | yes | embeddings endpoint for neural memory retrieval (unset = lexical fallback) |
| memory_embeddings_model | HELIX_MEMORY_EMBEDDINGS_MODEL | str | qwen4-35b-a3b | feature | yes | model name sent to the embeddings endpoint |
| memory_embeddings_dimensions | HELIX_MEMORY_EMBEDDINGS_DIMENSIONS | int | 1024 | feature | yes | expected embedding dimension; must match the endpoint |
| searxng_url | HELIX_SEARXNG_URL | str | http://192.168.68.68:8080 | endpoint | yes | SearXNG base URL for the search action |
| vision_source_url | HELIX_VISION_SOURCE_URL | str | http://127.0.0.1:18050/snapshot | endpoint | yes | camera snapshot URL for harness_observe (local/LAN plain http only) |
| upstream_url | HELIX_UPSTREAM_URL | str | (empty) | endpoint | yes | Optional upstream OpenAI-compatible URL (omni_harness). |
| piper_url | HELIX_PIPER_URL | str | (empty) | endpoint | yes | Optional Piper TTS daemon URL (omni_harness). |
| whisper_url | HELIX_WHISPER_URL | str | (empty) | endpoint | yes | Optional local Whisper STT server URL (omni_harness). |
| voice_stt_url | HELIX_VOICE_STT_URL | str | http://192.168.68.68:18030/transcribe | endpoint | yes | speech-to-text endpoint: raw audio in, JSON text out |
| voice_tts_cmd | HELIX_VOICE_TTS_CMD | str | espeak-ng --stdin --stdout -w - | feature | yes | text-to-speech command: text on stdin, wav bytes on stdout |
| sapi_rate | HELIX_SAPI_RATE | int | 0 | feature | yes | Windows SAPI rate -10..10 (0 = normal); voice.py sets it for its PowerShell child, internal |
| sapi_voice | HELIX_SAPI_VOICE | str | (empty) | feature | yes | Windows SAPI voice-name substring; voice.py sets it for its PowerShell child, internal |
| sapi_out | HELIX_SAPI_OUT | str | (empty) | feature | yes | Windows SAPI output .wav path; voice.py sets a temp file for its PowerShell child, internal |
| webhook_urls | HELIX_WEBHOOK_URLS | str | (empty) | endpoint | yes | comma-separated http(s) URLs notified on receipts, goals and startup |
| wallet_enabled | HELIX_WALLET_ENABLED | bool | off | feature | yes | operator wallet armed (off = every wallet surface is inert) |
| wallet_network | HELIX_WALLET_NETWORK | str | testnet | feature | yes | wallet network: testnet (default) or mainnet (must be explicit) |
| wallet_max_satoshis | HELIX_WALLET_MAX_SATOSHIS | int | 10000 | feature | yes | hard per-spend cap in satoshis |
| wallet_auto_spend | HELIX_WALLET_AUTO_SPEND | bool | off | feature | yes | wallet may broadcast signed transactions itself (off = ask mode) |
| tts_voice | HELIX_TTS_VOICE | str | amy | feature | yes | TTS voice name passed to the configured voice model. |
| tts_rate | HELIX_TTS_RATE | int | 170 | feature | yes | TTS speaking rate 50..300. |
| voice_dir | HELIX_VOICE_DIR | str | /home/nollspark/voices | endpoint | yes | Directory containing local TTS voice models. |
| omni_chat | HELIX_OMNI_CHAT | bool | off | feature | yes | Route UI and gateway chat turns through the dedicated Omni inference service (/api/omni/chat). |
| omni_planner | HELIX_OMNI_PLANNER | bool | off | feature | yes | Enable adaptive Omni planner steering on chat turns (default off; preserves prompt KV cache). |
| omni_gateway_url | HELIX_OMNI_GATEWAY_URL | str | (empty) | endpoint | yes | Loopback URL of the dedicated HELIX Omni inference service (e.g. http://127.0.0.1:8093). |
| omni_token | HELIX_OMNI_TOKEN | str | (empty) | secret | no | Bearer token required by standalone Omni Gateway POSTs; never persisted or echoed. |
| ui_token | HELIX_UI_TOKEN | str | (empty) | secret | no | Pre-shared UI/API session token; also accepted via --token. |
| comfy_image | HELIX_COMFY_IMAGE | str | helix-comfy:local | endpoint | yes | ComfyUI container image. |
| comfy_data_root | HELIX_COMFY_DATA_ROOT | str | /home/nollspark/comfyui-data | endpoint | yes | ComfyUI model/data root. |
| comfy_stage | HELIX_COMFY_STAGE | str | image | feature | yes | ComfyUI model download stage. |
| comfy_name | HELIX_COMFY_NAME | str | helix-comfy | endpoint | yes | ComfyUI container name. |
| comfy_port | HELIX_COMFY_PORT | int | 8188 | endpoint | yes | ComfyUI loopback port. |
| comfy_extra_args | HELIX_COMFY_EXTRA_ARGS | str | (empty) | feature | yes | Optional extra ComfyUI launch args. |
| music_name | HELIX_MUSIC_NAME | str | helix-music | endpoint | yes | Music container name. |
| music_port | HELIX_MUSIC_PORT | int | 8189 | endpoint | yes | Music loopback port. |
| music_url | HELIX_MUSIC_URL | str | http://127.0.0.1:8189 | endpoint | yes | Music service URL. |
| comfyui_url | HELIX_COMFYUI_URL | str | http://127.0.0.1:8188 | endpoint | yes | ComfyUI HTTP base URL for image/video workflows. |
| reimann_root | HELIX_REIMANN_ROOT | str | (empty) | endpoint | yes | Provider checkout root alias (sieve_surgeon_bridge). |
| frontier_provider_root | HELIX_FRONTIER_PROVIDER_ROOT | str | (empty) | endpoint | yes | Provider checkout root alias (sieve_surgeon_bridge). |
| frontier_root | HELIX_FRONTIER_ROOT | str | (empty) | endpoint | no | Optional homonculus frontier checkout for the provider bridge. |
| frontier_max_mersenne_exponent | HELIX_FRONTIER_MAX_MERSENNE_EXPONENT | int | 300000 | feature | yes | Mersenne exponent safety cap for the frontier bridge (2..4,000,000). |
| inference_api_key | HELIX_INFERENCE_API_KEY | str | (empty) | secret | no | Bearer key for HELIX inference clients. |
| wallet_wif | HELIX_WALLET_WIF | str | (empty) | secret | no | wallet private key, read from the env only; never persisted or echoed |
| state_dir | HELIX_STATE_DIR | str | state | feature | yes | Python state root for shadow/learning logs. |
| state | HELIX_STATE | str | (empty) | feature | yes | state directory override for the operator shell scripts (unset = ~/helix-state) |
| python | HELIX_PYTHON | str | (empty) | feature | yes | python interpreter override for the operator shell scripts (unset = the repo .venv) |
| llama_port | HELIX_LLAMA_PORT | int | 8091 | feature | yes | llama.cpp server port used by the operator shell scripts and the company worker client |
| model_alias | HELIX_MODEL_ALIAS | str | qwen4-35b-a3b | feature | yes | model alias sent to the llama.cpp server by the operator shell scripts and the company worker client |
| spark_learner_url | HELIX_SPARK_LEARNER_URL | str | (empty) | endpoint | yes | Node B split-brain learner base URL. |
| spark_token | HELIX_SPARK_TOKEN | str | (empty) | secret | no | Bearer token for the Node B learner; never persisted or echoed. |
| sudo_pass | HELIX_SUDO_PASS | str | (empty) | secret | no | Spark sudo password for the deploy scripts; never persisted or echoed |
| local_agent_backends | HELIX_LOCAL_AGENT_BACKENDS | str | http://127.0.0.1:8000,http://192.168.68.63:8091 | endpoint | yes | scripts/local_agent.py direct OpenAI-compatible backends, comma-separated, tried in order |
| local_agent_router | HELIX_LOCAL_AGENT_ROUTER | str | http://127.0.0.1:8787 | endpoint | yes | scripts/local_agent.py HELIX router URL tried first (--no-router skips it) |
| intern_backends | HELIX_INTERN_BACKENDS | str | http://127.0.0.1:18091 | endpoint | yes | local_agent.py --intern backends, comma-separated (the Spark tunnel by default) |
| intern_lock | HELIX_INTERN_LOCK | str | (empty) | feature | yes | local_agent.py --intern lock-file path; empty = helix_intern_request.lock in the temp dir |

(<empty> means the empty string, which the consuming module reads as "unset".)

---

## 3. Runtime overrides

The operator CLI (global --state selects the state directory):

    python -m qwen_learning --state state settings list
    python -m qwen_learning --state state settings set autonomy_cycles 24
    python -m qwen_learning --state state settings toggle tool_policy
    python -m qwen_learning --state state settings reset tool_policy

Every operation prints one JSON value. names are the lower-case keys in the
table; values are coerced by the declared kind:

* bool: on/off, true/false, 1/0 (case-insensitive; real booleans and 0/1 ints
  are also accepted by the Python API).
* int: an integer string or int (no floats, no booleans).
* float: a finite number (chat_temperature), bounded like an int when the
  switch has bounds.
* str: text, stripped, at most 2000 characters, no NUL.

Out-of-bound numbers and unknown enumerated values are refused:

| switch | accepted |
|---|---|
| autonomy_cycles | 0 .. 10^9 |
| autonomy_sleep | 10 .. 3600 |
| rate_limit_per_min | 0 .. 10^6 |
| rate_limit_burst | 1 .. 10^6 |
| chat_rate_limit_per_min | 1 .. 600 |
| chat_tool_rounds | 1 .. 12 |
| chat_max_tokens | 0 .. 4194304 |
| chat_temperature | 0 .. 2 |
| memory_embeddings_dimensions | 1 .. 65536 |
| model_max_context_tokens | 0 .. 10^9 |
| wallet_max_satoshis | 1 .. 2.1 * 10^15 |
| company_worker_rounds | 1 .. 12 |
| company_worker_sleep | 5 .. 3600 |
| company_worker_max_cycles | 0 .. 10000 |
| llama_port | 1 .. 65535 |
| smtp_port | 1 .. 65535 |
| sapi_rate | -10 .. 10 |
| autonomy_mode | full, menu |
| wallet_network | mainnet, testnet |
| smtp_security | starttls, ssl, none |

Python API in qwen_learning/settings.py:

* list_settings(state_dir=None) -> list of every row:
  {name, env, kind, value, source, default, description, scope, persistable}.
* get(name, state_dir=None) -> effective value; ValueError on an unknown name.
* enabled(name, state_dir=None) -> bool (kind bool: the value; other kinds:
  Python truthiness; a secret: whether it is set).
* set(name, value, state_dir, *, actor="operator") -> {name, previous, value,
  source: "override", changed}. Refuses unknown names, secrets, kind
  mismatches, out-of-bound values, and an unreadable/invalid settings file.
* reset(name, state_dir, *, actor="operator") -> {name, previous, value,
  source, removed, changed}; an absent override is an honest no-op.
* toggle(name, state_dir, *, actor="operator") -> set's shape plus toggled:
  true; refuses non-bool kinds.
* summary(state_dir=None) -> the bounded operator view used by the dashboard:
  {version, state_dir, ok, file: {path, status, reason, overrides,
  raw_overrides, invalid_overrides}, counts: {total, override, env, default,
  secrets, persistable}, settings: [rows]}. JSON-safe and never raises.
* health(state_dir=None) -> the same file diagnostics plus invalid_names.
* constraints() -> {bounds: {name: [low, high]}, choices: {name: [text]}}:
  the limits in the table above as data, for a settings page.
* apply_to_environ(state_dir=None) -> the names applied (see section 6).

When the state directory is omitted, the conventional ./state is used.

### Storage, atomicity, honesty

Overrides live in one bounded document, <state_dir>/settings.json:

    {"version": 1, "overrides": {"company_mode": false, "autonomy_cycles": 7}}

* Writes are atomic: the full payload is encoded, written to a tempfile in the
  same directory with fsync, then os.replace'd over the target. A crash leaves
  either the old file or the new file, never a half-written one.
* Reads are tolerant: a missing file is normal (no overrides). A corrupt,
  oversized (> 64 KiB), wrong-version, or structurally invalid file reads as
  no overrides with an honest health report (status "unreadable" and a
  reason such as "invalid_json" or "oversized"). Reads never create the
  state directory and never raise.
* Invalid individual entries inside an otherwise valid file are skipped on
  read and counted in health (raw_overrides vs valid_overrides vs
  invalid_overrides).
* Mutations are strict: they refuse to overwrite an unreadable file, a
  non-persistable/secret entry, or an invalid value for a known setting
  (ValueError explaining why), leaving the file on disk byte-for-byte intact.
  Unknown keys with valid JSON-safe scalar values (such as newer settings kept
  across a rollback) are carried through unchanged on write while remaining
  ignored on read.
* The state file is written with the default platform permissions; it holds
  no secrets, so this is safe (secrets are never persisted at all).

---

## 4. Secrets are never persisted or echoed

Two registered switches are secrets:

* wallet_wif (HELIX_WALLET_WIF) - the wallet private key, read once from the
  environment by qwen_learning/wallet.py and never logged or serialized.
* sudo_pass (HELIX_SUDO_PASS) - the Spark deploy password, read from the
  environment by scripts/spark_deploy.ps1 / .sh.

The registry treats them differently on purpose:

* They are scope "secret" and persistable false. set()/reset()/toggle() raise
  ValueError; an override for a secret in a hand-edited settings.json is
  invalid state and refused on write, ignored on read.
* Their effective value is reported only as the marker "set" or "unset",
  never the secret. list_settings() and summary() are safe to show in a
  dashboard, log, or prompt.
* The audit trail records setting changes for persistable switches only; a
  refused secret mutation writes nothing.
* apply_to_environ() never touches a secret. The existing modules keep
  reading HELIX_WALLET_WIF / HELIX_SUDO_PASS from the environment only.

---

## 5. Audit trail

Every accepted mutation appends one line to the existing policy audit trail
(<state_dir>/policy-audit.jsonl, via audit.append_audit):

* setting_changed - set() and toggle(); detail: {name, previous, value,
  actor, changed}.
* setting_reset - reset(); detail: {name, previous, value, actor, changed}.

previous/value are effective values (never secrets). append_audit itself never
raises, so a broken audit trail cannot break a mutation. Refused mutations
(unknown name, secret, kind mismatch, unreadable state) are not audited and do
not write the state file.

---

## 6. The environment bridge

The existing modules still read HELIX_* from os.environ. apply_to_environ()
applies every persisted override into this process's environment so those
readers honour a runtime toggle:

* bool -> "on" or "off"; int/float -> str; str -> the value as-is.
* secrets are skipped.
* the applied names are returned, in registry order.
* a missing or corrupt settings file applies nothing and never raises.

Three legacy expert gates (harness_tools, guided_budgets, prompt_ab) test
presence rather than the literal "on" (self_tune.expert_gate:
"if env_var and os.environ.get(env_var)"). Writing "off" would arm those, so an
override of false removes the variable instead of writing "off"; every other
bool is written as "on"/"off".

The bridge remembers each variable's pre-override value in-process. Resetting
an override therefore restores the original environment (or removes the
variable when it was absent) instead of leaving a stale value behind.

set(), reset(), and toggle() call apply_to_environ() themselves, and the CLI's
main() and the service startup call it before dispatch, so a live operator
toggle reaches in-process env-reading gates immediately.

---

## 7. Dashboard / service contract

The dashboard Settings card consumes the same payloads:

* GET /api/settings -> summary(state_dir) plus the two constraints() keys
  (bounds, choices), so the page can render a bounded number field or a
  pick-list instead of free text.
* POST /api/settings {"op": "set", "name": ..., "value": ...} -> set(...)
* POST /api/settings {"op": "toggle", "name": ...} -> toggle(...)
* POST /api/settings {"op": "reset", "name": ...} -> reset(...)

with actor "operator". The token gate, method handling, and error mapping live
in the service; this module owns validation, persistence, and the payload
shapes above.

---

## 8. Honest limits

* Code that reads os.environ at import time has already made its choice by the
  time apply_to_environ() runs. A changed value reaches such code only on
  restart. apply_to_environ() before constructing long-lived objects covers
  most readers; a restart is the complete answer.
* The environment is process-wide. Overrides applied by one long-lived process
  (the serve) do not change other processes; each process must apply them.
* A bad environment value (for example HELIX_AUTONOMY_CYCLES=garbage) is not
  fatal: the registry reads the default and reports source "default". The
  module that reads the raw environment itself may still see the bad text.
* The registry is code, not data: adding a switch means adding an entry. The
  completeness test scans qwen_learning/*.py (plus scripts and unit files) for
  HELIX_ tokens and fails if one is unregistered.
* Concurrent writers are not locked against each other: each atomic replace is
  whole-file, so the last writer wins, but two simultaneous mutations can lose
  one of the two overrides (the audit trail records both attempts). There is
  no cross-process file lock - the operator surface is expected to be one
  process at a time.
* Numbers are bounded as listed in section 3; text is bounded at 2000
  characters; the override document is bounded at 64 KiB.

---

## 9. Test evidence

tests/test_settings.py covers: registry shape and kind/default agreement; the
wave-switch defaults; completeness against every HELIX_ token in
qwen_learning/*.py (the registry module itself excluded), scripts/, and the
service unit files; bool/int/float/str coercion; override > environment >
default resolution including unparseable env fallback; unknown names; secret
redaction (list_settings, summary, audit, environment bridge); set/reset/
toggle semantics and the changed flag; out-of-bound numbers and enumerated
values; atomic persistence and cleanup; corrupt, oversized, wrong-version, and
forged override files (honest reads, refusing writes, byte-for-byte
preservation); audit events and audit-failure tolerance; the environment
bridge including presence-read gates, restoration on reset, and live mutation
application; JSON-safe summary shapes; CLI parser/helper/main dispatch
including the honest JSON error path; the company-worker switches
(company_workers / company_worker_rounds / company_worker_sleep /
company_worker_max_cycles) through the same resolution, bounds and
persistence paths; the multi-user hardening switch
(chat_rate_limit_per_min, default 30, bounds 1..600) through the same
resolution, bounds and persistence paths; and docs/SETTINGS.md staying in sync
with the registry.

Run:

    python -m pytest tests/test_settings.py -q
    python -m pytest tests/test_commands.py tests/test_service.py -q
