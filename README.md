# HELIX — organism workspace

HELIX wraps a local Qwen server with chat, a public-source research notebook, numerical solvers and an OpenAI-compatible inference API. The chat workspace keeps conversation, attachments, commands and the menu on screen. Replies stream as they are written — the model's thinking first, then the answer — and a small meter shows tokens per second and how much of the context window the conversation is using. When tools are switched on the model can search the web, read a page, recall stored memory, run the exact solvers and inspect or operate HELIX itself; each tool call and its result show inline. Open the menu for settings, saved chats, research and the other panels.

Choose **Menu → Research** to run one question or start continuous exploration. Leave the topic blank to let Qwen choose. Each cycle plans two searches, compares the retrieved excerpts and saves a cited finding and follow-up question. Continuous mode resumes after HELIX restarts and can be stopped from the same panel. Configure SearXNG with `HELIX_SEARXNG_URL`. The notebook and learned search-arm choices persist on disk. Qwen weights follow the separate adapter lifecycle.

Benchmark clients use `/v1` on the HELIX port (8092 locally, 8094 on the Spark). The `helix` model accepts the runner's transcript and tools. The `helix-research` model can also attach relevant public notebook excerpts. The same option is available in chat settings. [Benchmark setup and run commands](docs/CODING_BENCH.md)

Version 0.3 adds an exact geometry lab, packed modular filters, online integer policy weights, and bounded batch consolidation. See `GEOMETRY_RELEASE_REPORT.md` for the executed comparison and `GEOMETRY_SOURCE_AUDIT.md` for the Reimann source mapping. The previous 0.2 release ZIP and its acceptance report are preserved historical artifacts.

## Start

From this project directory in a normal PowerShell terminal:

```powershell
python -B -m qwen_learning serve
```

Open [HELIX on port 8092](http://127.0.0.1:8092/). It uses the existing model at [port 8091](http://127.0.0.1:8091/) without restarting it. Python 3.10+ and the standard library are sufficient. `Start-Learning.ps1` provides the same startup; `bash start-learning.sh` works from the project's WSL-mounted path. Keep `qwen_learning/ui.html` beside `service.py` when copying the package.

- **Chat:** automatic tool selection, optional memory recall, ordinary answers, or explicit typed jobs. Chat text is not automatically archived or trained on.
- **Organism:** bounded generations, branching, recipe DNA, ancestry, node inspection, and consolidation of verified candidates.
- **Memory:** search, explicit notes, evidence lineage, scope metadata, and forgetting.
- **Evidence:** inspect this browser session's returned receipts, export JSON, and copy the local test command.
- **Geometry lab:** open [the exact cube and modular views](http://127.0.0.1:8092/geometry). Rotate the 64-address cube, inspect projection collisions, compare mod 8/16/24, and explicitly run checked residue learning. Its blue/red tetrahedra carry actual address labels.

The lattice replays **recorded evaluation events** after a run finishes; it is not a streaming view. Node states and champions come from each event's snapshot. Idle particles are decorative, not simulated learning. Reduced-motion preferences are respected.

## Commands

Global options precede the command: `--state PATH`, `--base-url http://127.0.0.1:8091`, and `--model qwen4-35b-a3b`.

```powershell
python -B -m qwen_learning job examples/minimize.json
python -B -m qwen_learning job examples/factor.json --no-learn
python -B -m qwen_learning auto "Factor 10403 using at most 10000 evaluations and 1000 ms."
python -B -m qwen_learning solve "Minimize squared distance to 2, 7 and 8 over integers 0 to 20."
python -B -m qwen_learning organism examples/factor.json --generations 3 --branching 2 --max-nodes 16 --seed 0 --timeout-ms 5000
python -B -m qwen_learning remember "Use explicit evaluation budgets for numerical experiments."
python -B -m qwen_learning recall "evaluation budgets"
python -B -m qwen_learning forget MEMORY_ID_RETURNED_BY_RECALL
python -B -m qwen_learning status
python -B -m qwen_learning rollback
python -B -m qwen_learning geometry 10403 --moduli 8 16 24 --rotation 7
python -B -m qwen_learning geometry 10403 --run --max-positions 128
python -B -m qwen_learning batch examples/batch.json --batch-size 8
python -B -m qwen_learning tune-batches examples/tuning-training.json examples/tuning-validation.json
python -B -m qwen_learning batch examples/batch.json --batch-size auto
python -B -m qwen_learning factor 4294967297 --strategy wheel_trial
python -B -m qwen_learning frontier status
python -B -m qwen_learning frontier mersenne --exponent 2281
python -B -m qwen_learning mersenne --exponent 2281
python -B -m qwen_learning gpu-tune --suite small --repeats 3
python -B -m qwen_learning gpu-autotune --budget-s 120
python -B -m qwen_learning self-improve status
python -B -m qwen_learning self-improve cycle
python -B -m qwen_learning organism examples/factor.json --generations 3 --workers 8
python -B -m qwen_learning factor 10403 --all --workers 8 --no-baseline
python -B -m qwen_learning contribution --output state-live/contribution.json --workers 8
python -B -m qwen_learning --state state-live learn
python -B -m qwen_learning campaign 2974985406959806750341908499181016941 --arm pminus1 --state state-live/campaign-v5.json --chunks 20 --budget 1000000
python -B -m qwen_learning sweep examples/factor.json --seeds 8 --generations 4 --max-nodes 64
python -B -m qwen_learning sweep examples/factor.json --seeds 16 --swarm-workers 8
python -B -m qwen_learning nfs 549957173251
python -B -m qwen_learning batch-policy
python -B -m qwen_learning batch-rollback
python -B -m qwen_learning test-all --output runs/my-acceptance
```

Direct `job` and `organism` commands do not need model access. `auto --no-memory` disables recall; `job --strategy baseline` forces the simple installed baseline. `--explore` on `job`, `solve`, or `auto` requests explicit strategy exploration. Resume the same organism job and settings with `organism ... --resume`; restored champions are rechecked before certification.

## Chat commands

Usable by you or the model inside the chat (intercepted before any upstream call):
/clear · /compact · /learn · /policy LAYER DELTA | rollback · /brain · /status · /bench · /dataset · /goals · /act · /search · /tools · /tool KIND · /memory policy | pick ID | propose {...} · /quantum cost N | shor N [A] | lattice {...} · /prompt propose DELTA | list | baseline W JOBS | promote ID · /help.
Tool docs stay one line by default - /tools lists the catalog and /tool KIND pulls the deep dive only when a job needs it, keeping context free.

## Environment switches (all OFF by default)

Every switch below is a measured experiment: unset means the classic behavior, byte for byte.

| Env var | Door |
| --- | --- |
| HELIX_MODEL_MAX_CONTEXT_TOKENS | 1M-context budget (chat caps + neverending window) |
| HELIX_MODEL_ROUTES | Multi-model routing rules (JSON file) |
| HELIX_WEBHOOK_URLS | Sanitized webhook fan-out on receipts/goals/startup |
| HELIX_META_ROUTER_STATE | Online cost/win meta-router observation |
| HELIX_AB_EXPERIMENT | Live A/B on incoming jobs |
| HELIX_PROMPT_AB | Prompt variant A/B in the auto flow |
| HELIX_GPU_ECM | Fused batch-ECM GPU kernel (measured 3.4-7.9x Blackwell) |
| HELIX_ADAPTIVE_PARAMS + HELIX_ADAPTIVE_STATE | Failure-adaptive SIQS band parameters |
| HELIX_FRONTIER_ROOT | Optional frontier engine checkout (242-discriminant Weber ECPP, exact Mersenne Lucas-Lehmer, Rust-AVX2 SIQS); unset = honest abstention. See docs/FRONTIER_ENGINES.md |
| HELIX_FRONTIER_MAX_MERSENNE_EXPONENT | Explicit override of the Mersenne safety cap (default 300,000; hard max 2,000,000) for deliberate marathon proofs |
| HELIX_GUIDED_BUDGETS | Measured proposal-budget guidance |
| HELIX_NOTE_POLICY | Neverending note-policy pruning |
| HELIX_VISION_SOURCE_URL | The organism's camera source (observe action) |
| HELIX_MEMORY_EMBEDDINGS_URL / _MODEL / _DIMENSIONS | Neural memory embeddings provider |
| HELIX_SEARXNG_URL / HELIX_VOICE_STT_URL / HELIX_VOICE_TTS_CMD | Search / STT / TTS endpoints |
| HELIX_RATE_LIMIT_PER_MIN / _BURST | Per-token rate limits (0 disables) |
| HELIX_REMOTE_EXEC_AUTO | Unattended exec: model auto-mode requests stay auto (set to on; otherwise ask) |

## Deploy (the Spark, live)

HELIX runs under systemd on the DGX Spark (port 8094, model qwen4-35b-a3b at the full 1M context on 8091, SearXNG on 8888, whisper on 18030). The dashboard serves at:

- LAN (home Wi-Fi): http://192.168.68.63:8094/
- Tailscale (encrypted, anywhere): http://100.75.213.125:8094/

The page embeds the session token automatically - open the URL and it works, desktop or mobile. See docs/DEPLOY.md for the update cycle and the honest environment notes.

One-command updates: `bash scripts/spark_deploy.sh` on the Spark (or `./scripts/spark_deploy.ps1` from Windows) pulls, installs the systemd units when they changed (including the `helix-worker@.service` template, the `helix-company-tick.timer` and the adapter-aware model launch script), restarts `llama.service`, `helix.service` and `helix-autonomy.service`, and verifies health. Add `--model` to also reinstall and restart the model server.

## Operator terminal bridge (exec)

The harness does not run `target=ui` terminal commands itself. When the model requests one for the operator's machine (`harness_exec` with `target=ui`), the request waits in a queue until the operator-side bridge - a small stdlib-only Python process (`scripts/ui_exec_agent.py`) on the machine that should run it - picks it up, executes it there in the operator's session, and posts the exit code, stdout and stderr back. Run the bridge on this Windows box for commands in your own session; run it on the Spark only if you want Spark-side execution:

```powershell
# local harness (bridge and serve on the same machine)
python scripts/ui_exec_agent.py --url http://127.0.0.1:8092 --token SESSION_TOKEN

# Spark harness over the LAN (the Tailscale URL works too)
python scripts/ui_exec_agent.py --url http://192.168.68.63:8094 --token spark-helix-token
```

`serve` must already be running (see Start and Deploy above) and the URL must be reachable from the bridge. `SESSION_TOKEN` is the harness session token: start `serve --token ...` to choose it, or read it from the served dashboard page (`const TOKEN=...`). The bridge polls `GET /api/exec/poll?target=ui` (30 s request timeout, 3 s pause between empty polls), prints the request, runs it through the platform shell in the operator's session, and posts the result to `POST /api/exec/result`; outcomes are appended to `<state>/exec-results.jsonl` under the harness state directory (default `state/`; change it with the global `--state`). Stop the bridge with Ctrl-C.

Security model:

- Every bridge call carries the session token in the `X-Qwen-Token` header; the harness answers 403 without it. Treat the token as a password.
- ask mode is the default. The bridge prints `approve? y/N:`; anything except `y` runs nothing and reports `denied by operator` (exit code -1) back to the harness.
- `--auto` skips that prompt for ask-mode requests. It is an explicit choice for unattended operation, not a convenience: use it only when you mean to let the model's commands run unsupervised. Requests queued with `mode=auto` also run without a prompt regardless of the bridge flag; only the model's tool downgrades them (to ask) unless the serve has `HELIX_REMOTE_EXEC_AUTO=on`.
- The bridge is the consent boundary for operator-machine commands: the harness never opens a connection to the operator machine for exec requests, and a `target=ui` request does nothing until a bridge polls for it and runs it. Nothing executes while the bridge is stopped.
- Commands run with the operator account's own permissions through the platform shell (`cmd.exe` on Windows, `/bin/sh` elsewhere). ask mode is a per-command y/N gate, not a sandbox: an approved command can do anything that account can do.

Limits: the bridge serves `target=ui` only - `harness_exec` with `target=local` instead runs on the harness host through `bash -c` and never reaches the bridge. One request per poll, oldest first; queue entries older than one hour are pruned when the next request is queued, the queue is capped at 16 entries, commands are capped at 2,000 characters, each run times out after 300 s, and both output streams are capped at 32,000 characters. The results log keeps the last 64 records.

Honest gaps: the bridge prints the command line (first 120 characters) and the approval prompt but not the captured output; the posted outcome is recorded in `<state>/exec-results.jsonl`. The harness does feed the computer-use activity ledger (`qwen_learning/computer.py`): the dashboard's **computer** status row turns to `active · exec_bridge` when the bridge takes a request and back to `idle` when the result lands, and a request whose bridge dies mid-command is recorded `expired` after ten minutes rather than leaving the indicator on. The model's `harness_exec` call still returns the queued request item rather than waiting for the outcome - read `<state>/exec-results.jsonl` for the exit code and output.

## Self-extension: tools, skills, notes, dashboard

The agent can extend itself without new code. All of it is data in the state
directory (`extensions/tools.json`, `extensions/skills.json`,
`extensions/ui.json`), bounded, atomically written, and every accepted change is
appended to the policy audit trail. Details: [docs/EXTENSIONS.md](docs/EXTENSIONS.md).

- **Notes** (already existed): explicit memory notes, the chat mailbox, and
  `harness_memory_remember` / `/note`.
- **Tools**: the agent can declare tools composed from the *existing* gated
  harness calls and a strictly read-only command allowlist. They appear back to
  the model as `ext_<name>` in the harness tool schema and execute through
  exactly the same gated functions; there is no import, eval, exec or
  subprocess anywhere in the layer (a recipe cannot extend the registry, call
  itself, or mutate state). Managed with `harness_tool_define/remove/list`
  (16 tools, at most 4 steps each).
- **Skills**: named procedural text (`harness_skill_save/list/get`) mirrored into
  organism memory as an untrusted note. A skill says *how* to approach a task;
  it is context, never evidence, and is never executed.
- **Dashboard**: the agent can declare read-only panels
  (`harness_ui_panel_define/remove/list`) over allowlisted GET endpoints with a
  dotted JSON extraction path; the served UI renders them with textContent
  only (no HTML), refreshed on a bounded cadence. `GET /api/extensions` shows
  the registry summary and `GET /api/ui-extensions` feeds the dashboard.

The boundary is deliberate: the agent gets declarative composition and text,
not code. Any capability it composes is one it could already call directly, so
every existing gate, bound and audit still applies.

## Accounts, saved chats, company mode and runtime settings

**Local accounts (state-scoped, operator-managed).** The harness can run for
several local users on one machine: `python -m qwen_learning users add NAME
--role operator` creates a PBKDF2-HMAC-SHA256 account (240k iterations,
per-account salt; plaintext and hashes never appear in responses, audit events
or the UI), `users passwd` / `users delete` maintain it, and the dashboard has
a login card. A successful login issues an opaque session token (the store keeps
only its digest, 12 h TTL); the chat endpoints then save each turn to that
user's own bounded chat history, which the Chat tab can list, reopen and delete.
Passwords/chat data live under `<state>/users/`; see [docs/USERS.md](docs/USERS.md)
for the threat model (this is local attribution, not internet auth - the serve
session token still gates transport). `HELIX_MULTIUSER` (settings key
`multiuser`) turns the account requirement off; while no accounts exist the
legacy shared-token "operator" path keeps working.

Once accounts exist the page token alone no longer makes a caller an operator:
it is printed into the page, so everyone who opens the page holds it. The
server sorts each request into **operator** (everything), **member** (chat and
the read-only panels) or **signed out** (only the sign-in endpoints, except on
the machine itself, where local scripts and deploy checks keep working with the
token). People can **register** themselves when `open_registration` is on, and
**sign in by email** when an outgoing mail server is set (Settings → System →
Sign-in and email): HELIX mails a one-time link that signs them in and, for a
new address, makes an account. The first account made any way is the operator.
The split and the email flow are documented in [docs/USERS.md](docs/USERS.md),
enforced by `ServiceApp._access_denied`, and covered by
`tests/test_access_gate.py`, `tests/test_magic_link.py` and
`tests/test_chat_tools.py`.

**Named raw instances, company structure, full autonomy.** A newly created
instance is a named **raw (unlearned)** organism: POST /api/projects accepts no
name (a unique readable name like `calm-zephyr-91` is suggested and returned as
suggested_name) or an explicit one, and the agent can create/name instances with
`harness_instance_create`. When agents coordinate, the default structure is a
**company**: one boss with a bounded distributed hierarchy (`company_mode`
setting, on by default; flat peer mode when off). The boss can spawn named raw
workers, assign bounded tasks through the instance mailboxes, and tick progress
(`/api/company`, `python -m qwen_learning company ...`, harness_company_*).
The autonomy driver (`helix-autonomy.service`) is **full self-directed by
default**: each cycle the model chooses the most useful next action with the
whole harness, may delegate through the company tools, and keeps working -
`autonomy_enabled`, `autonomy_mode` (full|menu), `autonomy_cycles` (0 =
unlimited) and `autonomy_sleep` are runtime toggles. See
[docs/COMPANY.md](docs/COMPANY.md).

**Workers that actually work.** A worker-role member is not a label: each one
runs as its own supervised `helix-worker@<name>.service` process, claims at
most one assignment per cycle from its own mailbox, does bounded model +
harness-tool work, and replies to the assigner with a reply tagged
`[<assignment-id>] done: ...`; `company tick` only counts a completion when
that tagged evidence exists. The autonomy driver reconciles the systemd roster
to company.json each cycle (`scripts/company_reconcile.py`, bounded, honest on
sudo/systemd failures), and the toggles `company_workers`,
`company_worker_rounds`, `company_worker_sleep` and
`company_worker_max_cycles` bound the whole thing.

**Measured adapter lifecycle (the fine-tune loop, closed).**
The trained peft LoRA can now become a serving change through an explicit,
measured chain: convert with the pinned llama.cpp converter -> sha-pinned GGUF
registry -> stage at scale 0.0 (base behaviour; `--lora-scaled`, no output
change) -> paired live evaluation (per-request baseline scale 0.0 versus
candidate scale, calibration selects, one frozen holdout) -> PromotionGate ->
operator-run instant activation through llama.cpp's /lora-adapters -> recorded
rollback. Nothing deploys automatically and the model has no mutation tool; a
rejected gate is a recorded result that permits no activation.
`scripts/adapter_lifecycle.sh` drives it, `GET /api/adapters` and the dashboard
Adapters card are read-only, and the full contract is in
[docs/ADAPTERS.md](docs/ADAPTERS.md). Four real adapters were measured live and
all were **rejected** by the gate, so no activation was recorded: the 20-step
routing adapter tied quality (median wall-time ratio 1.027); the 80-step
response-style adapter was 2.54x faster at scale 1.0 but returned 1955 instead
of 3955 on a frozen arithmetic case (correctness-preserving scale 0.25 had no
gain); prompt-masked SFT candidates with labels on the answer only were
correct but 6% slower at lr 5e-5, and 2.54x faster with the same arithmetic
regression at lr 2e-4. That is the gate working: faster-but-wrong and
correct-but-no-gain both stay undeployed, and the server was returned to base
behaviour.

**Runtime measurement and hardening (wave 4).** The advisory tool-selection
hint can now be measured: `python -m qwen_learning tool-policy ab` runs a fixed
prompt set with the hint ON and OFF against one frozen policy snapshot, in
fresh scratch state, with the A/B's own observations suppressed, and records a
bounded comparison artifact (docs/TOOL_POLICY.md). Multi-user got per-identity
chat rate limits (token bucket, `chat_rate_limit_per_min`, 429 + Retry-After on
chat/chat-stream), a bounded sign-in audit (`GET /api/user/audit`, `users
audit`, dashboard card; no credentials stored, operator-only), and a documented
password-reset path (docs/USERS.md). Company completion evidence now advances
on its own: `helix-company-tick.timer` runs a bounded `company.tick` every five
minutes (systemd oneshot, no model/sudo) so tagged replies are observed even
when the autonomy driver restarts (docs/COMPANY.md).

**Every switch is toggleable at runtime.** A central registry
([docs/SETTINGS.md](docs/SETTINGS.md)) lists every HELIX_* switch (48 entries,
including the new company/autonomy/tool-policy/multiuser/extensions gates) with
kind, default and description. Effective value = state override
(`<state>/settings.json`) > environment > default; operator mutations are
validated, atomic, audited and applied to the running process immediately.
Surfaces: `python -m qwen_learning settings list|set|reset|toggle`,
`GET/POST /api/settings`, and the dashboard's Settings tab (members read-only).

**Learning which tools to use, and when.** The model loop now carries a learned
tool-selection policy ([docs/TOOL_POLICY.md](docs/TOOL_POLICY.md)): deterministic
prompt-intent buckets collect measured outcomes (verified/useful/error) per
(bucket, tool) with decay, and once a preference has at least four observations
and a clear margin the harness-loop system message carries one bounded hint
("measured preference for this request: ..."). It is advisory, never a gate, and
`tool_policy` / HELIX_TOOL_POLICY can turn it off. The same loop feeds real
per-candidate measurements into the self-tuning gate, so `/tune apply` now
compares values that were actually measured on verified receipts.

## What executes and learns

| Job | Installed approaches | Independent evidence |
| --- | --- | --- |
| `bounded_integer_minimization` | Enumeration; exact mean candidates | Exact bounded objective check |
| `integer_factorization` | `odd_trial`, `wheel_trial`, `fermat_wheel`, `rho_wheel`, `compact_gcd`, `compact_uniform`, `compact_weighted`, `residue_wheel`, `pminus1`, `pplus1`, `ecm`, `mpqs`, `squfof`, `siqs`, `lehman` | Product reconstruction and prime-factor checking |
| `numeric_pattern_fit` | Lagrange and Newton polynomial fits | Exact rational checks on separately supplied validation points |

Compact factor strategies use pinned, checked compact data; their eligible domain ends at 1,000,000, with an explicit exact-wheel fallback above it. The original frozen project data remains untouched. Costs include compact initialization, verification and fallback where applicable; learned routing does not automatically beat the baseline.

`integer_factorization` accepts integers of any size: there is no 32-bit input cap. Solver budgets allow up to 16,000,000 evaluations and ten-minute deadlines. The checker's exhaustive fallback walks the wheel-210 gap cycle (multiples of 2, 3, 5 and 7 can never divide what remains), the last slow certification path for unsmooth factors at/above 2^64.

The checker's last exact prover before the exhaustive fallback is the Goldwasser-Kilian ECPP downrun over the eight class-number-one curve families (the seven simplified-Weber curves with j = w^3 plus the j = 0 family for D = -3), iterating discriminants in a learned, measured order (D = -3 dominates the 65-66 bit class at 710/2000 first-hits): primes beyond the Miller-Rabin bound whose n-1 AND n+1 are both unsmooth certify in milliseconds - measured on 36893488147419104491 where BLS75, Pocklington and Morrison all fail and ECPP is the only exact certifier - and a 130-bit semiprime with that factor carries a fully verified receipt in ~15 s.

The independent checker proves primality of every factor with a hybrid that contains no probabilistic step: proven-deterministic strong Miller-Rabin (Sorenson-Webster 12-prime base set, exact below 2^64), the BLS75 Combined Theorem 1 (Brillhart-Lehmer-Selfridge 1975) when both n-1 and n+1 factor far enough (n < max(F1^2*F2/2, F1*F2^2/2) with Conditions I and II, implemented exactly as stated in the paper), exact Pocklington (n-1) and Morrison (n+1 Lucas) certificates as the single-side fallbacks, and exhaustive sieve/wheel trial division last - all under its own 16,000,000-step cap and the shared deadline. The exact wheel path inside the solver uses the same theorem to certify prime cofactors, which is what lets the v5 122-bit example return a VERIFIED receipt in ~2.4 s where it previously reported honest budget_exhausted. Runs that would exceed a budget report `budget_exhausted` honestly; an unverified answer is never accepted, and no probable-prime shortcut is used.

Every factor arm starts with a shared pattern pre-step that recognizes exact perfect powers (`n = a**k`) and factors them through their root. `pminus1` runs Pollard p-1 stage 1 with a smoothness bound derived from the remaining budget; `pplus1` runs Williams p+1 stage 1 through Chebyshev composition of Lucas V sequences with eight parameters, so p+1-smooth factors whose small primes all share a primorial are still reached; `ecm` runs Lenstra ECM stage 1 on Montgomery curves with fixed Suyama sigmas (engaging above 80 bits, where trial/rho budgets start to dominate); `mpqs` runs a hash-pinned single-polynomial quadratic sieve adapted from the Reimann factorization tree (engaging from 80 to 110 bits — it verifies 97-bit semiprimes in under a second on this machine); `siqs` adds the self-initializing multi-prime a, the single-large-prime variation, and the double-large-prime band (an lp-sieve plus the CRT one-inversion batch trick), measured to verified 136-bit receipts in ~30 s with two 69-bit factors both certified by the exact ladder; the sieve itself splits 138-bit semiprimes in ~51 s, where the bounded receipt's evaluation contract runs out inside the frozen GF(2) kernel enumeration (the honest cost wall, recorded); its sieve runs on full-precision fixed-point integer logs (2^16 scale) with a provable catch-all error band, so the quantized filter admits exactly what the real-valued sieve admits - no smooth relation can be lost to rounding, at coarse-sieve compute cost; `squfof` runs the hash-pinned Gower-Wagstaff square-forms walk — the ambiguous-form realization of the class-group 2-part — engaging from 40 to 96 bits (64-bit semiprimes in ~30 ms); `pminus1` also runs a stage-2 continuation whose bound scales with the remaining budget up to 2^27 (single large primes of p-1 up to ~134M, streamed straight from the sieve flags with batched gcds and a per-window replay that isolates one factor); `pplus1` takes a gcd after every prime power with a P^2-4 degeneracy gate... (line truncated to 2000 chars)

A GNFS project lives in `qwen_learning/nfs_scaffold.py` with the `nfs` CLI command: monic polynomial selection (f(m) = n exactly), rational/algebraic lattice log-sieving over a numpy grid, the frozen GF(2) kernel, an exact rational square root, and Montgomery's algebraic square root (quadratic-character columns make every kernel dependency an exact square; a field sqrt seeds a Newton lift whose p-adic precision doubles per step; an effective coefficient bound turns two consecutive identical reconstructions into an exactness witness). The whole pipeline is verified end to end: `nfs 549957173251` factors 8193^3 + 8193 + 1 into 2111 * 260519741 in ~2.6 s; every sieved relation is two-side smooth; every kernel dependency squares the rational product exactly. The honest scaling record: a 15-digit true semiprime (m = 50000) factors in ~1.2 s; beyond ~16 digits the 24000x1000 grid yields too few smooth relations and the pipeline abstains honestly. Lattice sieving with special-q, block Lanczos, and parameter optimization are explicitly not implemented.

## Contribution learning and campaigns

`constants-study` sweeps every sweepable tuning constant (Fermat probe cap, rho batch size, p-1 B1 divisor and stage-2 gcd window, ECM curve cap) over a deterministic corpus, Fibonacci/golden-ratio candidates included, and reports measured winners; defaults only change on a real margin. The last study adopted rho batch 64 (5.2% fewer evaluations than 128) and p-1 B1 divisor 8 (26% fewer), kept fermat 64 and ECM 8, and recorded that every Fibonacci candidate lost to the small defaults on this machine - the golden-ratio hypothesis is tested, never asserted. Hash-pinned vendor constants stay frozen by contract.

`contribution` measures when each strategy wins: every registered arm runs through the normal verified dispatch on a deterministic corpus (small factors, perfect powers, Fermat-close pairs, p-1/p+1-smooth semiprimes, generic semiprimes from 16 to 80 bits) and the report attributes each verified win to its strategy, per bucket of runtime-detectable features (bit length, perfect-power form, Fermat closeness). On the reference machine the full study takes about a minute: fermat_wheel leads with 7/28 wins, wheel_trial and pminus1 take 5 each, compact_gcd 4, rho_wheel and pplus1 2 each; ecm, mpqs and siqs win zero cases on this corpus because their niches (80+ bits with matching structure) sit outside it - the table records that honestly instead of inventing wins. The report also writes a priors map (bucket -> winning strategy); organism --priors REPORT reorders the unseen-strategy preference toward the measured winner for the current job bucket, factor --all --router REPORT orders the parallel arm batch by the same learned table (every row still carries its own verified receipt), and organism --episode-priors makes the organism self-improving: every verified node counts as a measured win for its bucket, the counts persist (bounded, least-won entries drop first), and later episodes prefer the strategies the organism itself has verified winning - merged under the study priors, so experience refines measurement but never overrides a receipt. Priors and routes are ordering hints only: they never bypass receipts, budgets, or the exact checker. Re-run the study after any arm change - the router is only as honest as its last measurement. See WILD_IDEAS.md for the full campaign record: what was thrown, what stuck, what is parked, and what was rejected with reasons.

`omni JOB.json` is the single coherent learner harness - one invocation runs every layer: measured constants, measured strategy contributions, evolved chains, organism episodes with episode priors, the gene policy, the meta weight rebalance, and the int8-quantized copy of the four combo weights (decision-invariance gated: it refuses to write when any stored bucket's ordering would flip). It writes `combo-policy.json` (the merged policy the next omni/combo run seeds from, `/brain` shows, and the `/policy` weight gate persists into), plus two report artifacts: a `brain.json` aggregate and the `combo-policy.json.int8.json` sibling. Nothing loads `brain.json` or the int8 artifact to choose a strategy or a weight, so those two are reports rather than a weight store the organism, router or chains consume: the router is fitted in the same run from the contribution report, chains persist in `chains.json` (read by `export-dataset`), and the combo policy only orders the organism's own exploration inside omni/combo runs. The model hook records only whether weight writes are enabled in the report; `omni` itself proposes no weight change - the proposal door is `/policy` and `POST /api/policy`, and it goes through the verified weight gate. `tiered_compact` is the 16th registered arm: the round6 zero-Huffman constant-depth engine (1-byte SPF + 101^3 > 10^6 prime isolator) vendored and hash-pinned, measured by the study alongside every other arm.

A sixth tool kind, `sat`, solves bounded CNF instances with a deterministic budget-ticked DPLL (unit propagation, pure literals, most-occurring branching) and re-checks every returned assignment against every clause independently. The smoothness scheduler computes Dickman's rho exactly and can drive the SIQS band parameters from real smoothness probabilities (adopted only if the constants study measures it better than the fixed bands).

A fifth tool kind, `partial_factor`, is Coppersmith's shortcut: factor n exactly when a factor lies within n^(1/4) of a supplied guess - the informed-guess-to-proof bridge (the lattice path plus a nearest-first exact scan, accepted only when the recovered factor divides n exactly). The served model's learned pattern guesses become exact factors through it.

A fourth tool kind, `inverse_tower`, recovers the exact corner pairs matching partial 4-strand parity observations through the bit-sliced tower (homonculus Theorems A-H: pairwise submask deduction, either_one/eq_mask/neq_mask locking, Mobius inversion) - the n = 64 case (18.4 quintillion states) resolves in milliseconds inside the normal verified receipts, with every returned pair re-evaluated independently.

`combo JOB.json` is the giant combo learner that merges every learning layer into one policy: L1 measured constants (adopted globally by the constants study), L2 measured strategy contributions (per-bucket winner orders), L3 the organism's own verified episode wins, L4 the authenticated gene policy, and L5 evolved chains - the combo breeds pipelines of arms (which methods, in what order, with what budget split, up to four stages) through crossover and mutation over generations, every stage dispatched through the normal verified receipts, and the champion chain's first stage joins the policy as the chain layer. A meta-layer counts which layer predicted verified winners, decays old hits, and rebalances the merge weights by water-filling (every layer keeps a minimum share, none is ever silenced). Each combo run re-measures both studies, runs organism episodes under the current merged policy with episode-priors recording, updates the hit counters from verified receipts only, and persists combo-policy.json; the next run starts from the rebalanced weights. The policy only orders attempts - receipts, budgets and the exact checker remain the gate for everything. The geometry lab stays untouched and verified by its own tests.

`campaign` keeps a sealed, chunk-advanceable state for a fixed classical attack (Pollard p-1 stage 1+2 with B2 up to 2^27, or Brent rho), so progress survives budget exhaustion instead of being discarded - the build-up-digit-by-digit mode. Every state is sha256-chained, re-validated before use, metered per operation class (sieve/modexp/modmul/gcd), and every reported divisor is re-verified by exact division. Five 1M-evaluation chunks split 2974985406959806750341908499181016941 this way (the last chunk of stage 2 caught q = 2053342588621326463). Campaigns change no asymptotic bound: on a random 2048-bit semiprime the same campaign exhausts its window honestly and reports no factor.

The harness serves a self-contained HTTP API with a minimalist dashboard at http://127.0.0.1:8092/ (or any host with `serve --host 0.0.0.0 --token T` for remote nodes like the Spark): status, exact job runs, organism episodes, chat, memory, and the geometry lab, all behind the session token. `bench --url http://HOST:8092 --token T` measures honest latency/throughput (measured live: ~211 health req/s, ~168 factor req/s with serialization counted), and `export-dataset` writes the verified learning records as fine-tuning-ready JSONL - the same informed-guess-to-proof loop applied to improving the LLM itself. See API.md.

Speed: trial division strips all primes below 24 with one gcd and recomputes its square root only on each split; an optional GMP backend (`pip install gmpy2`) accelerates the modulo work for large inputs, with identical results when it is absent; budget deadlines are sampled every 64 steps instead of on every tick. Measured on this machine: 2048-bit wheel scans ~15x faster, rho ~5x, p-1 ~6x. Organism episodes can additionally evaluate independent nodes through a local process pool (`--workers N`, 1-32): receipts, logical results and checkpoints are identical to the serial path, and a broken pool degrades to serial with an explicit fallback note.

A model-proposed numeric pattern must exactly match one user-supplied JSON job or JSON problem containing `training`, `validation`, `predict_x` and `max_degree`. Missing or changed evidence returns `needs_data` without execution, learning, or receipt persistence. A full job also binds its budget and verifier. Pattern fits certify supplied finite observations, not a universal law or reliable extrapolation.

Verified tasks can trigger one additional bounded challenger. Alternatives rotate rather than repeatedly testing the first one. The learner authenticates and rechecks receipts, requires distinct comparison evidence, preserves a deterministic baseline, and retains rollback history. Heterogeneous strategies use measured-cost admission; matching work units can use work comparisons. A faster solver does not establish faster full workflow execution.

Admitted strategies normally skip baseline replay between audits. Audit slots are reserved persistently in blocks; each new learner instance audits its first learning request, and reservations may leave gaps. The request counter is a reservation identifier, not a completed-task count. Processing timing excludes final receipt persistence; the evaluation harness measures caller wall time separately.

## DNA, generations and consolidation

`batch` accepts a JSON list of up to 128 typed jobs. Verified updates remain visible within each block; policy, memory and receipts are flushed synchronously at the block boundary. Default blocks contain eight jobs. Each job retains its original limits and verification. A crash can lose the current uncommitted block; prepared receipts make partial commits explicit. `batch --phase holdout` executes without updating policy, memory or schedules.

`tune-batches` measures a bounded set of consolidation sizes on caller-provided calibration jobs. It locks one candidate before comparing it with the baseline on separate validation jobs. These private measurement runs exercise learning writes, then discard the derived policy and memory; only a checked batch-size setting can be retained. Automatic batch execution uses the admitted setting or falls back to eight. Tuning cost and estimated break-even volume remain visible. Runtime tuning changes consolidation, never verification rules or per-job budgets.

The geometry lab separates three different constructions: original tower angle sums, raw factor-residue pairs, and Fermat center filters. Native Reimann wheel motion is an arithmetic 64-cycle; the 24 rigid cube rotations are display symmetries and do not authorize factor pruning. Mod 8 and 16 share information. Combining mod 16 with mod 24 uses period 48. The executable residue engine also supports mod 32/48/64/96, with combined periods bounded by 192.

`residue_wheel` is available to normal arm selection and organism strategy genes. It uses a fixed mod 16/24 filter, a 64-position Fermat search window, and exact wheel fallback. Its bounded cache stores only public residue masks. The geometry lab's separate online controller learns which of eleven fixed views to use; its real signed-int16 weights update from authenticated timings and can change subsequent choices. It requires matched versions, search bounds, cache modes and deadlines, and never trains on reserved evaluation inputs. These are harness policy weights; Qwen tensors are unchanged. Inspecting or rotating a view performs no learning or factor search.

Recipe DNA version 2 packs four bytes: **version, strategy ID, mutation rate, exploration rate**. Its 16 A/C/G/T letters represent 32 bits at two bits per letter; a packed representation uses four bytes, while the readable text uses more. This is an exact encoding, not arbitrary-text compression or an information multiplier. The episode's random seed is separate from the recipe.

The strategy gene selects an installed arm. Mutation and exploration genes control offspring generation and can undergo bounded edits. They cannot rewrite the objective, verifier, registry or resource limits. Exploration retains a nonzero floor. Chat dispatch and organism episodes share the same authenticated strategy-admission store, so an admitted strategy can seed either path and rollback applies to both. Superiority of inherited mutation/exploration rates has not been demonstrated.

Episodes have at most twelve generations, branching six, and 256 nodes. Equivalent deterministic strategies are evaluated once per episode; duplicate descendants gain no new evidence. Offspring slots are distributed round-robin across verified survivors so late survivors are not starved, exploration prefers strategies never dispatched this episode, and a parent whose offspring all failed receives a recorded exploration boost — an executable heuristic whose superiority over fixed rates is not established. Champion and observed rankings use deterministic verified solver work first with wall time only as a tiebreak, so episode results no longer depend on timing noise. Consolidation ranks freshly verified candidates, retains lineage, and checkpoints the run. Resume revalidates saved evidence. An episode's fastest observed candidate is not automatically a globally promoted policy or native model adapter.

The dyadic encoding and structural operations have bounded exact checks. They do not establish a bridge from the `Reimann` arithmetic work to arbitrary factorization, a complexity result, or a performance proof. Factor-pair DNA encodes the declared pair; other solution identities can be hashes rather than reversible answer encodings.

## Memory and forgetting

SQLite stores explicit notes and authenticated task evidence, scoped by namespace and model. The default vectors use deterministic **lexical feature hashing**, not neural semantic embeddings. A local embedding provider can be supplied separately. Retrieved material is always untrusted historical context and cannot supply the current task's missing validation observations.

Verified evidence has a four-epoch half-life in retrieval weighting, not a four-epoch deletion deadline. A shared persistent clock advances on actual learning tasks or consolidation; searching or writing a note is not a new verification. Evidence deduplication and retained lineage prevent repeated recall, forgetting and reinsertion from making old evidence newly verified. Notes remain distinguishable from checked skills.

Normal chats are not an automatic memory archive. Use **Save as note**, the Memory panel, or `remember` to retain text deliberately. Forgetting a visible entry does not erase the evidence-age protections used against rejuvenation.

## Native router and GPU experiments

Native tooling stages bounded rank-one, router-only GGUF LoRA files using tensor dimensions read from the original GGUF headers. It does not edit the base, enable adapters, or treat changed expert selection as improved ability. Supply every original shard:

```powershell
python -B -m qwen_learning router-inspect SHARD1.gguf SHARD2.gguf
python -B -m qwen_learning router-stage SHARD1.gguf SHARD2.gguf --output candidates --step-norm 0.01
python -B -m qwen_learning router-check candidates/CANDIDATE_ID/manifest.json
python -B -m qwen_learning preflight
python -B -m qwen_learning.benchmark run --mode stock --sample-power --output runs/stock.json
python -B -m qwen_learning.benchmark run --mode draft-mtp --sample-power --output runs/mtp.json
python -B -m qwen_learning.benchmark compare runs/stock.json runs/mtp.json --output runs/comparison.json
```

The two benchmark modes must actually be staged separately; the CLI mode is a label, not a server reconfiguration. Check installed `llama-server --help`, launch logs, model compatibility and available memory first. Current upstream documents `--spec-type draft-mtp`; installed-version support remains a local check. The benchmark never starts or stops a model. First-request timing is not cold checkpoint-load time, and sampled GPU energy includes other GPU use during observed intervals.

For an already preloaded compatible adapter, an explicit frozen scale experiment is available:

```powershell
python -B -m qwen_learning.adapter_trial evaluate --adapter-id 0 --experiment-label router-stock-001 --decoding-mode stock --output runs/native-trial.json
```

Use the server's actual adapter ID. A new file needs staged loading or a planned restart; per-request scale changes do not hot-load files. Confirm checkpoint identity, actual gate attachment, CUDA off/on/off restoration on identical fresh sequences, and held-out quality/cost retention before activation. `router.analyze_routing_probe()` reports membership and mixture-weight changes separately. Candidate header identity is explicitly not a full checkpoint hash; old Qwen2.5 adapters are incompatible with this Qwen4 base.

**A real LoRA run has now completed** on the Spark (see [docs/FINETUNE_PLAN.md](docs/FINETUNE_PLAN.md)): 20/20 steps on the verified dataset, train_loss 5.812, eval_loss 3.729, 1.02M trainable params, the adapter saved to `~/helix/finetune-out/adapter_model.safetensors`, peak process RSS 4.8 GiB. The enabling fix was a targeted loader patch (`scripts/ngram_loader.py`): stream the fused PLE n-gram embedding straight to the GPU, disable transformers' throw-away warmup allocation, and force the safetensors reader to `pread` because the mmap backend accounted checkpoint pages as host anonymous memory while the GPU copy grew. That adapter is now converted (pinned llama.cpp converter, a 2,051,360-byte f16
GGUF), sha-pinned in the adapter registry, staged at scale 0.0 and measured live
with the paired frozen-suite protocol: equal quality and a median wall-time
ratio of 1.027, so the PromotionGate **rejected** it and no activation was
recorded. A second, response-style adapter trained on 96 exact Python-computed
direct-answer records (80 steps, train_loss 7.981, eval_loss 7.635) was also
measured: 2.54x faster at scale 1.0 but it failed a frozen exact-answer case;
at scale 0.25 every answer was preserved but there was no cost gain - both
rejected. The serving model is unchanged, which is the gate working as
intended. The conversion -> staged evaluation -> gate -> instant
activation/rollback chain itself is implemented, operator-run and documented
in [docs/ADAPTERS.md](docs/ADAPTERS.md).

## Validation and current limits

The current execution session was denied WSL access (`Wsl/E_ACCESSDENIED`) and localhost model access (`WinError 10013`). **No attachment to the running GPU model, GPU speedup, or trained native router improvement is claimed.** The DGX Spark now runs the harness live (see Deploy above); the old launch scripts were superseded by the systemd units (`llama.service`, `helix.service`, `helix-autonomy.service`) and the versioned `deploy/serve-1m-vision.sh`.

See [LIVE_ACCEPTANCE.md](LIVE_ACCEPTANCE.md) for the final executed checks, measurements, skipped live probes and remaining limitations; the raw artifacts it cites live under a local, git-ignored `runs/` directory, so they are not part of the checkout. The older README linked HARNESS_REPORT.md and runs/acceptance/report.json - neither file exists here. The `test-all` example probes the reachable Qwen endpoint; add `--offline` only to intentionally skip model/GPU checks. Use a fresh output directory on every run: evaluation creates isolated learner/routing states inside it and refuses an existing directory. Optional `--probe`, `--adapter-id` and `--decoding-mode` supply explicit runtime evidence. Full test discovery is `python -B -m unittest discover -s tests -v`.

Arms execute installed code under strict schemas; they do not run generated shell commands, arbitrary programs or network operations. Candidate, baseline, checker, challenger, memory and persistence costs have distinct scopes. Saved JSON success flags cannot authenticate a training receipt in a new process. Frozen replay is a finite test, not a universal guarantee. The UI binds loopback with Host/Origin and session-token checks and has no shell-execution control; terminal requests for the operator's machine wait for the operator-run bridge (see Operator terminal bridge above).

## Sources and design lineage

The starting requirements are in [Qwen4-Routing-and-Arms-Handoff.md](https://chatgpt.com/library?file_id=libfile_fde3_f-ab2dfe2a973c819193d2c10419f9fca6_c754b6b7374c8191bd506241562ebfd1&account_id=personal). Existing `organism_unified` and Homunculus work informed verification and retention; their incompatible tensors were not imported.

[Hermes Agent](https://github.com/NousResearch/hermes-agent) and its [memory documentation](https://github.com/NousResearch/hermes-agent/blob/main/website/docs/user-guide/features/memory.md) are independent design inspiration, not a claim that HELIX embeds Hermes or reproduces its capabilities.

Primary runtime references: [llama.cpp adapter loader](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-adapter.cpp), [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), and [speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md). Pinned b12994 source was unavailable during the initial inspection; validate the installed runtime rather than assuming current upstream behavior.