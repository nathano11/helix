# Company mode, raw workers, and self-directed autonomy

This document describes three connected wave-2 pieces:

1. named **raw instances** (fresh blank harness instances that can be named by
   the operator, by an agent, or automatically);
2. **company mode** - the default coordination structure when agents work
   together: a boss plus a small distributed hierarchy of workers, togglable
   off into flat peer mode;
3. the **self-directed autonomy driver** (`scripts/night_autonomy.py`), where
   the model decides what to work on and for how long, still inside every
   existing gate.

Everything below is the current code, not a plan. The honest limits are
listed explicitly at the end.

---

## 1. Raw instances and their names

A *raw* instance is a brand-new blank organism: its own state directory with
its own learner, memory, chat context and tuning store. Nothing is shared with
the instance that created it.

### Naming rules

* Explicit names must match `^[a-z][a-z0-9-]{1,31}$` (2-32 chars: lowercase
  letters, digits, dashes). `helix` is reserved for the builtin.
* Names are optional. `instances.create_instance()` with no name generates a
  readable, unique `adjective-noun-NN` name such as `amber-fox-07`. The
  generator retries a bounded number of random draws, then performs one
  deterministic sweep of the finite name space; a `ValueError` means the space
  really is exhausted (honest failure, never a duplicate).
* `instances.name_suggestion(existing=None)` exposes the same generator for the
  operator UI/CLI: it returns a currently unused name without registering
  anything, and accepts a list of names or registry entries.
* New entries record `raw` (True for a freshly created blank instance),
  `parent` (optional creating/parent instance name), `tier` (optional 0-9
  hierarchy depth), `created_by` (e.g. `operator`, `agent`), and
  `created_at`. Old registry files without those keys keep working: every
  reader only uses `.get()`, and a missing `raw` marker reads as False
  (unmarked, not "unlearned" in a stronger sense than the file proves).

The registry is `instances-dir/instances.json` (override the directory with
`HELIX_INSTANCES_ROOT`). Writes are atomic; nothing ever deletes instance state
files - `delete_instance` drops only the registry entry.

Existing policy behavior is unchanged: `allowed_path`, `needs_approval`,
`verdict` and the folder-scope canonical-path checks are exactly as before.

---

## 2. Company mode

### The default structure

When agents coordinate, the default structure is a **company**: one boss
(`helix` by default) with a small distributed hierarchy below it. Each
hierarchy member is a named raw instance, so a worker's learning is its own.

| Piece | Meaning |
| --- | --- |
| boss | `helix` (the builtin, resolved to the boot state dir) or a registered instance |
| lead | internal-node member created by `configure` at a non-terminal tier |
| worker | leaf member; `spawn_worker` always creates a worker |
| tier | depth below the boss: boss 0, then 1..3 |
| flat | peers with no boss contract |

Persisted state lives in `<state_dir>/company.json` (atomic writes):

```json
{
  "version": 1,
  "mode": "company",
  "boss": "helix",
  "members": [
    {"instance": "helix", "tier": 0, "parent": null, "role": "boss",
     "created_at": 1796580000, "raw": false},
    {"instance": "quiet-island-78", "tier": 1, "parent": "helix",
     "role": "worker", "created_at": 1796580100, "raw": true}
  ],
  "assignments": [
    {"id": "f7867789917d4b8a", "from": "helix", "to": "quiet-island-78",
     "task": "factor 10403", "at": 1796580200, "status": "assigned",
     "message_id": "...", "inbox": ".../instances/quiet-island-78-state"}
  ],
  "updated_at": 1796580200
}
```

### Toggles and precedence

The settings registry (`qwen_learning/settings.py`) owns the switch
`company_mode` (env `HELIX_COMPANY_MODE`), default **on**.

`company.mode(state_dir)` resolves in this order:

1. `settings.enabled("company_mode", state_dir)` is consulted **first**. Off
   forces the effective mode to `flat`, whatever is persisted.
2. On defers to the persisted mode in `company.json` (`company` by default,
   or `flat` if the operator called `set_mode`).

Flipping the switch deletes nothing: the roster and assignments stay on disk
and become effective again when the switch returns. Empty/missing state is an
honest one-member company (the boss seat); a corrupt state file reads as
"corrupt, effective company" and `configure` is the explicit repair path.

### API (library, CLI, HTTP, harness tools)

`qwen_learning/company.py` is the implementation; the CLI is
`python -m qwen_learning.company --state <dir> status|tick|mode|set-mode|configure|spawn|assign`.
The same functions drive the `/api/company` endpoint and the model-facing
`harness_company_*` / `harness_instance_*` tools (those appear only when
harness tool rounds are armed; see the harness-tools gate).

```python
company.mode(state_dir)                         -> "company" | "flat"
company.set_mode(state_dir, "flat", actor="operator")
company.configure(state_dir, boss="helix", tiers=2, fanout=2, actor="operator")
company.spawn_worker(state_dir, name=None, parent=None, tier=None, actor="agent")
company.assign(state_dir, to="worker-name", task="...", from_instance=None, actor="agent")
company.tick(state_dir)
company.status(state_dir)
```

Bounds, enforced with plain `ValueError`s:

* `configure`: `tiers` 1-3, `fanout` 1-4, at most **8 members total**
  (boss included). When the ideal plan is larger it is truncated honestly and
  the result reports `truncated: true`; the parameters themselves are never
  silently clamped. Configure **replaces the roster and clears assignments**
  (existing instances are only un-membered, never deleted) and reports
  `assignments_cleared`.
* `spawn_worker`: the parent must already be a member; `tier` must be 1-3 and
  deeper than the parent; the company refuses beyond 8 members. The new name
  is auto-generated when omitted; duplicates are refused. The instance entry
  and the member record both say `raw: true`.
* `assign`: the target must be a member, `task` is 1-500 characters, and the
  message is delivered through `qwen_learning.mailbox.send_message` to the
  target instance's own inbox. Assignments are capped at 64 (newest kept).
* `tick`: bounded, best-effort, **never raises**. Delivery evidence is the
  assignment's message id still present in the target inbox. Completion
  evidence is a reply message addressed to the assigning member and tagged
  with the assignment id in brackets, e.g.
  `[f7867789917d4b8a] done: verified 101 * 103`; the reply snippet (200 chars)
  is stored and the transition is audited.
* `status`: full read-only, JSON-safe snapshot (effective and stored mode,
  boss, members with state dirs and raw markers, assignments, hierarchy depth).
  It never writes, and a corrupt file is reported as `corrupt: true` instead
  of raising.

Audit events (`policy-audit.jsonl`, via `qwen_learning/audit.py`):
`company_mode_changed`, `company_configured`, `company_member_added`,
`company_task_assigned`, `company_assignment_completed`. The audit append is
itself failure-tolerant (it can never break a mutation), which is the same
honest-log property the rest of the harness uses.

### Flat mode is a policy toggle, not a delete

When the effective mode is `flat`: the autonomy prompt stops carrying the
boss contract and `status` reports `mode: "flat"` (peers). The company API and
the persisted roster keep existing - an explicit operator/agent call can still
spawn or assign, and nothing is destroyed. That is deliberate: a toggle that
silently deleted a hierarchy would be worse than an explicit one.

---

## 3. Self-directed autonomy driver

`scripts/night_autonomy.py` runs the live model through the ordinary
`Workflow.run_auto` path, one cycle at a time. Settings are re-read **every
cycle**; the module lazily imports `qwen_learning.settings` and calls
`apply_to_environ(state_dir)` first when that API exists. If the module is
missing, the `HELIX_*` environment variables and then the defaults govern.

| Switch (env) | Default | Behavior |
| --- | --- | --- |
| `autonomy_enabled` (`HELIX_AUTONOMY_ENABLED`) | on | off logs `{"paused": true}` and sleeps 30s - **no model calls** |
| `autonomy_mode` (`HELIX_AUTONOMY_MODE`) | `full` | `full` = self-directed; `menu` = the old rotating bounded-task menu |
| `autonomy_cycles` (`HELIX_AUTONOMY_CYCLES`) | 0 | 0 = unlimited, run until stopped; N > 0 runs N cycles |
| `autonomy_sleep` (`HELIX_AUTONOMY_SLEEP`) | 180 | seconds between cycles, bounded 10..3600 |
| `company_mode` (`HELIX_COMPANY_MODE`) | on | adds the company contract to the prompt |

CLI overrides `--cycles` / `--sleep` exist for operators, but the settings
remain the source of truth for every cycle. Default invocation:

```
python scripts/night_autonomy.py --state ~/helix-state --base-url http://127.0.0.1:8091 --model qwen4-35b-a3b
```

### Full mode prompt

The model is told, in these words: *decide the most useful next action*, *call
the tools you need*, *keep working autonomously*, *do not ask the human*, and
*never fabricate* a tool result, measurement, verification or document. It is
reminded that the whole harness is available - long-term goals, organism
memory, web search, the factorization band, self-tuning proposals and
applications, grading, the quantum wing, company/instances coordination,
skills, declared tools, extensions, and the docs - and that if a needed tool
is not in its tool list it should say so and pick another action instead of
inventing a result.

When `company_mode` is on the prompt appends the company contract: *you are
the boss of a small distributed hierarchy; when delegation helps use the
instance/company harness tools to spawn workers and assign bounded tasks;
workers are named raw instances* that each learn only from their own verified
receipts. Keep the company bounded and never claim a worker finished something
it did not report.

### Menu mode

`autonomy_mode = "menu"` keeps the previous behavior: a rotating list of
bounded tasks (one tuning knob, one factorization, one search, one camera
frame, one memory proposal, one quantum estimate, one goal, one memory
search), each with "call the relevant harness tool FIRST, then answer from its
result".

### The honest log

Every cycle appends one JSON line to `<state_dir>/night-autonomy.jsonl`:

```json
{"at": 1796580000, "cycle": 1, "mode": "full", "status": "answered",
 "prompt": "...", "answer": "excerpt (2000 chars max)",
 "harness_rounds": [{"tool": "harness_search", "result": "..."}],
 "receipt_status": "verified", "company_action": true,
 "company_actions": ["harness_company_assign"]}
```

`harness_rounds` is the bounded list the workflow actually reports (at most 8
rounds; oversized results are stored truncated), `receipt_status` comes from
the workflow receipt, and `company_action` is true only when a tool whose name
mentions company/instance/project actually ran - never an aspiration. Errors
are logged as `{"status": "error", "error": "..."}` and the next cycle
continues; one bad cycle never kills the driver. Paused cycles log
`{"paused": true}` with no model call.

---

## 4. Handoff: boss, lead, worker

Intended workflow:

1. **Boss** (the operator-facing instance, `helix` by default) calls
   `configure(tiers, fanout)` to lay out a bounded plan, or spawns individual
   workers on demand.
2. **Lead** instances are the internal nodes created by `configure` at
   non-terminal tiers; they can receive more workers
   (`spawn_worker(parent=...)`) until the 8-member cap.
3. **Worker** instances are leaves (and every explicitly spawned instance).
   The boss (or any member) uses `assign(to=worker, task="...")` to put a
   bounded task in the worker's own mailbox.
4. The worker instance's own harness reads the message
   (`mailbox.read_messages(worker_state_dir, to_instance=worker)`), does the
   work under the normal gates, and replies with a mailbox message addressed
   to the assigning member whose text starts with `[<assignment-id>]`. The
   `qwen_learning.worker` driver (section 5, supervised by
   `deploy/helix-worker@.service`) does exactly this for a real worker
   process.
5. Anyone (usually the boss or the dashboard) calls `tick(state_dir)` to record
   delivery/completion evidence, and `status(state_dir)` for the full picture.

The mailbox lives per instance state directory: the assignment message is
written into the **worker's** state dir, and the reply is written wherever the
worker's harness runs (tick scans the company dir and every member state dir,
bounded). Nothing in `company.py` starts a worker's model loop by itself: the
worker driver process does that, and the autonomy driver's reconcile step
keeps one supervised worker unit alive per roster member (section 5).

---

## 5. Workers that work

Wave-2 workers are no longer a convention: a worker is a real supervised
process that claims assignments from its own mailbox, does bounded model work
with the harness control tools, and replies with the tagged evidence the
company already observed. The pieces:

```
company.assign(to=worker, task="...")          # boss writes the assignment
        |
        v
python -m qwen_learning.worker --loop          # one process per worker
  company.claim_work()  -> assignment "claimed" (oldest first, one per cycle)
  bounded model + harness-tools loop (1..12 rounds, default 4)
  mailbox reply to the assigner: "[<id>] done: <summary>"
  company.complete_assignment()  -> "completed" ONLY with that evidence
        |
        v
company.tick() / company.status()              # observes the same mailbox
```

### systemd supervision

`deploy/helix-worker@.service` is a template unit: `%i` is the worker's
instance name, so `helix-worker@quiet-island-78.service` runs
`python -m qwen_learning.worker --state ~/helix-state --instance
quiet-island-78 --loop` against the shared company state. It restarts on
failure (`Restart=always`, `RestartSec=5`) and the driver's loop sleeps
`company_worker_sleep` seconds (5..3600, default 30) between mailbox checks.
It is deliberately **not** enabled by the deploy script: the roster decides
which workers exist, and the reconcile step starts/stops units to match.

### Claim -> bounded work -> tagged reply -> completion

The library surface (in `qwen_learning/company.py`, JSON-safe and bounded):

* `claim_work(state_dir, instance, limit=1)` - takes the oldest
  `assigned` assignments for that member, marks them `claimed` with
  `claimed_at`, marks their messages read (a missing inbox is tolerated) and
  audits `company_assignment_claimed`.
* `complete_assignment(state_dir, assignment_id, instance, summary=..., actor=...)`
  - requires the assignment to belong to `instance` and to be
  `assigned`/`claimed`, and **refuses without mailbox evidence**: a message
  addressed to the assigning member whose text contains
  `[<assignment-id>]`. It stores `completed`/`completed_at`, a bounded
  `reply` snippet, audits `company_assignment_completed`, and returns the
  stored assignment. No evidence means `ValueError`, never a fabricated
  completion.
* `release_claim(state_dir, assignment_id, instance)` - returns a claimed
  assignment to `assigned` so the next cycle can retry it (audited
  `company_assignment_released`). A worker that stops or whose model is
  unavailable always releases its claim; stale claims older than the TTL are
  also released at the start of a cycle, so a killed process cannot strand
  work forever.
* `worker_status(state_dir, instance=None)` - read-only snapshot: member
  role/tier/parent, resolved state dir, assignment counts and up to eight
  pending assignment briefs. Corrupt state reports `corrupt: true`, never
  raises.
* `worker_members(state_dir)` / `desired_worker_units(state_dir)` - the
  worker-role roster with resolved state dirs, and the sorted
  `helix-worker@<name>.service` desired-unit list (names validated against
  the mailbox name rule, so a hostile state file cannot inject a unit).

Persisted worker evidence is `<state>/workers/<instance>/actions.jsonl`: one
bounded JSON line per claim/outcome (model unavailable, incomplete, completed,
reply failed, stale claim released), atomically rewritten and capped at the
newest 512 lines. The model's prompt and full answer are never stored there -
only a bounded completion summary is (that summary is also what the assigner
receives).

### Reconcile each autonomy cycle

After every cycle, `scripts/night_autonomy.py` runs a bounded reconcile step
(subprocess, hard 30s timeout, no shell). It computes the desired worker units
from the roster, observes reality with `systemctl list-units` /
`systemctl is-active` (5s bounds), and starts/stops only the delta through
`sudo -n systemctl start|stop <unit>` (10s bounds, captured output). The
per-cycle log gains a small `company_workers` field:

```json
"company_workers": {"ok": true, "skipped": false, "dry_run": false,
                    "desired": 2, "active": 1, "started": 1, "stopped": 0,
                    "errors": 0}
```

Reconcile is skipped (with an honest reason) while the autonomy driver is
paused, when `company_mode` is off, or when `company_workers` is off. A
denied sudo, a missing unit or a missing systemctl becomes an error count plus
an `error_sample`, and the cycle continues - reconcile can never raise or
change the model cycle's own status.

`scripts/company_reconcile.py --state DIR [--dry-run] [--json]` is the same
logic for operators: it always prints one JSON summary
`{desired, active, started, stopped, errors, dry_run, ok}`, never raises,
and `--dry-run` only plans. `--dry-run`'s `started`/`stopped` are the
planned actions, not claims that they happened.

### The company tick timer (systemd)

Mailbox evidence must keep being collected even when no model cycle runs. The
autonomy driver ticks once per cycle (section 3), but tick is also a standalone
bounded oneshot:

* `deploy/helix-company-tick.service` - `Type=oneshot`, `User=nollspark`,
  `WorkingDirectory=/home/nollspark/helix`, `TimeoutStartSec=30`. It runs
  `python -B scripts/company_tick.py --state /home/nollspark/helix-state
  --json` over the shared company state. No sudo, no systemctl, no model
  calls, no network; one bounded `company.tick()` (at most 8 member state
  dirs and 20 messages per inbox read) and one atomic save only when a
  transition was actually observed.
* `deploy/helix-company-tick.timer` - `OnCalendar=*:0/5` (every five
  minutes), `AccuracySec=30s`, `Persistent=true` (one catch-up tick after a
  reboot/downtime), `WantedBy=timers.target`. Only the timer is enabled; the
  oneshot service has no `[Install]` section and is never enabled
  directly. The timer's next tick is the retry, so the service does not
  restart-loop on failure.
* `scripts/spark_deploy.sh` installs both units (daemon-reload when they
  changed), enables and (re)starts `helix-company-tick.timer`, and lists the
  timer in its verification output. It never enables the oneshot service and
  never auto-starts company worker instances.
* The wrapper `scripts/company_tick.py` always exits 0 and prints exactly one
  JSON summary. `company_mode` or `company_workers` off is not an error: it
  prints `{skipped: true, reason: "company_mode off" | "company_workers
  off"}` and does nothing, so a disabled feature cannot fill the journal with
  failed units. A corrupt company file is reported as `corrupt: true` (with
  exit 0); an unexpected failure is reported as `ok: false` plus a bounded
  error. The second tick over unchanged mailboxes reports `updated: 0`.

```
# one bounded tick by hand (same code the timer runs)
python scripts/company_tick.py --state ~/helix-state --json

# timer inspection
systemctl list-timers helix-company-tick.timer
journalctl -u helix-company-tick.service -n 20 --no-pager
```

The timer is intentionally independent of `helix.service`,
`helix-autonomy.service` and `llama.service`: a worker completion should be
recorded even while the autonomy driver is paused, the model server is
restarting, or the operator is deploying.

### Operator commands

```
# one honest cycle (claim at most one assignment, or exit idle/refused)
python -m qwen_learning.worker --state ~/helix-state --instance NAME --once

# debug a loop for two cycles with a shorter sleep and fewer rounds
python -m qwen_learning.worker --state ~/helix-state --instance NAME --loop \
    --max-cycles 2 --sleep 5 --max-rounds 2 --json

# converge systemd to the roster; inspect the plan first
python scripts/company_reconcile.py --state ~/helix-state --dry-run
python scripts/company_reconcile.py --state ~/helix-state

# enable/disable the whole worker layer, or tune one worker's bounds
python -m qwen_learning --state ~/helix-state settings set company_workers off
python -m qwen_learning --state ~/helix-state settings set company_worker_rounds 6
python -m qwen_learning --state ~/helix-state settings set company_worker_sleep 60
python -m qwen_learning --state ~/helix-state settings set company_worker_max_cycles 0
```

The worker CLI refuses honestly (exit 0, one JSON object with
`refused: true`) when the instance is not a company member, when
`company_mode`/`company_workers` are off, or when the company state is
corrupt. The client is `LocalClient(base_url, model)` from `--base-url` /
`--model`; when those are omitted the registered `llama_port` /
`model_alias` switches (settings override > environment > default
`http://127.0.0.1:8091` / `qwen4-35b-a3b`) decide, so one operator override
retargets the workers too. The model call is always bounded: no retries, no
unbounded backoff.

### Honest limits of the worker layer

* **Shared model, bounded spending.** Every worker calls the same local model
  endpoint the boss uses. Each cycle is one claim, at most 12 (default 4)
  model tool rounds plus at most one final summary request - never an
  unbounded loop, never a retry storm.
* **One assignment per cycle.** A worker claims exactly one assignment per
  check and handles a missing inbox / empty queue as an idle cycle. The loop
  sleep is 5..3600 s and the whole run is capped at 0..10000 cycles
  (`company_worker_max_cycles`; 0 = until stopped).
* **Failures are logged and retryable.** A model outage, malformed response
  or truncated answer produces `unavailable`/`incomplete` in
  `actions.jsonl`, sends **no** done reply, does not complete the assignment,
  and releases the claim so a later cycle retries it. Completion without the
  tagged mailbox reply is impossible by construction.
* **Models can be wrong; the gates still decide.** A worker's completion
  summary is prose - the evidence that matters is the tool receipts it
  actually ran under the same validated gates as the daytime surfaces.
  Company completion proves *reported*, not *correct*; re-run work with a
  checked tool when correctness matters.
* **Supervision is bounded too.** Reconcile runs once per autonomy cycle with
  hard timeouts and at most 32 units; a denied sudo is reported, not
  escalated. The deploy script deliberately does not start every worker.
* **The worker's tool state is its own.** Harness tools run against the
  worker's raw instance state directory (memory, tuning, learning stay
  isolated); company/instance tools inside the worker read that worker-local
  snapshot, not the boss's. Only the completion reply crosses back into the
  shared company mailbox.

### Worker isolation: own state, mailbox-only crossing (design note)

Decision: a worker process runs its harness tools against **its own** raw
instance state directory, and constructs no shared memory store
(`qwen_learning/worker.py:run_cycle` resolves the member's `state_dir` and
passes it to every tool call with `memory=None`). Consequences - all observed
live and reported honestly by the worker itself, never fabricated:

* `harness_learned` reads `<worker-state>/`, so a **fresh** worker reports
  its ledger artifacts absent: they are absent (its own ledger is empty), not
  broken.
* `harness_memory_remember` / `harness_memory_search` /
  `harness_memory_pick` return "memory unavailable" because the worker has no
  memory store object; its completion summary says so instead of claiming a
  note was stored.
* Learning, tuning, goals, skills and extension tools created by a worker stay
  in that worker's state directory. A worker tool never writes the boss's
  organism.
* The only cross-instance channel is the mailbox: assignment in, tagged
  `[<assignment-id>] done: ...` reply out. `company.tick` (and the tick
  timer above) observes that evidence; `complete_assignment` refuses without
  it.

Why: a raw instance is a blank organism by design. Letting a worker write into
the boss's learner/memory/tuning store would silently blend learning
provenance, break the per-instance audit story, and let a delegated task mutate
shared state through model prose. Isolated state is the honest default; a
worker that cannot see something says so.

**"Shared read-only view" design note (not implemented).** The considered
alternative is a read-only shared view: a worker could *read* the boss's
learned ledger or memory search results as explicitly marked **untrusted
context** (like web-search results), bounded and never written back. That would
let a delegated task know what the company has already learned without
contaminating state. It is deliberately outside this contract: it needs its own
server-side filtering (no secrets, no unbounded paths), an operator setting to
arm it, a distinct untrusted label in tool results and prompts, and an audit
event per read. Until those exist, the isolation contract above stands and a
fresh worker truthfully reports its own empty ledger instead of pretending to
see the boss's.

### Verified live (2026-12-06, Spark)

* Deploy installed the template; `helix-worker@spark-worker.service` ran under
  systemd (`active`, User=nollspark, literal working/state paths after the
  system-unit `%h` pitfall was fixed).
* `scripts/company_reconcile.py --dry-run` and the real reconcile both reported
  `desired=[helix-worker@spark-worker.service]`, `active=[...]`, no errors; the
  autonomy driver's own cycle log now carries
  `company_workers: {desired:1, active:1, ok:true}`.
* The demo assignment `74bd4598910b45e1` was claimed by the worker, worked in
  two bounded harness-tool rounds (it used `harness_learned`), replied to the
  boss inbox as `[74bd4598910b45e1] done: ...`, and `company tick` reported
  `completed=1, delivered=1` with the assignment status `completed` and the
  bounded reply stored.
* Honest notes from that run: the worker's own fresh instance state directory
  made its ledger snapshot report 16 artifacts absent (it said so), and its
  memory note-back returned "memory unavailable" (also reported in the
  summary); neither blocked the bounded completion or its tagged evidence.

---

## 6. What full autonomy actually gives the model, and its limits

What it gives: the model chooses its own next action from its available tool
catalog, can keep cycling without a human prompt, and can coordinate through
the company/instance tools when company mode is on. Every tool call still runs
through the same validated, measured code paths the daytime surfaces use:
factorization receipts are independently checked, tune/memory changes apply
only on strict measured improvement, search/HTTP results and memory/skills are
context (never evidence), goals are bounded by their round caps.

Honest limits:

* **Tools bound the autonomy.** The model can only call tools present in its
  schema for the workflow configuration. The `harness_*` tools (including
  `harness_company_*`) appear when the harness-tools gate is armed (the
  learned expert gate or the `harness_tools` setting); the company library,
  CLI and `/api/company` exist independently of that.
* **No shell unless the exec bridge runs.** The model cannot execute commands
  directly. `harness_exec` requests a command through the operator's exec
  bridge in ask mode; auto mode stays off unless the operator sets
  `HELIX_REMOTE_EXEC_AUTO=on`. There is no code-execution tool generally.
* **No fabricated evidence is accepted.** The prompt forbids fabrication, but
  more importantly the gates do not trust model text: only checked receipts,
  measured improvements and read files count.
* **One model loop per process.** `night_autonomy.py` runs *the current*
  workflow's model; each `helix-worker@<name>.service` runs one worker's
  model loop, one assignment per cycle. Spawning a worker only adds a roster
  member - the reconcile step starts (or stops) its unit to match the roster,
  and an operator can run one cycle by hand with `python -m
  qwen_learning.worker --once`. Nothing in `company.py` starts a model loop,
  and `tick` is still evidence collection, not a scheduler.
* **Completion is by convention.** A worker task is "completed" only when the
  worker sends a reply tagged with the assignment id; unread messages are
  delivery evidence, not proof of work. The id tag is documented here because
  the mailbox has no built-in reply linkage.
* **Bounded history.** Members <= 8, tasks <= 500 chars, assignments <= 64,
  autonomy log lines are truncated excerpts, mailboxes and audit files are
  capped by their own modules. Reconciling a lost record means doing the work
  again, not recovering it.
* **The toggle is policy, not deletion.** Flat mode stops advertising the boss
  structure and the autonomy prompt drops the contract; it does not erase the
  roster or disable the API. Settings overrides applied late can miss code
  that read its environment at import time (`apply_to_environ` is used before
  constructing long-lived objects to avoid this).
* **Audit is best effort.** `append_audit` never raises, so a full disk means
  a missing audit line rather than a broken mutation. Failures are not
  fabricated into the trail.

---

## Tests

```
python -m pytest tests/test_worker.py tests/test_company.py tests/test_instances.py \
    tests/test_mailbox.py tests/test_settings.py tests/test_company_tick.py -q
```

`tests/test_company.py` covers auto/explicit naming and back-compat, the company
configure/spawn/assign/tick/status bounds and audit events, settings precedence
and flat mode, corrupt-state tolerance, the autonomy prompt selection,
cycle=0 unlimited behavior, paused-without-model-calls behavior, company
context, and bounded log lines. `tests/test_worker.py` covers the worker
claim/evidence/completion rules, the one-shot and unavailable-model paths with
an injected fake client (no network), loop bounds and settings-off refusals,
the bounded actions log, and the reconcile plan/dry-run logic with a fake
runner (no real systemd or sudo). `tests/test_company_tick.py` covers the
static systemd/deploy contract for `helix-company-tick.service` +
`helix-company-tick.timer` (oneshot, no sudo/restart, timer enabled and the
oneshot service not enabled, no worker auto-start) and the pure
`scripts/company_tick.py` wrapper: settings gating, an honest skipped summary,
idempotent tick, corrupt-state and hostile-path tolerance, JSON-safety, and
exit code 0 with one JSON object (no real systemd or timer firing).
