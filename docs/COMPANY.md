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
   to the assigning member whose text starts with `[<assignment-id>]`.
5. Anyone (usually the boss or the dashboard) calls `tick(state_dir)` to record
   delivery/completion evidence, and `status(state_dir)` for the full picture.

The mailbox lives per instance state directory: the assignment message is
written into the **worker's** state dir, and the reply is written wherever the
worker's harness runs (tick scans the company dir and every member state dir,
bounded). Nothing in `company.py` starts a worker's model loop by itself - see
the limits.

---

## 5. What full autonomy actually gives the model, and its limits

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
* **One driver process, one model loop.** `night_autonomy.py` runs *the
  current* workflow's model. Spawning workers coordinates other raw
  instances, but nothing here starts their model loops automatically; a
  worker acts only when a harness/instance loop (service, UI or another
  process) is running for it. `tick` is evidence collection, not a scheduler.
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
python -m pytest tests/test_company.py tests/test_instances.py tests/test_mailbox.py -q
```

`tests/test_company.py` covers auto/explicit naming and back-compat, the company
configure/spawn/assign/tick/status bounds and audit events, settings precedence
and flat mode, corrupt-state tolerance, and the autonomy prompt selection,
cycle=0 unlimited behavior, paused-without-model-calls behavior, company
context, and bounded log lines.
