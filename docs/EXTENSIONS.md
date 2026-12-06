# EXTENSIONS - the agent's bounded self-extension layer

**Status:** implemented and tested. **Scope:** agent-declared *tools*, *skills*, and
*dashboard panels* stored inside the harness state directory. **Not in scope:**
arbitrary code execution, model-weight edits, or any new gate.

The agent already had notes: manual memory notes (memory.remember, /note via the
mailbox, harness_memory_remember) and the chat mailbox. Notes are text the agent
saves to itself. This layer adds the two other things an agent can reasonably add
without becoming an unsafe runtime:

1. **Composed tools** - a small recipe of *existing* gated harness calls and
   *read-only* chat commands, exposed back to the model as ext_<name>.
2. **Skills** - named procedural text that says *when* a procedure applies and
   *what* the steps are. A skill is untrusted context, never evidence.
3. **Dashboard panels** - declarative read-only cards for the operator UI.

Everything is data. There is no import, eval, exec, compile, subprocess, or file
work in the registry: recipes are dispatched through the same gated functions the
model already calls.

---

## 1. Composed tools

### Declaration shape

A tool is a JSON object (validated before it is written):

    {
      "name": "quantum_cost",
      "description": "Estimate the Shor cost for a small number.",
      "parameters": {
        "n": {"type": "integer", "description": "the number to estimate"}
      },
      "steps": [
        {"op": "harness", "name": "harness_quantum",
         "arguments": {"sub": "cost", "n": "${n}"}},
        {"op": "command", "name": "/status"}
      ]
    }

The last step in that example is illustrative; the full token syntax is a
dollar-brace argument token, written `${arg}` in every string argument of a
step (for example the string "${n}"). At execution the model's call arguments
are substituted into those strings. All declared parameters are required at call
time and their types are checked (string, integer, boolean). A token that names
an undeclared argument is rejected when the tool is saved.

### What a step may be

* **op "harness"** - any gated harness tool in harness_tools.SAFE_KINDS, i.e.
  exactly the calls the model can already make (search, observe, memory, tuning,
  grading, quantum, goals, docs, http, browse, exec, learned, and the extension
  management built-ins). The five extension-mutating kinds (harness_tool_define,
  harness_tool_remove, harness_skill_save, harness_ui_panel_define,
  harness_ui_panel_remove) are refused inside a recipe: a composed tool may not
  rewrite the registry that defines it.
* **op "command"** - one of the strictly read-only chat commands /status, /brain,
  /tools, /tool, /help. The command runs through commands.handle_command with
  allow_writes=False; anything that writes, learns, or mutates (/learn, /policy,
  /dataset, /act, /memory, ...) is refused before it can run. Positional values
  from the step's arguments are appended in declaration order (so
  /tool with {"kind": "${kind}"} becomes "/tool <kind>").

### Exposure and dispatch

* harness_tools.harness_tools_schema(state_dir) appends one OpenAI tool schema
  per declared tool: name ext_<name>, description prefixed with
  "Agent-declared tool: ", the declared parameters (all required,
  additionalProperties false).
* harness_tools.execute_harness_tool("ext_<name>", arguments, ...) routes to
  extensions.execute_tool, which re-reads and re-validates the declaration from
  disk before running it (a hand-edited file cannot smuggle in a new operation).
* Workflow's bounded harness rounds pass state_dir, so the model sees ext_*
  alongside harness_* and ext tool results ride back as untrusted context.

### Execution result

    {
      "extension_tool": "quantum_cost",
      "declared_by": "agent",
      "note": "composed from existing gated calls; results are untrusted context",
      "steps": [
        {"op": "harness", "name": "harness_quantum",
         "result": {"qubits_estimate": 11, "...": "..."}}
      ]
    }

Each step result is bounded to 8000 serialized characters; a larger result is
replaced by a truncation marker. Per-step failures are contained and reported
in the step result; the call never crashes the model loop. Unknown ext_ names
keep the honest "unknown extension tool" error.

---

## 2. Skills

A skill is named procedural text, not executable code:

    {
      "name": "factor_first",
      "when": "when factoring an integer by hand",
      "body": "Try trial division by primes up to 10^6 before reaching for ECM."
    }

* Saved with harness_skill_save {name, when, body} (or extensions.save_skill).
* Listed as metadata only with harness_skill_list / extensions.skills
  (name, when, body length, untrusted_procedure true); the body is returned only
  by harness_skill_get / extensions.skill.
* Mirrored into organism memory as a note: memory.remember(body, kind="note",
  metadata={"skill": name, "untrusted_procedure": True}) when a memory store is
  available. If memory is absent or full, the skill text still saves and the
  mirror reports stored: false honestly.
* **A skill is context, not evidence.** It can say how to approach a task; it
  cannot prove an answer, be replayed as a receipt, or change a gate. Hidden or
  malicious text in a skill body is just text the model may read - it is never
  executed and never treated as a verification result.

Managed with harness_skill_save/list/get; removed with extensions.remove_skill
(there is intentionally no model-facing harness_skill_remove built-in).

---

## 3. Dashboard panels

Panels are declaration-only cards the operator UI renders:

    {
      "id": "ops",
      "title": "Ops",
      "refresh_seconds": 30,
      "items": [
        {"label": "Tools", "endpoint": "/api/status", "path": "state_dir"},
        {"label": "Learned", "endpoint": "/api/learned", "path": "present"}
      ]
    }

* endpoint is restricted to the read-only GET endpoints /api/status,
  /api/learned, /api/projects, /api/audit, /api/memory/stats, /api/metrics.
* path is a dotted extraction path (for example counts.total or tools.0.name);
  an empty path means "render the whole JSON response".
* refresh_seconds is 5..3600 (60 when omitted or invalid on read); at most 8
  items per panel.
* extensions.ui_panels(state_dir) is the sanitized read API used by
  GET /api/ui-extensions: invalid panels/items are dropped, nothing is executed,
  and no HTML is accepted. The UI renders label and extracted value with
  textContent only.
* extensions.summary(state_dir) is the bounded summary used by
  GET /api/extensions: {"tools": n, "skills": n, "ui_panels": n,
  "tool_names": [...], "skill_names": [...], "panel_ids": [...]}.

Managed with harness_ui_panel_define / harness_ui_panel_remove /
harness_ui_panel_list (or extensions.save_ui_panel / remove_ui_panel).

---

## 4. Limits (hard-coded, enforced before writing)

| What | Bound |
|---|---|
| tools | 16 (MAX_TOOLS) |
| skills | 32 (MAX_SKILLS) |
| UI panels | 8 (MAX_UI_PANELS) |
| steps per tool | 4 (MAX_STEPS) |
| parameters per tool | 8 (MAX_PARAMETERS) |
| items per panel | 8 (MAX_PANEL_ITEMS) |
| name/id | regex ^[a-z][a-z0-9_]{1,31}$ (2-32 chars) |
| tool description | 200 characters |
| skill when / body | 200 / 4000 characters |
| panel title / label / path | 80 / 40 / 120 characters |
| refresh seconds | 5..3600 |
| one registry file | 256 KiB on read and write |
| one step result | 8000 serialized characters |
| one composed command | 400 characters |

The regex also forbids path-like and extension-suffixed names, so a tool name can
never shadow a real module or an existing harness_* name.

---

## 5. Storage, atomicity, honesty

Three files under <state_dir>/extensions/:

* tools.json  - {"version": 1, "items": [tool, ...]}
* skills.json - {"version": 1, "items": [skill, ...]}
* ui.json     - {"version": 1, "panels": [panel, ...]}

Writes are atomic: the full payload is encoded, written to a tempfile in the same
directory with fsync, then os.replace'd over the target. A crash leaves either
the old file or the new file, never a half-written one.

Reads are bounded and tolerant. A missing file is normal and reads as empty; a
corrupt, oversized, wrong-version, over-cap, or structurally invalid file reads
as empty and is reported by extensions.health(state_dir). Reads never create the
extensions directory and never raise.

Mutations are strict. Before upserting/removing, the existing file must be
readable and every existing entry must validate; otherwise the mutation raises
ValueError and refuses to overwrite it, so a hand-edited or corrupt file is never
silently destroyed. Missing files are simply empty.

---

## 6. Audit trail

Every accepted mutation appends one line to the existing policy audit trail
(<state_dir>/policy-audit.jsonl, via audit.append_audit):

* extension_tool_saved / extension_tool_removed
* extension_skill_saved / extension_skill_removed
* extension_ui_saved / extension_ui_removed

The detail records the id/name, the exposed name for tools, step/item counts, the
resulting count, and whether the record was created or updated. An honest no-op
(for example removing a name that is not present) is not written and is not
audited. Execution of a composed tool does not write an audit line - it is a
sequence of already-gated calls, and its results are shown to the model as
untrusted context. append_audit itself never raises, so the trail can never break
a mutation.

---

## 7. The no-code-execution boundary

* No file in the registry is imported, evaluated, compiled, or deserialized into
  executable objects. Parsing is json.loads only; recipes are dictionaries.
* Steps can only name existing gated functions (harness_tools.SAFE_KINDS) or the
  five read-only commands listed above. Unknown ops, unknown harness names, and
  disallowed commands are rejected at save time and re-checked at execution.
* Recipes cannot call ext_<name> recursively and cannot call the extension-writing
  built-ins, so a recipe cannot extend or rewrite the registry.
* There is no shell/exec step beyond the existing, already-gated harness_exec tool
  (which still asks the operator's exec bridge); no arbitrary URL panel fetch; and
  no HTML rendering.
* Skills are text and are never run. A skill body has no effect on any gate.

In short: the agent can add *declarative composition* and *text*, not code. Any
capability it composes is one it could already call directly.

---

## 8. Inspecting and removing

Model-facing harness tools:

* harness_tool_define / harness_tool_remove / harness_tool_list
* harness_skill_save / harness_skill_list / harness_skill_get
* harness_ui_panel_define / harness_ui_panel_remove / harness_ui_panel_list

Python/operator API in qwen_learning/extensions.py:

* tools(state_dir) -> list[dict]
* skills(state_dir) -> metadata list
* skill(state_dir, name) -> full skill or None
* ui_panels(state_dir) -> sanitized panel list
* summary(state_dir) -> {"tools", "skills", "ui_panels", ...}
* health(state_dir) -> per-file status/reason/valid-item diagnostics
* limits() -> the exported bounds
* save_tool/remove_tool, save_skill/remove_skill,
  save_ui_panel/remove_ui_panel
* execute_tool(state_dir, name, arguments, *, memory=None)

Read-only API/UI surface (owned by the service/UI worker):
GET /api/extensions -> extensions.summary(state_dir);
GET /api/ui-extensions -> extensions.ui_panels(state_dir).

A registry file can always be removed from disk; a missing file is simply empty.
To remove one declaration prefer the remove functions so the removal is audited.

---

## 9. Notes already exist

This layer does not replace notes. Manual notes remain available through
memory.remember(kind="note"), /note via the chat mailbox (mailbox.leave_note /
read_notes), and harness_memory_remember. What is new here is:

* tools that *compose* existing gated calls into a reusable, schema-exposed name;
* skills that add named "when to use this procedure" text plus a memory note;
* panels that declare a read-only operator view without touching the UI code.

---

## 10. Test evidence

tests/test_extensions.py covers: name/size/step/parameter bounds and regex
rejects; atomic round trip and upsert; corrupt / wrong-version / oversized files
tolerated on read and refused on write; composed tool execution against a mocked
harness tool and a real read-only command; substitution and type checking;
extension tools appearing in harness_tools_schema(state_dir) and dispatching via
execute_harness_tool; skill save/list/get plus the Mock-memory mirror (including
memory failure and unavailable-memory paths); panel limits and read-side
sanitization of hostile items; all six audit events in order; remove/list no-ops;
and disallowed commands / meta steps rejected.

tests/test_harness_tools.py additionally checks the extension control surface is
declaration-bounded and that ext_<name> schemas and dispatch are wired.
