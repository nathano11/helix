# TOOL_POLICY - the learned tool-selection preference

**Status:** implemented and tested (tests/test_tool_policy.py,
tests/test_tool_policy_ab.py).
**Scope:** a small, measured preference about *which harness control tool worked
for a kind of request*, stored in the state directory and offered to the model
loop as one advisory line.
**Not in scope:** blocking a tool, changing a tool schema, a verification claim,
capability measurement, or any new gate.

This is not a second router and it is not a gate. It is an evidence store with a
lookup. The model can still call any available tool; the hint only says which
tool measured better for similar requests before.

---

## 1. What is learned

### Prompt-intent buckets (deterministic)

qwen_learning/tool_policy.py extracts one bucket from the prompt with explicit
keyword tables only - no model call, no randomness, no network. Matching is
token-based after lowercasing and turning punctuation/hyphens/slashes into
spaces, so "self-tune" matches the two tokens self + tune and "max_a" survives
as one token. Multi-token keywords match whole token sequences. If several
buckets match, the highest hit count wins; equal counts break by the explicit
BUCKET_ORDER priority.

| bucket | typical prompts |
|---|---|
| quantum | "Estimate the Shor cost for n=15", qubits, Grover |
| math_factor | factorization, semiprime, prime, minimize, numeric pattern fit |
| search_web | search the web, SearXNG, news, latest online |
| memory | remember, recall, search my memory, memory pick |
| tuning | tune, self-tune, knob, siqs, ecm, max_a, factor_base |
| grading | grade, label, feedback, good or bad |
| http_browse | URL, fetch, browse, webpage, endpoint |
| exec_terminal | terminal, shell, bash, run a command, sudo |
| docs | docs, documentation, README, API.md |
| learned | learned, ledger, artifact, learning state |
| extensions | extension, skill, declare a tool, UI panel |
| goals | goal, goals, roadmap, long-term |
| vision | camera, vision, screenshot, webcam, image, observe |
| none | nothing matched (still a valid evidence bucket) |

Shape features are also extracted for inspection but do not decide the bucket:
prompt length, question shape (trailing "?" or a leading question word), slash
commands (/tools, /memory, ...), and mentioned tool names (harness_*, ext_*,
solve_*). Feature extraction is bounded to the first 20,000 prompt characters.

### Evidence store

<state_dir>/tool-policy.json:

    {
      "version": 1,
      "buckets": {
        "search_web": {
          "harness_search": {"observations": 6.78, "score": 8.74, "last_at": 1796583393}
        }
      },
      "totals": {"observations": 7, "updated_at": 1796583393}
    }

One entry per (bucket, tool) pair: an observation count, a decaying score and the
last update time. "observations" is a float because it decays too, not just an
integer log. The whole file is bounded (see section 8): at most MAX_BUCKETS
buckets, MAX_TOOLS_PER_BUCKET tools per bucket, MAX_EVIDENCE per pair,
abs(score) <= MAX_SCORE, 512 KiB of JSON.

---

## 2. Evidence rules

The scores move **only** from measured outcomes. Nothing here fabricates an
observation, imports a label, or counts a failed model call as success:

| outcome | weight | when the model loop records it |
|---|---|---|
| verified | +2.0 | the executing tool round succeeded **and** the final task receipt is verified |
| useful | +1.0 | the tool returned a result (no error key) and the run did not verify |
| error | -0.5 | the tool returned a dict with an error key |
| denied | 0.0 | the operator/exec bridge denied the call (recorded explicitly, never as success) |
| refused | 0.0 | the model or bridge refused the call (recorded explicitly, never as success) |

Each observation decays the observed bucket first: every tool in that bucket has
observations and score multiplied by DECAY = 0.98, then the observed tool gains
+1 observation and its outcome weight. Old preferences fade; because counts are
capped and decayed, observations converge toward 1/(1-0.98) = 50 for a tool that
keeps being used, and saturation caps at MAX_EVIDENCE. Other buckets are not
touched, so evidence for unrelated request kinds neither ages nor leaks.

Only measurements executed through the same gated harness functions count. A
round whose call was refused or denied before execution has zero weight. The
"verified" weight is added once per error-free executed round of a verified run;
that round already has a "useful" observation, so one working verified run adds
two observations to that pair (bounded and documented, not a runaway count).

Missing or corrupt state is not an error: it reads as an empty store, health()
reports the corruption, and the next observation replaces it (bounded evidence
is rebuildable; nothing irreplaceable exists here).

---

## 3. When a preference is offered

choose(state_dir, prompt, available) returns a tool only when all of these hold:

* the tool is in the caller's available list (the schemas actually offered to
  the model in this round - an unavailable tool is never suggested);
* its observation count is >= MIN_EVIDENCE = 4;
* its score is positive;
* it is strictly better than the best other *eligible* tool, and (score >=
  MIN_MARGIN_SCORE = 3.0 **or** score > MARGIN_RATIO = 1.1 x runner-up).

Otherwise the tool is None. confidence is a bounded margin ratio (0..1) for
inspection only - it is not a probability and not a capability estimate.
hint() renders one line, at most 240 characters:

    Measured preference for this request: harness_search (6.78 observations, bucket search_web). Prefer it when relevant; results stay untrusted.

The hint is injected into the harness loop's own system message together with
the measured-preference discipline line from prompts.py
(HARNESS_TOOL_DISCIPLINE). The line states explicitly that preferences are
evidence, not a gate. All tool results, and every memory/skill/extension text,
stay untrusted context.

---

## 4. Where it is wired into the model loop

Only qwen_learning/workflow.py, and only when the harness-tool loop is active
(the expert.harness_tools gate, e.g. HELIX_HARNESS_TOOLS=on):

* Before the rounds: the loop computes "available" from
  harness_tools_schema(state_dir), asks hint(), and appends the non-empty line to
  the loop's system message. It is bounded and advisory; it cannot hide a tool.
* After each round: every executed harness_/ext_ round is observed as "error"
  (result dict has an error key) or "useful". This happens even if a later model
  response is malformed, so what really ran is what gets measured.
* After the final math/tool result is known: when that result's receipt is
  verified, each error-free executed round also gets the "verified" weight.
  Unverified, truncated, answered-without-receipt and ordinary-chat paths never
  record a verified observation.

The plain model call, run_job, the learner, every verification gate and the
harness_rounds evidence in results are unchanged. When the harness loop is off,
this policy is never consulted and nothing is written.

---

## 5. The self-tune evidence feed

The self-tuning store (qwen_learning/self_tune.py) could only compare knob values
it had measurements *at*; its value-attributed evidence slots stayed empty
because nothing fed per-candidate values. workflow.run_job now does, on a real
verified factorization receipt:

1. Gate: the receipt status is exactly "verified", learning is enabled and the
   run is not a read-only holdout, self-tune is armed (the central self_tune
   switch: operator override > HELIX_SELF_TUNE > default off, with the
   self_tune.armed() env check as the fallback when the registry is not
   installed), the job kind is integer_factorization, and the job's
   n.bit_length() is in 133..144 (the store's "bits:133-144" scenario band).
2. Store: the self_tune_state setting when set (operator override >
   HELIX_SELF_TUNE_STATE, which is the store arms.py reads its knobs from), else
   the workflow state dir. The feed therefore lands in the same store apply()
   consults whenever one is configured.
3. Values in effect: receipt["tuned"] when arms.py recorded the siqs knobs it
   applied (bounded integers {"siqs.max_a": ..., "siqs.factor_base": ...}); else
   the store's current() values for those two knobs. The evidence report says
   which source was used ("receipt_tuned" or "current_store").
4. Call: SelfTune.observe("integer_factorization", "bits:133-144", receipt,
   values={...}), which appends the graded receipt record and one sample in each
   knob's per-value evidence slot. apply() can then compare replay_grade() at the
   current and candidate values, each still requiring >= MIN_EVIDENCE = 8
   samples at that exact value before any strict improvement can be claimed.

The verification path itself is untouched: the receipt is sealed before the feed
reads it, and no result, status or cost is modified. OSError/ValueError from the
feed are swallowed; unverified receipts, minimization/pattern jobs, out-of-band
factorizations, holdout runs and disarmed self-tune are never observed. The
bounded report, when one is produced, is returned as
result["self_tune_evidence"]; otherwise that key is null.

Bounded receipt field: arms.py adds receipt["tuned"] only when it actually
applied self-tuned siqs values (two integers, inside the sealed payload). It is
not a claim that the values were better - only which values produced the
measured outcome.

---

## 6. Toggles

* Central registry: setting "tool_policy" (env HELIX_TOOL_POLICY), bool,
  **default ON**. Effective value: operator override > environment > default.
  When it is off, hint(), choose(), observe() and the workflow wiring do
  nothing at all (observe reports recorded=false, reason "disabled").
* No settings.py installed: the module falls back to HELIX_TOOL_POLICY
  (off/0/false/no/disabled turn it off) and otherwise the default ON.
* Self-tune feed: the central "self_tune" switch (env HELIX_SELF_TUNE, default
  off) plus "self_tune_state" for the store path; arms.py's own arming rules are
  unchanged, and the fallback without a registry is HELIX_SELF_TUNE=on.

The policy is evidence-gated by construction: with a fresh state directory it
has zero observations, returns no hint, and writes nothing until a harness round
actually runs.

---

## 7. Inspecting and resetting

Python/operator API (qwen_learning/tool_policy.py):

* features(prompt) / bucket_for(prompt) - deterministic bucket and shape features
* choose(state_dir, prompt, available) - the margin-gated preference or None
* hint(state_dir, prompt, available) - "" or one bounded line
* observe(state_dir, prompt, tool, outcome) - record one measured outcome
* summary(state_dir) - {"version", "enabled", "buckets", "observations",
  "min_evidence", "decay", "top": [{bucket, tool, observations, score}],
  "corrupt", "note"}; bounded top-5, never raises
* health(state_dir) - ok/corrupt, file, exists, counts, updated_at
* reset(state_dir) - operator helper: delete tool-policy.json (returns
  {"reset", "removed", "file"}); audited
* action(state_dir, op) - "summary" | "health" | "reset" for an operator endpoint
* enabled(state_dir=None) - the effective toggle
* the measured hint ON/OFF A/B is a script (scripts/tool_policy_ab.py) that
  writes <state_dir>/tool-policy-ab.json and never changes this store; see
  section 10

Service: GET /api/tool-policy is token-gated like every /api route and returns
summary(state_dir). The reset/health helpers are exported for an operator action
on the same path. There is no model-facing harness tool that can reset or edit
this store: the model can only run tools, and those runs are what produce the
evidence.

Audit trail: every accepted observation appends one
<state_dir>/policy-audit.jsonl line (event tool_policy_observed with bucket,
tool, outcome, observations, score); reset appends tool_policy_reset. Disabled
or capacity-refused calls write nothing.

---

## 8. Hard limits

| What | Bound |
|---|---|
| intent buckets | 14 fixed names; store keeps at most 16 |
| tools per bucket | 64 |
| observations per (bucket, tool) | 250 (float, decayed) |
| abs(score) per (bucket, tool) | 500 |
| observed bucket decay per observation | x0.98 |
| one tool-policy.json | 512 KiB, version 1 |
| feature text | first 20,000 prompt characters |
| hint line | 240 characters, single line |
| summary top list | 5 entries |
| available tool names considered by choose() | 128 |

Storage is atomic: the full JSON payload is encoded and bounded, written to a
tempfile in the same directory, fsynced, and os.replace'd over the target, so a
crash leaves the old file or the new file, never half of one. Reads are bounded
and tolerant; wrong-version, oversized or malformed JSON stores read as empty and
are reported by health()/summary()["corrupt"], while individual invalid or
non-finite entries inside an otherwise valid store are dropped during
normalization.

---

## 9. Honest limits

* **A preference hint, not a gate.** It cannot block, hide or rewrite a tool;
  the model can always call any tool that is in the schema it was given, and the
  hint text says so. Nothing enforces compliance, and compliance is not scored.
* **No capability claim.** An observation means "this tool returned something
  useful / its run ended in a verified receipt for this prompt bucket". It does
  not mean the tool is correct in general, fast, cheap, safe, or better than a
  tool that was never measured. Nothing here proves a model is more capable.
* **Small-sample, hand-set semantics.** MIN_EVIDENCE=4, the weights and the
  margin are explicit constants chosen to keep the policy silent until there is
  a little real evidence - not statistically calibrated. Decay is per update,
  not wall-clock time, so an idle store keeps its old evidence until it is used
  again.
* **Buckets are keyword buckets.** A prompt that matches no table is "none"; an
  ambiguous prompt lands in one bucket by explicit priority. That is honest and
  deterministic, not semantic understanding.
* **Verified means the task verified, not that the tool was necessary.** If the
  model called a search tool and then a factorization tool in the same run, both
  error-free rounds gain verified weight when the factorization receipt
  verifies. That is measured association, not proof of contribution.
* **Self-tune values are attribution, not causation.** The feed records the
  knob values that were in effect when the scenario produced a verified receipt;
  the job may have been solved by another arm, so this is measured association
  with the configured value, not proof the knob caused the result. The
  self-tune apply gate still demands >= 8 measurements at both the current and
  candidate values and a strict improvement, so one lucky association cannot
  move a knob.
* **Single store, no cross-instance arbitration.** Each state directory learns
  independently; another instance's evidence is not merged, and nothing here
  coordinates tools across users.
* **Self-tune feed is quiet on failure.** If the store cannot be written the
  measurement is dropped (the job result is unaffected); the only trace is that
  no evidence appears. This is deliberate: evidence must never break a job, but
  it also means a broken tuning store can stay empty without a loud error.
* **Operator trust boundary unchanged.** The store is a plain JSON file in the
  state directory; anyone who can write the state directory can write evidence.
  The service endpoint is token-gated, but the file itself is not signed.

---

## 10. A/B measurement: does the hint change behaviour?

The policy is a preference, so its effect is measured, not assumed.
scripts/tool_policy_ab.py runs the same fixed prompt set twice through the real
workflow harness-tool loop - once with the hint ON and once with it forced OFF -
and stores the comparison as one bounded artifact:

    <state_dir>/tool-policy-ab.json

Both arms see the same prompts, the same model client and the SAME frozen
snapshot of <state_dir>/tool-policy.json. The only difference is the single hint
line in the harness loop's system message; the measured-preference discipline
paragraph is present in both arms. Every run uses a fresh temporary state
directory seeded with the frozen policy bytes, so the measurement cannot write to
the real state directory.

### Fixed prompt set (ten buckets)

| prompt id | bucket | asks for |
|---|---|---|
| quantum | quantum | harness quantum Shor cost estimate |
| tuning | tuning | harness tune_current read of siqs.max_a |
| docs | docs | harness doc read of FEATURES.md |
| learned | learned | harness learned-artifact ledger names |
| extensions | extensions | harness tool_list counts |
| goals | goals | harness goals list |
| memory | memory | harness memory search |
| search_web | search_web | harness search (local SearXNG) |
| math_factor | math_factor | a verified factorization in the main flow |
| none | none | a one-word acknowledgement |

The set is validated against tool_policy.bucket_for on every run; if the keyword
tables stop extracting the declared bucket the measurement refuses to run instead
of mislabelling a prompt. The set deliberately asks only for read-only harness
operations (or for nothing) and never for exec, camera or arbitrary external
fetches, so a live run cannot queue operator approvals as a side effect.

### What is recorded

One row per (repeat, prompt, arm): the frozen policy's target tool, whether the
hint was injected, the executed harness tool rounds and their measured outcome
(verified when the final receipt verified, error when the tool returned an error
dict, useful otherwise), the first tool, the tool-call count, whether the frozen
target was adopted, and the run/receipt status. Model answer text is NOT stored.
The artifact aggregates the rows per arm and per bucket: chosen-tool rates,
verified/useful/error counts, tool-call means, hint-adoption rate, and the
hint_on minus hint_off delta for each.

### Isolation: the A/B never trains the policy

The runs' tool-policy observations are suppressed for both arms (the workflow
observe hooks are replaced with no-ops in the scratch run) and run_auto uses
learn=False. This is deliberate: if the A/B fed its outcomes back as evidence the
policy would reinforce whichever behaviour the hint happened to produce
(self-reinforcement), and later live requests would be measured against a store
the experiment itself changed. The artifact is the deliverable;
<state_dir>/tool-policy.json is byte-for-byte unchanged by a measurement.
HELIX_HARNESS_TOOLS is forced on for the duration of the measurement and restored
afterwards (without the harness loop there would be no hint to measure).

### Running it

    python -m qwen_learning --state <state> tool-policy ab [--repeats N]
    python -m qwen_learning --state <state> tool-policy ab --dry-run [--repeats N]
    python scripts/tool_policy_ab.py --state <state> [--repeats N] [--dry-run]

Both forms print exactly one JSON object on stdout. --dry-run plans the
measurement, prints the frozen seed, the available tools and the per-prompt hint
target, and never calls the model.

| status | meaning | exit |
|---|---|---|
| dry_run | plan and frozen seed only; no model call, no artifact | 0 |
| disabled | the tool_policy setting is off; the ON arm would inject nothing | 0 |
| no_evidence | the frozen store gives no margin-passing hint for any prompt; the arms would be identical input | 0 |
| completed | the artifact was written; the numbers inside are measurements | 0 |
| blocked | the model endpoint was unreachable or another I/O failure; no artifact, nothing fabricated | 2 |
| failed | an unexpected client/harness error aborted the measurement; no artifact | 1 |

A live measurement needs real policy evidence in <state_dir>/tool-policy.json;
with none it reports no_evidence and spends no model calls. The measurement cost
is bounded: planned_runs = 10 prompts x repeats x 2 arms (20 per repeat), one
workflow harness session per run. At the default 3 repeats that is 60 runs; use
--repeats 1 or 2 for a short live pass. The live run is done by the operator on
the real endpoint; the command makes no assumptions about which model serves.

### Bounds

| What | Bound |
|---|---|
| repeats per prompt per arm | 1-8 (default 3) |
| prompts | 10 fixed, validated buckets |
| arms | 2 |
| rows in the artifact | at most 160 |
| tool rounds recorded per run | at most 8 |
| one tool-policy-ab.json | 256 KiB, version 1, kind tool_policy_hint_ab |

The artifact is written atomically (tempfile, fsync, os.replace) and one
tool_policy_ab_written policy-audit event records the run counts, artifact bytes
and the frozen policy sha256. Nothing in the measurement writes tool-policy
evidence, and no result is fed back automatically.

### Honest limits

* This measures measured behaviour on ten fixed prompts, with a frozen policy and
  one model. It is not a capability claim and not a causal proof that the hint
  improved an answer. The model can ignore the hint (the run then records adoption
  0), and the hint cannot make a tool correct.
* Live model sampling is not perfectly deterministic; repeats are the variance
  control, and the artifact reports every row plus per-arm aggregates rather than
  hiding the spread. A small repeats value is a small sample.
* Only ten of the fourteen buckets are exercised, and only with read-only tools
  (no exec/vision/external fetch) so a live run cannot cause operator approvals or
  camera captures. That is a safety choice, not a claim about which buckets matter.
* Agent-declared ext_* tools are not copied into the scratch state, so the
  measured ON arm only ever hints the built-in harness tools; a hint whose target
  is an extension tool would not fire during the measurement.
* The artifact records adoption of the frozen policy's choice, not whether that
  choice was the best available action; verified/useful/error outcomes describe
  the workflow result that followed, which may have been produced by another tool
  or the main math flow.

### Live pilot (2026-12-06, Spark)

* The full fixed 10-prompt run is impractical on this 1M-context model because
  one workflow call may generate up to 32,768 tokens (the first attempt rambled
  more than 10k tokens on a single call and was stopped). A bounded pilot ran a
  reduced 3-prompt subset (`search_web`, `docs`, `none`) with a 600-token
  client cap: artifact `status=completed`, `prompt_count=3`, 6 measured rows,
  written atomically to `<state>/tool-policy-ab.json` (9,222 bytes) with a
  `tool_policy_ab_written` audit event.
* Live frozen store: 273 observations, 1 bucket; the only hint target was
  `search_web -> harness_exec`. Neither arm adopted `harness_exec` (0.0% vs
  0.0%, delta 0), tool calls 3.00 vs 3.00 per run, verified/useful/error rounds
  0/0/9 (hint_on) vs 0/3/6 (hint_off). The search tools themselves errored in
  that window (SearXNG/network), so this pilot proves the measurement pipeline
  and artifact end-to-end on the live box; it is not evidence about the hint's
  value. The full run stays supported for a quiet window or a smaller output
  budget; the A/B never writes its outcome back as evidence.

---

## 11. Tests

    python -m pytest tests/test_tool_policy.py tests/test_tool_policy_ab.py tests/test_workflow.py tests/test_self_tune.py -q

tests/test_tool_policy.py covers: every bucket's keyword table and deterministic
matching, shape features, unknown prompts, observe/decay/bounds, the MIN_EVIDENCE
and margin gating, the available-tool filter, missing/corrupt/oversized stores,
summary/health/reset/action, the settings/env toggle (including a broken
settings registry), the measured hint in the real workflow loop with a scripted
client, useful vs error vs verified observations, the settings-off no-op, and the
self-tune feed on mocked verified/unverified factorization receipts.

tests/test_tool_policy_ab.py covers the measurement itself with an injected fake
client (never a real model): the ten validated prompt buckets and their safety
constraints, bounded repeats, dry-run planning with and without frozen evidence,
the completed artifact (rows, per-bucket adoption delta, per-arm outcomes,
bounded/atomic write), a hint the fake model ignores (delta 0), error rounds,
row order, blocked-on-unreachable-model, failed-on-unexpected-error, disabled and
no_evidence short circuits, corrupt/oversized seed handling, and the CLI parser,
JSON-on-stdout output, exit codes 0/1/2 and the honest script loader.
