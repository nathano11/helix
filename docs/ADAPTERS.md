# Adapter lifecycle (R4-R6) - the honest version

This closes the code side of the fine-tune LoRA loop:
**peft adapter -> llama.cpp LoRA GGUF -> registry -> paired evaluation behind
the PromotionGate -> operator-run staged activation -> recorded rollback.**

Nothing here trains, converts, activates or deploys automatically. The model
itself has no tool, API or chat command that can reach any of it: registration,
evaluation and activation are operator commands (or read-only views). The live
Spark lifecycle is driven by scripts/adapter_lifecycle.sh, which calls the
"python -m qwen_learning adapter ..." CLI described below; the operator shell
script owns the model process, this checkout owns the evidence.

## State layout

All adapter state lives under <state>/adapters (atomic writes with
mkstemp + os.replace, tolerant reads - a corrupt file is reported, never
raised):

| Path | Contents |
|---|---|
| registry.json | bounded artifact registry (MAX_ARTIFACTS = 64) |
| reports/<artifact>/<report-id>.json | evaluation report envelopes, newest 16 kept per artifact |
| activation.json | current activation (active_artifact, scale, previous_artifact, at, by) + history (last 16 records) |

Every mutation appends a policy-audit event (adapter_registered,
adapter_report_recorded, adapter_activated, adapter_rolled_back).

## 1. Conversion (operator, on the Spark)

The converted file is a llama.cpp LoRA GGUF, not a peft directory:

    ~/qwen4-spark/llama.cpp-b12994/convert_lora_to_gguf.py \
        ~/helix/finetune-out \
        --base ~/models/Qwen4-35B-A3B-HF \
        --outfile ~/helix/finetune-out/adapter.f16.gguf \
        --outtype f16

- The llama.cpp checkout is **pinned** (llama.cpp-b12994, the build the Spark
  serves); do not mix converter and server builds. The converter needs the
  base model config, hence --base (metadata only - the served base weights
  are not modified).
- The peft run must have completed (adapter_config.json,
  adapter_model.safetensors, summary.json under the run directory).
- Old Qwen2.5 adapters are incompatible with this Qwen4 base.

scripts/adapter_lifecycle.sh convert does this, moves the GGUF to
<state>/adapters/artifacts/lora-<sha256[:16]>/adapter.gguf and registers it.

## 2. Registry

    python -m qwen_learning --state DIR adapter register \
        --gguf PATH --label L [--source DIR] [--base-model DIR] \
        [--training-summary FILE]
    python -m qwen_learning --state DIR adapter list
    python -m qwen_learning --state DIR adapter status

register validates that the path is a **real absolute file**, 1 KiB..1 GiB,
whose first four bytes are GGUF; it sha256s it and stores:

    {"id": "lora-<sha256[:16]>", "label": "<=64 chars",
     "gguf_path": "<absolute>", "gguf_sha256": "...", "size_bytes": ...,
     "registered_at": <int>, "created_by": "operator",
     "provenance": {"source_dir": ..., "base_model": ...,
                    "training_summary": {bounded JSON copy}}}

The file is **never copied, moved or rewritten** by the harness: gguf_path is
the path the Spark preload file (preload-lora.txt) and the llama.cpp
/lora-adapters registry must report. Re-registering the same sha256 returns
the existing entry ("duplicate": true) instead of a second artifact.

## 3. Evaluation protocol (evaluation only)

Stage the GGUF on a running llama-server **without applying it** (llama.cpp
--lora-scaled <path>:0.0, from the deployment's preload file), then run:

    python -m qwen_learning --state DIR adapter evaluate \
        --artifact ID --base-url http://127.0.0.1:8091 [--model M] \
        [--experiment-label L] [--decoding-mode D] [--full-scale] \
        [--scales S ...] [--repeats N] [--output FILE]

- The client sends a **per-request native LoRA scale**; global adapter
  settings are never changed by the harness client (it refuses payloads on
  POST /lora-adapters). The evaluation pairs, for every case and repeat:
  **baseline at scale 0.0** (adapter off for that request) versus the candidate
  scale, alternating the order to reduce cache/thermal confounding.
- Default bounded mode tests small scales with abs(scale) <= 0.03.
  --full-scale is the staged-activation evaluation: candidates are unique
  finite nonzero scales with abs(scale) <= 1.0; the default candidates are
  (0.5, 1.0), and an explicit --scales list wins.
- A two-case calibration set selects one candidate scale (quality first, then
  median wall-time ratio, then smaller absolute scale). The selection is frozen
  and then measured **once** on the fixed frozen suite.
- PromotionGate (qwen_learning/learning.py) requires no previous-pass or
  quality regression, no per-case cost regression, and either a repeated
  quality improvement or a repeatable cost gain. A pass sets
  status = candidate_for_staged_retest; a failure is "rejected"; a broken
  server/registry is "blocked".
- Every stored report carries deployed: false and
  global_adapter_settings_changed: false plus scale_policy
  (full_scale_activation with max_abs_scale 1.0, or bounded_native_scale) and
  the observed adapter identity (adapter_identity.registry_entry + its sha256).
- Exit codes: 0 for rejected/candidate (a rejected gate is a valid, honestly
  recorded measurement) and 2 when the evaluation is blocked. The
  blocked/rejected report is still recorded.

**Holdout caveat:** the frozen suite is tiny (four benchmark cases) and this
public suite has already been used to tune the 20-step adapter run. Repeated
tuning against its results invalidates its holdout interpretation; reserve a
fresh, representative held-out set before another tuning round. A stored
candidate_for_staged_retest is a small measured signal, not a capability
claim.

## 4. Activation protocol (operator-run, never automatic)

Activation is an operator decision after a pass, and its evidence is
recorded - the harness cannot restart or reconfigure llama.cpp:

1. Stage the GGUF as above (server at scale 0.0).
2. Evaluate with --full-scale; confirm the latest report status.
3. Apply the measured scale through llama.cpp's own registry
   (POST /lora-adapters with the selected scale) - instant, no restart.
4. Re-run the paired frozen suite as a **post-activation confirmation**; if it
   does not pass, apply scale 0.0 and record a rollback.
5. Build an observed record JSON object and store it:

    python -m qwen_learning --state DIR adapter mark-activated \
        --artifact ID --record activation.json

activation.json must be a JSON object with:

| Field | Meaning |
|---|---|
| report_id | id of the latest stored passing report (a trailing .json suffix from basename(report_path) is accepted) |
| scale | finite applied scale, 0 < abs(scale) <= 1.0, selected by a stored evaluation of this artifact |
| launch_argv | observed launch lines/arguments (array of strings; empty lines allowed) |
| previous_launch | observed previous launch object (may be {} for the first activation) |
| lora_registry | observed /lora-adapters answer (list of entries) |
| health | observed health object, e.g. {"ok": true, "n_ctx": 1048576} |

mark-activated **refuses** (exit 1, {"ok": false} on stdout) unless the latest
stored report for the artifact has status candidate_for_staged_retest, its gate
promoted, its artifact identity/path/digest matches the registry entry, the
supplied report_id matches, and the applied scale was selected by a stored
evaluation. It adds report_id, the gate summary and the artifact sha256 to the
record, appends to the bounded history and audits. Extra observed fields (e.g.
post_activation_status) are kept under observed_extra (bounded).

After a server restart the recorded activation can be re-applied by
scripts/apply_activated_lora.sh (a best-effort ExecStartPost helper: it reads
activation.scale from "adapter status" and POSTs that scale; it never fails
the model unit and is a no-op when no adapter is recorded active).

### Rollback

    python -m qwen_learning --state DIR adapter mark-rolledback \
        --artifact ID --record rollback.json

The record needs reason (string), health (object) and lora_registry (list);
optional launch_argv, previous_launch and extra evidence fields are kept.
mark-rolledback accepts only the **currently active** artifact, sets the
recorded activation back to the previous artifact (null for the first
activation), keeps the full history and audits the change. The operator shell
script also applies scale 0.0 to llama.cpp before recording, and runs a frozen
benchmark for evidence.

## 5. Read-only surfaces

- GET /api/adapters (session-token gated, same contract as GET /api/learned):
  {"ok", "version", "corrupt", "deployed": false, "artifacts": [...],
  "activation": {...}, "counts"}. Each artifact exposes id, label, gguf_path,
  gguf_sha256, size_bytes, report_count and latest_report (with report_id,
  status, deployed: false, gate.promote, at, selected_scale, scale_policy).
  The activation object carries active_artifact, scale, at, report_id.
- harness_adapters model tool: the same bounded read-only status. No adapter
  mutation tool exists for the model.
- Dashboard card "Adapters": label/id, gate status, deployed=false, active
  artifact; textContent only.
- **Why no POST:** evaluation needs a live server with the GGUF preloaded and
  activation requires a llama.cpp restart or an operator POST to its registry -
  the service never manages the upstream model process. Exposing
  activation/evaluation over HTTP would let any token holder change model
  serving state without the observed launch/health evidence; the operator CLI
  and shell script keep that action (and its audit) human-owned.

## 6. Honesty limits

- The 20-step adapter was trained on ~30 verified routing records; the
  evaluation suite is three frozen public benchmark cases plus two calibration
  cases. A pass is a small measured signal about that suite, not a general
  capability gain.
- deployed: false on every report is literal: the harness did not deploy, load
  or enable the adapter. Only the operator shell script applies a scale, and
  only after the stored gate passes.
- The model cannot activate, evaluate, register or roll back an adapter; it can
  only read the read-only status tool.
- The reported adapter identity is the server's observed /lora-adapters
  metadata (integer id + path + scale) and the registry's local sha256. It is
  not an independent hash of the bytes the server loaded; the path match ties
  the two observations together.
- Activation/rollback records are operator observations, not harness
  verification: the harness checks their structural/identity consistency with
  the stored reports and the registry, then records them as history.
- A rejected or blocked gate is a valid, honest result and stays recorded. It
  permits no activation.
- The frozen holdout is public and repeatedly reusable; further tuning
  invalidates it.

## 7. Troubleshooting

- register refuses: path not found / not absolute / not 1 KiB..1 GiB / not GGUF
  magic / label empty or >64 chars / registry full. Fix the file or label; do
  not bypass the check.
- evaluate exits 2 or prints {"ok": false}: the server is unhealthy, the
  registered GGUF is not preloaded at that path, the preloaded registry is
  malformed, or the server URL/model is wrong. Stage the artifact at scale 0.0
  first.
- mark-activated refuses: no stored report, latest report is not
  candidate_for_staged_retest, the report identity/path/digest does not match,
  the report_id is stale, or the supplied scale was not selected by a stored
  evaluation. Re-run "adapter evaluate" and use its output.
- corrupt: true in "adapter status": a registry/activation JSON file could not
  be parsed. The read-only status still works; mutations refuse rather than
  overwrite evidence. Inspect <state>/adapters before repairing by hand.

## 8. Live evidence (2026-12-06, Spark)

Two real adapters went through the live lifecycle; both were **rejected by the
gate**, so no activation metadata exists and the serving model stayed at base
behaviour (`/lora-adapters` empty after the final unstage; n_ctx 1048576).

### Routing adapter (the original 20-step fine-tune)

- Converted: 2,051,360-byte f16 LoRA GGUF, sha256
  `ea45be5d565f93721692d3bf0b08abcef2c332b114fa895a287a76be1115ced4`,
  artifact `lora-ea45be5d565f9372`.
- Staged at scale 0.0 via `--lora-scaled <gguf>:0.0`; registry
  `[{"id":0,"path":"...","scale":0.0}]`, health 200, n_ctx 1048576.
- Evaluated (`--full-scale`, repeats 3, autonomy and workers paused):
  calibration selected scale 1.0 (quality 1.0 both candidates); frozen quality
  identical `[1.0, 0.0, 1.0]` for baseline and candidate, median wall-time
  ratio **1.027**, gate reasons `no_repeatable_quality_or_cost_gain` ->
  **rejected**. Latest report `1796592626186187139-57c531f288116596`.

### Response-style adapter (96 verified direct-answer records, 80 steps)

- Dataset: 96 exact Python-computed records (frozen benchmark suite held
  out), sha256 `55474ca3cad8fdccaad86adbc619c4fec80ba88040584ddc823bedfb8573c19b`;
  train 77 / val 19, train_loss 7.981, eval_loss **7.635**, 80/80 steps in
  562 s, 1,024,000 trainable params. Artifact `lora-e8795ea4c1344918`.
- The gate found a real speed/correctness frontier: at scale **1.0** the
  candidate was **2.54x faster** (median wall-time ratio 0.394) but failed
  `frozen_short_arithmetic` while the baseline passed ->
  `previous_pass_regression, quality_regression` (rejected); at scale **0.25**
  quality was identical but there was no cost gain (ratio 1.02 ->
  `no_repeatable_quality_or_cost_gain`, rejected); at scale 0.5 the calibration
  trials did not produce a complete eligible candidate (rejected without a
  gate). The evaluation reports are stored under
  `<state>/adapters/reports/` and are visible in GET /api/adapters and the
  learned ledger.
- This is the gate doing its job: a much faster adapter that changes exact
  answers is not deployable, and a correctness-preserving scale showed no
  measured gain on this suite. A future adapter (different data/rank/lr) has a
  concrete target: preserve every frozen/protected case AND win the paired
  wall-time majority.

### What that proves, and what it does not

- Proven live: conversion with the pinned converter, registration/identity,
  staged scale-0.0 preload, paired evaluation on the real server, PromotionGate
  decisions, report storage, the read-only surfaces, the operator unstage, and
  the model server returning to base behaviour.
- Not exercised live: `mark-activated` and the instant POST /lora-adapters
  apply/rollback, because no candidate passed. Those paths are covered by the
  registry's refusal rules and by the CLI end-to-end test against a fake
  llama.cpp server (register -> candidate report -> mark-activated -> status
  active -> mark-rolledback -> status inactive); a passing candidate on this
  box is the remaining live step.

### Second-generation candidates (prompt-masked SFT, 2026-12-06 ~17:00)

Two more candidates used the prompt-masked SFT pipeline (labels masked on the
user prompt; only the assistant answer is trained) so the direct-answer style
could be learned without corrupting the prompt format. Both were rejected:

| candidate | training | eval_loss | scale 1.0 quality | median cost ratio | verdict |
|---|---|---|---|---|---|
| `lora-15a657ad5529d002` (masked, lr 5e-5, rank 8) | 80 steps, 77/19 | 0.242 | identical to baseline on all frozen cases | 1.061 (slower) | rejected: per_case_cost_regression, no_repeatable_quality_or_cost_gain |
| `lora-c29e94ad007759f6` (masked, lr 2e-4, rank 8) | 80 steps, 77/19 | 0.039 | **regressed** frozen_short_arithmetic: returned `1955` instead of `3955` | **0.393 (2.54x faster)** | rejected: previous_pass_regression, quality_regression |

The second candidate, like the first response-style adapter before it, is a
clean demonstration of the exact tradeoff the gate exists to catch: suppressing
the chain of thought makes the model ~2.5x faster but changes a computed exact
answer (`137*29-18` becomes `1955`). At scale 0.75 its calibration trials did
not produce a complete eligible candidate (rejected without a gate); at 0.25 the
earlier response adapter preserved answers but had no cost gain. So across four
trained adapters and nine stored reports no configuration is both
correctness-preserving and repeatably faster on this frozen suite. The
correctness-first next target is explicit: train with *short but complete*
reasoning traces in the labels (not answer-only targets), or add arithmetic
coverage that preserves carries, and re-measure. No activation exists; the
registry shows four rejected artifacts and the server is unstaged back to base
behaviour.
