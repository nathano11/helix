# LEARNERS_AUDIT — can the agent learn new skills/maths/responses as editable weights?

**Audit date:** 2026-12-06 (America/Chicago). **Auditor:** learners-audit (read-only code audit; no code, config, or live state was changed).

**Question (user's words):** "make sure the agent can use its learners to constantly learn new things/skills/maths/responses as weights that can be edited freely, ideally the llm could use the learners on its own 'frozen' weights as well for efficiency and better problem solving, I think a lot of this is already implemented but please check and correct me if im wrong, if theyre not there then we will need to add them."

**Citation basis.** Code line numbers are from commit 7b124c9 (HEAD). At audit time another worker had uncommitted edits in qwen_learning/service.py (working tree truncated mid-file), README.md, API.md and a few unrelated files; service.py citations therefore use the HEAD file line numbers, and dirty docs are cited by section name where line drift is possible. All other cited files were clean in the working tree and equal HEAD, with one exception: scripts/finetune_pipeline.py and scripts/spark_finetune_run.sh were being edited concurrently for the Spark run (GPU device_map streaming, CPython-header fix); their citations are HEAD line numbers and the behavioral claims (guarded, manual, no completed artifact in this checkout) still hold. No model server was probed (no live endpoint reachable from this session), so nothing here claims a live run result.

---

## 0. Verdict (read this first)

**Short version: you are partly right and partly wrong.**

- **Right:** the harness does have a real, persistent, measured learner loop, and several learned artifacts are genuinely editable at runtime **within verified gates**. Every verified job with learning on updates a durable dispatch policy (state-live/learner/strategy-state.json) and the memory store, and the strategy policy has version history + rollback. A guarded real-LoRA script, a verified-dataset exporter, a router-only LoRA **candidate** stager, and a native-adapter **evaluation** gate all exist.
- **Wrong, and this is the important correction:** **none of that edits the LLM's weights.** In this codebase "weights" means small policy scalars — per-strategy utilities, four combo-layer weights, memory-scoring weights, Q14 geometry-view weights, a max_a knob. The phrase "small dispatch-policy weights, not Qwen tensor edits" is literal (qwen_learning/learning.py:3). There is **no code anywhere** that writes, trains, quantizes, prunes, distills, or activates a base-model tensor, and the loop that would turn a trained adapter into a serving-model change is **not closed** (no peft-to-GGUF conversion, no registration, no activation, no adapter rollback).
- **Wrong #2:** the agent cannot "edit weights freely" even at policy level. The model-facing weight-write door is dead at all three layers: /policy in chat always fails validation (it passes an empty verify-job list, qwen_learning/commands.py:151); POST /api/policy returns "accepted" but **never persists** an accepted proposal (qwen_learning/weight_gate.py:47-53); and the gate does not even test the proposed weights — it re-dispatches caller-supplied jobs without them, so the delta is irrelevant inside the gate. "Freely editable" is not what this repo does at any layer; it is deliberately "measurably gated".
- **Wrong #3:** "constantly learn" is only half true. Automatic learning = verified job -> dispatch-policy + memory update + organism gene memory (when an organism runs). The big learning studies (learn, contribution, omni, combo), dataset export, fine-tune, and adapter evaluation are **operator commands**, not autonomous loops. The self-tuning framework's apply gate is a **structural no-op** (replay-grade ignores the candidate value), and several learner modules (calibration.py, curriculum.py, options.py, action_learning.py, torch_bench.py) have **no runtime caller** at all.
- **Wrong #4 (docs):** brain.json is written but **never read**; the int8 combo artifact is write-only; combo-policy.json has no dispatch consumer. The README claim that brain.json is "the single coherent weight state every consumer reads" (and that "the organism, the router and the chains all consume it") is not supported by the code. HARNESS_REPORT.md and runs/acceptance/report.json, both linked from the README, do not exist in this checkout.

**One-line verdict:** *learners-as-policy-weights:* mostly implemented, partly dead, strictly gated, no unconstrained editing; *learners-as-LLM-weights:* absent; *learners-on-the-frozen-model (efficiency):* measurement/scaffolding only — no quantization, distillation, pruning, or adapter activation, and the LoRA that does exist is trained for router-style behavioral cloning, not for skills/maths capabilities.

---

## 1. What "weights" this harness actually has

### 1.1 Learned policy artifacts (these are the real "weights")

| Capability | Status | Evidence | Gate / limits / persistence |
|---|---|---|---|
| Strategy dispatch policy (per-context, per-strategy utility + weight) | **implemented, live, auto-updating, rollback** | learning.py:114-580; choose 441-465; observe only on independently verified receipts 467-565; weight = exp(2*utility) 544-547; rollback 567-580; wired in workflow.py:84-125,163-172; live state-live/learner/strategy-state.json revision 7, 7 version files, 17 receipts | Only receipts that are verified + independently confirmed + have a verified matched baseline enter (learning.py:469-508); duplicate-job anti-replay 519-527; capacity caps; ordering only — native_model_weights_changed:false at 565; rollback via POST /api/rollback (service HEAD:245-246) |
| Per-arm utility/weights | **implemented** (same store) | learning.py:460-465 exposes per-strategy weights/utilities/observations; strategy-state.json holds them | Ordering only; no arm code or budget is changed |
| Memory "verified skill" ledger (procedures) | **implemented, live** | auto-stored from verified receipts memory.py:391-424, wired workflow.py:163-172; live state-live/memory.sqlite3 has 2 verified_skill rows (read-only immutable query) | Recall is untrusted context and cannot be validation evidence (memory.py:1-8); 4-epoch half-life; dedupe + lineage; capacity caps |
| Memory retrieval scoring policy | **implemented, model-editable, gated** | memory.py:551-577 (policy file memory-policy.json), 619-733 propose/confirm; model door /memory propose (commands.py:61-91) and harness_memory_propose (harness_tools.py:102-106) | Requires confirmed picks; accepted only on strict new_wins > old_wins, ties/regressions rejected (memory.py:661-733); live state has **no** memory-policy.json yet (unused so far) |
| Organism gene policy (recipe DNA + gene memory) | **implemented; scoped to organism episodes** | DNA version 2 = version/strategy/mutation/exploration (organism.py:74-147); gene memory = adapter over the same StrategyLearner (genome_learning.py:26-122) | Gene only selects an **installed** arm; mutation/exploration rate advantage explicitly not established (genome_learning.py:45-48); cannot rewrite objective/verifier/registry/budgets |
| Episode priors (verified wins per bucket) | **implemented, opt-in** | organism.py:150-191,363-367,744-755; live state-live/combo-organism/episode-priors.json | Only reorders unseen strategy exploration when record_episode_priors=True; never bypasses receipts/budgets |
| Champion chains (multi-stage pipelines) | **implemented; no runtime consumer** | chains.py:11,183-189; evolved in omni.py:71-83; live state-live/chains.json | Consumed only by export_dataset.py:33-44 and options.py (dead code) — not by dispatch |
| Combo policy (four layer weights + per-layer predictions) | **implemented offline; no dispatch consumer** | combo.py:30-35,38-73,83-120,123-150; written omni.py:115-116 and __main__.py:298-372; live combo-policy.json weights 0.1/0.1/0.4/0.4, hits 0/0/1/1 | Only read by /brain, /policy, POST /api/policy and the next omni run; never read by arms.dispatch/router |
| brain.json aggregate | **implemented as a report; never consumed** | written omni.py:122-134; repo-wide grep: only writer + tests (backup/restore uses it as an arbitrary file) | Write-only report; not a weight store |
| int8-quantized combo artifact | **implemented gate; write-only** | quantize.py:88-123; decision-invariance check (refuses to write when a bucket ordering would flip) | No reader anywhere; not present in live state (state-live/combo-policy.json.int8.json absent); compresses policy scalars, **not model tensors** |
| Self-tune knobs (18 registered settings) | **partial — inert in practice** | registry self_tune.py:36-75; read at dispatch arms.py:1151-1161; but apply compares replay_grade(...,current) vs replay_grade(...,value) and replay_grade ignores value (self_tune.py:185-196), so before==after always -> "no strict measured improvement" (198-216); no production caller of observe (grep: only tests); the only writer that could set a bucket, torch_bench.apply_measured_winner, is itself uncalled | Audit probe (same code, temp dir, 8 graded records): propose works (candidates 4500/3500), apply 500 and apply 4500 both return applied:false with grade_before == grade_after; current unchanged. Env vars remain the only effective expert switches (expert_gate self_tune.py:264-276) |
| Adaptive SIQS max_a | **implemented, real, tiny** | adaptive_params.py:1-9,58-86; wired in arms.py:1162-1183 | Env-gated (HELIX_ADAPTIVE_PARAMS, HELIX_ADAPTIVE_STATE); one int 4000->6000 step 1000; solver parameter only, no model weights; live adaptive-params.json absent |
| Geometry residue policy (signed int16 Q14 weights) | **implemented, live, versioned** | residue_learning.py:1-7,89-357; choose 189-207, observe 238-334, rollback 336-357; live state-live/geometry/.../residue-policy.json revision 1 + 1 version | Only from current-process, independently checked matched-baseline experiments; reserved eval inputs cannot train; gain gate (>3% Q14); selects one of eleven residue views — not model weights |
| Meta-scout ("learn when to scout") | **implemented, opt-in** | meta_scout.py:1-11,21-29,36-90; workflow.py:101-108; live state-live/meta-v1.sqlite3 exists | Only bounded_integer_minimization; aggregate timings only; every winner re-checked, unverified reuse falls back to baseline |
| Meta-router (learner above the router) | **implemented, env-gated** | meta_router.py:30-146; observe workflow.py:140-155; portfolio split consumer workflow.py:186-210 | OFF unless HELIX_META_ROUTER_STATE set; recommend/suggest_switch never used for dispatch; only observed receipts count |
| Live A/B over policies | **partial — behaviorally inert** | ab.py:1-13,27-44; assignment/score service HEAD:751-786 (result carries ab_policy only, HEAD:248-255) | Policy name is recorded but does not change any model/prompt/arm behavior; live ab-policy.json has "policies": {} |
| Prompt-delta gate | **partial — candidates only, promotion inert** | prompt_gate.py:1-9,77-89,125-154; /prompt commands.py:252-270 | Never swaps the live prompt ("it never swaps anything itself", line 8); a promoted status is stored but no code consumes it; live prompt-gate.jsonl absent |
| Calibration learner (ECE) | **missing (dead code)** | calibration.py:1-9,98-166 | No caller outside tests; honest "estimate, not proof" labels |
| Curriculum study | **missing (dead code)** | curriculum.py:1-13,85-134 | Simulation-only, explicitly "not a dispatch change"; no caller |
| Options / action-learning / torch-bench | **missing (dead code)** | options.py, action_learning.py:13, torch_bench.py:24-181 | Only tests import them; torch_bench.apply_measured_winner even bypasses the self-tune replay gate ("measurement, not proposal", lines 164-167) |
| Portfolio budget split | **implemented, env-gated** | portfolio.py; workflow.py:116-121,186-236 | Requires expert.portfolio expert + HELIX_META_ROUTER_STATE + trained cells; shares the job budget, every attempt independently checked |

### 1.2 LLM / frozen-weight capabilities

| Capability | Status | Evidence | Gate / limits |
|---|---|---|---|
| Edit/train base Qwen weights from the agent | **missing** | No writer/trainer/quantizer for base tensors; client.py:34-37 rejects global adapter changes ("Global adapter changes are disabled"); learning.py:3 says policy weights only; /api/status hardcodes native_weights_changed: False (service HEAD:161); DOT_HANDOFF.md:42 "No adapter was activated and base-model tensors were not changed" | Deliberate: uncheckable native edits break the contract |
| Real LoRA fine-tune | **implemented script, not wired into runtime** | scripts/finetune_pipeline.py:21-26,73-90,144-160 (guarded: torch+transformers+peft required; real Trainer run, saves finetune-out/ + summary.json); scripts/spark_finetune_run.sh (current version: header fix, EXIT-trap server resume, 20 steps bf16) | Manual only; no finetune-out in this checkout; local probe: torch 2.15.0+cpu, transformers present, **peft absent**, datasets absent -> the pipeline blocks honestly here; the working tree was additionally being edited during this audit to stream the 114 GB base straight to GPU (device_map) for the Spark run — still the same guarded/manual pipeline, and no completion artifact exists in this checkout; Spark "FINETUNE IS RUNNING" is an unverified operator handoff (docs/HANDOFF.md:21-33) |
| Dataset for fine-tune | **implemented; manual export; tiny scope** | export_dataset.py:17-59; CLI __main__.py:283-285; chat /dataset commands.py:169-171; live state-live/dataset.jsonl: **30 records = 28 choose_strategy + 1 choose_chain + 1 choose_discriminant_order** | Sources are study/chains/disc reports (not raw receipts); factorization-routing behavior only — no chat, skills, or maths-response examples |
| LoRA -> GGUF conversion (peft output to llama.cpp adapter) | **missing** | grep: convert_lora_to_gguf.py appears only as a reference URL in router.py:6; no conversion code or command | — |
| Adapter registration / activation / hot-load | **missing** | client.py:34-37; no service endpoint, no CLI; README "Native router" section itself says a new file needs staged loading/restart | Activation is an operator restart with --lora; no code path verifies it |
| Adapter evaluation (preloaded server adapter) | **implemented, evaluation-only** | adapter_trial.py:35-48,109-194: reads /lora-adapters registry, paired baseline/candidate at scales <=0.03, calibration selects a scale, one frozen holdout, PromotionGate (learning.py:583-671); CLI adapter_trial.py:178-195; wired only via test-all --adapter-id (evaluation.py:305-306) | deployed:false, global_adapter_settings_changed:false; cannot evaluate the pipeline's finetune-out peft dir (different format; needs a preloaded GGUF adapter); one fixed holdout — repeated tuning invalidates it |
| Router-only LoRA candidate staging (frozen-model efficient edit) | **implemented, candidate-only** | router.py:1-9,254-310: rank-1 F32 A/B LoRA for blk.N.ffn_gate_inp.weight, step-norm <=0.1, writes candidate + manifest; validate_candidate 313-380; probe analysis 383-451 | Never activates ("candidate_only", activation_approved:false); directions are seeded exploration or external, **not learned from receipts** (256-260,297-299); feedback_receipt_ids are provenance labels, "not_asserted_by_generator"; needs local GGUF shards; quality improvement "not_measured" |
| Model quantization (GGUF/GPTQ/AWQ/int8 tensors) | **missing** | grep: no llama-quantize, GPTQ, AWQ, bitsandbytes; the only "quantize" module quantizes the combo policy's four scalars (quantize.py:88-123) | — |
| Distillation / pruning / draft-head training | **missing** | grep: no distillation/pruning/draft-head code; WILD_IDEAS.md:125 parks "Swarm MLP/distillation" as uncheckable | — |
| Speculative-decoding / MTP measurement | **partial, measurement-only** | benchmark.py:208-243 (stock vs draft-mtp benchmark, mode_verified:false); compare_reports 256-294 refuses to attribute gains to MTP ("Server modes are operator labels") and never promotes; tower_draft.py:1-11 is a shadow-only exact suffix draft (no trained head; cannot emit live tokens; LIVE_ACCEPTANCE.md:19 recorded 250/640 token matches, learned order tied fixed) | No server reconfiguration by the client; needs operator-staged modes |
| Prompt/context compression (frozen-model efficiency the harness *can* do) | **implemented** | budget-aware windows context_budget.py:1-70; neverending rolling window sentinel.py:69-100; /compact commands.py:109-126; /tools on-demand docs tool_docs.py; tool rounds with thinking off workflow.py:387-400 | Chars/4 estimate, not a tokenizer; affects context/recall quality, not weights |
| Neural semantic retrieval (frozen model as an embedder) | **implemented, env-gated** | neural_embeddings.py:22-95 (llama.cpp + OpenAI /embeddings dialects); wired workflow.py:64-82 via HELIX_MEMORY_EMBEDDINGS_URL | Falls back to lexical hashing; recall remains untrusted; not a model edit |
| Measured efficiency gate for model-side changes | **partial** | benchmark.py:256-294 + PromotionGate (learning.py:583-671); evaluation.py:274-317 aggregates live stages | Both are evaluation-only; no deployment path; no report in this checkout shows a model-side win |

---

## 2. Which doors the model itself can use — and what is unreachable

### 2.1 Doors that exist

| Door | What the model can actually do | Gate / wiring |
|---|---|---|
| Chat/auto commands emitted in model text | /learn /status /brain /policy /dataset /bench /tools /tool /memory /prompt /tune /grade /search /quantum (autocommands.py:22-30; AUTO_SAFE 27-30); intercepted before upstream in chat (service HEAD:402-419) and executed after /api/auto (service HEAD:788-811) | /learn = 8-case measurement, writes nothing; /dataset **does** write dataset.jsonl; /brain reads; /policy always rejects (below); /tune apply is inert; /prompt records candidates only; /memory propose can persist on strict wins; /grade records feedback |
| Harness tools in the model loop | harness_search/observe/memory_search/memory_remember/memory_pick/memory_propose/tune_current/tune_propose/tune_apply/grade/quantum/goals_list/goals_create/doc/http/browse/exec (harness_tools.py:13-67); up to 4 rounds, only when expert.harness_tools fires (workflow.py:517-518) | All routes go through the same gated functions; **no** weight/brain/finetune/dataset/adapter tool exists |
| REST | POST /api/policy (weight proposal), POST /api/rollback (strategy learner only), /api/organism (runs episodes -> gene memory/episode priors), /api/geometry with run (updates residue policy), /api/memory/*, /api/compact, /api/backup|restore | /api/policy requires --allow-model-weight-writes on the **service.py own CLI** (HEAD:1149-1155); python -m qwen_learning serve never passes the flag (__main__.py:450-453), so the documented serve command cannot enable it. No /api/dataset, /api/brain, /api/tune, /api/finetune, /api/adapter |
| Autonomy drivers | scripts/night_autonomy.py:20-31 menu: tune propose/apply, factor, search, observe, memory propose, quantum, goals, memory search; sentinel.Sentinel neverending chat + notes; Autopilot re-dispatches one job and notes the receipt (sentinel.py:270-319) | Harness-tool gates apply; **no** menu item exports a dataset, fine-tunes, changes model weights, or activates an adapter. Autopilot dispatches via arms.dispatch directly and does **not** call learner.observe/memory.add_verified_receipt — its docstring "learning between attempts" overstates it |

### 2.2 The weight-write gate is triple-inert

1. **Chat path cannot pass it.** /policy calls propose_weight_update(policy, layer, delta, []) — the gate rejects anything with fewer than one verify job (weight_gate.py:25-32), so every /policy from the model returns "proposal failed validation". The model *can* emit /policy (it is in AUTO_SAFE), but it can never succeed.
2. **API path does not persist.** With allow_writes=True, a valid proposal returns accepted:true plus an audit line — but **no file is written** (weight_gate.py:47-53). combo-policy.json is untouched; /brain will not show the change; nothing consumes the returned weights. There is no weight-write rollback because no write ever happens.
3. **The gate does not test the proposed weights.** Its docstring says it "dispatches the verification jobs under the new policy" (weight_gate.py:1-8), but the dispatch call receives only the caller's job/strategy and never the proposed policy (weight_gate.py:34-46); combo weights are not consumed by arms.dispatch at all. What the gate really checks is: delta within +-0.5, layer exists, 1-8 *caller-supplied* jobs still verify when re-run. The verify_jobs are caller-controlled, so the admission test is not an improvement test and not policy-dependent.

Tests encode this exact behavior (tests/test_quantize_gate.py:73-96, tests/test_audit_trail.py:40-113); they verify the gate's returns, not persistence or decision improvement. The gate is a stub with good documentation.

### 2.3 What cannot be edited by the agent (explicit)

- Base model tensors/quantization/pruning/router weights of the served Qwen — no code path, and the client refuses global adapter changes.
- Fine-tune hyperparameters that actually take effect: HELIX_SELF_TUNE knobs are read by finetune_pipeline.py:29-43 only if FINETUNE_SELF_TUNE=on, but the store can never be written in production (self-tune row / 2.2), so operators set env values manually.
- LoRA training trigger, dataset export trigger (tools/API), adapter conversion/registration/activation, adapter rollback.
- brain.json / combo-policy.json / .int8.json edits that affect behavior — they are not read by dispatch; editing them changes only reports.
- Prompt promotion: even a "promoted" prompt candidate is not applied to the live system prompt.

---

## 3. Is there an end-to-end "learn -> weights -> use" loop?

### 3.1 Loop A — dispatch policy (this one is real, if small)

    verified receipt (independent re-check)
       -> StrategyLearner.observe()          [auto on every learn=True job]   IMPLEMENTED
       -> strategy-state.json (history, anti-replay)                        IMPLEMENTED
       -> choose() on the next job / gene memory select()                   IMPLEMENTED
       -> attempt ordering only; receipts/budgets/checker unchanged        BY DESIGN
       -> /api/rollback restores previous_good                              IMPLEMENTED
       -> memory.add_verified_receipt() -> verified_skill -> recall context IMPLEMENTED

Caveat: this is **ordering/recall learning**, not capability learning. The harness's own acceptance experiment compares learned vs fixed-best on a tiny corpus and only reports a ratio (evaluation.py:146-209); no report in this checkout demonstrates an end-to-end speed or quality win from it.

### 3.2 Loop B — receipt -> dataset -> LoRA -> adapter -> activation -> rollback (the user's "learn new things as weights")

    17 live receipts (state-live/receipts)
       -> contribution/chains/discriminant reports      IMPLEMENTED (explicit learn/omni/combo)
       -> export_dataset()                              IMPLEMENTED but MANUAL (/dataset chat or CLI)
       -> state-live/dataset.jsonl (30 records)         IMPLEMENTED, tiny scope (routing choices only)
       -> scripts/finetune_pipeline.py (real LoRA)      IMPLEMENTED but MANUAL/guarded; blocked here (no peft);
                                                        Spark run unverified; no finetune-out artifact in repo;
                                                        script actively edited for the Spark GPU run during this audit
       -> peft -> GGUF conversion + registration        MISSING (no code; docstring reference only)
       -> adapter activation (llama.cpp --lora/restart) MISSING (operator restart; client refuses global changes)
       -> adapter_trial evaluate + PromotionGate        IMPLEMENTED but only for a PRELOADED server adapter,
                                                        only when operator passes --adapter-id
       -> staged activation                             MISSING
       -> measured rollback for a model adapter         MISSING (rollback exists only for strategy/residue policies)

**Verdict on the fine-tune loop: the two ends exist; the middle is manual and the last third is absent.** Nothing in the repo has ever trained on the live dataset, evaluated the trained adapter, or activated one. That is stated honestly in docs/FINETUNE_PLAN.md:3-24,48-60 and DOT_HANDOFF.md:42; docs/HANDOFF.md:21-33 says a Spark run was launched, but no finetune-out/summary.json, eval report, or adapter file exists in this checkout, so this audit does not count it as done.

### 3.3 Where "skills / maths / responses" actually live

- **Skills:** as *textual procedures* in memory.sqlite3 (verified_skill rows auto-derived from verified receipts; 2 in live state) plus manual notes — retrieval, not weights; and as *policy orderings* in strategy-state.json (which installed math arm to try first). No neural skill weights.
- **Maths:** learned artifacts are strategy selection/order (strategy learner, router report, chains, priors) and the geometry residue policy. The math arms themselves are fixed, hand-coded solvers; no learned numeric capability or math-tensor weights.
- **Responses:** the only learned response artifact is the **prompt-delta candidate log** (prompt_gate.py), which is inert (never applied), and the live A/B policy scaffold, which also does not change responses. There is **no** learned response/weights artifact at all; a fine-tuned adapter could be one, but the loop is not closed.

### 3.4 Evidence inventory in this checkout

- Live state: strategy-state.json revision 7 (7 versions), 17 receipts, contribution.json 28 rows/28 winners, chains.json, combo-organism/episode-priors.json, combo-policy.json, constants.json, ecpp-discriminant-order.json, memory.sqlite3 with 2 verified_skill rows, meta-v1.sqlite3, geometry residue policy revision 1.
- Absent: brain.json, combo-policy.json.int8.json, self-tune.json, calibration.json, memory-policy.json, prompt-gate.jsonl, adaptive-params.json, finetune-out/, HARNESS_REPORT.md, runs/acceptance/.
- Local dependency probe (read-only): torch 2.15.0+cpu/transformers yes, **peft no, datasets no** -> finetune_pipeline.py correctly blocks on this box.
- Self-tune probe (temp dir, no repo/live-state writes): propose returns candidates; apply returns applied:false with identical grade_before/grade_after for both a lower and higher candidate — the structural no-op reproduced independently.

---

## 4. "Learners on the LLM's own frozen weights" — what exists vs what is missing

**What exists (honest list):**
1. **Frozen-model inspection:** GGUF v2/v3 header reader for Qwen4-family MoE checkpoints, explicit shard-set validation, no tensor loading (router.py:93-218).
2. **Router-only candidate "edit":** a rank-1 bounded LoRA candidate for blk.N.ffn_gate_inp.weight, with integrity/norm validation, a manifest listing the confirmations required before activation, and a probe comparator for expert membership/mixture changes (router.py:254-451). It is deliberately **not** trained from receipts and **never** activates.
3. **Adapter evaluation:** per-request native LoRA scale selection on a calibration set, one frozen holdout, paired correctness/cost, PromotionGate (adapter_trial.py:109-175). Evaluation only; requires the adapter already preloaded in the server; cannot evaluate the pipeline's peft output.
4. **Prompt/context compression (real, deployed):** token-budget windows, rolling-window neverending mode, /compact, on-demand tool docs, thinking-off tool rounds.
5. **Frozen model as an embedder:** optional llama.cpp/OpenAI /embeddings provider for memory.
6. **Measurement scaffolding for efficiency:** stock vs draft-MTP benchmark, power sampling, paired comparison gate that refuses unverified mode labels (benchmark.py:208-294); torch/CUDA knob sweep (dead apply); tower-draft shadow evaluation (no live emission).
7. **Draft speculation measurement:** tower_draft.py (offline oracle only), benchmark.py MTP modes (operator-staged).

**What is missing (the user's "use learners on the frozen weights for efficiency"):**
- No base-model **quantization** (GGUF q4/q8, GPTQ/AWQ/int8), so no learner can trade quality for memory/speed.
- No **distillation**, **pruning**, or **draft-head training**.
- No **LoRA training -> conversion -> registration -> activation** path integrated with the harness's verified gates; the guarded trainer is a standalone script whose output format (peft) cannot be loaded by the current llama.cpp adapter registry.
- No **router/adaptor activation** path at all: router.py candidates and adapter_trial scales stop at evaluation; the operator must restart the model server manually.
- No **measured deployment loop** (compare baseline vs adopted artifact over live traffic, auto-revert). The strategy learner has this; the model side does not.
- No **efficiency probe tied to the served runtime** (KV-cache/quantization/speculative-decode effect on the harness's own task suite with mode verification). The benchmark exists but its modes are operator labels, and no stock/MTP or adapter run is stored here.

So today "learners on the frozen weights" concretely means: *the harness orders fixed arms, selects residue views, scores memory, and compacts context around a frozen model* — not *the learners modify/compress the frozen model*.

---

## 5. Documentation vs code (claims check)

| Claim | Where | Status in code |
|---|---|---|
| "Weight-write gate for model proposals" | FEATURES.md:27 | **Partial/misleading**: proposal-only; not persisted; gate does not exercise the proposal; chat path always rejects. See 2.2. |
| "Learn from agent actions (action-priors.json from verified outcomes)" | FEATURES.md:28 | **Unsupported**: action_learning.py has no caller outside tests; state-live has no action-priors.json. |
| "Live A/B of policies on incoming jobs ... verified receipts score 1.0" | FEATURES.md:29-30; API.md "Live A/B" | **Partial**: assignment/scoring happen, but policy choice changes no behavior; live ab-policy.json policies are {}. |
| "Fine-tune pipeline: guarded LoRA script + honest FINETUNE_PLAN.md" | FEATURES.md:92 | **Accurate as a script**; not wired to service/UI/auto; nothing trained here. |
| "self_tune.py: every default becomes a named, bounded knob ... /tune apply applies ONLY on strict replay improvement" | FEATURES.md:116-128; API.md "Self-tuned knobs" | **Partial**: registry/current/propose exist; apply can never apply (value-blind replay), observe has no production caller; only env switches work. |
| "omni ... writes one brain.json that the organism, the router and the chains all consume" | README.md:123 (HEAD) | **False**: nothing reads brain.json; router uses the contribution report; chains only via export + dead options.py; combo policy only influences the next omni run's own priors. |
| "brain.json is the single coherent weight state every consumer reads" | WILD_IDEAS.md:43 | **False** (same). |
| "/api/policy ... verified gate (serve --allow-model-weight-writes to enable)" | API.md:39 (HEAD) | **Misleading**: flag exists only on qwen_learning.service's own CLI; python -m qwen_learning serve never passes it; even enabled, accepted proposals are not persisted. |
| "Weight writes ... proposals pass through the verified weight gate only" (omni model hook) | omni.py:5-8,128-131; README.md:123 (HEAD) | **False for omni**: run_omni never calls propose_weight_update; the flag only writes the string enabled/disabled into the report. |
| "int8-quantized brain file (decision-invariance gated)" | omni.py:5-6; FEATURES.md:26; WILD_IDEAS.md:43 | **Partial**: int8 applies to the four combo weights only, is write-only, and is absent from live state. |
| "See HARNESS_REPORT.md and runs/acceptance/report.json" | README.md:199 (HEAD) | **Broken**: both paths do not exist. |
| Fine-tune status: GGUF-only Spark cannot train; nothing trained/claimed | docs/FINETUNE_PLAN.md:3-24,48-60 | **Accurate and honest** for the state it describes; later docs/HANDOFF.md:21-33 claims HF weights downloaded and a run in flight — not verifiable from this checkout (no artifact). |
| "No server restart, model weight change, global adapter activation ... no candidate was activated" | LIVE_ACCEPTANCE.md:3,23; DOT_HANDOFF.md:42 | **Accurate**; these are the honesty claims this repo is proud of. |
| "Native tooling stages bounded rank-one, router-only GGUF LoRA files ... does not edit the base, enable adapters, or treat changed expert selection as improved ability" | README.md "Native router and GPU experiments" | **Accurate.** |
| "export-dataset writes the verified learning records as fine-tuning-ready JSONL" | README.md:135 (HEAD) | **Accurate**, with the scope caveat in 3.3. |

---

## 6. Gaps and ranked recommendations (smallest high-value first)

### R1 — Make the weight-write gate real, or delete the claim (S; low risk; highest value for this request)
- **Exists to build on:** weight_gate.py (validation/audit), combo.py:38-73 (merge_order is the only thing combo weights affect), quantize.py:70-106 (**already computes the per-bucket decision set** before/after a weight change — reuse this idea as the gate), audit.py, strategy-learner rollback pattern.
- **Change:** (a) persist an accepted proposal atomically to combo-policy.json (bump a revision, keep previous copy) or explicitly document the gate as simulation-only; (b) make the gate evaluate the proposal by requiring the induced per-bucket orderings to stay identical to the current verified preferences (decision-invariance, as quantize.py does), instead of re-running unrelated jobs; (c) let /policy construct its verify set from the last N verified receipts (or use the decision-invariance gate, which needs no jobs); (d) add weight-write rollback and audit before/after weights.
- **Proof:** a test where /policy study +0.1 (or POST /api/policy) changes combo-policy.json, shows in /brain, appends policy-audit.jsonl, and rolls back; plus a test that a decision-flipping delta is rejected even when all jobs verify. Today neither is true.

### R2 — Fix self-tuning for real (S; low risk)
- **Exists:** 18 bounded settings, strict-improvement philosophy, /tune, harness tools, torch knob sweep.
- **Change:** make replay_grade(value) value-sensitive for at least the cost-shaped settings (re-simulate costs/latencies from stored measured features) and refuse non-cost settings honestly (or collect per-candidate outcomes); add the production SelfTune.observe() call in the dispatch path (workflow.run_job after a receipt, arms band successes/failures); add a test that a knob actually moves and changes the next dispatch's parameters.
- **Proof:** self-tune.json gains records and a knob changes after /tune apply; the changed value is read by arms._siqs_split on the next run; the strict-improvement test fails a regression candidate.
- Note: this is what FEATURES/API already imply exists; today it does not.

### R3 — Add a learned-artifact ledger + expose it (S-M; low risk)
- **Exists:** every artifact already has a file and often a snapshot/rollback API.
- **Change:** a single state/learned/index.json (or /api/learned) that lists strategy policy revision, memory policy, residue policy revision, gene/episode priors, chains, combo/quantization status, adapter candidates, dataset record counts, last update time, gate status and provenance. Add a harness_learned tool and a dashboard panel; extend /api/status.
- **Proof:** the ledger matches the file inventory in 3.4, updates after a job/dataset export/geometry run, and is readable from the model loop.
- This directly answers "can the agent constantly learn new things?" with visible, auditable state instead of scattered JSON.

### R4 — Surface adapter evaluation in service + UI (M; low risk)
- **Exists:** adapter_trial.evaluate_adapter + PromotionGate; test-all --adapter-id; /lora-adapters client support.
- **Change:** POST /api/adapter/evaluate {adapter_id, scales, repeats, experiment_label} writing state/adapters/<sha>/report.json; GET /api/adapters; UI tab; include in /api/status; model tool harness_adapter_evaluate (evaluation-only, never deploys).
- **Proof:** a stored report with status in {rejected, candidate_for_staged_retest}, deployed:false, and the frozen/calibration manifests; no weights changed.

### R5 — Automate dataset export + guarded fine-tune trigger (M; low risk if kept guarded)
- **Exists:** /dataset, export-dataset, scripts/finetune_pipeline.py, spark_finetune_run.sh, documented honesty bar.
- **Change:** one operator command/job (helix finetune run) that: refreshes contribution/chains/disc, exports dataset, records dataset hash/count, runs the guarded pipeline if deps+weights exist, stores state/finetune/<id>/summary.json with base model hash, config, eval_loss, and a "not activated" flag. Optionally a scheduled job via the existing scheduler (operator-created, not model-created).
- **Proof:** a run directory with dataset hash, train/val split, eval_loss, and the honesty fields; refusal path when peft/HF weights are missing.
- Keep the trained-adapter evaluation (R4) separate and mandatory before any activation claim.

### R6 — Close the adapter activation + rollback link (L; medium risk; owner decision)
- **Exists:** PromotionGate, adapter trial, server restart docs, GGUF staging + probe comparator.
- **Change:** peft -> GGUF conversion step (llama.cpp convert script pinned), a staged load sequence (start server with --lora on a spare port or restart with previous-good recorded), verify with routing probe + frozen quality/cost suite, then explicit activate flag + one-command rollback to previous launch config. All operator-run; never automatic.
- **Proof:** an end-to-end recorded run: baseline suite -> adapter loaded -> adapter_trial candidate_for_staged_retest -> activation flag recorded -> rollback restores the previous server config and re-verifies with the frozen suite.
- Do not attempt until R4/R5 exist and a trained adapter actually exists (today: none in repo).

### R7 — One measured frozen-weight efficiency experiment (M-L; medium risk)
- **Exists:** benchmark.py (stock/draft-MTP with mode honesty), PromotionGate, router candidate staging, torch_bench.
- **Change (pick one, measure, publish honestly):** (a) quantize a small Qwen GGUF (q4/q8) and run the same frozen suite via benchmark.py run with the operator-verified mode; (b) evaluate a preloaded router LoRA via adapter_trial while recording expert-membership probes (router.analyze_routing_probe); (c) load the fine-tuned adapter (when it exists) and run the frozen suite. Report cost/correctness with compare_reports; no claim without mode_verified and a stored report.
- **Proof:** stock vs candidate JSONs with matched suite/manifests and a candidate_for_staged_retest/reject verdict; routing probe shows effect and restoration.

### R8 — Learn router directions from verified evidence (M; low-medium risk)
- **Exists:** router.stage_router_candidate accepts feature_vector/expert_direction + feedback_receipt_ids; contribution/learner data exists.
- **Change:** derive direction vectors from measured per-expert routing on verified receipts (operator-side), keeping the candidate-only contract and the "provenance labels are not proof" honesty.
- **Proof:** a candidate manifest with provenance external_directions and a measured routing effect; activation still gated by R6.

### R9 — Docs honesty pass + dead-module triage (S; low risk)
- Correct README/API/FEATURES/WILD_IDEAS claims listed in section 5 (brain.json consumption, weight-gate persistence, self-tune, action-priors, live A/B).
- Either wire or explicitly mark dead: calibration.py, curriculum.py, options.py, action_learning.py, torch_bench.py, prompt-gate promotion.
- Restore/remove HARNESS_REPORT.md and runs/acceptance/report.json links.

**Not recommended near-term:** distillation/pruning/neural hidden layers inside the verified arms. WILD_IDEAS.md:125 already rejects uncheckable neural outputs; a distillation or pruning change to the base model has the same checker problem and needs an evaluation rig that does not exist (R7 first).

---

## 7. Honest limits of this audit

- **No model was trained, activated, quantized, or configured by this audit.** No live model server was reachable; no /lora-adapters, /health, or chat endpoint was probed. All statements about the Spark serve/routing come from the repo's docs, not from a live observation.
- **No trained adapter exists in this checkout** (finetune-out/ absent), so there is nothing to evaluate; the "Spark fine-tune running" note is an operator handoff, not evidence.
- **No claim of a general capability gain** from any learner. The strategy learner is an ordering policy over fixed arms; the only stored end-to-end comparison code (evaluation.py:146-209) is a small-run ratio, and no such report is committed here.
- **"Weights" in this repo means policy scalars/utilities**, not neural network tensors. The only tensor-like learned weights are the geometry residue Q14 int16 policy and the per-strategy utilities; neither is a neural model.
- **The weight gate has never written a weight.** All "editable weights" statements in this audit refer to artifacts that another module writes with a measured gate (strategy learner, memory policy, residue policy, adaptive params, gene/episode priors), not to the model-weight door.
- **Byte-level verification was read-only:** live SQLite was opened immutable=1; all probes used temp directories; no state-live/repo state was modified by this audit.
- **Concurrency caveat:** the working tree was being edited by another worker during the audit (service.py, README.md, API.md, remote_exec.py, wallet.py, ui.html, scripts/finetune_pipeline.py, scripts/spark_finetune_run.sh). service.py was mid-rewrite and truncated when first read; by the end of the audit the working-tree file parsed cleanly again with the same /api/policy and weight-gate semantics but shifted line numbers (e.g. _policy_proposal moved from HEAD:978 to 994). Citations use HEAD line numbers; re-run the relevant greps before acting on line numbers.
- **What would change the verdict:** committing an end-to-end fine-tune run (dataset -> train -> eval report) plus an activation record would move Loop B from "manual/missing" to "partially implemented"; making the weight gate persist and evaluate its proposal would make policy weights genuinely agent-editable; wire-or-remove decisions on the dead modules would make the docs match the code.

---

## Appendix A — Read-only evidence reproduced during this audit

**Self-tune gate (temp dir, no repo state touched):**

    propose: {"name":"siqs.max_a",...,"current":4000,"candidates":[4500,3500],"records":8}
    apply 500:  {"applied": false, "reason": "no strict measured improvement",
                 "grade_before": 0.657232, "grade_after": 0.657232}
    apply 4500: {"applied": false, "reason": "no strict measured improvement",
                 "grade_before": 0.657232, "grade_after": 0.657232}
    current after: 4000

Cause: self_tune.py:185-196 replay_grade never uses the candidate value, so apply compares a value against itself.

**Live state inventory (read-only):** dataset.jsonl 30 records (28 choose_strategy, 1 choose_chain, 1 choose_discriminant_order); contribution.json 28 rows/28 winners; 17 receipt files; 7 learner version files; combo weights {study 0.1, episode 0.1, gene 0.4, chain 0.4}; memory.sqlite3 2 verified_skill rows; brain.json, .int8.json, self-tune.json, memory-policy.json, prompt-gate.jsonl, adaptive-params.json absent; meta-v1.sqlite3 and one geometry residue policy (revision 1) present.

**Local dependencies:** torch 2.15.0+cpu present, transformers present, peft absent, datasets absent -> finetune_pipeline.py blocks honestly here.

**Repo-wide absence checks:** no distillation/pruning/draft-head code; no GPTQ/AWQ/bitsandbytes/llama-quantize; convert_lora_to_gguf only as a URL in router.py:6; no reader of brain.json, combo-policy.json (except report commands/next omni), or .int8.json in dispatch.

## Appendix B — Key files read

qwen_learning/: learning.py, self_tune.py, adaptive_params.py, weight_gate.py, combo.py, omni.py, quantize.py, export_dataset.py, prompt_gate.py, calibration.py, curriculum.py, meta_router.py, memory.py, neural_embeddings.py, harness_tools.py, autocommands.py, commands.py, workflow.py, organism.py, genome_learning.py, residue_learning.py, strategy_router.py, router.py, adapter_trial.py, evaluation.py, benchmark.py, torch_bench.py, ab.py, tower_draft.py, context_budget.py, sentinel.py, service.py (HEAD), client.py, __main__.py, arms.py (self-tune/adaptive integration).

scripts/: finetune_pipeline.py, spark_finetune_run.sh (current), night_autonomy.py.

Docs: README.md, API.md, FEATURES.md, IDEAS_BEYOND.md, WILD_IDEAS.md, docs/FINETUNE_PLAN.md, docs/HANDOFF.md, DOT_HANDOFF.md, LIVE_ACCEPTANCE.md, docs/DEPLOY.md, docs/SPARK_INTEGRATION.md.

---

## 8. Implementation addendum (same session, after this audit)

The lead implemented three of the ranked recommendations immediately after this
audit was written; the audit's status tables above describe HEAD 7b124c9 and
remain the historical answer, this addendum records the delta:

- **R1 LANDED** — `qwen_learning/weight_gate.py` now evaluates the proposal
  (decision invariance over every stored bucket ordering, the same contract
  `quantize.py` uses), persists accepted changes atomically to
  `combo-policy.json` with the previous copy kept as `.prev`, appends a
  `weight_update_accepted` audit event, and supports `/policy rollback` /
  `POST /api/policy {"op":"rollback"}` (audited as
  `weight_update_rolled_back`). `python -m qwen_learning serve
  --allow-model-weight-writes` now passes the flag. Optional caller-supplied
  verify jobs still have to verify. Tests: `tests/test_quantize_gate.py`,
  `tests/test_audit_trail.py`, `tests/test_commands.py`,
  `tests/test_service.py`.
- **R2 LANDED (gate), partial (feed)** — `SelfTune.replay_grade` is now
  value-sensitive: it averages measurements taken AT the compared value
  (`record_measurement` or `observe(..., values={name: value})`) and
  `apply` refuses honestly when either side has fewer than
  `MIN_EVIDENCE` measurements instead of comparing a value with itself.
  Accepted moves append `self_tune_applied` audit events. Still open: wiring
  automatic per-dispatch observation/trial so the evidence feed is not
  manual.
- **R3 LANDED** — `qwen_learning/learned.py` (`ledger(state_dir)`, 15 fixed
  artifacts, read-only/tolerant) + `GET /api/learned` + the
  `harness_learned` tool + the dashboard "Learned artifacts" card +
  `tests/test_learned.py`.
- **R9 LANDED (docs)** — README/FEATURES/WILD_IDEAS corrected per section 5;
  API.md updated for the new `/api/policy` contract and `/api/learned`.
- R4-R8 remain open; the §6 rankings still stand.
- **Loop B moved forward (same session, later):** a REAL 20-step LoRA
  fine-tune of Qwen4-35B-A3B completed on the Spark (train_loss 5.812,
  eval_loss 3.729, 1.02M trainable params, adapter saved at
  ~/helix/finetune-out/adapter_model.safetensors, peak process RSS
  4.8 GiB). The loader root cause - safetensors' mmap backend accounting
  checkpoint pages as host anon alongside the GPU copy - is fixed in
  scripts/ngram_loader.py (pread backend + streaming fused embedding +
  warmup disabled). Still missing, unchanged: peft -> llama.cpp LoRA
  conversion, registration, staged activation and adapter rollback
  (R4-R6). Nothing has been activated and no serving weight changed.
