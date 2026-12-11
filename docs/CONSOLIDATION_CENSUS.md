# HELIX consolidation census ("clean the space")

*Generated 2026-12-11 ~00:30 local, HEAD `3da6fa5`, working tree as of that moment (it moves: see §1).*
*Status: **evidence + plan only.** Nothing was deleted, moved, merged or committed. Regenerate the numbers with*
`python scripts/repo_census.py --with-collect --summary` *(stdlib only; writes `C:\Users\natha\AppData\Local\Temp\opencode\census.json`).*

Targets from the user: **one agent graph, one scheduler, one inference-backend contract, one codec registry,
one tool registry, one managed service surface.**

## 0. Headlines

| | |
|---|---|
| Files scanned | 923 (336 `qwen_learning` modules = 605,449 LOC; 77 `scripts/*.py`; 358 `test_*.py`; 52 live entry points) |
| Tests collected | **4,196** (`pytest --collect-only -q`, exit 0, CPU only after the GPU rule landed) |
| `qwen_learning` modules | **286 live / 48 test-only / 2 orphan** (live = 512,579 LOC, test-only = 92,177 LOC, orphan = 693 LOC) |
| `scripts/*.py` | 28 live / 8 test-only / **41 orphan** (one-off benchmarks/smokes; they are CLIs, not dead code, but nothing references them) |
| Import-time vs lazy | Only **90 of the 286 live modules** are reachable through module-level imports; 196 are live only through lazy (in-function / flag-gated) imports. 14 need a python *string* reference to count as live. |
| The hub | **`qwen_learning/qwen4_e8_native_runtime.py` (29,420 LOC, 1.49 MB, one file) is the sole liveness anchor of 77 modules / 320,553 LOC = 53 % of all library code.** Its only importer is `scripts/serve_compressed_5090.py`; it lazily imports 76 modules behind default-off feature flags (`blackwell_*`, `hlx_*`). |
| Working tree | 40 `git status` entries: **4 real content changes, 21 stat-only phantoms, 5 staged by someone else, 12 untracked** (§1) |
| EOL root cause | System-level `core.autocrlf=true` + a `.gitattributes` that only covers 6 patterns + a one-off bulk LF rewrite of 21 files + 56 `.py` files still CRLF on disk (§1.3) |
| Biggest duplication | 69 `blackwell_*` files = 262k LOC; ~15 copies of an FP8-E4M3 encoder; 4 tANS decoders; 5 codec-name lists that disagree; 3 sets of agent tools; 6 model loops (§3) |
| Top finding for the plan | The suite is green-able and the live product is small; the weight is a **default-off GPU experiment stack hanging off one 29k-line file.** Quarantining it is a move, not a rewrite. |

**Caveats (read these).** The graph is static: `importlib` with computed names is invisible, and "live" means *reachable*,
not *executed under default settings*. An independent junior verified 12 sampled chains (26 hops): 12/12 correct, 0 false
edges, but **all 12 were lazy / flag-gated** (e.g. `conformal_adaptive_compute_router` is live only if `conformal_top_k_alpha`
is set; its default is `None`). So "live" ≠ "used". String-literal file names count as launch edges only when the file can
launch code; the 14 modules that need such an edge are listed in the JSON (`summary.live_library_needing_string_edge`).

---

## 1. Working-tree hygiene

Snapshot 2026-12-11 00:24 (`git status --porcelain`, HEAD `3da6fa5`). Other agents are committing/staging while this is
written (README/DEPLOY/HANDOFF/spark_deploy.sh/`test_deploy_script_secrets.py` became staged, `inference_backend.py` and
its tests were committed, `local_agent.py`/`claude_company_router.py` were committed) so **re-run before acting.**

### 1.1 Classification

Method: `git diff --numstat`, `git diff --ignore-cr-at-eol --numstat`, `git diff-files`, `git hash-object --path` vs
`git rev-parse HEAD:<path>`, `git ls-files --eol`.

**A. Phantom "M": 21 files, content byte-identical to HEAD** (`git diff` empty, `hash-object` == blob id). All have
mtime 2026-12-10 16:47–16:49 (a bulk rewrite) and the index entry still records the pre-rewrite size (e.g.
`agent_hierarchy.py`: index 95,625 B vs disk 93,202 B = the CRLF→LF byte difference). That is a stale index stat cache,
not a change. **Recommendation: nothing to commit; steward runs `git update-index --refresh` (index-only write, no
tree/content change).** I did not run it.

`docs/MULTIMODAL_COMPRESSION_PLAN.md`, `native/taurus_sgl.c`, `qwen_learning/{adaptive_constant_learner, agent_hierarchy,
client, lagged_live_checker, qwen4_e8_native_runtime, scheduler_tools, sigil_12plus1_shortcut, sigil_torch,
taurus_qwen4_sgl_runner}.py`, `scripts/serve_compressed_5090.py`, `tests/test_{adaptive_constant_learner, agent_hierarchy,
lagged_live_checker, media_image_gen_wiring, native_zero_py_taurus, scheduler_tools, sigil_torch, taurus_qwen4_sgl_runner,
unbounded_gen_and_prefix_hit}.py`.

**B. Real content changes (unstaged): 2**

| file | diff | likely owner / purpose | recommendation |
|---|---|---|---|
| `docs/CHAT_PERFORMANCE.md` | +42/−4, no EOL component | Fable (noteboard roster: "UI, chat pipeline, bundle deploy"). Rewrites the deploy paragraph to say "deploy from the PC with `python scripts/spark_deploy_bundle.py`" because GitHub push hangs. | **Needs review, commit with its subject.** It documents `scripts/spark_deploy_bundle.py`, which is itself still *untracked* (below), so a doc that points at a non-committed script. |
| `native/Makefile` | +20/−0 | TAURUS native-BPE lane: new `taurus_bpe_cli` target + `bpe-clean`. Goes with the untracked `native/taurus_bpe*` files. | **Commit with the BPE set after `make taurus_bpe_cli` + `scripts/bpe_parity.py` pass.** |

**C. Staged by someone else (index ≠ HEAD): 5 — leave alone.** `README.md` (+1/−1), `docs/DEPLOY.md` (+1/−1; the diff
is the removal of a literal token string flagged in §4), `docs/HANDOFF.md` (+1/−1), `scripts/spark_deploy.sh` (+9/−2),
`tests/test_deploy_script_secrets.py` (new, 93 lines, a guard test for that exact problem). Looks like the steward's
in-flight "no literal secrets in deploy docs/scripts" commit.

**D. Untracked: 12 entries**

| path | size / mtime | likely owner / purpose | recommendation |
|---|---|---|---|
| `.claude/launch.json` | 655 B | Fable's dev-preview config (noteboard roster row) | Either commit as a dev convenience or add `.claude/` to `.gitignore`; the noteboard's own P0 row says "excluding `.claude/`". **Ignore it.** |
| `AGENT_NOTEBOARD.md` | 636 KB, 12-10 12:07 | Shared agent board; many `[DONE]`/"parked read-only" rows dated 12-08 are stale (e.g. Aegis `fdfcb1f`, "waiting for Vesper to run the suite"), and 0 mentions of the 12-10 work (BPE, inference_backend, intern lane) | **Stale / needs pruning.** Don't commit 636 KB of mixed state as-is. Keep it untracked or move it to `docs/archive/` after pruning. (A regex scan found no secret-like `token=…` lines in it, but the full secret scan is still the steward's job before any commit.) |
| `KESTREL_CONSOLIDATION_2026-12-08.md` | 10.9 KB, 12-08 | Kestrel's audit reconciliation; several statements are now false (§4) | **Stale → archive** (`docs/archive/`), do not leave at repo root. |
| `native/taurus_bpe.c`, `.h`, `taurus_bpe_cli.c`, `taurus_bpe_tables.h` | 44 KB / 4.7 KB / 8 KB / **245 KB generated** | TAURUS native BPE tokenizer lane (12-10 23:36–23:48) | **Commit as one unit with `scripts/bpe_parity.py`, `scripts/gen_taurus_bpe_tables.py`, `native/Makefile`.** Decide whether the 245 KB generated table is committed or built by `gen_taurus_bpe_tables.py` at build time (prefer the latter). Has parity script, no pytest wrapper found. |
| `scripts/bpe_parity.py` (58 KB), `scripts/gen_taurus_bpe_tables.py` (19 KB) | 12-10 23:36–23:48 | same lane | as above |
| `scripts/spark_deploy_bundle.py` (54 KB), `tests/test_spark_deploy_bundle.py` (28 KB) | **12-08** | Fable; claimed on the noteboard on 12-08, still never committed; `docs/CHAT_PERFORMANCE.md` (tracked) and `spark_deploy.sh` already reference it | **Needs review, then commit as-is** (they are 3 days old, referenced by tracked files, and its test is already present). Highest-value untracked item. |
| `scripts/repo_census.py` | new | this workstream | commit with this doc after review |

Also noteworthy: `opencode.json` and `helix-*.tgz` are not in `git status` (the tgz are `.gitignore`d); the 1.36 MB
`helix-comfy-deploy.tgz` and 6 other root tarballs sit in the repo root.

### 1.2 Counts

The first snapshot (≈23:45) had 42 entries (25 `M`, 17 `??`); by 00:24 there were 40 entries: **2 real unstaged, 21 phantom, 5 staged,
12 untracked** (`.claude/` counted as one). In between, `AGENTS.md`, `scripts/local_agent.py`, `scripts/claude_company_router.py`,
`inference_backend.py`, `backend_parity*`, `test_inference_backend/backend_parity`, `_fake_llm_server.py` were committed, and
`README/DEPLOY/HANDOFF/spark_deploy.sh/test_deploy_script_secrets` were staged.

### 1.3 Root cause of the EOL noise (and a proposed fix — not applied)

Evidence:

1. **`core.autocrlf=true` is set in the *system* gitconfig** (`C:\Program Files\Git\etc\gitconfig`); the repo
   `.git/config` has no override (`filemode=false`, `ignorecase=true` only) and the user gitconfig has only editor/identity.
2. `.gitattributes` forces LF for only: `*.py *.c *.h *.html *.sgl Makefile docs/MULTIMODAL_COMPRESSION_PLAN.md`
   (+ two `-text` vendor files). Everything else — `*.md`, `*.sh`, `*.service`, `*.timer`, `*.ps1`, `*.yml`, `*.json`,
   `*.cu`, `*.cpp` — falls under `autocrlf=true`: LF in the repo, **CRLF on checkout**, hence the recurring
   `warning: LF will be replaced by CRLF the next time Git touches it` (`README.md`, `docs/CHAT_PERFORMANCE.md`,
   `docs/DEPLOY.md`, `docs/HANDOFF.md`, `scripts/spark_deploy.sh`).
3. The `eol=lf` rule only landed in commit `bdfadc9` (12-10, "enforce LF via gitattributes"). `git ls-files --eol` now shows
   **65 tracked files with `i/lf w/crlf|mixed`**: 56 `.py` (all under the `eol=lf` rule!), 3 `.md`, 3 `.json`, 2 `.ps1`
   (`Start-HELIX.ps1`, `Connect-Spark.ps1`, mixed), 1 `.yml`. They are stat-clean *today*; the first tool that rewrites any
   of them (or any `git checkout`/stash) produces whole-file diffs.
4. Someone bulk-rewrote 21 files to LF at 16:47 on 12-10 without refreshing the index → the 21 phantoms in §1.1-A.
5. `scripts/spark_deploy.sh` and `helix.service` run on the Spark under bash/systemd; CRLF in a *working-tree* copy
   shipped by `scp`/`rsync` would break them. The current bundle path (`git bundle`) ships blobs, which are LF, so it is
   safe today; it is a latent hazard for any non-git copy path.

**Proposed fix (steward; blast radius noted):**

| step | change | blast radius |
|---|---|---|
| 1 | `git update-index --refresh` | index only; clears the 21 phantoms; no content change |
| 2 | add to `.gitattributes`: `* text=auto eol=lf`, then `*.sh *.service *.timer *.yml *.yaml *.json *.md *.cu *.cpp text eol=lf`, `*.ps1 text eol=crlf` (or lf), binaries `-text` (`*.png *.wav *.mp4 *.tgz *.safetensors`) | no index change (all tracked text is already LF, so `git add --renormalize .` should be an empty diff; **verify** with `git add --renormalize --dry-run .` first) |
| 3 | repo-local `git config core.autocrlf false` (and `core.eol lf`) | affects only this clone; removes the warnings |
| 4 | one-time rewrite of the 65 CRLF working files to LF (a script, not `git checkout`, so other agents' edits to those files are not lost) | **touches 65 files' mtime**; every agent with those open sees a change; do it in a quiet window and announce it on the board; running `pytest` mid-rewrite is unsafe |
| 5 | add a CI/pre-commit check: `git ls-files --eol | grep -v 'i/lf\|i/-text\|i/none'` must be empty, plus `tests/test_*` guard that `*.sh`/`*.service` contain no `\r` | none |

Do **not** do step 4 while the official benchmark or other writers are active.

---

## 2. Module census summary

Source: `scripts/repo_census.py` → `census.json` (per module: LOC, last commit date, heavy imports, imports,
imported-by, live-via chain, tested-by). 12 chains hand-verified (see caveats above).

### 2.1 Counts

| set | live | test-only | orphan |
|---|---|---|---|
| `qwen_learning/*.py` (336) | 286 (512,579 LOC) | 48 (92,177 LOC) | 2 (693 LOC: `vendor/homonculus_verifier.py` — no references anywhere; `vendor/reimann_group_compact.py` — loaded by byte-authenticated path from the compact arm, bypassed by import) |
| `scripts/*.py` (77) | 28 | 8 | 41 (includes `scripts/repo_census.py` itself, which nothing references by design) |
| native (`native/*`, 9) | 9 (Makefile root) | – | – |
| launchers/units/config (55) | 45 | – | 10 (`deploy/gpu/docker-compose.yml`, `deploy/searxng-settings.yml`, `docker/docker-compose.helix-ultimate.yml`, `comfyui_*.sh` ×4, `spark_finetune_run.sh`, `spark_qwen4_release.sh`, `install_windows_sync_task.ps1`) |

There are almost no true library orphans. The repo's pattern is the opposite: *every module is wired in somewhere (usually
lazily behind a flag) and has a test.* 328/336 library files have a direct test; the 8 without: `coding_bench`, `gpu_cli`
and six `vendor/` files. So "dead" here means "default-off and unproven on the production path", not "unreferenced".

Growth rate (last-commit date of library files): 52 files on or before 12-06, 25 on 12-07, **89 on 12-08, 64 on 12-09,
105 on 12-10**. 284 of 336 modules were last touched in the last five days; the oldest file in the repo is 12-05.

### 2.2 The hub (most important structural fact)

`qwen4_e8_native_runtime.py` (29,420 LOC) is imported only by `scripts/serve_compressed_5090.py`. It lazily imports 76
modules (e.g. `hlx_v5_self_evolving_compiler`, `blackwell_overdrive_v2`, `blackwell_hlx_ir_ptx_supercompiler`,
`conformal_adaptive_compute_router`, ...). Removing that single node from the graph un-lives **77 modules / 320,553 LOC**; also
removing `serve_compressed_5090` and `omni_harness` un-lives 97 modules (361,344 LOC). These are the "Blackwell overdrive"
generations. Hand-verified example chains: `gpu_ple_gather` is used only if `gpu_ple_gather == "on"`; `blackwell_chunked_prefill_ingest_turbo`
only if `ingest_prefill_turbo == "on"`; `blackwell_eagle_horizon_booster` only if the eagle readiness check passes.

### 2.3 Largest test-only modules (code that only tests import)

`blackwell_elastic_kv_vvram_pager` 4,691 · `blackwell_compressed_wire_vvram_cubin` 4,659 · `blackwell_adaptive_vvram_migrator` 4,626 ·
`blackwell_cluster_vvram_fabric` 4,290 · `learned_torch_cuda_hlx_compiler` 4,001 · `disaggregated_blackwell_fabric` 3,627 ·
`blackwell_omni_media_compressor_v2` 3,336 · `persistent_hlx_megakernel_graph` 3,284 · `gpu_resident_tans_moe_megakernel` 3,239 ·
`omni_voice_realtime_e8_codec` 3,101 … 48 in total (list in `census.json`, `status == "test-only"`). Also test-only:
`taurus_*` (4 modules, 12-10, the native-engine lane), `sigil_torch`, `team_mcp` (but it is a documented IDE entry point),
`telegram_bot` (80 LOC, no caller in repo).

### 2.4 Duplicate / near-duplicate families

* **`blackwell_*`: 69 modules, 262,245 LOC** (62 live-by-lazy-import, 7 test-only). Name pairs the tool flags as near-duplicates:
  `blackwell_parallel_tree_verify_cubin` ↔ `..._accept_cubin`; `blackwell_triton_kernels` ↔ `blackwell_triton_train_kernels`;
  version suffixes `blackwell_overdrive_v2` / `_v4_fp8_async_moe` / `blackwell_async_wgmma_pdl_overdrive` / `blackwell_cuda_overdrive`;
  `hlx_v3_toolchain` / `hlx_v5_self_evolving_compiler` / `helix_lang_ir` / `helix_lang_v2_triton_codegen` / `learned_torch_cuda_hlx_compiler`
  (4 "compiler" generations); `blackwell_speed_codesign_compressor` ↔ `blackwell_compression_time_speed_codesign` ↔ `blackwell_iqhq_to_speedpack_compiler`.
* `hlx_*`/`helix_*`: 11 modules, 42,396 LOC. `omni_*`: 10. `taurus_*`/`sigil_*`: native-engine lane (the parity-gated replacement path).
* Same filename in two dirs (all four are thin CLI wrappers, not duplicates): `delta_gate`, `frontier_episodes`,
  `qwen_benchmarks`, `training_budget` (`scripts/` vs `qwen_learning/`).
* Within scripts: `train_omni_brain` ↔ `_v2`; `frontier_gnfs_smoke` ↔ `_live_smoke`; 9 `benchmark_pass*/benchmark_*` one-shot benches.

### 2.5 Heavy-import cost on live paths

| entry | import-time modules | heavy at import time | lazily reachable |
|---|---|---|---|
| `python -m qwen_learning` (CLI + serve) | 9 | numpy (3 modules), gmpy2 (1) — **no torch** | 283 modules incl. torch/triton/transformers/cupy |
| `scripts/serve_compressed_5090.py` | 35 | torch (12 modules), triton (11), numpy (12), safetensors (2) | 144 |
| `scripts/night_autonomy.py` | 1 (+ Workflow lazily) | – | 270 |
| `scripts/local_agent.py` / `claude_company_router.py` | 11 | **numpy (3) + gmpy2** — for a stdlib HTTP client | 270 |
| `scripts/company_tick.py` | 1 | none | 27 |

Of the live modules (libraries + scripts), ~133 import `torch` at module level, ~102 `numpy`, 13 `triton`, 3 `safetensors`. None of those is on the default `python -m qwen_learning` import path; they load when a GPU/compiler/codec feature is touched.
**Cheap finding:** `qwen_learning/__init__.py` eagerly does `from .arms import VERSION`, so *any* `import qwen_learning.<x>` (including the tiny
`inference_backend`/`local_agent`/router) runs `arms` → numpy + gmpy2. Measured on this PC: `import qwen_learning.inference_backend` ≈ 235–266 ms vs ≈ 25–105 ms
for a stdlib-only baseline (noisy, CPU only, CUDA hidden). A lazy `__getattr__("__version__")` would make the router/agent CLIs truly stdlib-only
(`pyproject` `[project.scripts] helix = qwen_learning.__main__:main`, CI `import qwen_learning.arms` unaffected).

### 2.6 Interns and verification of this census

98 intern one-line module summaries (every non-live library + every non-live script) were generated one request at a time with
`python scripts/local_agent.py --intern` (≈40 s each; 0 failures; file `…\census\intern_summaries.jsonl`). A Haiku junior
spot-checked 12 of them (12 %) against the code: **8 accurate, 4 partly accurate, 0 wrong**; the failure mode is overclaiming
"verified/validated/cryptographic" where the code only prints metrics (e.g. `benchmark_pass10_shatter` — five sections, not four; the "cryptographic receipt" is a printed SHA-256).
Treat the intern text as description, not as proof of behaviour. Use them only to triage, never to justify a deletion.

---

## 3. The six consolidation targets

Legend: **live** = reachable from a live entry point, *default* = on in the shipped unit configuration.

### 3.1 One agent graph

| implementation | LOC | status | notes |
|---|---|---|---|
| `team.py` (+`team_runner.py`, `team_api.py`, `team_mcp.py`) | 2,689 + 1,029 + 504 + 400 | live (service `/api/team*` :849-1229, MCP stdio, UI, `harness_team_*` tools `harness_tools.py:914-1073`) | session graph (role, parent, `spawned_by`), topology flat/hierarchy/hybrid (`set_topology`:698), tasks with handoff/review/race, resource claims, proposals/votes; **cross-process `team.lock`** (:252), atomic JSON (:318/349); `MAX_SESSIONS=12` |
| `company.py` (+`worker.py`, `mailbox.py`, `company_tick.py`, `company_reconcile.py`, `instances.py`) | 1,458 + 1,039 + 327 | live; **the only stack deployed as OS processes** (`helix-worker@.service`, `helix-company-tick.timer`, `night_autonomy` → `company_reconcile`) | boss + ≤3 tiers, fanout ≤4, ≤8 members; **`company.lock`** and `mailbox.lock` cross-process |
| `agent_hierarchy.py` (+`agent_runtime_bridge.py`) | 2,423 + 104 | live (`/api/agents`, `harness_agent_*`, `overnight_companion`) | manager→lead→worker tree, scoped tools/context/schedules; **thread locks only** (:84-100) → two processes can race `agents.json`; zero imports to/from team or company; 1 test file |
| `peer.py` | 83 | live (`service.py:5805`) | HTTP instance↔instance chat, `MAX_TURNS=24` |
| `agent_app_builder.py` (6,399), `organism.py`, `omni_brain.py`, `specialist_model_orchestrator.py`, `split_brain*` | – | live/offline | **not agent graphs** (window apps / recipe evolution / model internals / tool dispatch / training) — exclude from the count |
| routers: `model_router`, `meta_router`, `strategy_router`, `router.py`, `scripts/claude_company_router.py` | – | | four different things called "router"; only `claude_company_router` is a service. `qwen_learning/router.py` is a GGUF LoRA-router stager, **not** an agent router |

*Overlap:* spawn/delegate/claim/handoff/message/board/tree/pause exist in all three of hierarchy/team/company; the model
sees three overlapping tool families (`harness_agent_*`, `harness_team_*`, `harness_company_*`); `delegate_task` is defined in
both `agent_hierarchy.py:1365` and `team.py:1822`; team writes to company (`_sync_company_mode`:612) and the mailbox
(`_mirror_to_mailbox`:1416) → two sources of truth; two per-member model loops (`team_runner.run_session_turn`:319 and
`worker.run_model_work`:434).

**Survivor: `team.py` as the graph + `mailbox.py` as the message store; `worker.py`/`company_*` kept as an optional
out-of-process *executor* of team tasks, not a second graph; `agent_hierarchy.py` retired into team.** (Junior's
recommendation; I agree, with one hard precondition below.)

*Migration steps:*
1. **Confirm what the Spark actually runs** (units only reference company/worker today; team may be UI-only there).
2. Port `AgentNode` extras (scoped tools, context section, schedule attachments, child-spawn gates) onto team session records; swarm `plan.json` → team proposal.
3. Alias `harness_agent_*` → `harness_team_*` for one release; route `/api/agents` (service.py:748-772) to team handlers.
4. Freeze `agent_hierarchy` writes; read-only importer for `agents.json/messages.jsonl/board.jsonl/runs.jsonl`; **do not delete state dirs**.
5. Collapse the two dual-writes into one adapter; unify limits (team 12 sessions vs company 8 members).
6. Pick one model-turn loop (`team_runner` vs `worker`) — only with parity evidence.

*Risk:* team.py is 126 KB; company is the only battle-tested process model; state migration. *Tests:* `test_team_coordination.py`,
`test_team_wave3_discovery.py`, `test_company.py`, `test_company_tick.py`, `test_worker.py`, `test_mailbox.py`,
`test_agent_hierarchy.py`, `test_harness_tools.py`, `test_autonomy_wiring.py`.

### 3.2 One scheduler

| mechanism | trigger / cadence | state | lock | live |
|---|---|---|---|---|
| systemd timers (6): company-tick `*:0/5`, sync 30 min, improve 1 h, gpu-tune 2 h, sleep 03:30, node-b Sun 04:00 | systemd | per job | foreground lease, `company.lock` | yes (all `Persistent=true`) |
| `ModelSchedulerDaemon` `scheduler_tools.py:1185` | thread in helix.service, 5 s poll | `schedules.json`, `schedule_runs.jsonl` | in-process RLock only | yes |
| `ResearchScheduler` `research_scheduler.py:15` | thread, 300 s + backoff | `research-control.json`, `research.sqlite3` | in-process | yes (lazy on first use) |
| `Sentinel`/`Autopilot` `sentinel.py:259/326` | thread, 60 s | `neverending-conversation.json`, `goals.json` | **none** | on request |
| `scripts/night_autonomy.py` | systemd loop, 180 s | `night-autonomy.jsonl` | none (yields to foreground lease) | yes (`helix-autonomy.service`, `Restart=always`) |
| `helix-worker@` | systemd loop, 30 s | `workers/<id>/actions.jsonl` | company.lock | not enabled by deploy |
| `IdleGPUSelfDistillScheduler` `idle_gpu_self_distill_scheduler.py` (4,306 LOC) | idle-gated thread | `idle_optimizer_ledger.json` | lease file | **no live caller found** (only `qwen4_e8_native_runtime.py:20943`) |
| `scripts/spark_overnight_mode.py` | manual loop, 180 s | `overnight_companion.json` | none, **no foreground yield** | manual only; no test imports it |
| `install_windows_sync_task.ps1` | Windows task, 30 min | `state/sync/*.json` | none | script only; duplicates `helix-sync.timer` |

*Overlap:* five job-queue holders with different id/status/receipt formats; six model-calling loops each re-implementing bounded
sleep + foreground wait + logging; two sync drivers at the same cadence; `foreground.activate()` overwrites an existing lease
(`foreground.py:30-41`) and both maintenance wrappers only check that a token was printed (`spark_sleep_maintenance.sh:66-75`,
`spark_node_b_maintenance.sh:51-57`) → on Sundays the daily sleep (03:30 + ≤15 min jitter, 65 min timeout) can overlap the
weekly node-b (04:00 + ≤20 min jitter): both stop llama. *(read from code; not confirmed at runtime).*

**Overnight-theater verdict (requested check): CONFIRMED.** `scripts/spark_overnight_mode.py` per cycle makes **one chat call**
(`max_tokens=320`, system prompt "Reply concisely with: Focus, Action, Verification"; user prompt "Propose and summarize one verified
step"), prints the text, and optionally calls `run_companion_checkin`, which is another chat call (`max_tokens=280`) plus
duplicate-goal pruning of `goals.json`. It **executes no tool, runs no test, verifies nothing and writes no receipt for the proposed
action**. The only persisted effects are a cycle counter and de-duplicated goals. The `summary` default
`"verified state hygiene and ready for scheduled skill/tool study"` is a hard-coded string that is logged as the cycle result even
when the model call fails; the module docstring claims "bounded, receipt-verified learning + reversible environment-customization
cycles". `grep` finds no test importing it and no unit starting it. By contrast `night_autonomy.py` runs `Workflow.run_auto`
(model + harness tools, gated), `company_reconcile`, and `run_learning_loops_tick` (six gated learning loops), logs
`night-autonomy.jsonl` with tool counts, and wraps the client in `foreground.yielding`.
→ **Add "turn overnight mode into a real verified job queue" to the plan (Phase 3, item 7).**

**Survivor:** *systemd stays the only trigger layer* + one `jobs` table (`{id, cadence, argv, budget, lock{name,kind,exclusive}, gate, state, restart}`);
in-process daemons become job kinds owned by `helix.service` only; a single exclusive `maintenance` flock for sleep/node-b/gpu-tune; one
`repo-sync` lock for both sync drivers; `spark_overnight_mode` folded into `night_autonomy` (`--companion on`) *only after* it gets a verified
step (see above). Full mapping table of every mechanism: `…\census\schedulers.md`.

*Migration:* (1) add the exclusive `maintenance` flock to the two wrappers + gpu-tune (smallest safe fix, no refactor); (2) `jobs.json` +
`python -m qwen_learning jobs run <id>`; (3) re-point each timer's ExecStart; (4) retire spark_overnight_mode/the Windows task only after
equivalents run. *Risk:* every timer is on the Spark (not touchable from here); a lock bug can stall nightly training. *Tests:*
`test_scheduler_tools.py`, `test_research*.py`, `test_company_tick.py`, `test_worker.py`, `test_serve_port_conflict.py`, `test_adapter_lifecycle_scripts.py`,
`test_spark_deploy_bundle.py`.

### 3.3 One inference-backend contract

*(owned by the parallel lead — cross-reference, not redone: `qwen_learning/inference_backend.py`, `docs/INFERENCE_BACKEND_CONTRACT.md`.)*
That lead's deliverable already contains the contract (`InferenceBackend` protocol, `ChatRequest/ChatResponse/Receipt`, `BackendPool`,
`OpenAICompatHTTPBackend`, `AnthropicMessagesHTTPBackend`, `TaurusNativeBackend` stub), the parity harness (`scripts/backend_parity.py`), the
inventory of ~25 call sites and a migration table. Census-side additions only:

* **Live callers still bypassing it** (from that doc + census): `client.py:LocalClient` (11 callers: `workflow`, `worker`, `team_runner`, `service`,
  `evaluation`, `adapter_trial`, `night_autonomy`, `spark_overnight_mode`, `tool_policy_ab`…), `omni_harness.execute_chat`,
  `lagged_live_checker.make_http_helper_fn`, the four benchmark clients (`run_official_qwen4_benchmarks`, `bench_qwen4_modelcard`, `bench_long_context_niah`, `qwen_benchmarks`), `neural_embeddings`.
* **The `/v1` surface is three different servers** (service.py, `serve_compressed_5090.py`, llama-server) with three auth rules (§3.6).
* Only `local_agent.py` and `claude_company_router.py` are migrated (the two files already committed in this window).
* Consolidation edge: `service.py:_inference` + `/v1/messages` should become the *consumer* of the contract (item 5 of that migration plan) so
  `TaurusNativeBackend` can be swapped by config. **Parity rule:** nothing replaces llama/NVIDIA components without the parity harness evidence.
* *Tests:* `test_inference_backend.py`, `test_backend_parity.py`, `test_local_agent.py`, `test_anthropic_company_bridge.py`, `test_serve_compressed_5090.py`.

### 3.4 One codec registry

Detailed inventory (≈45 modules): `…\census\codecs.md`. Facts that matter:

| layer | implementations | notes |
|---|---|---|
| E8 base | `e8_lattice_compressor.py:718-979` (`quantize_e8`, `PackedE8Weight`:944, Spin(8) rotors) — 93 non-test refs, 32 test files | live core; also holds a *prototype* Leech/Golay (1788-2010) |
| entropy stage (tANS) | `tans_lattice_codec.py:697/817`; GPU decode `gpu_resident_tans_moe_megakernel.py:193`; **turbo re-implementation** `blackwell_turbo_e8_codec.py:2008-2461`; C `cpp/helix_ggml/ggml_helix_e8.h:170` | **4 decoders, 3 encoders** of the same `HTAN` stream; 4th (Turbo) is a duplicate encoder |
| Leech | `leech24_tans_codec.py:320/988/1247` | production; builds on E8 + tANS |
| Ultra-Squeeze | v2 `ultra_squeeze_v2_pipeline.py` (E8 spin8 LDLQ + tANS); v3 `ultra_squeeze_v3_fractal_tcq_codec.py` (D4 fractal + TCQ) + `fractal_3d_cube_compressor.py` + `non_uniform_trellis_e8_vq.py`; GPU twin `gpu_batched_ultra_v3_ops.py` | **v3 imports v2** (`stream_ultra_squeeze_v3.py:1736`), so v2 is a dependency, not dead; 14 modules here are live only via a string-launch edge |
| LLM production path | `scripts/stream_compress_hf_model.py` (9,846 LOC, v2.7.2) with codec **tuples** `PLE_CODECS:129 UNIFIED_CODECS:145 COLD_CODECS:153 WARM_CODECS:162` and a load-side **if-chain** on slot `kind` (~4183-4193) | names in tuples ≠ slot `kind` strings (`bitnet158` vs `cold_shared_basis_bitnet158`) |
| media | `scripts/stream_compress_omni_media.py` (lane enum:524) vs `blackwell_omni_media_compressor_v2.py` (codec constants:125-128); allow-list `compressed_media_specialists_runtime._SUPPORTED_COMPRESSED_CODECS:125-138` (wave-numbered IDs) | two compressors, two index schemas |
| KV | `fractal_kv_100m`, `spectral_wavelet_kv_compressor`, `e8_simhash_dag_kv_dedup` (own magics), `blackwell_elastic_kv_vvram_pager.KVPageCodec`, `blackwell_fp8_nvfp4_kv_attention_cubin`, GGUF E8-KV 88/120 B | 6+ KV encodings |
| FP8/NVFP4/LUT2 | ~15 copies of an FP8-E4M3 encoder; 4 NVFP4/MXFP4 packers; 3+ LUT2; two "speed-codesign" engines (`blackwell_speed_codesign_compressor` vs `blackwell_compression_time_speed_codesign` with the only documented shard magic `HLXFP8C\0`) | |
| cross-language | GGUF ggml types 40–43 (`export_helix_gguf.py:77-80` ↔ `ggml_helix_e8.h`), tANS header 536 B, magic `HTAN` | matched **by text comparison only**; `cpp/helix_ggml` not built here, `third_party/llama.cpp` not vendored; `export_helix_gguf.py` has no CLI caller, tests only |
| wire (not weights) | `blackwell_cluster_vvram_fabric.py:101-118` vs `dual_blackwell_disagg_spec_fabric.py:225-233` | **conflicting integer IDs** (ZLIB=3 vs ZLIB=1) — never merge naively |
| exclude (not codecs) | `quantize.py` (int8 policy JSON), `compact_arm.py` (integer factorisation), `dyadic.py`, `packed_int2/torch_int2` (learner MLP) | name-collision hazards |

There is **no central registry**; no magic→decoder dispatch exists, each decoder checks its own magic.

**Survivor:** a *thin* `qwen_learning/codecs/` registry (alias table + capability record), **not** a rewrite: `name → {family, encode_fn, decode_fn, magic/format_id, ggml_type|None, kv|weights|media|wire, parity_test}`, layered E8 (base quantizer) →
tANS (entropy) → shape-set plug-ins (E8 / Leech / fractal-TCQ); wire codecs in their own namespace.
*Migration:* (1) build the alias table from the 5 name lists (hf tuples, slot kinds, media allow-list, omni v2 enum, GGUF type ids) + a test that
every name in every list resolves; (2) route the load-side if-chain and the media allow-list through it; (3) dedupe encoders one at a time
(FP8-E4M3 first) *each behind a bit-exact cross-decode test*; (4) decide v2 vs v3 and speed-codesign #1 vs #2 owners with data.
*Risk:* parity ("parity or it doesn't ship"): 4 tANS decoders, 4 Voronoi decoders, 15 FP8 copies need cross-decode matrices; on-disk formats must not change.
*Tests:* `test_e8_lattice_compressor*`, `test_tans_lattice_codec*`, `test_blackwell_turbo_e8_codec.py:201` (bit-exact), `test_gpu_resident_tans_moe_megakernel.py:171`, `test_blackwell_iqhq_to_speedpack_compiler.py:130`, `test_stream_compress_hf_model*`, `test_ultra_squeeze_v2_pipeline.py`, `test_stream_ultra_squeeze_v3.py`, `test_helix_ggml_export.py`.

### 3.5 One tool registry

*Already mostly one.* `harness_tools.harness_tools_schema()` (`harness_tools.py:81`) currently returns **87 tools** (verified by calling it on CPU), dispatched by
`execute_harness_tool` (:615). It already *absorbs* `agent_app_builder` (:398-400), `scheduler_tools` (:408-409), `agent_hierarchy` (:413-414) and
`context_library_tools` (:1918). Everything else is a view or an island:

| surface | role | verdict |
|---|---|---|
| `harness_tools.py` | registry + dispatch (87 tools; name groups: memory, tune, settings, instance/company, team, library, schedule, agent/board, media generation, builder/tool-define, self-edit/env, windows/terminal) | **survivor** |
| `chat_tools.py` | role-narrowed view: `tool_schemas(role)`:108, `admit`:127, `run_tool_call`:725, inline `<tool_call>` parsing | keep as the *policy/admission* layer over the registry |
| `extensions.py` | user-defined tools/skills/panels composed from existing harness calls (`harness_tool_define`, `MAX_TOOLS=16`) | keep; it is composition, not a registry |
| `mcp.py` | JSON-RPC adapter over `tools_schema()` | keep (adapter) |
| `team_mcp.py` | **second** MCP server with its own team tools (join/messaging/tasks/locks/consensus), own dispatch | fold into `mcp.py` behind a `--toolset team` flag |
| `omni_harness.omni_harness_tools_schema()`:106 | **separate registry of 8** (`omni_image_generate`, `omni_voice_speak`, …) + `dispatch_tool`:1322 + `/api/omni/tools` | merge into `harness_tools` as a plugin namespace |
| `tool_policy.py`, `tool_docs.py` | gate + docs | keep |
| **two custom-tool systems**: `agent_app_builder` (`harness_create_tool`, `harness_run_custom_tool`, `export_tool_schemas`:4803) **vs** `extensions` (`harness_tool_define`, `harness_tool_list`) | duplicate concept | pick one (extensions: it has limits, audit and a name pattern) |
| name-space triplets | `harness_agent_*` / `harness_team_*` / `harness_company_*` (see §3.1); `harness_self_improve` / `harness_learner_artifacts` etc. | resolves when the agent graph does |

*Migration:* (1) **diff all schema sources** by tool name (script, 30 lines) to prove the table above; (2) turn each module's `get_*_schemas()`/`dispatch_*()` pair into a
formal plugin interface `register(registry)` and have `harness_tools` iterate plugins; (3) move omni's 8 in; (4) retire one custom-tool system; (5) `team_mcp` → `mcp`.
*Risk:* tool names are model-visible (prompting, policy A/B in `scripts/tool_policy_ab.py`, learned priors in `action-priors.json`); keep aliases. *Tests:*
`test_harness_tools.py`, `test_chat_tools.py`, `test_extensions.py`, `test_mcp*.py`, `test_tool_policy.py`, `test_agent_app_builder.py`, `test_scheduler_tools.py`, `test_agent_hierarchy.py`, `test_omni_*`.

### 3.6 One managed service surface

| surface | port / bind | started by | auth | routes |
|---|---|---|---|---|
| `service.py` (harness/UI/API) | **8094** `0.0.0.0` on Spark via `helix.service`; default **8092** loopback elsewhere (Start-HELIX, Dockerfile) | systemd / launchers | `X-Qwen-Token` (random if absent on 0.0.0.0), Host/Origin checks, `/v1` has its own key rules | ≈95 (4 unauth GET, 4 `/v1`, 32 auth GET/DELETE, 55 auth POST) |
| Omni gateway `omni_harness.py:2166` | 8093 loopback (docker: 0.0.0.0 with token) | `helix-omni-gateway.service`, compose, `docker/entrypoint.sh` | token; refuses non-loopback without it | 18 |
| split-brain learner | 8199 `0.0.0.0` | unit, `Restart=on-failure` (all others `always`) | token; **empty token ⇒ open on loopback** | 4 |
| `serve_compressed_5090.py` | 8000 loopback | `launch_helix_5090.ps1` (manual) | optional `--api-key`; default none | 5 |
| llama-server | 8091 | `llama.service` (+ never-enabled `llama-opt-mtp.service`) | none | – |
| Team Studio standalone `team_api.py` | 8095 default | **nothing in repo**; embedded copy already in service.py | token, **empty ⇒ open**, `?token=` in URL accepted | ~6 |
| `claude_company_router.py` | 8787 | manual | – | `/v1/messages`, `/router/stats`, `/health` |
| Piper TTS, ComfyUI :8188, music :8189 | 18031/8188/8189 | manual / docker | none | 2 / – / 7 |
| `anthropic_bridge`, `telegram_bot`, `router.py` | – | – | libraries / outbound client; not services | |

**Facts for the service-surface consolidation item:**
* **`helix.service` has exactly one tracked copy, `/helix.service` at the repo root** (every other unit lives in `deploy/`; `deploy/helix.service` does not exist; history: 10 commits, newest `19b6de4` backoff fix). `scripts/spark_deploy.sh:146` installs `"$ROOT/helix.service"`.
  Other "copies": the excerpt + table row in `docs/DEPLOY.md` (stale: said all units `Restart=always`, listed a literal token; the token removal is staged), and **the live `/etc/systemd/system/helix.service` on the Spark, which I could not read (no Spark access)**. Evidence the live copy has drifted: live `:8094/health` reports `max_context_tokens: 1073741824` but the tracked unit sets `HELIX_MODEL_MAX_CONTEXT_TOKENS=1048576`; KESTREL says live has `HELIX_OPEN_REGISTRATION=on`, which is not in the tracked unit; the notebook says the sudo install of the current unit was still "pending". I cannot confirm a "three copies" count from the repo alone (one tracked + one doc excerpt + one live unreadable).
* **Spark `:8095` is a manually launched HELIX instance outside systemd (PID 3031282, per the coordinator).** Consistent with my check: GET `http://192.168.68.63:8095/health` returns the *service.py* health payload (HTTP 200, identical to `:8094`), not `team_api`'s (which has no `/health`), and nothing in the repo starts anything on 8095. An unmanaged second instance sharing the state dir is a split-brain risk with `helix.service` and invisible to `systemctl`.
* **`scripts/spark_deploy.sh` does not just restart active units: it `enable`s `helix.service`, `llama.service`, `helix-autonomy.service` (:199-200), the Omni gateway (:203, if `~/ft-venv` exists), the split-brain learner (:208), and the company-tick/gpu-tune/improve/sync timers**, and its own header says "pull + HELIX + autonomy + verify". On a Spark where those were deliberately stopped (e.g. autonomy during a benchmark/maintenance window, the omni gateway before its checkpoint is ready), a routine deploy starts them. Needs an explicit `--units` allow-list / "only touch units that are currently active" mode.
* Port collisions: **8094** = harness (helix.service) = compose llama-server (`docker/docker-compose.helix-ultimate.yml:66`) = `launch_helix_5090.ps1` UI = the Spark SSH tunnel; **8092** is the code/launcher default but the unit uses 8094; **8095** also appears as a Spark UI port in `blackwell_cluster_vvram_fabric.py:161`.
* Unauthenticated-by-default listeners: team_api (empty token), piper, music, ComfyUI, serve_compressed_5090, llama; split-brain open on loopback when no token; `docker/entrypoint.sh:19-20` still passes `--token` on argv.
* The `/v1` API is served by three different processes.

**Survivor:** one **`helix.service` template** — `helix@<role>.service` (`serve`, `omni`, `learner`, `autonomy`, `worker`, optional `team`), all sharing one `--state`, one auth scheme, one env file, one health contract (`/health` with `role`, `version`, `git_sha`), generated from a single table (the same `jobs`/`services` table as §3.2); `deploy/` becomes the only home of unit files (move root `helix.service` there); deploy script installs, never enables-by-default, and only (re)starts units that are active or named.
*Migration:* (1) read-only inventory of the live Spark units/processes by the Spark owner (`systemctl list-units 'helix*'`, `ss -ltnp`) → fixes the "three copies" ambiguity; (2) fix `spark_deploy.sh` enable/start semantics; (3) move `helix.service` into `deploy/` + update `spark_deploy.sh`, `spark_deploy_bundle.py:98/343-377`, `tests/test_serve_port_conflict.py:73-77`; (4) adopt `:8095` into a unit or stop it; (5) one port map in `docs/DEPLOY.md`. *Risk:* every step touches the live Spark (needs approval); port changes break the UI tunnel. *Tests:* `test_serve_port_conflict.py`, `test_spark_deploy_bundle.py`, `test_deploy_script_secrets.py`, `test_adapter_lifecycle_scripts.py`, `test_sentinel_review_fixes.py`, `test_settings.py`.

### 3.7 Summary table

| target | implementations today | proposed single survivor | first safe step |
|---|---|---|---|
| agent graph | team, company(+worker/mailbox), agent_hierarchy, peer | **team.py + mailbox** (company/worker = executor) | alias `harness_agent_*`→`harness_team_*`; confirm what Spark runs |
| scheduler | 6 timers, 4 in-process daemons, 2 loop units, 1 manual loop, 1 Windows task | **systemd timers + one `jobs` table; one exclusive `maintenance` flock** | add the flock to sleep/node-b/gpu-tune wrappers |
| inference contract | LocalClient, 4 benchmark clients, omni, lagged checker, router, local_agent | **`inference_backend.py`** (other lead) | migrate benchmark clients *after* the official run ends |
| codec registry | 5 name lists, ~45 modules, 4 tANS decoders, ~15 FP8 copies | **`codecs/` alias table + layered E8→tANS→shape sets** | alias table + "every name resolves" test (no behaviour change) |
| tool registry | `harness_tools` (87) + omni (8) + team_mcp + 2 custom-tool systems | **`harness_tools` + plugin interface** | name-diff script; move omni's 8 |
| service surface | 8 listeners, 1 tracked unit + 1 doc excerpt + 1 unreadable live copy + 1 unmanaged :8095 | **`helix@<role>.service` template, all in `deploy/`** | Spark-side read-only inventory; fix deploy enable/start semantics |

---

## 4. Claims vs reality

(Junior-verified against the repo with grep/read, spot-confirmed by me where marked ✔. Tables with ~100 checked claims:
`…\census\claims_handoff.md`, `claims_readme.md`, `claims_other.md`. Docs were not edited.)

| # | claim (doc) | reality | severity |
|---|---|---|---|
| 1 | `docs/HANDOFF_NEXT_SESSION.md:21` "Spark :8094/:8095 both synced + running" | `:8094` = `helix.service` (which the coordinator reports crash-looped ~8,500× before `19b6de4` added backoff / exit-75 on EADDRINUSE ✔ commit message). `:8095` has **no unit and no code default**; live it is a manually launched instance (§3.6) answering with the harness payload. | HIGH |
| 2 | `HANDOFF_2026-12-07.md:9-11` "origin/main synced at 754b759; local = Spark = origin" | origin/main later at `57f4bec`; notebook says push hangs from Windows; docs/CHAT_PERFORMANCE now says deploy by bundle because push hangs | HIGH |
| 3 | handoff "Mersenne hard cap 2M/4M" (12-07:127,332) | `MERSENNE_HARD_CAP = 20_000_000` (`frontier_engines.py:33`) | HIGH |
| 4 | `HANDOFF_NEXT_SESSION:19` "GPQA 9/10" | first-10-items number; checkpoint now 198 items, 87 passed (44 %) | HIGH |
| 5 | `KESTREL_CONSOLIDATION:46` `serve-1m-vision.sh` "now defaults to `1.5m_2slot_q4v`" | script default is `1m_1slot_q8` (:85); DEPLOY.md agrees | HIGH |
| 6 | `docs/DEPLOY.md:12` token row; `:38` "all units Restart=always, all enabled at boot" | tracked unit has no `--token`/uses `HELIX_UI_TOKEN` (literal-token removal now staged — **if it was ever live, rotate it**); `helix-split-brain-learner` is `on-failure`; six timer-driven oneshots have no `Restart` | HIGH (secret hygiene) / MED |
| 7 | `docs/DEPLOY.md` "47 settings"; README:261 + FEATURES:322 "48 entries" | `settings.py` has 94 entries (SETTINGS.md itself says 94) | MED |
| 8 | `API.md:172` "32 messages / 600,000 chars" chat cap | `_chat_limits()` is (100,000 / 100,000,000, "no practical cap"); 600k is `client.py MAX_PROMPT_CHARS` | MED |
| 9 | `docs/CHAT_PERFORMANCE.md:124,129` `--enable-sleep`, `undo-<commit>.sh` | **TRUE, but one half lives only in an untracked file.** `--enable-sleep` is in `spark_deploy.sh` (also in HEAD); `undo-<commit>.sh` is generated by `scripts/spark_deploy_bundle.py:437,657,721`, which is **untracked** (the junior's "appears nowhere" was wrong — I corrected it by grep). The tracked doc therefore describes behaviour that does not exist in any committed file. | MED |
| 10 | `KESTREL:23` "`test_settings.py` fails on 9 `HELIX_DEPLOY_*` tokens — STILL BROKEN" | no `HELIX_DEPLOY_` token exists any more (renamed `SPARK_DEPLOY_*`); the test was **not run** by me | STALE |
| 11 | `LIVE_ACCEPTANCE.md:7` "299 tests passed" | 4,196 tests collected; scope of the 299 undefined | MED |
| 12 | DOT handoff "eight factor strategies" | `arms.py:98-106` lists 16 | LOW |
| 13 | HANDOFF "MTP drafter complete" (NEXT:33) | `qwen4_mtp_drafter.py` exists (+ 915 MB head file), **nothing imports it** except its test; decode-loop wiring not done | MED |
| 14 | docs: Spark IP `192.168.68.63` | code defaults for SearXNG/Whisper use `192.168.68.68` (`agent.py:328`, `settings.py:308,332`, `voice.py:18`) | MED |
| 15 | `12-07:51,265` ComfyUI "NOT installed" vs `:91,:310` "runs" | self-contradictory | LOW |
| 16 | docs of "PC path": `C:\code\HELIX-v0.3` vs DOT's OneDrive path | two canonical roots | LOW |
| 17 | `spark_overnight_mode.py` docstring "bounded, receipt-verified learning cycles" | one chat call, no tool, no receipt (§3.2) | HIGH (misleads the operator about what runs overnight) |
| 18 | `AGENT_NOTEBOARD.md` roster/open-task rows | 12-08 state; "waiting for Vesper to run the suite", "P0 push", none of the 12-10 work (BPE, inference_backend, intern lane) | MED |
| 19 | `README.md:111` lists `helix.service` among units "deploy restarts" | no `deploy/helix.service`; the file is at the root | LOW |
| 20 | (from §3.6) `spark_deploy.sh` comment "restart" | it also **enables** autonomy, omni gateway, learner and timers | HIGH |
| 21 | CI (`.github/workflows/ci.yml`) runs `pytest tests/` on ubuntu + windows | the notebook says the learner socket tests fail on Windows and 10 tests skip without GPU/Spark; CI has never been shown green for the current tree | MED (unverified) |

Contradictions between docs: canonical Spark repo path consistent (`/home/nollspark/helix`); two PC root paths; model name consistent (Qwen4-35B-A3B on Spark :8091, E8-IQHQ on PC :8000).

---

## 5. Phased cleanup plan

Rules: every step is independently revertible; the test suite stays green after each; nothing here is applied. "Verify" commands are run by the steward/owner with `CUDA_VISIBLE_DEVICES=-1` and never while the official benchmark is mid-run.

**Phase 0 — zero code risk (can start immediately, ~1 h)**
1. **Clear the 21 phantom entries**: steward `git update-index --refresh`. *Blast radius:* index only. *Verify:* `git status --porcelain | wc -l` drops by 21; `git diff --stat` unchanged.
2. **Land the in-flight work as three coherent commits** (steward): (a) deploy-secrets set already staged (README/DEPLOY/HANDOFF/spark_deploy.sh + `test_deploy_script_secrets.py`) → verify `pytest tests/test_deploy_script_secrets.py tests/test_serve_port_conflict.py -q`; (b) Fable set: `scripts/spark_deploy_bundle.py`, `tests/test_spark_deploy_bundle.py`, `docs/CHAT_PERFORMANCE.md` → verify `pytest tests/test_spark_deploy_bundle.py -q`; (c) BPE set: `native/taurus_bpe*`, `native/Makefile`, `scripts/bpe_parity.py`, `scripts/gen_taurus_bpe_tables.py` → verify `make -C native taurus_bpe_cli` then `python scripts/bpe_parity.py` (CPU). *Blast radius:* additive files only.
3. **Secret hygiene**: confirm the token literal that was in `docs/DEPLOY.md:12` is not live; rotate if it is. *Verify:* `pytest tests/test_deploy_script_secrets.py`.
4. **Park stale root docs**: `KESTREL_CONSOLIDATION_2026-12-08.md`, `GEMINI_*.md`, `HANDOFF_2026-12-07.md`, `DOT_HANDOFF.md`, `IDEAS_BEYOND.md`, `WILD_IDEAS.md`, and the self-contained geometry-release set (`GEOMETRY_*.md`, `package_geometry_release.py`, `verify_geometry_release.py`, `RELEASE.json` 390 KB) → `docs/archive/` (steward `git mv`). *Blast radius:* `package_geometry_release.py:38-39` lists those names (move as a unit); `tests/test_page_reading.py:177` mentions `HANDOFF_2026-12-07.md` in a file-name list (check whether it requires the file); code docstrings cite IDEAS_BEYOND/WILD_IDEAS only in comments. *Verify:* `grep -rn "<name>" --include=*.py --include=*.md --include=*.sh .` then `pytest tests/test_page_reading.py -q`.
5. **Ignore/prune scratch**: `.claude/` → `.gitignore`; decide the fate of `AGENT_NOTEBOARD.md` (prune to current state or archive); the 7 root `helix-*.tgz` are already ignored. *Verify:* `git status`.

**Phase 1 — repo-wide hygiene (30 min of quiet window)**
6. **EOL fix** (§1.3 steps 2-5). *Verify:* `git ls-files --eol | grep -c 'w/crlf'` → 0; `git add --renormalize --dry-run .` empty; `pytest tests/test_*scripts* -q`.

**Phase 2 — quarantine, don't delete (each is reversible, suite stays green)**
7. **Archive the 41 orphan one-off scripts** (`scripts/benchmark_pass6…10`, `frontier_*_smoke`, `run_round29/30`, `comfyui_*smoke/bench/tune`, `train_omni_brain*` …) → `scripts/archive/` or a `scripts/lab/` dir. No test or unit references them (verified by the census: `referenced_by == []`, tests: none). Keep the ones with doc mentions (`benchmark_exclusive.py` is a useful "free the GPU for a benchmark" helper). *Blast radius:* docs that mention paths. *Verify:* re-run `python scripts/repo_census.py`; `pytest -q` collect-only count unchanged (4,196).
8. **Quarantine the 48 test-only modules + their tests** into `qwen_learning/lab/` (or `archive/`) as *pairs*: each is imported by exactly its own test(s). Moving the pair keeps tests green if the test's import path is updated mechanically; alternatively leave in place and mark them with a pytest marker `lab` excluded from the default CI. Start with the ones that have no doc mentions and `last_commit` ≥ 3 days old. *Verify:* collect-only count drops by exactly those tests; `pytest -q -x tests/test_<paired>.py`.
9. **Fold `qwen4_e8_native_runtime.py`'s flag-gated satellites**: for each of the 77 hub-only modules list the flag that enables it and its default; flags that are default-off *and* have no benchmark receipt go to `lab/` (the hub's lazy imports become a try/except-ImportError). *Blast radius:* the 5090 serving path; **requires parity evidence on the GPU** (not from agents: coordinator-assigned GPU window). *Verify:* `pytest tests/test_serve_compressed_5090.py tests/test_qwen4_e8_native_runtime*.py -q` (CPU) + a GPU parity run by the benchmark owner.

**Phase 3 — the six targets, in this order** (cheapest/most-leverage first)
10. **Scheduler**: exclusive `maintenance` flock for sleep/node-b/gpu-tune (+ overnight-mode → verified job queue per §3.2). *Verify:* `bash -n` on the wrappers + new unit test that two lock holders exclude each other; dry-run on the Spark by the owner.
11. **Tool registry**: schema-diff script, omni plugin, retire one custom-tool system.
12. **Codec registry**: alias table first (no behaviour change), then FP8-E4M3 dedupe behind cross-decode tests.
13. **Agent graph**: alias tools, `/api/agents`→team, importer, freeze hierarchy.
14. **Service surface**: Spark inventory, deploy-script semantics, `helix@.service` template, adopt/stop :8095.
15. **Inference contract**: migrate the 4 benchmark clients and `LocalClient` (other lead's table), after the official benchmark has finished.

**Top 10 actions in proposed order** (for the report): ① `git update-index --refresh` · ② commit the staged secrets set · ③ commit Fable's bundle-deploy set · ④ commit the BPE set after `make`+parity · ⑤ rotate/confirm the DEPLOY.md token · ⑥ fix `.gitattributes` + normalise 65 CRLF files · ⑦ archive stale root docs + geometry-release set + prune the notebook · ⑧ add the exclusive `maintenance` lock (O5) and fix `spark_deploy.sh` enable-semantics · ⑨ archive the 41 orphan scripts, then quarantine the 48 test-only modules, then the 77 hub-only ones (GPU parity first) · ⑩ build the alias tables (codec names, tool names, agent tool names) — the no-behaviour-change step of three of the six targets.

---

## 6. Shortcuts and innovation threads

* **The product is smaller than the repo.** `python -m qwen_learning` imports 9 modules at start; the live product (service, workflow, harness, memory, factoring arms, learner, units) is the 90 import-time modules. The remaining ~200 "live" and 48 test-only modules are a GPU/compiler/codec experiment space that is default-off and mostly proven only by its own unit tests. Treat it as a *lab package* with its own CI tier.
* **One 29k-line file anchors 53 % of the library.** Splitting `qwen4_e8_native_runtime.py` along its 76 lazy-import seams (or just moving the default-off ones out) gives a reviewable serving core.
* **A "tools registry" already exists.** The consolidation is a diff + plugin interface, not a design (87 tools in one function).
* **`qwen_learning/__init__.py` eagerly imports `arms`** (numpy + gmpy2) for `__version__`: ≈150 ms per cold start for every tiny CLI/router and a hard dependency for a client that should be stdlib-only. One-line lazy `__getattr__` fix.
* **Parity infrastructure exists and is reusable.** `scripts/backend_parity.py` + `tests/_fake_llm_server.py` are exactly the harness the codec/tANS/FP8 dedupes need ("same inputs, bit-exact"): extend them with a `codec_parity.py` matrix rather than building a new one.
* **Tests are 4,196 across 358 files; 328/336 modules have a direct test.** A fast-core marker (`-m "not lab"`) cuts the default run to the live product; `pytest --durations` (CPU) would show the real split.
* **systemd already provides jitter, persistence, timeouts and locks-by-unit.** The scheduler consolidation should *delete* code (research/scheduler daemons keep, overnight mode and Windows task go), not add a scheduler.
* **Heavy cost isn't on the hot path:** import time for the service is small. The cost is *reviewability*: 605k LOC with 105 files touched in a single day.
* **Unit files are the cheapest source of truth for the service surface:** a table → generated `.service/.timer` files removes the three-places drift class (repo / doc / live) and the port collisions.
* `scripts/benchmark_exclusive.py` (orphan today) already implements "pause autonomy + company workers + research, wait for GPU drain, run, restore" — it is the missing *benchmark mode*; wiring it into the maintenance lock gives the official-benchmark guardrail the coordinator just had to impose by hand (`CUDA_VISIBLE_DEVICES=-1`, no traffic).

---

## 7. Wild bets (each with the cheapest falsifier)

1. **"≥80 % of the 77 hub-only modules are never imported under default settings."** *Falsify:* run the CPU server tests (`tests/test_serve_compressed_5090.py`, `CUDA_VISIBLE_DEVICES=-1`) under `python -X importtime`/a `sys.modules` diff and count how many of the 77 get loaded. 10 min. If true, the quarantine in §5-9 is a pure move.
2. **"The tool registry is already done; the schema diff across all surfaces is only omni(8) + team_mcp."** *Falsify:* a 30-line script that prints names from `harness_tools_schema`, `omni_harness_tools_schema`, `team_mcp`'s list, `mcp._tools_list`, and `extensions` and shows set differences.
3. **"One `team.py` graph can host company's tier rules and agent_hierarchy's scopes."** *Falsify:* write the 50-line adapter that replays `test_company.py` scenarios as team tasks; the first scenario it cannot express is the real missing feature.
4. **"All six timers + two loops + the sync/gpu-tune/maintenance wrappers can be *generated* from one 40-line table."** *Falsify:* render `deploy/*.timer`/`*.service` from the table and diff against the committed files; any unit needing a feature the table lacks (the `ExecStartPre` lease, docker flags) shows the table's gaps.
5. **"A 200-line alias table unifies all five codec-name lists."** *Falsify:* build it; any codec name with no counterpart in the others (e.g. `wave14a_cross_layer_lie_transport` ↔ `dit_lie_transport` ↔ ?) is an undocumented fork.
6. **"Overnight mode is replaceable by `night_autonomy --cycles 1` + a gate with no loss of function."** *Falsify:* run both against `tests/_fake_llm_server.py` for 3 cycles and compare what each persists (the answer today: overnight persists only a counter).
7. **"The Sunday overlap of sleep and node-b is real."** *Falsify:* read-only on the Spark: `systemctl list-timers helix-sleep.timer helix-node-b-train.timer` + `journalctl -u helix-sleep -u helix-node-b-train --since "-14d"`; if the windows never overlapped, downgrade O5 to a latent risk.
8. **"Making `qwen_learning/__init__` lazy removes numpy/gmpy2 from the router and every agent CLI."** *Falsify:* `python -X importtime -c "import qwen_learning.inference_backend"` before/after (CPU, 1 min).
9. **"The live Spark `helix.service` differs from the repo copy in ≥2 settings (context cap, open registration)."** *Falsify:* the Spark owner diffs `/etc/systemd/system/helix.service` against `/helix.service` (read-only); the `/health` value (1073741824 vs 1048576) is already a hint.
10. **"A `lab` pytest marker makes the default suite ≈ the live product (~60-70 % of the time)."** *Falsify:* `pytest --collect-only -m "not lab"` count + `pytest --durations=0` on CPU in a quiet window.
11. **"A generic `helix@<role>.service` template replaces 6 hand-written units."** *Falsify:* `systemd-analyze verify` on rendered template instances on the Spark (read-only, no start).

---

## Appendix A — How this was produced

* `scripts/repo_census.py` (new, stdlib only, ~740 lines; `--with-collect` hides the GPU with `CUDA_VISIBLE_DEVICES=-1`). Edge kinds: `top`, `lazy`, `string` (only from files that can launch code), `text` (units/launchers/Makefile/Dockerfile), `weak` (bare-name mentions; never counted as live). Docstrings are excluded. Entry points (52): every `*.service`/`*.timer`, `python -m qwen_learning`, the named operator scripts, launchers, images, CI, `pyproject`, `team_mcp`/`team_api`.
* **Haiku juniors:** scheduler, codec, agent-graph, service-surface, three claims-vs-reality sweeps (handoff docs / README+API / other docs), an edge verification (12 chains, 6 orphan claims), an intern spot-check. Five spawns died at start-up with the harness error "does not support assistant message prefill" (tools registry ×2, claims ×2, agent+services); they were re-split/re-run, and the **tool-registry inventory was done by me with grep and one CPU `harness_tools_schema()` call.** Their outputs were reviewed against code: the edge verification found 26/26 hops correct; the codec, scheduler, service and agent tables were spot-read against the files I opened myself (`harness_tools.py`, `spark_overnight_mode.py`, `overnight_companion.py`, `spark_deploy.sh`, `.gitattributes`, `helix.service`); claims tables are junior-checked and only partly re-checked by me (marked ✔ where I did).
* **Interns:** 98 requests (cap 120) via `local_agent.py --intern`, strictly sequential; spot-check 12/98 (§2.6).
* **GPU disclosure:** before the "RTX 5090 reserved" rule I ran `pytest --collect-only` twice (via `repo_census.py --with-collect`) and two CPU `python -c` imports (`harness_tools`, `omni_harness`) **without** `CUDA_VISIBLE_DEVICES=-1`. They were import/collection only (no test bodies executed, no model loaded), but test-module imports may import `torch`; if the benchmark's 23:03 HTTP 500s correlate with that window, tell me and I'll give exact timestamps. Every later run used `CUDA_VISIBLE_DEVICES=-1`. No traffic to `:8000/:8787`; two GETs to Spark `:8094/:8095 /health` (by a junior); no Spark access otherwise.
* **Not done / unverified:** the live Spark state (unit contents, :8095 owner, timers, Sunday overlap); runtime behaviour (the census is static); whether `cpp/helix_ggml` builds; GPU parity of anything; CI status of the current tree; `test_settings.py` current pass/fail; the Windows sync task registration.
