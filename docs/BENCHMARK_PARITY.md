# Benchmark parity with the Qwen4-35B-A3B model card (2026-12-11, partial handoff)

Reference scores (user-provided chart image, 2026-12-11): `state/benchmarks/reference/model_card_2026.json`.
Models to compare (user-confirmed): compressed Qwen4 on the 5090 (:8000), Spark Q8 reference (llama-server via tunnel
`127.0.0.1:18091`), later Inkling-2-Mini. **No budget for paid judge APIs.** Tags: **V** = I checked it myself;
**J** = Haiku junior research, not independently re-verified (notes in `state/benchmarks/reference/research/*.md`);
**E** = my estimate or assumption.

## Matrix

| # | Benchmark (Qwen4 ref) | Class | Why |
|---|---|---|---|
| 1 | DeepSWE v1.1 (61.8) | **BUILD** | V: 113 tasks local (`state/benchmarks/deep-swe`, 32.7 MB, HEAD `0b9fabbb`), binary reward, no-network, agent 3 h / verifier 0.5 h per task, prebuilt images from public ECR, Pier (>0.3.0) + mini-swe-agent. Docker 29.9.3 and WSL2 exist; `uv`/`harbor`/`pier` are NOT installed; daemon state unknown. E: ~100 turns x thinking = 50+ min/task, so ~90 h for a full pass. Run a 10-20 task subset first. |
| 2 | Terminal Bench 4.1 (21.2) | **BUILD** | V: local copy is **4.0.0** (66 tasks, harbor `0.23.1.dev...`), no "4.1"/AA subset in the repo. Agent timeout 8 h; 3 tasks need a GPU, 2 have no internet. Needs `harbor` + terminus-2. Score = mean trial success. AA's subset/agent unknown, so only roughly comparable. |
| 3 | FrontierCode-AA 2.0 (16.1) | **NOT-POSSIBLE** | J: 132 private tasks; AA judge is closed (GPT-6 Luna). Only a gated 6.8 GB HF upload of unknown provenance. |
| 4 | NL2Repo (51.7) | **BUILD** | V: checkout at `state/benchmarks/NL2RepoBench`, 104 task dirs. J: OpenHands 0.56 + Docker, score = mean test-pass fraction, no license file, paper has no Qwen4 row (the 51.7 source is unconfirmed). E: ~20 min/task, ~35 h full. Tasks are public, so contamination risk is high. |
| 5 | Work360 (42.9) | **NOT-POSSIBLE** | Qwen in-house (V: card footnote 3); J: no public tasks or grader. |
| 6 | APEX Agents v1.1 (59.0) | **NEEDS-DECISION** | J: `mercor/apex-agents` is gated (a human login); 9 GB; Archipelago harness (Docker/MCP); judge Gemini 3 Flash (closed API). The paper and leaderboard disagree on task count (480 vs 240) and metric. A local judge is non-comparable. |
| 7 | AA-Briefcase v1.1 (1486 Elo) | **NOT-POSSIBLE** | J: 91 private tasks, Elo from multi-vendor judge panels and other models' outputs, so a third party cannot reproduce it. Only a "Lite" set is public (excluded from scoring). J also saw 1491/1484 on AA for Qwen4, not 1486; source of 1486 unconfirmed. |
| 8 | AutomationBench-AA (57.9) | **BUILD** (non-comparable) | J: AA uses a private 657-task set and a modified metric. Zapier's public set (600 tasks, MIT, deterministic asserts, no judge, `verifiers` harness) could be run as a labelled proxy. |
| 9 | HealthBench Professional (47.4) | **NEEDS-DECISION** | V: data present (525 items, 1,135 rubric items, sha256 `d44b08e6...c4e2`, MIT), runner supports it. See below. |
| 10 | GPQA Diamond (86.9) | **RUN-NOW** | V: done on :8000 = **72.7 % (144/198)**, 0 error rows, thinking high. Spark Q8 reference not yet run (cheapest next step). Local data is the public `fingertap` mirror with our own prompt, not the gated original, so it is "similar, not identical". |
| 11 | Chartography (27.8) | **NEEDS-DECISION** | J: probably Surge AI's Chartography; only 2 public samples, the full 100 tasks by email request; judge `gemini-3.5-flash`. Card says min_pixels = 4096x32x32. Identity not confirmed. |
| 12 | VideoIndex (52.9) | **BUILD** after identity check | J: likely `Video-Index/Video-Index` (840 items, ~9.2 GB, public, rule-based scoring, no judge). Official protocol 1 fps / 512 frames differs from the card's fps=2. Not downloaded (budget stop). Two similarly named sets exist. |

Summary: RUN-NOW 1 (GPQA); BUILD 5 (DeepSWE, TB, NL2Repo, AutomationBench proxy, VideoIndex); NEEDS-DECISION 3 (HealthBench, APEX, Chartography);
NOT-POSSIBLE 3 (FrontierCode-AA, Work360, AA-Briefcase). The model card's own footnotes (V) say the AA/Mercor numbers come from the vendors' private runs.

## HealthBench Professional: runnable today?
V: partly. Dataset and grader code exist (`run_official_qwen4_benchmarks.py`, suite `healthbench_pro`, score = mean of clipped rubric ratio),
and it is in `DEFAULT_SUITES`, but the finished benchmark run has **0 HealthBench rows**. Without `--judge-url` it falls back to a keyword-overlap
`offline_rubric_proxy`, which is not a valid score. The official judge is GPT-5.4 low (per the dataset README, V) = paid, so NEEDS-DECISION.
Fallback: `--judge-url http://127.0.0.1:18091 --judge-model qwen4-35b-a3b` (Spark Qwen4 as judge, 1,135 short calls), **labelled non-comparable** (self-judge bias;
our judge prompt is custom, not simple-evals). Generation for 525 items is text-only and fine on :8000.

## Serving capability (V unless noted)
- PC :8000: **text-only**. Vision/visual keys are skipped at load, and the compressed dir has no vision weights (code + index read; no traffic sent). It parses OpenAI tool calls, so it can drive agent loops.
- Spark llama-server: `/props` reports `vision: true, video: true, audio: false`. One image probe through the tunnel worked (a 256x128 PNG containing "SEVEN 7" was read as "seven", 75 prompt tokens, 0.7 s).
  **Video end to end is untested**; frames as multi-image is the fallback. Vision benchmarks can only run on the Spark.

## Datasets downloaded
None (budget stop). `state/benchmarks/hf/MANIFEST_parity.json` records this plus the HealthBench SHA. `state/` is gitignored, so the reference JSON and
research notes are not tracked; the steward may copy them to a tracked path.

## Proposed order and schedule (E)
1. Tonight, Spark Q8 via the tunnel: GPQA-198 reference (~3 h at ~57 tok/s). Pause interns on the tunnel first. Then the HealthBench generation set.
2. Daytime (CPU only, no GPU): install `uv`, `harbor`, `pier`; check `docker info`; smoke one DeepSWE and one TB task against an endpoint reachable from the containers.
3. Overnight on the 5090 (only when the 5090 lab releases it): HealthBench generation (525), then DeepSWE/NL2Repo/TB subsets (10-20 tasks each) sorted by timeout.
4. After decisions: judge for HealthBench; Chartography access; VideoIndex download (9.2 GB, within the 20 GB cap).
Never overlap with the 5090 lab or the IQ-loss lab; keep `CUDA_VISIBLE_DEVICES=-1` for all agent python.

## User direction: run ALL 12, in two reporting tracks
- **MODEL track (comparable to the card):** the model alone, the official protocol, native vision for Chartography/VideoIndex (frames -> Spark llama-server vision projector).
- **HELIX SYSTEM track (NOT comparable, always labelled):** HELIX tools and auxiliary models allowed (e.g. small video/3D models believed to be on the Spark).
- Private-data benchmarks (3, 5, 7) can only get a proxy or system-track number on substitute tasks, never a card-comparable one.

## Harness build plan (E: reuse candidates seen by name only; not reviewed)
- Agentic SWE/terminal/NL2Repo/APEX/automation: one HELIX agent loop (OpenAI tool-calling against :8000 or the Spark) + a Docker sandbox adapter. Reuse `qwen_learning/harness_tools.py`
  (`harness_tools_schema`, `execute_harness_tool`), `scripts/night_autonomy.py` (the real loop), and the `qwen_learning/coding_bench.py` sandbox/rlimit ideas; the PC server already parses tool calls.
- Missing: a Docker/WSL exec tool (shell, file edit, patch/diff extract); a Harbor/Pier-compatible agent shim so the official verifiers score the result; per-task time/turn/token caps and receipts; an MCP or simulated-app layer for APEX/automation; a judge-client abstraction (local vs paid).
- Vision/video: a frame-sampler (ffmpeg) feeding multi-image messages to the Spark; a min_pixels/fps knob; chart grader. The PC server cannot do this.
- Next-agent task: verify which video/3D models really exist on the Spark (ops saw a Hunyuan3D download; unconfirmed). Read-only inventory, then record paths and sizes.

## Not comparable, whatever we do
Private task sets (3 of 12); different judges; different agent scaffolds, turn caps and thinking budgets; the quantisation itself; max_tokens/sampling; AA subsets.
Report every number with its protocol and the "non-comparable" tag where applicable.

## Next steps for the next agent
- Decide: HealthBench judge (paid GPT-5.4 vs labelled local), APEX gated access, Chartography email request, VideoIndex identity.
- Verify the J claims before relying on them (especially APEX/AA specifics and the NL2Repo 51.7 source); read the score PNG itself (our tools could not).
- Run the one-image/one-video probe against the Spark (video untested). No edits to the runner have been made yet; harness work needs approval.
