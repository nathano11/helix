# Overnight plan: 2026-12-10 -> 12-11

The user approved batch/overnight mode. Coordinator (Opus) decides; Sonnet leads execute; Haiku juniors
do bounded pieces; local-model interns (`python scripts/local_agent.py --intern ...`) do free drafts.
Follow AGENTS.md at all times.

## Pre-approved queue
1. Finish the running workstreams: C11 BPE tokenizer parity, inference-backend contract + parity
   harness, repo census + consolidation map, language/compiler + learners audit, Spark narrow deploy.
2. The git steward commits each finished workstream after its tests pass (explicit pathspecs only).
   Push `main` only after a case-insensitive secret scan says SAFE. Never force.
3. RTX 5090: when the official benchmark process exits on its own, record final scores, stop :8000,
   profile decode (NVIDIA-library vs own-kernel vs Python-host time split), restart :8000 with the
   current code, and verify health + one smoke request. Never interrupt the benchmark.
4. DGX Spark GB10 learner runs: up to 4 hours total GPU time, from the language-audit runbook,
   executed only by the Spark-ops lead. Keep MemAvailable >= 8 GiB (abort below). Never touch
   llama.service, ComfyUI, or served model files. Outputs go to a run dir, not the repos.
5. Census phase-1 cleanup: prepared as reviewable patches/proposals only. No deletions or moves until
   the morning review.
6. Language-audit fixes: small kernel/codegen fixes ship only with parity (bit-exact or tolerance
   tests + ptxas metrics equal or better).
7. Interns: tokenizer test corpus, module summaries, brainstorm drafts. One request at a time; a
   junior or lead verifies before use.

## Rules while the user sleeps
- Nothing destructive; no history rewrite; no force push; no improvised fixes on the Spark.
- Parity or it doesn't ship.
- Ambiguous? Park it in the morning report instead of guessing.
- Secrets never go in files, logs, commits or reports.
- Spend: Opus for decisions/review only; push bulk work down to Haiku and interns.

## Morning report: docs/MORNING_REPORT_2026-12-11.md
- What shipped (commit shas), measured results, what failed and why, decisions needed.
- "Wild bets": bold hypotheses with the cheapest falsifying experiment for each. The user's
  review style is "amazing" + wild speculation that tends to work; match that spirit.
