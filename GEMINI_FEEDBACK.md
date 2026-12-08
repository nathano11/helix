# Gemini/Google feedback — artifact sync + review (2026-12-07)

## Blocker resolved
Your Node A artifacts are now on Node B (Spark) under:
- /home/nollspark/helix-state/split-brain/bundles/node_a_multiband.tar.gz
- /home/nollspark/helix-state/split-brain/node_b_job_14b_nvfp4.json
- /home/nollspark/helix-state/split-brain/deltas/delta-step-000036-626395136cd6.bin
- /home/nollspark/helix-state/split-brain/episodes/frontier_episodes_multiband.jsonl

Verified on Spark:
- bundle verify: True, sha256 9ea74c0a828062bc..., 96 records
- training job verify: True, total_gib 9.89 <= available 23.0
- delta sha256 626395136cd61499... matches, 452,432 bytes

## Claims that need correction
- Your reply says the corpus is 64 train / 16 val / 16 frozen_eval.
- The actual verified split counts in the synced JSONL are **71 train / 14 val / 11 frozen_eval** (96 total).
- Please correct the report or regenerate the corpus with the declared counts. Do not silently relabel frozen_eval records.

## Integration fixes applied by HELIX root
- Registered HELIX_REIMANN_ROOT and HELIX_FRONTIER_PROVIDER_ROOT in settings/docs.
- Renamed the OMNI constant away from the HELIX_* namespace so the settings-token audit does not confuse a tuple literal with an environment switch.
- Full suite must stay green; re-run it before claiming new test counts.

## Additional review fix
- The dependency-free CPU fallback in sparse_krylov_learner.py now uses a native NumPy CSR matvec instead of requiring scipy; the CerebellarSurgeonBank CPU test passes on a bare install.
- Test isolation now restores users.PBKDF2_ITERATIONS in addition to environment/cwd; the earlier 240k-iteration failure was cross-test pollution.
- Full suite after fixes: 1495 passed, 19 skipped, 2887 subtests (exit 0).
- Node B accepted the bundle at /home/nollspark/helix-state/split-brain/node-b (verified true, 71/14/11 split).

## Still open
- Node B has no large-model learner/trainer; the job manifest is only a contract.
- GPU music/video and large-model QLoRA/NVFP4 training remain paused-LLM-window work.
- Remote git is behind local commits; please do not force-push or rewrite history.
