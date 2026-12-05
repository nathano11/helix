# HELIX live integration and speed checks

Installed at `C:\code\HELIX-v0.3`. Open http://127.0.0.1:8092/ or http://127.0.0.1:8092/geometry on NathansPC. Restart with `Start-HELIX.ps1`; persistent HELIX state is `state-live`. Its separately running Qwen endpoint is http://127.0.0.1:8091. No server restart, model weight change, global adapter activation, or Spark harness deployment was made.

## Release and checks

The 0.3 ZIP in the original Learning folder remains unchanged (SHA256 7580d0cf5ab15ead28063902a10ac5e60f21960ed48e10b6d64dae51548c2e68). All 2,642 files matched its manifest before the local copy was extended. The installed copy intentionally differs. Its final suite passed 299 tests; the UI JavaScript parsed with Node. HTTP entry points were verified (not a visual browser QA claim). Live Qwen selected a numeric arm for two checked minimization problems, matched scripted independent expectations, and skipped the arm for a greeting. Geometry preview and a three-generation bounded organism episode also passed. No sealed release test corpus was re-run for an additional performance claim.

## Meta-learning

For checked bounded integer minimization only, **Learn when to scout** uses measured saved work versus the cost of scouting to choose a fixed baseline, a bounded probe, or reuse an admitted strategy. It starts with the baseline, warms on measured expensive work, and audits periodically. The winner must pass the unchanged checker; an unverified reuse falls back to the baseline. Disabling Learn disables meta-state writes. Aggregate timing state is stored in `meta-v1.sqlite3`, not in Qwen weights. Other job types continue using the original controller.

Single paired 24-case local run, alternating cheap and expensive minimization, with a process-state reload halfway: all paths agreed on 24/24. Meta: 13 baseline, 3 scouts, 8 reuses, 819 ms total. Normal: 976 ms; always explore: 2,701 ms. Single timed run on a synthetic workload; not a throughput guarantee. Fixed and adaptive controls on a separate training/holdout test found the same best installed strategy on 24/24 holdouts; learned behavior did not beat that fixed strategy.

## Prefix cache and token drafts

**Cache prompt** is opt-in; disabled when auto mode is configured to recall notes. The local model runtime may retain the active prompt in RAM for reuse. HELIX does not store chat text automatically. Five matched synthetic repeat pairs on the RTX 5090 reused 3,619 of 3,623 prompt tokens. Identical generated output in all five pairs; median total request 921.3→418.4 ms, decode 174.4→172.2 tokens/sec. The live HELIX UI route sent the opt-in and exposed the cache count. This is prompt-processing latency, not a decode acceleration.

The bounded tower draft ranks exact 1/2/4/8-token suffix views on separate calibration traces and checks proposed prefixes offline against actual greedy Qwen token streams. Held-out evidence: 250/640 total tokens matched, including 231/320 structured and 19/320 prose/explanation. Learned order tied fixed longest-first on every case. 392 simulated model checks is not a timing or native GPU result; the draft is shadow-only and cannot emit live tokens.

## Native Qwen weights

Fixed the GGUF importer for real split checkpoints whose later shards omit model metadata. It now orders explicit complete shard sets, takes embedding/experts from split zero, and rejects metadata conflicts, duplicate tensor names and inconsistent tensor totals when present. An isolated llama.cpp probe loaded both tensors of a new 0.05-norm experimental router adapter; the CPU-mapped layer retained identical expert membership on 11 positions with and without the adapter. That is file/loader compatibility only, so no candidate was activated. There is no learned native router or GPU decode speedup in this release.

## Receipts

See `runs/dot-live-20261204`: live-extended.json, live-http.json, unit-final-v2.log, paired/report.json, meta-accept/report.json, prefix-cache.json, tower-draft/holdout.json, native-cpu.json and native-cpu.log. Native adapter remains under that run's `native` folder.

