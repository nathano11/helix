# HELIX 0.3: geometry, modular learning and consolidation

The release passed all 293 tests, with no skips. The useful measured speed improvement came from batching synchronous learning and persistence. The new geometric residue controller did not beat the strongest fixed factoring method. Its failed performance gate is preserved.

## Measured results

| Comparison | Relative elapsed time | Result |
| --- | ---: | --- |
| Eight-job consolidation versus individual learning requests | 0.296x | 70.4% less elapsed time |
| Eight-job consolidation versus individual frozen requests | 0.779x | 22.1% less elapsed time |
| Learned residue selection versus training-selected `rho_wheel` | 2.352x | Slower; learned advantage gate failed |
| Fixed mod 16/24 filter versus `rho_wheel` | 1.582x | Slower on this corpus |
| Plain Fermat window versus `rho_wheel` | 2.536x | Slower on this corpus |

Batch ratios are medians of four paired whole-workload repetitions. Each path used fresh matched states, 64 learning jobs and 64 separate frozen jobs. All answers, strategy traces, deterministic learned state, memory evidence and frozen-state retention matched. Measurements include initialization, verification, every receipt/store write and final flush. The durability tradeoff is explicit: up to eight jobs share a commit boundary, so an interrupted block can require inspection of its prepared receipt.

These are local Windows/Python CPU workflow measurements, not token-generation or GPU speed measurements. Source files remained unchanged during the checks and comparison. The previous release ZIP and the original Reimann releases were not modified.

## Factoring comparison

The protocol fixed 48 calibration/training inputs and 48 separate held-out inputs across close factors, far factors, prime powers and primes. Recoverable previous local and Reimann inputs were excluded, including the exhaustive range 2 through 10,000. This is a documented local exclusion rule, not a claim of global novelty.

Thirteen fixed controls were calibrated using training inputs only. `rho_wheel` was selected before examining held-out outcomes. The residue policy received 528 authenticated training updates, then remained frozen for evaluation. It selected mod 16/24 on 123 of its 144 held-out calls, mod 64/96 on 12, and mod 96 on nine. Thus its learned weights affected execution; the chosen behavior still failed the performance gate.

All 1,877 recorded factor evaluations passed: 624 fixed-control calibration records, 528 paired training records, 720 held-out records, and five fresh-process probes. A paired training record can contain additional baseline work; record counts are not primitive-operation counts. The learned controller's paired median time ratio was 2.3517, with descriptive bootstrap interval 2.1620–2.5271, versus the strongest fixed control. Family ratios were 2.2172, 2.2534, 2.0029 and 3.5727 respectively. No family-level no-regression or learning advantage is claimed.

Learning initialization, calibration, paired training and state persistence cost 20.332 seconds. Including this training, cold process overhead and the held-out calls, the learned lifecycle cost was 21.823 seconds versus 0.615 seconds for the fixed control given its selected identity for free. Charging the fixed comparison's calibration gives 4.721 seconds. No query or model defaults were replaced by the study policy; the policy lives inside the experiment artifacts. No retry or tuning followed these held-out results.

The separate arithmetic stress suite passed 81,080 dispatches across eight strategies and 10,135 inputs, including structured boundary cases through 2^32−1. This validates the bounded implementations; it does not establish arbitrary-width factorization or a complexity breakthrough.

## What now executes

- The source-grounded cube lab has 64 persistent codon addresses, 24 exact rigid rotations, multiple projections, projection collisions, and 16 opposed tetrahedra. The diagonal projection has 37 image positions. Rotation transports arithmetic labels; it does not grant a pruning rule.
- Original tower-angle sums, raw factor-residue pairs and Fermat center filters are presented separately. The source audit records their different hypotheses. A richer picture does not create missing factor information.
- Packed filters support mod 8, 16, 24, 32, 48, 64 and 96. Intersections use the least common multiple, so mod 16 and mod 24 share period 48; shared constraints are counted once. Exact square and factor checks remain necessary.
- `residue_wheel` is the eighth normal factor strategy and is selectable by the organism's inherited strategy gene. It uses a fixed 64-position mod 16/24 window and exact wheel fallback. Public residue masks have a bounded cache with charged builds and lookups.
- The geometry experiment updates actual signed-int16 policy weights from checked timing feedback. Policies bind source version, window, work cap, timeout and cache mode. Evaluation inputs cannot train the policy. Learning mode uses admitted choices between bounded scouting runs; it no longer explores on every admitted request.
- Synchronous batch consolidation preserves within-block verified learning, exact job budgets and evidence. It reduces repeated policy, receipt and SQLite writes. Frozen execution does not update the learner, memory or schedule.

These integer policy changes affect the harness. Native Qwen tensors were not changed.

## Learning to reduce its own overhead

`BottleneckTuner` tests bounded batch sizes using isolated fresh Python processes and disposable state. It selects one candidate on calibration, locks it, then performs three matched validation comparisons on separate mathematical tasks. A candidate must preserve complete checked results, strategy decisions, learning state and memory writes; show at least 10% median improvement; avoid repeat/context regressions; and pass a timing-dispersion gate. Deployment includes policy lookup and source validation costs. Only the batch-size setting is retained; validation-derived model policy and memory are discarded.

Admitted settings are actually applied by `batch --batch-size auto` to matching learning workloads. Unvalidated, mixed or frozen scopes fall back to eight; runtime execution does not silently retune. Rollback is available. The plan records that fresh-state validation may not predict an accumulated live state's timing. Tuning and publication costs, and a break-even estimate when positive, remain visible.

A separate end-to-end CLI mechanics run used the bundled 16-job calibration and 16-job validation examples. It selected size 32 for validation, took 4.592 seconds overall, and measured a 1.0349 median ratio versus size eight. Admission was correctly rejected; no live plan was installed. This run is a functional demonstration with known examples, not fresh evidence of an additional speedup.

## Interface and runtime limits

`/geometry` provides the gold/red/blue lattice, exact rotation controls, 2D/3D views, modular rings, finite-window mask inspection and explicit checked searches. Previewing does not write policy state. The service and offline endpoint tests passed; JavaScript syntax and the rotated-cell inspector regression passed. No interactive browser rendering claim is made.

The RTX 5090 was visible. Model health, listing and adapter requests were blocked by `WinError 10013` in this session, so live Qwen routing, generation throughput and GPU weight learning remain unverified. No adapter was activated. `DOT_HANDOFF.md` supplies the destination launch and validation commands.

## Reproducible evidence

The included `runs/geometry-evaluation-v1` folder contains the protocol, source freeze, once-only started marker, all factor records, cold probes, batching records, final report, unit log and separate tuner mechanics evidence. The main experiment completed once in 32.351 seconds; the test suite took 22.780 seconds.

- Protocol SHA-256: `a9f96a25bfc44314f95f7d560c8953b06675c915055b684c3b2cfd289c362bd9`
- Source-freeze SHA-256: `441ad2a4ba7c2c1502d06b1cd6704e5b60b5b84b392cb2ded30bffe2b0150f4d`
- Unit log SHA-256: `1e11ace6c214d7e98a885e120b2759c73100101e17d4bbc659ae1aef65244a39`

The packager binds the protocol, source freeze, started marker, executed report, test receipt and current sources. Per-process receipt authentication protected the original measurements; archived receipt signatures are not portable external attestations. Inspect the saved evidence without reusing its consumed held-out corpus as a new result.
