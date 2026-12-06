# Wild ideas: what was thrown and what stuck

Every idea from the improvement campaign is recorded and judged by measured
evidence plus the harness contract: bounded, offline, independently verified,
honest. Stuck = implemented and tested. Parked = plausible but not yet worth
the complexity. Rejected = measured or reasoned away.

## Stuck (implemented, tested, measured)

1. **wheel-210 trial division**: wheel_trial now walks the 48-gap cycle over
   numbers coprime to 2*3*5*7 instead of 6k+-1. Multiples of 5/7 cannot
   divide what the gcd strip leaves behind, so results are identical; large
   trial runs cost roughly 30% fewer divisibility tests (2^64+1 certifies
   with 1.87M tests). odd_trial stays the untouched odd-only baseline.
2. **Learned router**: a deterministic decision rule fitted from the
   contribution study - each bucket (bit length, power form, Fermat
   closeness) maps to its measured winner, ties broken by global win share
   then name. Orders `factor --all --router REPORT` and the organism's
   unseen-strategy preference (`--priors`). Ordering only: receipts,
   budgets, and verification are never touched.
3. **Resumable campaigns** (p-1 stage 1+2, Brent rho, ECM stage 1):
   sha256-sealed, chunk-advanceable search states with per-operation
   metering (sieve/ladder/modexp/modmul/gcd) - the build-up-digit-by-digit
   mode. Five 1M-evaluation chunks split the v5 122-bit example.
4. **p-1 multi-base rotation**: a campaign rotates bases (2, then 3, ...)
   after a full stage-2 window misses, instead of discarding the structure.
5. **p+1/ECM hardening** (from the reimann organism_prime arms): gcd after
   every prime power, P^2-4 degeneracy gate, gcd=n curve skip.
6. **Contribution study + priors**: all 14 arms measured on a deterministic
   28-case corpus; per-bucket winners and honest per-strategy win shares
   (pminus1 6/28, wheel_trial 5, fermat 4, compact_gcd 4, squfof 4,
   residue_wheel 3, rho/odd_trial 1, ecm/pplus1/mpqs/siqs 0 - their niches
   sit outside the corpus; recorded, not invented).
7. **factor --all --workers N**: all arms concurrently through the proven
   organism process pool with shared receipt keys and serial fallback.
8. **p-1 stage 2 with B2 up to 2^27**: budget-driven, streamed straight
   from the sieve flags, per-window replay isolating one factor.
9. **Lehman's method**: deterministic O(n^(1/3)) arm engaging at 20-48
   bits; measured 2 study wins at ~1.7k evals where the wheel needs 10^5+.
11. **Williams p+1 stage 2**: the exact mirror of the p-1 continuation - V_{M(k+2)} = V_{Mk} V_{2M} - V_{M(k-2)} second-order walk over odd k, batched gcds with window replay; the measured study now credits pplus1 with 2 wins (up from 0). Verified on p+1 = primorial19 * 1048601 where all eight parameters miss in stage 1.
12. **learn command**: one step re-measures constants and strategy contributions and refreshes both reports - the always-learning loop as a single command.

20. **Omni learner harness**: LANDED - one command runs the whole brain (constants + contributions + chains + organism + gene + meta-rebalance + the int8-quantized copy of the four combo weights, decision-invariance gated + the model hook that only records whether weight writes are enabled). It writes brain.json as an aggregate report and combo-policy.json.int8.json as a quantized report copy; nothing loads either file to make a dispatch or weight decision, so they are reports, not a weight store. The combo policy that is read (combo-policy.json: the next omni/combo run seeds from it, /brain shows it, and the /policy weight gate persists into it) only orders the organism's exploration inside omni/combo runs; ordinary job dispatch never consults it. The int8 artifact compresses four policy scalars, not model tensors, and is absent from live state.
21. **tiered_compact arm (round6 math)**: LANDED - the zero-Huffman 101^3 > 10^6 + 1-byte SPF engine vendored hash-pinned as the 16th strategy; verified receipt on 100160063 -> [10007, 10009]; the contribution study now measures it against every other arm.
26. **Coppersmith partial_factor**: LANDED - the classic shortcut domain joins the harness: a factor within n^(1/4) of the guess is recovered exactly (LLL path for small n + nearest-first scan), never accepted without p | n; wrong guesses are rejected, never fabricated. The model's informed guesses now have a proof bridge.
44. **Shelf 4 measurements**: the SIQS ceiling is the arm band, not the kernel (2,473 ticks at 138 bits; 140-bit direct split in 76.6 s); the packed-GF(2) fast kernel landed with the same gcd gate; five h=2 Hilbert polynomials computed and verified with an h=2 ECPP certificate (36893488147419104321); NFS at 49 digits measured honestly (None in 0.1 s).

38. **138-bit honest boundary**: the sieve SPLITS 138-bit semiprimes (50.9 s direct), but the bounded receipt contract (16M evaluations) exhausts in the frozen GF(2) kernel enumeration before the dependency hit - the verified-receipt frontier stands at 136 bits and the kernel is the documented cost wall at 138.
43. **Neverending mode + autopilot + peer conversations**: LANDED - one long rolling conversation with honest notes (the Muse/Dot pattern), a fully autonomous task loop that keeps dispatching its verified job until the goal completes, and instance-to-instance conversations (local <-> Spark) through the same chat API.
44. **Agent layer**: LANDED - long-term goals, recorded actions (http, browse, make_file, env), and the feature map in FEATURES.md.

42. **Chat commands**: LANDED - /clear, /compact, /learn, /policy, /brain, /status, /bench, /dataset, /help, callable by the user OR the model (intercepted before upstream calls); the model manages its own context budget through them.

41. **Dashboard + API + benchmark**: LANDED - a minimalist dark dashboard (single file, Windows/Linux), remote binding with a pre-shared token, an API reference (API.md), the bench command (measured live: 211 health req/s, 168 factor req/s, serialization counted honestly), and the verified-dataset export for LLM improvement.

39. **Tower out-of-order strategy (Theorem I)**: LANDED - bitsliced_ooo joins the inverse_tower kind with the same independent parity verifier.
40. **Combo cross-validation**: LANDED - the router is learned on 80% of the study rows and adopted only when the held-out 20% is no worse than no learning at all; the gate is applied in-run and its report is written into brain.json, the write-only report aggregate.

37. **136-bit frontier**: LANDED - two 69-bit factors, both beyond Miller-Rabin, verified in 29.5 s (verify_receipt True). New measured knobs: _ECM_B1_DIVISOR (measured best 32, default kept on the margin rule) and _SIQS_TOP_B (measured best 16000, default kept) - the study records them and adoption stays gated.

34. **134-bit frontier**: LANDED - two 67-bit factors, both beyond the Miller-Rabin bound, fully verified in 27.3 s via the double-large-prime sieve and the exact certification ladder.
35. **ECPP j = 1728 family (D = -4)**: wired with the small-case-verified convention (A=1 -> n+1-a, A=4 -> n+1+a over F_29); no demo found in 60k primes of the 65-66 bit window (recorded honestly - the family can only help).
36. **Multipath SAT strategy**: LANDED - the homonculus cube-and-conquer engine vendored (pycosat installed), signed-literal conversion fixed, verified identical to dpll on the shared instance.

32. **ECPP j = 0 family (D = -3)**: LANDED - y^2 = x^3 + 1 with order n+1+a and the cubic non-residue twist for n+1-a (convention settled by small-case brute force); measured 36893488147419103363 certified by the j = 0 family alone.
33. **Discriminant-order learning**: LANDED - measured first-hit counts over 2000 primes: D = -3 dominates (710), then -11 (130), -19 (118), -43 (98), -163 (84), -67 (81), -7 (0); the downrun now iterates the measured order and the report lives in state-live/ecpp-discriminant-order.json.

30. **BLS75 Theorems 2/3**: LANDED - the factoring-bound rung with Conditions III/IV and the k*F1*F2 + r*F1 + 1 divisor search; essential demo n = 1180591620717411317671 where T1, Pocklington and Morrison all return None and T2/3 certifies.
31. **Double-large-prime SIQS**: LANDED - the lp-sieve + CRT batch inversion extends the verified frontier to 132 bits (13.4 s receipt, verify_receipt True). ECPP h>1 is data-blocked (Sutherland's ClassPolys URL moved); D=-3/-4 special-curve families documented as the next self-contained extension.

28. **SAT tool kind**: LANDED - bounded deterministic DPLL with independent clause re-checking (three solver bugs found and fixed on the way: unseeded unit queue, signed-literal satisfied checks, sign-derived queue values).
29. **Dickman-rho scheduler**: LANDED as a measured constant - rho(u) integrated exactly (verified at rho(2) = 0.3069, rho(3) = 0.0486), wired behind _SMOOTHNESS_SCHEDULED with the constants-study sweep gating adoption.

27. **Shortcut domain survey**: Dickman-rho smoothness scheduling and reimann prime-window calibration recorded as the next calibration layer (estimates only, measured before adoption); homonculus SAT engines parked as a future tool kind behind the tower.

25. **Tower tool kind**: LANDED - the bit-sliced inverse-tower engine (Theorems A-H) is now a verified HELIX job kind with the independent parity re-check; n = 64 solves in milliseconds inside receipts, verified pairs only, tamper-tested.

24. **ECPP-essential crown**: r = 36893488147419104491 (66-bit) with unsmooth n-1 AND n+1 - BLS75, Pocklington and Morrison all measured None, so the downrun is the ONLY exact certifier; the 130-bit receipt (64-bit factor + r) verifies in 14.9 s with verify_receipt True. The certification ladder is complete from trial to ECPP.

23. **ECPP downrun LANDED**: the certification bug was the condition itself - q*P = O needs a point of EXACT order q, so the correct search is m*P = O with (m/q)*P != O; fixed, and ecpp_certify(2^64+13) = True in milliseconds. Wired into the checker after BLS75/Pocklington/Morrison, and a 128-bit semiprime with a 65-bit factor (2^64 + 13) now carries a verified receipt in 15.3 s (64-bit factor via Miller-Rabin, 65-bit factor via the exact ladder, verify_receipt True).

22. **ECPP demo found**: N = 2^64 + 13 with D = -19, a = 5401367315, b = 1532322067, m = N + 1 - a, q = 47372832389497 prime > (N^(1/4)+1)^2 - the Goldwasser-Kilian data exists; the downrun point/twist search is the remaining debug.

18. **128-bit frontier**: LANDED - the SIQS band now runs to 128 bits with per-band scaling (B up to 16000, M up to 2^17, max_a up to 2400) because 64-bit factors are provable by the deterministic Miller-Rabin bound; a 128-bit semiprime carries a fully verified receipt in ~25 s (measured). The trial loop also hoists the per-candidate a%p checks into a per-a active list, and the 113-bit band case now splits through the arm itself.
19. **All frontier options tried and measured**: double-large-prime needs the large-prime sieve plus batch inversion (costed, not built); GPU batch scatter loses 2x to bincount at this granularity (7.1 vs 3.5 ms/a, bit-identical); B^3 large_bound is statistically dead by value-pairing - the honest verdicts are recorded.

17. **Chain evolution (L5)**: LANDED - the combo breeds pipelines of arms (which methods, in what order, with what budget split, up to four stages) through crossover and mutation; every stage is its own verified dispatch on the remaining composite; the champion chain persists per bucket in chains.json and its first stage joins the combo policy as the chain layer, weighed and hit-counted like the rest.

14. **Giant combo learner**: LANDED - one weighted strategy ordering per bucket from the study orders, the organism's verified episode wins, and the gene policy, with a meta-layer that rebalances the merge weights by measured hits (water-filling floors, decay); combo-policy.json persists between runs so the policy self-propagates. The constants layer is adopted globally, never weighted.
15. **ECPP attempt (said no to before)**: TRIED - fetched the downrun structure, derived the simplified Weber conversion j = w^3 (verified exactly against the classic invariants including the Ramanujan family j(-163) = -640320^3), implemented Cornacchia, the seven class-number-one Weber polynomials, the curve construction and the Goldwasser-Kilian downrun skeleton with tests for every verified piece. The end-to-end demo prime search is postponed by owner decision; full ECPP still needs class polynomials for general discriminants.
16. **GPU sieve**: MEASURED - cupy installed on the RTX 5090 and working; the integer-log scatter_add is bit-identical to bincount but 6.8 ms/poly vs 0.7 ms/poly at B=8000 (transfers dominate at this granularity), so the CPU bincount stays default and the GPU route is recorded for bigger grids.

10. **ECM stage 2**: difference-chain continuation over primes in
    (B1, B2] with budget-driven B2 up to 2^22, batched gcds with
    per-window replay, and a stage-1 bit-level backtrack that recovers a
    split when one prime power hits both factors at once (verified on
    66931 * 69119, which the old gcd==n skip discarded).

## Measured ceilings (honest scaling records)

- GNFS scaffold end to end: 12-digit semiprime in 2.6 s, 15-digit
  semiprime (m = 50000) in 1.2 s, 16-digit case splits via the
  derivative-gcd shortcut. Beyond ~16 digits the 24000x1000 grid yields
  too few smooth relations and the pipeline abstains honestly (None),
  never a fabricated factor.
- Checker certification ceiling, as of the theorem waves: every factor
  below 2**64 certifies through proven-deterministic strong Miller-Rabin
  (Sorenson-Webster bases - a theorem, not a probable-prime heuristic);
  factors at/above 2**64 certify through exact Pocklington (n-1) and
  Morrison (n+1 Lucas, with the (Q|n) = -1 witness space that avoids the
  U_{(p+1)/2} == 0 degeneracy) certificates when n-1 or n+1 factors inside
  the budget, else exhaustive trial. The v5 122-bit example now returns a
  VERIFIED receipt in ~2.4 s. The next frontier is the BLS75 hybrid
  (n-1 AND n+1 partial factorizations combined), then ECPP (exact
  certification at any size) - see IDEAS_BEYOND.

## Parked (plausible, not yet worth the complexity)

- ECM stage 2 baby-step/giant-step (sublinear in B2): the difference-chain
  continuation is in; the baby/giant version would widen B2 at the same
  cost but needs careful table management.
- Single-large-prime variation for SIQS: LANDED - partial relations keyed by residual pair into full relations (combined rows span both polynomials' a-parity bits); the honest range moved from 113 to 121 bits (6.2 s). The MPQS port of the same idea remains parked.
- GNFS special-q lattice sieving + block Lanczos: the scaffold's next
  frontier; needs the linear-algebra stage first.
- Swarm MLP/distillation (reimann swarm_consolidation): outputs are not
  independently checkable, so only admissible as an optional ordering
  experiment OUTSIDE the verified arms.
- Batch smoothness across corpora (Bernstein batch gcd) for audits.
- Parallel contribution study (contribution/learn --workers N): LANDED -
  cases run across the proven receipt-key process pool; logical outcomes
  identical to serial (locked by an equivalence test), per-arm evaluation
  counts are process-local for the cache-charging compact/residue arms.
- Full-precision quantized sieve: LANDED - the SIQS integer logs moved to 2^16 fixed point (per-term error 2^-17 log2 units) with a provable catch-all band (term count x 0.5 units): the quantized filter admits everything the real-valued sieve admits, at identical integer-scatter cost; no guessing needed because the rounding error is bounded exactly.
- SIQS inner-loop early exit (v == 1): LANDED - the factor-base trial stops the moment the residual is fully factored; the v < p*p early exit was tried and REVERTED because the honest A/B showed it converts full relations into unpaired partials and starves the kernel at B = 8000 (recorded, not shipped).
- p-1 stage-2 numpy prime scan: LANDED - the 134M-byte composite scan moves into C; the v5 122-bit split dropped from 2.4 s to 1.7 s with identical 4.18M evaluations (pure wall-time win, accounting untouched).
- campaign sieve memoization by limit: LANDED - a campaign process re-sieves the same bound every chunk; the cache removes the rebuild (v5 campaign chunks shrink 1.36 s to 1.05 s across the run).
- wheel-210 checker trial: LANDED - the exhaustive fallback now walks the
  48-gap cycle instead of 6k+-1 (~3.75x fewer divisions on the >=2^64
  unsmooth path), exact and spot-checked against known composites.
- Residue-wheel primorial widening and a hybrid wide+ECM portfolio arm
  (reimann factor_hybrid): moderate win, moderate effort.
- Arm-level multi-base p-1 (the campaign already rotates bases 2,3; the
  ARM is base-2 only): parked because a base-3 known-winner needs a
  divisor-construction search over 3^(2q1)-1 that did not close in a
  bounded session; the rotation code would otherwise ship untested.
- ECM stage 2 baby-step/giant-step tables (sublinear B2 walk).

## Rejected with reasons

- The 'semismooth' v5 port: it is a fixed 1061-prime stage-2 window
  (B2 = 9973); HELIX's budget-driven B2 up to 2^27 strictly subsumes it
  (verified against the v5 example).
- Neural hidden layers inside the verified arms: uncheckable outputs break
  the harness contract. The organism's genome + exact checker readout is
  the checkable analog.
- The 16-handle attacks as code: their origin (handle_lever_brain.py) is a
  reduced-round SHA-256 sensing benchmark; its inputs do not exist in
  HELIX. The methodology (pay-per-probe accounting, oracle comparison,
  exact readout) was already HELIX's receipt design.
- 2-adic secant levers and pair-problem arms: need reimann tower L-values.
- CFRAC: superseded by MPQS/SIQS; the tree's dixon.py is reference-only.
- Probable-prime shortcuts, anywhere, ever: rejected by the contract.

## Constants: found, swept, and locked (the phi experiment)

Every hand-tuned constant in the non-vendor arms was hoisted to module
level and swept by `qwen_learning/constants_study.py` over deterministic
corpora, with Fibonacci (golden-ratio-aligned) candidates entered on equal
footing with powers of two. Measured 2026-12-05:

- rho batch: 64 beats 128 by 5.2% fewer evaluations; adopted 64.
- p-1 B1 divisor: 8 beats 4 by 26% fewer evaluations; adopted 8.
- Fermat probe cap: 64 optimal; Fibonacci 89/144 lose ~2-20% - kept 64.
- p-1 stage-2 gcd window: measured-insensitive on the corpus; kept 256.
- ECM curve cap: no margin; kept 8.

The golden-ratio hypothesis did not survive measurement on this machine:
phi-derived candidates were tested and lost. The fractal structure that
DID win is the loop itself - constants feed the arms, the contribution
study measures the arms, the router and priors consume the measurements,
and the constants study closes the cycle at the lowest level. Vendor
(frozen, hash-pinned) constants stay frozen by contract and are listed in
the vendor audit.

## The loop

`contribution` re-measures everything after any arm changes (it is the
'learn what sticks' step); `organism --priors` and `factor --all --router`
consume the fresh report, and `campaign` accumulates sealed work across
budget windows. Re-run the study after every arm edit - the router and
priors are only as honest as their last measurement.