# IDEAS_BEYOND: the wildest long-shots, assessed honestly

Consider nothing impossible - then measure what is. Every entry here is a
genuine direction for the next campaign, ordered by honest expected value
against the harness contract: bounded, offline, independently verified.

## Landed this campaign (what made "nothing impossible" real)

1. **Verification ceiling broken by a theorem.** Proven-deterministic
   strong Miller-Rabin (Sorenson-Webster 12-prime base set, exact below
   2**64) replaced trial division for every factor under 2**64, and the
   exact wheel path inside the solver certifies prime cofactors with the
   same theorem. Result: the v5 122-bit example - which sat at honest
   budget_exhausted for an entire campaign - now returns a VERIFIED
   receipt with both 61-bit factors in 2.4 s. Zero probabilistic tests
   involved: it is a theorem, exactly the contract's spirit.
2. **Pocklington (n-1) AND Morrison (n+1 Lucas) certificates** for
   factors at/above 2**64 whose n-1 or n+1 factors within the checker
   budget - the closed loop, doubled: pminus1 and pplus1 each find factors
   BECAUSE n-1 or n+1 is smooth, and their own mathematics (Lucas V/U
   chains) now certifies those factors back. Verified on 65-bit primes on
   both sides, with the (Q|n) = -1 witness space that avoids the
   U_{(p+1)/2} == 0 degeneracy.

## The next tier (real, bounded, prioritized)

1. **ECPP (elliptic curve primality proving)** in the checker: exact
   certification of factors of ANY size, polynomial in log n. This is the
   true "nothing impossible" for verification; it needs a careful
   Atkin-Morain-style port with exact arithmetic - a serious project,
   but it would make budget_exhausted receipts extinct forever.
2. **ECM stage 2 baby-step/giant-step**: widen B2 by a factor ~100 at the
   same tick cost; the difference-chain continuation already in place
   stays as the honest fallback.
3. **SIQS single-large-prime variation** and GNFS special-q/block-Lanczos:
   the classical escalations that would move the honest factoring
   frontier from ~110 bits toward ~200 bits. Multi-day projects each.
4. **GPU sieving (the RTX 5090 is in this machine)**: the NFS line sieve
   and the MPQS/SIQS log sieves are embarrassingly parallel numpy grids;
   a cupy/CUDA port is the single largest constant-factor speedup
   available locally. Feasible; needs a CUDA kernel with pinned memory
   discipline.
5. **Distributed campaigns over the Spark tunnel**: Connect-Spark.ps1
   already maintains an SSH tunnel; sealed campaign states are designed
   to move between machines, so chunk-advancing on a remote host is a
   transport question, not a math question. The remote must cooperate.

## Assessed and parked with reasons

- **BLS75 Combined Theorem 1**: LANDED - implemented exactly as stated in the paper (n < max(F1^2*F2/2, F1*F2^2/2), Conditions I and II), verified on p = 2**64 + 13 and its composite multiples. ECPP is now the only higher certification rung left.
- **probabilistic tests anywhere (BPSW, probable-prime):** rejected by
  contract forever, regardless of how good the odds are.
- **Quantum factorization:** no local quantum hardware exists; Shor is
  the only known asymptotic break and there is nothing classical to
  port from it. Honest non-finding.
- **The 617-digit target via any classical method:** GNFS at 2048 bits
  needs ~2^112 operations; no constant, no golden ratio, no local GPU
  changes that. The harness can accumulate sealed honest work against
  it forever - and will keep saying so.
- **Learning a neural factor-predictor:** outputs are not independently
  checkable; as an ordering-only experiment it remains admissible but
  the deterministic router already wins on measured data.