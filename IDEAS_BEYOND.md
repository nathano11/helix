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

- **SIQS ceiling, measured exactly (shelf 4)**: the verified-receipt
  frontier is the ARM's engagement band (136 bits in arms.py), NOT the
  kernel. Measured: 138 bits splits with only 2,473 total ticks (the
  frozen GF(2) enumeration finds its dependency almost immediately), and
  the direct sieve splits 140-bit semiprimes in 76.6 s (B=20000,
  M=2^17, max_a=4000, double-LP, factor verified by exact division). The
  unblock for 138+ receipts is a one-line band extension in arms.py plus
  the certification of 69-70-bit factors (the exact ladder handles
  those). A packed-GF(2) fast kernel (numpy uint64 elimination with the
  same gcd gate, pure-kernel fallback) landed in siqs.py: the 97-bit
  winner splits in 1.7 s and the dependency never bypasses the gate.
- **ECPP h = 2 (shelf 4)**: five Hilbert class polynomials computed by
  the repository's own mpmath j(tau) q-expansion at mp.dps = 120 and
  verified (imaginary noise below 1e-100, re-verified at dps = 60 in
  the test suite): H_{-15} = x^2 + 191025x - 121287375,
  H_{-20} = x^2 - 1264000x - 681472000,
  H_{-24} = x^2 - 4834944x + 14670139392,
  H_{-35} = x^2 + 117964800x - 134217728000,
  H_{-40} = x^2 - 425692800x + 9103145472000. The downrun now factors
  these mod p (roots are real j-invariants) and the Goldwasser-Kilian
  search completes: 36893488147419104321 (66-bit) certifies through
  H_{-20} in 20 candidates. h > 2 remains parked (needs the same
  computation for cubic class polynomials - costed, not built).
- **NFS honest measurement (shelf 4)**: at a 49-digit semiprime the
  scaffold returns None in 0.1 s (its parameter limits reject the size)
  and siqs returns None in 16.4 s (relation budget) - neither
  fabricates; the scaffold's ceiling stands at ~15 digits and siqs's at
  ~140 bits. No NFS superiority claim; the numbers are recorded.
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