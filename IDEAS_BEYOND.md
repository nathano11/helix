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

## Self-audit + brainstorm (2026-12-05, final pass)

### Found in self-audit
- [FIX QUEUED] service.py streaming releases the busy lock before the stream
  runs (handle's finally fires before the generator iterates), so two
  concurrent /api/chat-stream calls can overlap. Fix: move the lock release
  into the generator's finally, and have the SSE responder close the
  generator in its own finally. Applied after the wiring wave lands.
- [VERIFIED OK] ui.html SSE parsing survives deltas containing blank lines
  (frame split on the double newline re-joins data lines per spec).
- [VERIFIED OK] client.chat_stream flags non-streaming upstreams honestly
  (stream_used: false); body/line caps are hard, not silent truncation.
- [VERIFIED OK] vision adds one empty text part per image - harmless.
- [ENV LESSON, RECORDED] node-spawned pythons on this box get an empty
  environment, so the user site resolves to a literal "~" directory
  relative to the cwd. Run python through the pwsh tool, always. This
  caused the phantom "packages disappeared" episodes, the junk ~ dir, and
  a 1.7MB accidental commit (removed in f4519ff, ignored since).
- [CLEANUP] Killed two stale background jobs from the previous session
  (old local serve on 8092 and an old unittest loop).

### Next shelves (honest status)
- Batch-level GPU sieving: per-polynomial scatter_add loses ~14x to CPU
  bincount on BOTH the RTX 5090 and the Spark's Blackwell (transfers
  dominate). A batched multi-polynomial kernel could amortize transfers;
  the ~/cupy-probe venv on the Spark is ready for that measurement.
- Neural memory embeddings: MemoryStore already accepts a caller-provided
  embedding provider; the Spark's llama.cpp exposes /embeddings. Wiring
  Qwen embeddings as the memory provider gives real semantic retrieval
  under the same verified-gate contract - the natural next memory shelf.
- Fine-tune: docs/FINETUNE_PLAN.md exists and the Qwen4 base is live on
  the Spark; a measured LoRA on the verified dataset is the next real
  training step (nothing trained yet - honesty preserved).
- Still open in FEATURES.md: multi-model routing, webhooks, audit trail.
- Owner decision note: psychbot's 122B backend on :8000 was stopped per
  "we only need the qwen". If the practice bot should keep working, point
  its model URL at http://127.0.0.1:8091/v1 with model qwen4-35b-a3b -
  one env line in the psychbot config, owner's call.


## The missing-learner map (2026-12-05, honest ranking)

Walked the whole pipeline looking for places where efficiency is lost or
a learner is missing. What exists: strategy learner + router + chains +
combo/omni + gene memory + constants/contribution studies + action
learning + live A/B + learnable memory + meta-router experiment.

GAPS, ranked by expected value:
1. [LANDED AS ENGINE] Budget-split portfolio (qwen_learning/portfolio.py):
   the biggest real waste was budget-level - one strategy eats the whole
   evaluation budget; a loser burns it all. suggest_split shares budgets
   by measured success-per-eval (floor for exploration), replay_gate
   switches ONLY on measured shadow-scout outcomes (strict). Execution
   integration into dispatch remains the next measured wave.
2. [NEXT] Failure-adaptive parameters: SIQS B/M/max_a, ECM/p-1 B1/B2 are
   fixed per band; a band failure repeats the same losing parameters.
   A per-(band,params) outcome memory would shift parameters on failure
   and be gated the same way.
3. [NEXT] Neural memory embeddings: MemoryStore already accepts a
   caller-provided embedding provider; the Spark's llama.cpp serves
   /embeddings. Qwen semantic retrieval replaces lexical hashing with
   the same verified-gate contract - a real recall-quality jump.
4. [NEXT] Proposal-guidance learner: the model-loop default "10000 evals
   / 1000 ms" is static; a learner could predict per-kind success and
   move the prompt guidance with measured proposal outcomes.
5. [OPEN] Prompt A/B: the live A/B engine exists; routing /api/auto
   through prompt variants is unwired.
6. [OPEN] Neverending note-policy learner: which notes get reused
   (memory picks already record that signal) could tune what the
   sentinel notes.
7. [OPEN] GPU batched sieving (probe exists), multi-model routing,
   webhooks, audit trail - see FEATURES.md.


## GPU ECM verdict (measured 2026-12-05, gpu-curves)

The one GPU door with a real chance: batched ECM stage-1 (Montgomery
x:z ladder, p~2^22, B1=1024, 1478 ladder bits, bit-identical across all
implementations, verified against a pure-Python reference).

| batch | CPU numpy | cupy elementwise | cupy FUSED (thread/curve) | fused speedup |
|---|---|---|---|---|
| 1 | 13.6 ms | 313.9 ms | 4.0 ms | 3.41x |
| 16 | 14.5 ms | 312.6 ms | 4.1 ms | 3.56x |
| 64 | 17.7 ms | 314.6 ms | 4.1 ms | 4.27x |
| 256 | 33.0 ms | 313.3 ms | 4.2 ms | 7.94x |

(Spark GB10 Blackwell, cupy 14.2.0, ~/cupy-probe venv. Local RTX 5090:
6.5x at batch 1 up to 12.1x at batch 256, same shape.)

VERDICT: WON at batch >= 16 (criterion: >= 1.5x). The trap that lost
before was per-operation kernel launches (elementwise: ~0.05x - launch
overhead). The winning structure: ONE fused kernel, one thread per
curve, the whole ladder in registers, one launch for the batch.
Transfers are negligible (tiny arrays).

Integration sketch (next measured wave): HELIX_GPU_ECM=on arms.py
env-gated path - batch ECM curves through a fused RawKernel with the
SAME modmul sequence as the CPU path (bit-identical), pure-Python
fallback when cupy is absent. Candidate factors still go through the
independent exact checker, so the GPU can never fabricate a result -
it only accelerates candidate generation.
