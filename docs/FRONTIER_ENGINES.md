# Frontier engines in HELIX

HELIX can optionally borrow the stronger math engines from the homonculus research
checkout (Reimann) while keeping its own gates, receipts and honest-abstention
behavior. Nothing here is required for the classic harness: when the checkout is
absent, every frontier call reports why it is unavailable and HELIX continues with
its native ECPP/SIQS arms.

## Architecture split

- Reimann/homonculus is the math research tree: the frontier ECPP/SIQS/IBDWT engines and
their receipts live there and are treated as a provider.
- HELIX is the harness for the Qwen model: agent features plus learning primitives. The
learning-side pieces are NATIVE here (exact Mersenne LL engine, packed int2 MLP export,
CRC32 artifact/weight guards, CLI/tool surfaces); the heavy math engines are reachable
through the optional bridge when the provider checkout is installed.
- Nothing in HELIX silently promotes a provider result into its learned ledger.

## What is integrated

- qwen_learning/frontier_engines.py - optional bridge with frontier_status(),
  prove_prime(n, budget_s), mersenne_certificate(exponent),
  factor(n, budget_s) and engine_report().
- Harness tool harness_frontier (subcommands status, prove, mersenne, factor) so the
  model loop can use the engines through the same tool path as every other gated tool.
- CLI: python -B -m qwen_learning frontier status|prove|mersenne|factor.
- qwen_learning/learner_artifacts.py - packed int2 quantization for learned scalar
  artifacts (lossy, with measured NMSE/R^2) and a rolling-CRC32 artifact guard that
  fails closed on tamper.
- Harness tool harness_learner_artifacts (status, quantize) for the int2 learner
  artifact path.
- NATIVE (no external checkout): qwen_learning/mersenne_ll.py - exact Crandall-Fagin
  IBDWT Lucas-Lehmer with a strict per-step rounding guard and independent dual-radix
  verification (N2 > N1); CLI mersenne and harness tool harness_mersenne; default
  exponent cap 300,000 with the same explicit env override.
- NATIVE (no external checkout): qwen_learning/packed_int2.py - 4-centroid
  function-space packed 2-bit MLP export (61 bytes for 6-24-3, measured loss metrics,
  explicitly lossy) and qwen_learning/learner_artifacts.py RollingWeightGuard for
  CRC32 + atomically saved weight checkpoints that fail closed on tamper.

## Configuration

| Env var | Meaning |
| --- | --- |
| HELIX_FRONTIER_ROOT | Path to the homonculus checkout (the directory containing
  homonculus/). If unset, a sibling checkout named Reimann next to the HELIX repo is
  tried. |
| HELIX_FRONTIER_MAX_MERSENNE_EXPONENT | Optional explicit override of the Mersenne
  exponent cap (default 300,000; hard maximum 4,000,000). Set this deliberately for
  a marathon such as M1,257,787 or M3,021,377. |

When the checkout or its optional dependencies (numpy, mpmath, gmpy2, torch) are
missing, frontier_status() returns available: false with a reason and every call
raises FrontierUnavailable instead of silently claiming a weaker result.

## Provenance and gates

- Results carry engine: homonculus:... and provenance: external:homonculus.
- proven / certificate_verified are the external engine's booleans; HELIX does not
  promote them into its learned-artifact ledger or strategy memory. Any HELIX gate
  that wants to consume a frontier result must verify it under its own contract first.
- The helper is bounded: prove/factor budgets are clamped (prove <= 300 s, factor
  <= 1800 s), inputs must be exact integers >= 2, and no network is used.

## Examples

    python -B -m qwen_learning frontier status
    python -B -m qwen_learning frontier mersenne --exponent 2281
    python -B -m qwen_learning frontier prove --n 633825300114114700748353858799 --budget-s 10
    python -B -m qwen_learning frontier factor --n 4294967297 --budget-s 60

Harness tool call (from the model loop):

    {"name": "harness_frontier", "arguments": {"sub": "mersenne", "exponent": 2281}}

## Learner artifacts (portable, no external checkout needed)

    from qwen_learning.learner_artifacts import quantize_int2, dequantize_int2, RollingArtifactGuard

    payload = quantize_int2(weights_list)      # lossy; metrics included; decision_invariant=False
    value = dequantize_int2(payload)
    guard = RollingArtifactGuard("state/learned-artifact.json")
    guard.save({"weights": payload})
    loaded = guard.load()                       # raises on any tamper/corruption

int2 is explicitly lossy (NMSE/R^2 are measured, and the payload says
lossy: true, decision_invariant: false). The existing int8 decision-invariant
gate for combo policy weights is unchanged.

## Tests

- tests/test_frontier_engines.py - status/capabilities, Mersenne LL, general proof,
  small factor, honest abstention on a missing checkout.
- tests/test_learner_artifacts.py - int2 quantization metrics/round-trip, empty input
  rejection, checkpoint round-trip and tamper rejection.
- tests/test_native_math.py - native Mersenne LL (M2281 shift path, M44497 IBDWT
  dual-radix, composites rejected), 61-byte int2 MLP export/dequantization, and
  RollingWeightGuard round-trip + tamper rejection.

## Current frontier (Round 19 engine receipts, externally measured)

| Wall | Engine receipt |
| --- | --- |
| 315-bit / 95-digit balanced safe-prime SIQS | 865.76 s, Rust GF(2) 31.14 s, both 158-bit factors ECPP-proven in 489 ms |
| Random-1280b / 386-digit unstructured Weber-242 ECPP | proven 77.01 s, independent verify 3.91 s, tamper rejected |
| M1,257,787 = 1,257,787 bits / 378,632 digits | prove 2,572.6 s + independent verify 1,508.9 s, FFT 75,000/76,800, tamper rejected |
| Random-1024b / 308-digit unstructured | proven 14.81 s + verify 1.58 s |
| Round 22 SPSC Rust SIQS (provider engine) | 279b 43.78 s (2.63x vs R19), 303b 178.58 s (2.55x), 315b 357.00 s (2.43x), **323b / 98-digit NEW 777.57 s**, both 162-bit factors ECPP-proven 201 ms |
| Round 22 rolling CRC32C watchdog (provider engine) | M44497 live 2-cosmic-ray recovery (2 rollbacks, identical max_round_err); M216091 watched prove 25.72 s + dual-radix verify 28.91 s |

The organism reaches these through the same prove/factor paths; HELIX's bridge adds
budget caps and provenance but does not duplicate the engines. The 2,048-bit
unstructured probe hit the honest discriminant/backtrack limit and is not claimed.

Round 22 provider-only engine work (lock-free SPSC divisor kernel, cache-line
alignment/prefetch, u8 half-footprint siever, rolling CRC32C watchdog) lives in the
Reimann provider, not in HELIX: it is Rust SIMD/host-specific. HELIX's native
learning path uses its own exact Mersenne LL (dual-radix, no Rust dependency). The
provider's 323-bit run used 5,500,928 polynomials and the 330-bit/100-digit run
used 10,174,464, above the provider portfolio's general 4,500,000 envelope. The
HELIX bridge now has a direct SPSC path (`frontier spsc_factor --n ... --threads ...`,
`harness_frontier` sub `spsc_factor`) that calls the provider `siqs_factor_spsc`
engine with up to 20M polynomials and an 1800 s cap, so the 323/330-bit class is
reachable without the old portfolio envelope. A CRC32C-watched IBDWT path is
available as `frontier mersenne_watched --exponent N`; `frontier_status()` reports
`spsc_siqs` and `ibdwt_watchdog` capability flags. Measured provider receipts:
330-bit / 100-digit (RSA-100 scale) in 1,646.40 s, both 165-bit factors ECPP-proven,
p-1/p+1 controls negative; watchdog M44497 2-cosmic-ray recovery with identical
max_round_err and M216091 watched prove (-1.06% overhead) both verified.

## Safety limits

- prove budget is clamped to 1..300 s; factor budget to 1..1800 s.
- Mersenne exponent cap defaults to 300,000; a deliberate marathon needs
  HELIX_FRONTIER_MAX_MERSENNE_EXPONENT set (hard maximum 4,000,000).
- `batch_gcd` accepts 2..8,192 moduli per call; `factor_spsc` passes `use_cpu_cosieve=True`
  alongside `use_gpu=True` and allows up to 32,000,000 polynomials for >=350-bit targets
  (20,000,000 below 350 bits).
- The factor frontier in the organism is banded and caller-capped; a budget that
  expires returns residuals, never a fabricated factor.

## Limits

- The frontier checkout is optional and platform-specific (the Rust kernels are
  host-compiled); on the Spark deployment the checkout is absent, so frontier calls
  honestly abstain while the classic harness keeps working.
- These engines are external evidence, not HELIX-native certificates; do not relabel
  them as HELIX proofs.
- The int2 artifact path is lossy; only the int8 combo-policy gate is decision-invariant.



## Round 25 RTX 5090 GPU SIQS (provider)

The provider's Round 25 adds a zero-dependency RTX 5090 OpenCL path inside
`siqs_factor_spsc(..., use_gpu=True)`; HELIX does not duplicate or vendor those
kernels. On the Spark (no provider checkout/GPU path) the bridge abstains or the
provider falls back to Rust CPU; on the RTX 5090 host the same bridge call gets:

- 279b/84d: 7.73 s (3.79x vs Round 24 CPU)
- 303b/91d: 23.33 s (4.04x)
- 330b/100d RSA-100: 115.07 s (4.97x)
- 337b/102d RSA-102: 133.03 s (5.09x)
- 347b/105d RSA-105: 245.41 s (5.74x)
- 364b/110d RSA-110: 623.08 s, exact factors + independent Weber-242 ECPP

HELIX reports `gpu_siqs` in frontier status, passes `use_gpu` through the
bridge/CLI/tool, and reports the provider `backend`, device, and timing fields.
The 364-bit target fits the 1,800 s bridge budget; set a larger `--budget-s`
only deliberately. No HELIX code path claims these external receipts as its own
learned artifact.

### Independent ECPP certificate verification

`frontier verify_ecpp` / `harness_frontier {sub: "verify_ecpp", n, certificate}`
recomputes a provider ECPP certificate with the provider's independent verifier and
returns only a boolean/provenance result. HELIX does not adopt the certificate or
the proof into its learned artifacts; it is external evidence.

### GPU IBDWT Lucas-Lehmer (Round 26 provider)

`frontier mersenne_gpu --exponent N` / `harness_frontier {sub: "mersenne_gpu", exponent}` uses
the provider's zero-dependency RTX 5090 fp64 Bailey 4-step IBDWT engine with its
rolling VRAM watchdog. HELIX does not implement or vendor the kernels; it returns
only the provider receipt fields (proven, device, FFT length, max round error,
elapsed, watchdog sweeps/rollbacks) with external provenance. Live bridge check:
M1279 proven on an RTX 5090, max_round_err 0.0, 0.0982 s, watchdog enabled.
The existing Mersenne safety cap (300k default, 2M hard) still applies.

### Provider carry parallelization (inherited)

The Round 26 provider IBDWT engine now chooses `n_blks = max(256, min(32768, fft_len // 16))`
for carry_pass1/carry_pass2, using far more of the RTX 5090 than the old 512-block
fixed size. This is entirely provider-internal; HELIX calls the same
`mersenne_ll_ibdwt_gpu(exponent)` bridge function and inherits the speedup without
changing its API or copying kernels.

### Round 27 GNFS / sparse GF(2) / batch GCD / heterogeneous GPU+CPU SIQS (provider)

- `frontier_status` reports `gnfs` (`homonculus.gnfs_engine.gnfs_factor`), `gpu_block_lanczos` (`gf2_nullspace_gpu_block_lanczos`), `batch_gcd` (`batch_gcd_product_remainder_tree`), and `gpu_ibdwt_ll` (`mersenne_ll_ibdwt_gpu`) live and available.
- `HELIX_FRONTIER_MAX_MERSENNE_EXPONENT` hard clamp raised to `4,000,000` (unlocking RTX 5090 fp64 IBDWT proofs such as M3,021,377 / 909,526 digits: 266.7 s prove / 660.4 s dual-verified).
- `factor_spsc(...)` passes `use_cpu_cosieve=True` alongside `use_gpu=True` and allows `max_polys` up to `32,000,000` for `>=350b` targets (unlocking heterogeneous RTX 5090 v2b + CPU co-sieving + Sparse Montgomery Block Lanczos: 330b/100d in 95.15 s with 4.52 s GF(2), and 380b/115d RSA-115 in 943.8 s using 63.2 MB VRAM for 150k GF(2)).
- `batch_gcd(...)` corpus cap raised from 2,000 to 8,192 moduli (`batch_gcd_product_remainder_tree` + Newton fast-mod: 4,096 x 512b keys in 4.185 s = 1.02 ms/key).
- `factor_gnfs(n, budget_s, use_gpu, sieve_mode)` calls the provider Special-q Lattice-Sieving GNFS with Couveignes Explicit-CRT sqrt; HELIX rechecks the returned factor by exact division and reports method/elapsed/sqrt/deps/relations.
- The GPU Block Lanczos solver is capability-detected; HELIX does not vendor its kernels.
