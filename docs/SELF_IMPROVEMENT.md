# Recursive self-improvement

HELIX runs two nested loops:

1. **The instance improves itself** through bounded autonomy cycles, gated self-tuning,
   tool-policy evidence, memory consolidation, GPU autotune plans and verified math arms.
2. **The instance improves how it improves itself** via `qwen_learning/self_improve.py`:
   a meta-controller that measures its own artifact deltas, adapts its exploration/threshold/
   cadence within hard bounds, and records a fingerprint of the improvement code so a new
   engine version is noticed and exploration is reset instead of trusting stale meta-state.

## Everything self-improves, but not everything optimizes

Every learning domain is tracked: voice, tool_policy, memory, math, gpu, coding, prompts,
routing, autonomy, ui, security. Coding uses the benchmark's recorded score: a perfect
score exploits the benchmark, anything less branches harder tasks/holdout work. Each cycle chooses a mode:

- **exploit**: mature evidence -> optimize through that domain's own measured gate;
- **explore**: thin/uncertain evidence -> create and retain a *branch* with candidate changes,
  lineage and open status; branches are never auto-promoted;
- **hold**: default for security and deliberately for domains that need stability.

This is true learning rather than greedy optimization: diverse branches stay on disk and can be
evaluated later; the meta-policy decides how much exploration to fund globally.

## Voice

Voice is a first-class domain. Its evidence proxy checks whether the STT endpoint is configured
and whether voice receipts exist. When evidence is thin it creates branches such as
"compare alternate STT endpoints for latency/accuracy" and "branch a replacement TTS command
and retain the current one". Voice is never collapsed to one greedy configuration: alternate
endpoints/commands stay as measurable branches until they beat the current one under the same
honest gates.

## Artifacts

- `state/self-improve/spec.json` - bounded meta-policy + per-domain mode/evidence.
- `state/self-improve/ledger.jsonl` - append-only cycle records: engine fingerprint, signals,
  score delta, meta before/after, reasons, domain modes, branches, advisory recommendations.
- `state/self-improve/branches/<domain>/<branch>.json` - preserved open branches.

## Surfaces

    python -B -m qwen_learning self-improve status
    python -B -m qwen_learning self-improve cycle
    harness tool: harness_self_improve {sub: status|cycle}

Systemd: `helix-improve.timer` runs one bounded cycle hourly (10 min after boot, persistent,
randomized); the unit runs as `nollspark` and exits fast.

## Boundaries

- The controller writes only its own spec/ledger/branch files; it never edits source, never
  changes harness settings directly, never calls the model and never auto-adopts a branch.
- Meta changes are clamped to hard bounds and always recorded before/after.
- Branches are advisory learning state for the gated channels; promotion remains a measured decision.
- A human/agent improving the improvement code changes the engine fingerprint; the next cycle
  records the new version and increases exploration for it.

