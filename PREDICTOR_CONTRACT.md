# Predictor contract — GPU sparse/int2 sieve & skew policy

Date: 2026-12-07
Status: HELIX side ready; provider/Gemini build requested in **shadow mode first**.

## Answer to the provider question
Yes: build the 250k-feature sparse/int2 **Neural Sieve & Skew Predictor** in
`homonculus/`, but as a *policy adviser*, never as a correctness authority.
Start with offline/shadow inference on logged telemetry. No online adoption,
no checkpoint writes into the live provider, and no HELIX/Reimann edits from
the predictor.

## Stable HELIX feature contract
Schema: **`helix-sieve-features-v1`**
Implemented in `qwen_learning/sieve_features.py`; every certified episode now
carries a `features` object.

Feature order (do not reorder; new feature = new schema version):
1. log2_n
2. bits_mod_64
3. engine_gnfs
4. engine_siqs
5. engine_mersenne
6. sieve_mode_special_q
7. sieve_mode_hybrid
8. sieve_mode_line
9. degree_log2
10. polys_log2
11. relations_log2
12. deps_log2
13. elapsed_log2
14. sqrt_log2
15. smooth_yield_log2

Explicitly excluded: factors, certificates, reward, engine timing labels after
the action, and any exactness flag. The predictor sees only problem/action
features and bounded telemetry.

## Required provider API (shadow mode)
Create a new read-only module, e.g. `homonculus/neural_sieve.py`:

```python
FEATURE_SCHEMA = "helix-sieve-features-v1"

def load_predictor(path=None) -> object: ...
def predict_action(feature_vector, *, engine: str) -> dict:
    # bounded values only, e.g. {"sieve_mode": "special_q", "skew": ..., "max_polys": ...}
    ...
def predictor_status() -> dict: ...  # loaded, schema, checkpoint sha256, device, vram
```

Rules:
- No file writes, no network, no service restarts from inference.
- Bounded outputs; invalid/NaN input -> deterministic abstain.
- CRC32/checkpoint manifest fail-closed; report checkpoint sha256.
- Keep it import-safe on aarch64 and x86_64.
- Expose it through `helix_math_bridge` or a similarly named read-only hook so
  HELIX can detect capability without vendoring the model.

## HELIX-side state already ready
- `qwen_learning/frontier_episodes.py`: certified GNFS/SIQS/batch-GCD/Mersenne
  episodes with `features`, exact re-verification, deterministic SHA-256 splits.
- `qwen_learning/split_brain.py`: verified Node A -> Node B bundle transport.
- `qwen_learning/training_budget.py`: full vs QLoRA/NVFP4 memory planning.
- `qwen_learning/training_job.py`: training-job manifest with frozen_eval guard.
- `frontier_episodes.validate_jsonl()`: rejects bad features/certificates/splits.

## Adoption path (hard gates)
1. Provider ships read-only `predict_action` and a checkpoint manifest.
2. HELIX records predictor outputs on live sieves **without using them**.
3. Offline evaluation: does predicted action improve verified time/reward on
   train/val only? frozen_eval stays untouched.
4. Only after a measured, repeatable win: A/B shadow -> bounded canary.
5. Every candidate still passes exact division or standalone ECPP. A predictor
   can never declare a factor, prune a relation only it can see, or bypass a
   certificate.
6. Rollback is a config flip; no learned artifact is promoted automatically.

## Requested first deliverable
- `homonculus/neural_sieve.py` read-only inference + status,
- checkpoint schema/CRC32 + sha256,
- a tiny fixture test that loads a known checkpoint, rejects reordered feature
  names, and abstains on NaN,
- a short report with measured inference latency and VRAM.
