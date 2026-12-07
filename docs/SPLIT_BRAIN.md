# 2-Node Local Split-Brain Training (`RTX 5090` Actor/Oracle ↔ `DGX Spark 128 GB` Learner)

## Cluster Topology

| Node | Hardware | Role |
| --- | --- | --- |
| **Node A** (Windows `x86_64`) | NVIDIA RTX 5090 (`32 GB` GDDR7 @ `1,792 GB/s`) + 32t AVX2 CPU | Fast rollout actor, `250k`-feature sparse/`int2` sieve & skew controller (`< 1.5 GB` VRAM), live zero-hallucination RLVR reward oracle (`C:\code\Reimann\homonculus`, strictly read-only) |
| **Node B** (`DGX Spark`, Linux `aarch64` GB10) | `128 GB` coherent C2C unified LPDDR5x + 20-core Armv9.2 + Blackwell Tensor Cores | Teacher trajectory synthesizer (`32B–72B` / `NVFP4`) and batched GRPO / full-param (`7B–14B`) or LoRA (`32B–72B`) learner pushing checksummed deltas back to Node A every `K` steps |

## Round 26–27 Frontier Envelope Unlocks (`qwen_learning/frontier_engines.py`)

1. `HELIX_FRONTIER_MAX_MERSENNE_EXPONENT` hard cap: `4,000,000` (with O(1) exact decimal digit counting so `M3,021,377` / `909,526` digits never hits Python's `int_max_str_digits` limit).
2. `factor_spsc(...)`: passes `use_cpu_cosieve=True` alongside `use_gpu=True` and allows `max_polys` up to `32,000,000` for `>= 350b` targets (`20,000,000` below 350b).
3. `batch_gcd(...)`: corpus cap raised from `2,000` to `8,192` moduli.

## Pipeline (`qwen_learning/split_brain_trainer.py` (paired with bundle transport in `qwen_learning/split_brain.py`) & `scripts/split_brain_train.py`)

1. **Stage 1 — 250k-Feature Sparse / `int2` Sieve & Skew Controller (`SparseSieveController`)**:
   - Deterministic `250,000`-dim sparse prime-residue + Dickman-rho + GNFS polynomial + Babai-Gram features projected to a compact tanh MLP head, exported to packed 2-bit (`packed_int2.py`) and sealed with `RollingWeightGuard` CRC32.
2. **Stage 2 — Certified Episode & Teacher SFT Corpus (`run_oracle_episode`, `build_teacher_sft_dataset`)**:
   - Generates exact cryptographically verified episodes ordered by `curriculum.order_curriculum`.
   - Rejects any teacher trace whose proposed factors fail exact `p * q == N` + primality/ECPP verification.
3. **Stage 3 — Async Split-Brain RLVR / GRPO (`collect_grpo_rollout_group`, `grpo_policy_step`, `SparkLearnerBridge`)**:
   - Exact reward: `R(x, a) = 1[certified_exact(a)] * clip(log2(T_baseline / max(T_policy, 1e-4)), -2.0, +4.0) - 0.5 * 1[invalid_or_timeout]`.
   - Stages rollout batches atomically with SHA-256 digests and pushes them over LAN (`HELIX_SPARK_LEARNER_URL` / `HELIX_SPARK_TOKEN`), verifying SHA-256 on returned weight deltas before staging.

## Scientific Split Hygiene

- Every modulus `N` is deterministically partitioned into `train` (80%), `val` (10%), or `frozen_eval` (10%) via `SHA-256(salt + ":" + str(N))`.
- Training, SFT, RLVR rollouts, and GRPO steps reject any `frozen_eval` modulus with `ValueError`.
- Hyperparameter and checkpoint selection use `val` only; `frozen_eval` is strictly read-only.

## Operational Memory Constraint (DGX Spark Node B)

- Node B (`DGX Spark 128 GB`) currently serves the live `1x1M` MTP Qwen-35B model, leaving ~24–30 GiB `MemAvailable`.
- Full-parameter `7B–14B` `bf16` + 8-bit AdamW (`~45–90 GiB`) or a co-resident `70B–120B` teacher **cannot** co-reside with the live serving process: Node B training runs must either execute inside an approved paused-LLM window or use a compact LoRA/NVFP4 footprint that fits the remaining headroom.
- Node A stages certified episodes (`Stage 2`) and rollout batches (`Stage 3`) locally with atomic SHA-256 manifests even while Node B is serving, ready to push once a learner window opens.

## Quick Commands

```bash
python -B scripts/split_brain_train.py --stage status
python -B scripts/split_brain_train.py --stage episodes --bits 64 --count 12
python -B scripts/split_brain_train.py --stage controller --bits 64 --count 12
python -B scripts/split_brain_train.py --stage rlvr --bits 64 --count 4 --group-size 8
```
