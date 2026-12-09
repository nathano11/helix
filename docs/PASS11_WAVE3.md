# Wave 3 Pass 11: Self-Sliced `Qwen4-Hero-Draft` & DeltaNet Holographic KV Teleportation (`.hkvt`)

**Module:** `qwen_learning/pass11_hero_draft_and_holographic_kv.py`  
**Tests:** `tests/test_pass11_hero_draft_and_holographic_kv.py`

Pass 11 targets the two dominant inference bottlenecks on the local **RTX 5090 (`1,792 GB/s`, 32 GB VRAM) <-> DGX Spark GB10 (`273 GB/s`, 128 GB unified, 2.4 TB NVMe)** cluster serving `Qwen4-35B-A3B` (`40` layers: `30` GatedDeltaNet + `10` full-attention GQA, `256` MoE experts, `248,320`-token vocabulary):

1. **Breaking the Cross-Tokenizer Speculative Wall (`Qwen4-Hero-Draft`)**:
   - External smaller models such as `UnifiedOmni-1.5B` (`151,936` vocab) cannot perform exact token-level speculative decoding against `Qwen4-35B-A3B` (`248,320` vocab) without tokenization drift or corrupted rejection ratios.
   - `Qwen4HeroDraftSlicer` instead extracts the **Top-`M` Hero experts** directly from Qwen4's own MoE layers (ranked by `ExpertAttributionProfiler` or explicit attribution scores), inheriting the exact native `248,320` tokenizer and router subspace, and packs every sliced expert into `HadamardTernaryBitNet158` (`~1.61 bits/weight`, 5 trits/byte, zero-multiply LUT-243 GEMV).
2. **Instant Hybrid Slot Teleportation (`.hkvt`)**:
   - `DeltaNetHolographicKVCodec` exploits Qwen4's 75/25 hybrid topology: the 30 GatedDeltaNet recurrent state layers have fixed size regardless of sequence length, while the 10 full-attention GQA layers are distilled to **attention sinks + Top-`B` salience tokens + local window** and quantized with `Blackwell4MHadamardCache` (`FWHT` + K4/V2 + 1-bit sign index) into a tamper-evident `.hkvt` container for Spark's `--slot-save-path` NVMe cache.

---

## 1. Security & Fail-Closed Integrity Invariants

Both subsystems are fail-closed by construction:

| Boundary | Mechanism | Failure Mode |
| --- | --- | --- |
| Draft <-> Target parity | `TokenizerHandshake` + `verify_tokenizer_handshake` | Rejects mismatched `vocab_size`, invalid/mismatched 64-hex `tokenizer_sha256`, missing/mismatched `model_revision`, or `bos`/`eos` mismatch before accepting a single draft token (`TokenizerHandshakeError`). |
| Speculative RPC latency | `HeroDraftSpeculativeSession` (`DEFAULT_DRAFT_RPC_TIMEOUT_MS = 8.0`) | Any draft RPC exceeding `max_rpc_timeout_ms` (`<= 8.0 ms`), raising an error, or emitting out-of-vocab token IDs / wrong prob shapes immediately falls back to target-only decode. |
| Output fidelity | `LosslessSpeculativeVerifier` (Leviathan/Chen rejection sampling) | Greedy (`temperature == 0.0`) is 100% bit-identical to target greedy; stochastic (`temperature > 0.0`) samples rejected steps from `norm(max(0, p_target - p_draft))`, preserving exact `p_target` marginals regardless of draft quality. |
| `.hkvt` container tamper & DoS | `DeltaNetHolographicKVCodec.decode_bytes` | Enforces 8-byte magic (`HKVT\x01\x00\x00\x00`), `<= 1 MiB` JSON header cap, **SHA-256 verification of the compressed payload BEFORE decompression**, `<= 256 MiB` zip-bomb decompression cap + `decomp.eof` validation, strict declared-vs-actual shape/byte-count checks before every `reshape`, and optional `TokenizerHandshake` binding. |
| Checkpoint persistence | `DeltaNetHolographicKVCodec.save_file` | Writes to a sibling temporary file, calls `flush()` + `os.fsync()`, sets `0o600` permissions where supported, and atomically replaces the target via `os.replace()`. |

---

## 2. Measured Results & Analytical Cluster Budgets

All runtime metrics below were executed directly against `qwen_learning/pass11_hero_draft_and_holographic_kv.py` on CPU (`seed=11`). Analytical projections are explicitly marked as such.

### 2.1 Self-Sliced `Qwen4-Hero-Draft` (Measured Runtime)

- **Layer Slice + BitNet-1.58b Pack (`64 experts -> Top-8`, `D=256`, `H=128`):**
  - Full BF16 MoE layer: `8,421,376` bytes
  - Packed Hero-Draft layer: `116,736` bytes (**`72.14x`** compression vs full BF16)
  - Mean expert weight cosine: **`0.90092`**
  - Zero-multiply LUT-243 GEMV vs dense dequantized reference max abs error: **`8.94e-8`** (`float32` parity)

### 2.2 `Qwen4-35B-A3B` Hero-Draft VRAM Budget (Analytical)

Using `Qwen4HeroDraftSlicer.estimate_qwen4_hero_draft_vram()` (`40` layers, `256` experts, `D=2048`, `H=512`, `vocab=248,320`, `1.61 b/w` experts, NVFP4/int4 shared backbone):

| Config | Full BF16 | Hero Experts | Shared Backbone | Total Hero-Draft | vs BF16 | Fits RTX 5090 (32 GB) | 5090 BW Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `Top-16` | `63.145 GiB` | `0.377 GiB` | `0.884 GiB` | **`1.262 GiB`** | **`50.05x`** | Yes | `2,515.7 tok/s` |
| `Top-32` | `63.145 GiB` | `0.755 GiB` | `0.884 GiB` | **`1.639 GiB`** | **`38.52x`** | Yes | `2,515.7 tok/s` |

### 2.3 Head-to-Head LAN RTX 5090 vs Local Spark Draft (Analytical Model)

Using `benchmark_lan_5090_vs_local_draft()` anchored to Spark's measured baseline decode (`48.11 tok/s`) and batch-verify throughput (`2,638 tok/s`), `K=8` draft horizon, `0.45 ms` LAN RTT (`<= 8.0 ms` RPC guard), and local Spark draft (`115 tok/s`, `0.88` bus-contention factor on the `273 GB/s` unified bus):

| Scenario | Expected Tok / Step | LAN 5090 Hero-Draft | vs Baseline | Local Spark Draft | vs Baseline | LAN / Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `K=8, alpha=0.78, 5090=420 tok/s` | `4.060` | **`93.72 tok/s`** | `1.95x` | `42.01 tok/s` | `0.87x` | **`2.23x`** |
| `K=8, alpha=0.80, 5090=420 tok/s` | `4.329` | **`99.94 tok/s`** | `2.08x` | `44.80 tok/s` | `0.93x` | **`2.23x`** |
| `K=8, alpha=0.78, 5090=600 tok/s` | `4.060` | **`107.97 tok/s`** | `2.24x` | `42.01 tok/s` | `0.87x` | **`2.57x`** |

Because local Spark co-resident drafting shares Spark's `273 GB/s` unified memory bus with target verification, offloading the `~1.3 GiB` Hero-Draft to the LAN RTX 5090 (`1,792 GB/s`) eliminates bus contention while staying well below the `8.0 ms` RPC budget.

### 2.4 DeltaNet Holographic KV Teleportation `.hkvt` (Measured Runtime)

Round-trip benchmark (`seq_len=8,192`, `6` DeltaNet `(8, 32, 32)` states + `2` GQA `(2, 8192, 64)` layers with 4 high-salience needles planted at positions `500, 2048, 5120, 7000`, `n_sinks=4`, `local_window=64`, `top_b_salient=64`):

- **Wire size:** `8,486,912` bytes BF16 -> **`79,574` bytes** `.hkvt` (**`106.65x`** measured end-to-end compression)
- **Latency (CPU):** `7.84 ms` encode / `3.19 ms` decode
- **Needle preservation:** **4 / 4** distant needles retained at exact logical token positions for YaRN-4x RoPE alignment
- **Measured round-trip cosines:**
  - DeltaNet recurrent state min / mean cosine: **`0.999963` / `0.999969`**
  - GQA Key mean cosine (`FWHT` + int4): **`0.994894`**
  - GQA Value mean cosine (`FWHT` + int2): **`0.942729`**
  - Single-query GQA attention output cosine: **`0.929559`**

### 2.5 Full `Qwen4-35B-A3B` 1M-Context Slot Teleportation Budget (Analytical)

Using `DeltaNetHolographicKVCodec.estimate_qwen4_1m_slot_teleportation(seq_len=1_048_576)` (`30` DeltaNet layers `16x128x128` + `10` GQA layers `H_kv=2, D=256`):

| Kept GQA Tokens / Layer | Uncompressed BF16 | Uncompressed `q8_0` | `.hkvt` Total | DeltaNet Slice | GQA Slice | vs BF16 | vs `q8_0` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512` | `20.015 GiB` | `10.015 GiB` | **`10.020 MiB`** | `7.501 MiB` | `2.520 MiB` | **`2,045.3x`** | **`1,023.4x`** |
| `2,048` | `20.015 GiB` | `10.015 GiB` | **`17.579 MiB`** | `7.501 MiB` | `10.078 MiB` | **`1,165.9x`** | **`583.4x`** |

---

## 3. Verification & Reproduction

Run the dedicated Pass 11 test suite together with the settings-registry invariant check:

```bash
python -m pytest -v tests/test_pass11_hero_draft_and_holographic_kv.py tests/test_settings.py
```

The suite covers:
- Fail-closed `TokenizerHandshake` rejection of `151,936` vs `248,320` vocab, SHA-256 mismatch, revision mismatch, and `bos`/`eos` mismatch.
- `ExpertAttributionProfiler` -> `Qwen4HeroDraftSlicer` integration, compression ratio, and zero-multiply LUT-243 vs dense dequantized parity.
- Exact greedy identity and 6,000-trial stochastic rejection-sampling distribution invariance (`LosslessSpeculativeVerifier`).
- `<= 8.0 ms` RPC timeout fallback, out-of-vocab token fallback, and head-to-head LAN RTX 5090 vs local Spark benchmark checks.
- `.hkvt` `>100x` compression, distant needle retention, round-trip cosine fidelity, custom logical token position remapping, wrong-handshake refusal, single-bit payload tamper rejection, zip-bomb cap enforcement, atomic file save/load, and 1M-context slot budget assertions.
