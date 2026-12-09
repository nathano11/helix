# HELIX Native `llama.cpp` (`ggml`) C++/CUDA Integration Guide

This directory contains the self-contained C/C++17 and Blackwell CUDA (`sm_120a`/`sm_121a`, plus `sm_89`/`sm_90`) implementation of the HELIX `E8` lattice, 32-way warp-interleaved `tANS`, `Spin(8)` octonion rotor, and `E8-KV` (`FractalKV100M`) backend for upstream `llama.cpp`.

## Files

| File | Purpose |
|---|---|
| `ggml_helix_e8.h` | Byte-exact packed block structs (`block_helix_e8_1bit` 34 B, `block_helix_e8_1p6bit` 54 B, `block_helix_e8_tans` 536 B header, `block_helix_e8_kv` 88 B, `block_helix_e8_kv_xnor` 120 B), `GGML_TYPE_HELIX_E8_*` enum extensions (`40..43`), and C/C++ prototypes. |
| `ggml_helix_e8.cpp` | Zero-UB C++17 reference implementation (`static_assert` ABI checks, IEEE-754 FP16 conversion, Conway-Sloane O(1) `D8`/`E8` snap, `E8-Shell-256` with `phi`-shell radii + cubic companding, zero-LUT `E8/(3*E8)` Voronoi decode, Fano-plane `Spin(8)` octonion algebra, 32-way `tANS` decoder, and `ggml_vec_dot_helix_e8_*`). |
| `mmvq_helix_e8.cu` | Warp-cooperative Blackwell CUDA GEMV kernels (`mmvq_helix_e8_1bit_kernel`, `mmvq_helix_e8_1p6bit_kernel`, `mmvq_helix_e8_tans_kernel`) with register-resident `tANS` + `E8` + `Spin(8)` decode and zero intermediate HBM writes (`<= 8 KB` SMEM/CTA). |
| `fattn_helix_e8kv.cu` | Fused FlashAttention `E8-KV` online-dequant decode kernel (Milakov-Gimelshein online softmax, `int64_t` 100M-token-safe strides, Hadamard-domain execution) and 1-bit XNOR-POPCNT (`__popcll`) Level-2 64:1 super-block screener. |

---

## 1. Patching Upstream `llama.cpp`

Copy the four files from `cpp/helix_ggml/` into your `llama.cpp` checkout:

```bash
cp cpp/helix_ggml/ggml_helix_e8.h      third_party/llama.cpp/ggml/src/
cp cpp/helix_ggml/ggml_helix_e8.cpp    third_party/llama.cpp/ggml/src/
cp cpp/helix_ggml/mmvq_helix_e8.cu     third_party/llama.cpp/ggml/src/ggml-cuda/
cp cpp/helix_ggml/fattn_helix_e8kv.cu  third_party/llama.cpp/ggml/src/ggml-cuda/
```

### A. Register `GGML_TYPE_HELIX_E8_*` in `ggml/include/ggml.h`

Append the four HELIX quantization types before `GGML_TYPE_COUNT` in `enum ggml_type`:

```c
    GGML_TYPE_HELIX_E8_1BIT   = 40,
    GGML_TYPE_HELIX_E8_1P6BIT = 41,
    GGML_TYPE_HELIX_E8_TANS   = 42,
    GGML_TYPE_HELIX_E8_KV     = 43,
```

### B. Register Block Traits in `ggml/src/ggml-quants.c`

Add entries to `type_traits[GGML_TYPE_COUNT]`:

```c
    [GGML_TYPE_HELIX_E8_1BIT] = {
        .type_name  = "helix_e8_1bit",
        .blck_size  = QK_HELIX_E8_1BIT,        // 256
        .type_size  = sizeof(block_helix_e8_1bit),   // 34 B
        .is_quantized = true,
    },
    [GGML_TYPE_HELIX_E8_1P6BIT] = {
        .type_name  = "helix_e8_1p6bit",
        .blck_size  = QK_HELIX_E8_1P6BIT,      // 256
        .type_size  = sizeof(block_helix_e8_1p6bit), // 54 B
        .is_quantized = true,
    },
    [GGML_TYPE_HELIX_E8_TANS] = {
        .type_name  = "helix_e8_tans",
        .blck_size  = 1,
        .type_size  = 1,                       // byte-addressed variable-length tANS stream
        .is_quantized = true,
    },
    [GGML_TYPE_HELIX_E8_KV] = {
        .type_name  = "helix_e8_kv",
        .blck_size  = QK_HELIX_E8_KV,          // 256
        .type_size  = sizeof(block_helix_e8_kv),     // 88 B (54 B K + 34 B V)
        .is_quantized = true,
    },
```

### C. Wire Sources into `CMakeLists.txt`

1. In `ggml/src/CMakeLists.txt`, add `ggml_helix_e8.cpp` to `ggml-base` / `ggml-cpu` target sources.
2. In `ggml/src/ggml-cuda/CMakeLists.txt`, add `mmvq_helix_e8.cu` and `fattn_helix_e8kv.cu` to `GGML_SOURCES_CUDA`.
3. In `ggml/src/ggml-cuda/ggml-cuda.cu`, dispatch `GGML_TYPE_HELIX_E8_1BIT`, `GGML_TYPE_HELIX_E8_1P6BIT`, and `GGML_TYPE_HELIX_E8_TANS` in `ggml_cuda_op_mul_mat_vec` to `ggml_cuda_mmvq_helix_e8_*`, and dispatch `GGML_TYPE_HELIX_E8_KV` in FlashAttention decode to `ggml_cuda_fattn_helix_e8kv_decode`.

---

## 2. Building on Windows RTX 5090 (Blackwell `sm_120a`, CUDA 12.8+)

Open an `x64 Native Tools Command Prompt for VS 2022` (with CUDA Toolkit 12.8+ in `PATH`):

```powershell
cmake -S third_party/llama.cpp -B build-win-sm120 -G Ninja `
  -DGGML_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES="120a;89" `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_CUDA_FA_ALL_QUANTS=ON

cmake --build build-win-sm120 --config Release -j
```

---

## 3. Building on DGX Spark `aarch64` GB10 (Blackwell `sm_121a`, CUDA 12.8+)

On DGX Spark GB10 (128 GB unified LPDDR5X + Grace ARMv9 CPU, CUDA 12.8+):

```bash
cmake -S third_party/llama.cpp -B build-spark-sm121 -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="121a" \
  -DGGML_CUDA_ENABLE_UNIFIED_MEMORY=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON

cmake --build build-spark-sm121 --config Release -j "$(nproc)"
```

---

## 4. Exporting & Running a HELIX GGUF Model

Export a compressed HELIX checkpoint to GGUF v3 with full round-trip verification:

```bash
python scripts/export_helix_gguf.py \
  --input /path/to/Qwen4-35B-A3B-E8 \
  --output /path/to/qwen4-35b-a3b-helix-e8.gguf \
  --max-context-tokens 100000000 \
  --pyramid-levels 3 \
  --verify
```

Launch `llama-cli` / `llama-server` with native `E8-KV` cache enabled via CLI flags:

```bash
./build-spark-sm121/bin/llama-cli \
  -m /path/to/qwen4-35b-a3b-helix-e8.gguf \
  --cache-type-k helix_e8_1p6bit \
  --cache-type-v helix_e8_1bit \
  -c 131072 -ngl 99 -p "Explain the Gosset E8 lattice."
```

## 5. CPU Reference Parity Verification

Run the Python + GGUF + C++ parity test suite (works with `CUDA_VISIBLE_DEVICES=""`):

```bash
CUDA_VISIBLE_DEVICES="" pytest tests/test_helix_ggml_export.py tests/test_settings.py
```
