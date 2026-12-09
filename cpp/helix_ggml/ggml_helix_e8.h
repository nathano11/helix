#pragma once
// =============================================================================
// HELIX Wave 12A: Native llama.cpp (ggml) C/C++ Header for E8 / tANS / E8-KV
//
// Byte-exact struct definitions, GGML_TYPE_HELIX_E8_* enum extensions, and
// CPU reference quantize / dequantize / vec_dot prototypes matching:
//   - qwen_learning/e8_lattice_compressor.py (E8-Shell-256, E8/(3*E8) Voronoi, Spin(8))
//   - qwen_learning/tans_lattice_codec.py    (32-way warp-interleaved tANS, L=1024)
//   - qwen_learning/blackwell_kv_kernel.py   (E8-KV: 54 B K + 34 B V = 88 B/head/tok)
//   - qwen_learning/fractal_kv_100m.py       (12,288 B NVMe pages, 3-level pyramid)
// =============================================================================

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// -----------------------------------------------------------------------------
// 1. Canonical HELIX E8 / tANS / E8-KV Compile-Time Constants
// -----------------------------------------------------------------------------

#define QK_HELIX_E8_1BIT           256u
#define QK_HELIX_E8_1P6BIT         256u
#define QK_HELIX_E8_KV             256u

#define HELIX_E8_1BIT_BYTES        34u   // 2 B fp16 scale + 32 B uint8 E8-Shell-256 codes
#define HELIX_E8_1P6BIT_BYTES      54u   // 2 B fp16 scale + 52 B base-3 5-trits/byte payload
#define HELIX_E8_KV_BYTES          88u   // 54 B K (E8-1.6bit) + 34 B V (phi-Shell E8-1bit)
#define HELIX_E8_KV_XNOR_BYTES     120u  // 88 B E8-KV + 32 B 1-bit XNOR-POPCNT sign hash
#define HELIX_E8_TANS_HDR_BYTES    536u  // 24 B scalar header + 512 B uint16_t freqs_u16[256]

#define HELIX_E8_VORONOI_SHIFT     0.25f
#define HELIX_TANS_MAGIC           0x4854414Eu  // "HTAN" (little-endian: 'N','A','T','H' or 0x4854414E)
#define HELIX_TANS_TABLE_LOG       10u          // L = 1024 states -> 4,096 B SMEM decode table
#define HELIX_TANS_TABLE_SIZE      1024u
#define HELIX_TANS_NUM_LANES       32u          // 1 CUDA warp per chunk
#define HELIX_TANS_SPREAD_STEP     643u         // (1024 >> 1) + (1024 >> 3) + 3

#define HELIX_KV_NVME_PAGE_BYTES   12288u       // Exact 3 x 4,096 B NVMe physical sectors
#define HELIX_KV_L2_BLOCK_SIZE     64u
#define HELIX_KV_L1_BLOCK_SIZE     4u

// Portable IEEE-754 binary16 storage type (mirrors ggml_half = uint16_t)
typedef uint16_t ggml_helix_half_t;

// -----------------------------------------------------------------------------
// 2. Native ggml_type Enum Extensions (appended after upstream GGML_TYPE_COUNT)
// -----------------------------------------------------------------------------

enum ggml_type_helix_ext {
    GGML_TYPE_HELIX_E8_1BIT   = 40,  // phi-Shell E8-Shell-256 (34 B / 256 weights = 1.0625 b/w)
    GGML_TYPE_HELIX_E8_1P6BIT = 41,  // E8/(3*E8) Voronoi zero-LUT (54 B / 256 weights = 1.6875 b/w)
    GGML_TYPE_HELIX_E8_TANS   = 42,  // 32-way warp-interleaved tANS over E8-256 (~0.60-0.75 b/w)
    GGML_TYPE_HELIX_E8_KV     = 43,  // Paired E8-KV token block (54 B K + 34 B V = 88 B/head/tok)
};

// -----------------------------------------------------------------------------
// 3. Byte-Exact Packed Block Structs
// -----------------------------------------------------------------------------

#if defined(_MSC_VER)
#pragma pack(push, 1)
#define HELIX_PACKED_ATTR
#else
#define HELIX_PACKED_ATTR __attribute__((packed))
#endif

// A. GGML_TYPE_HELIX_E8_1BIT: 34 bytes per 256 weights (32 x 8-D E8 vectors)
typedef struct HELIX_PACKED_ATTR block_helix_e8_1bit {
    ggml_helix_half_t d;       // 2 B: IEEE-754 FP16 block/row scale
    uint8_t           qs[32];  // 32 B: 32 x uint8 E8-Shell-256 indices (1 byte / 8 weights)
} block_helix_e8_1bit;

// B. GGML_TYPE_HELIX_E8_1P6BIT: 54 bytes per 256 weights (32 x 8-D E8 Voronoi vectors)
typedef struct HELIX_PACKED_ATTR block_helix_e8_1p6bit {
    ggml_helix_half_t d;          // 2 B: IEEE-754 FP16 block/row scale
    uint8_t           trits[52];  // 52 B: 256 base-3 digits {0,1,2} packed 5/byte (weights 1,3,9,27,81)
} block_helix_e8_1p6bit;

// C. GGML_TYPE_HELIX_E8_TANS: 536-byte fixed stream header followed by variable-length chunk arrays
//    Trailing payload layout (immediately following this 536 B header):
//      uint16_t init_states[num_chunks * num_lanes];
//      uint32_t lane_bit_offs[num_chunks * num_lanes];
//      uint32_t lane_sym_counts[num_chunks * num_lanes];
//      uint64_t chunk_out_offs[num_chunks];
//      uint32_t bitstream[bitstream_words];  // includes +2 trailing zero pad words
typedef struct HELIX_PACKED_ATTR block_helix_e8_tans {
    uint32_t magic;            // 4 B: 0x4854414E ("HTAN")
    uint32_t num_symbols;      // 4 B: total E8-256 uint8 symbols (M * (N_pad / 8))
    uint16_t table_log;        // 2 B: 10 (L = 1024 -> 4,096 B SMEM decode table)
    uint16_t num_lanes;        // 2 B: 32 (1 CUDA warp per chunk)
    uint32_t num_chunks;       // 4 B: number of 32-way chunks
    uint32_t max_steps_chunk;  // 4 B: max symbols per lane in any chunk
    uint32_t bitstream_words;  // 4 B: W uint32 words (including +2 trailing zero words)
    uint16_t freqs_u16[256];   // 512 B: normalized frequencies summing to (1u << table_log)
} block_helix_e8_tans;

// D. GGML_TYPE_HELIX_E8_KV: 88 bytes per KV head per token at head_dim = 256
typedef struct HELIX_PACKED_ATTR block_helix_e8_kv {
    block_helix_e8_1p6bit k;   // 54 B: E8/(3*E8) Voronoi Key block
    block_helix_e8_1bit   v;   // 34 B: phi-Shell E8-256 Value block
} block_helix_e8_kv;

// E. Extended E8-KV block with embedded 256-bit (32 B) XNOR-POPCNT sign hash (120 bytes)
typedef struct HELIX_PACKED_ATTR block_helix_e8_kv_xnor {
    block_helix_e8_1p6bit k;          // 54 B: E8/(3*E8) Voronoi Key block
    block_helix_e8_1bit   v;          // 34 B: phi-Shell E8-256 Value block
    uint64_t              k_xnor[4];  // 32 B: 256-bit Hadamard sign hash for O(1) POPCNT screening
} block_helix_e8_kv_xnor;

#if defined(_MSC_VER)
#pragma pack(pop)
#endif

// -----------------------------------------------------------------------------
// 4. Runtime Parameter Descriptors (Orbit Radii, Cubic Companding, Spin(8))
// -----------------------------------------------------------------------------

typedef struct helix_e8_codebook_params {
    float r_type_a;     // Orbit radius for 112 Type-A integer roots (default: sqrt(2))
    float r_type_b;     // Orbit radius for 128 Type-B half-integer roots (default: sqrt(2))
    float r_axis;       // Orbit radius for 16 Shell-2 axis anchors (default: 2.0)
    float cubic_gamma;  // Parametric cubic companding c * (1 + gamma * c^2) (default: 0.0)
} helix_e8_codebook_params;

// -----------------------------------------------------------------------------
// 5. Core Math, Codebook, Spin(8), and tANS Prototypes
// -----------------------------------------------------------------------------

// Zero-UB IEEE-754 FP16 <-> FP32 conversion
float             ggml_helix_fp16_to_fp32(ggml_helix_half_t h);
ggml_helix_half_t ggml_helix_fp32_to_fp16(float f);

// Build 256 x 8 FP32 E8-Shell-256 codebook (pass params == NULL for canonical radii & gamma=0)
void helix_e8_build_shell_256_codebook(
    float                          out_cb[256][8],
    const helix_e8_codebook_params * params);

// Exact Conway-Sloane O(1) D8 and E8 = D8 U (D8 + 1/2) nearest-point quantizers
void helix_e8_snap_d8(const float x[8], float out[8]);
void helix_e8_snap_e8(const float x[8], float out[8]);

// Exact E8/(3*E8) zero-LUT Voronoi decode of 8 base-3 digits {0,1,2}
void helix_e8_voronoi3_decode_vec8(
    const uint8_t k_trits[8],
    float         shift_val,
    float         cubic_gamma,
    float         out[8]);

// Exact Fano-plane Cayley-Dickson Spin(8) octonion algebra (8-D register-resident)
void helix_spin8_octonion_conj(const float a[8], float out[8]);
void helix_spin8_octonion_mul(const float a[8], const float b[8], float out[8]);
void helix_spin8_sandwich(
    const float u_left[8],
    const float x[8],
    const float u_right[8],  // may be NULL for left-only rotor
    float       out[8]);

// Rebuild 4 KB (L=1024) uint32 tANS decode table from 512 B uint16_t freqs_u16[256]
// Returns 0 on success, non-zero on invalid table_log or frequency sum mismatch.
int helix_tans_build_decode_table(
    const uint16_t freqs_u16[256],
    uint16_t       table_log,
    uint32_t     * out_decode_table);

// Decode a complete serialized block_helix_e8_tans binary buffer into out_syms[num_symbols].
// Returns 0 on success, negative error code on corrupt header / bounds failure (fail-closed).
int helix_tans_decode_stream(
    const uint8_t * stream_buf,
    size_t          stream_nbytes,
    uint8_t       * out_syms,
    size_t          out_capacity);

// -----------------------------------------------------------------------------
// 6. GGML-Compatible Reference Quantize / Dequantize / Vec-Dot Prototypes
// -----------------------------------------------------------------------------

void quantize_row_helix_e8_1bit_ref(
    const float                    * x,
    block_helix_e8_1bit            * y,
    int64_t                          k,
    const helix_e8_codebook_params * params);

void dequantize_row_helix_e8_1bit(
    const block_helix_e8_1bit      * x,
    float                          * y,
    int64_t                          k,
    const helix_e8_codebook_params * params);

void quantize_row_helix_e8_1p6bit_ref(
    const float                    * x,
    block_helix_e8_1p6bit          * y,
    int64_t                          k,
    float                            alpha);

void dequantize_row_helix_e8_1p6bit(
    const block_helix_e8_1p6bit    * x,
    float                          * y,
    int64_t                          k,
    float                            cubic_gamma);

void dequantize_helix_e8_kv_token(
    const block_helix_e8_kv        * kv,
    float                            out_k[256],
    float                            out_v[256],
    const helix_e8_codebook_params * v_params);

void ggml_vec_dot_helix_e8_1bit(
    int                              n,
    float                          * s,
    const block_helix_e8_1bit      * vx,
    const float                    * vy,
    const helix_e8_codebook_params * params);

void ggml_vec_dot_helix_e8_1p6bit(
    int                              n,
    float                          * s,
    const block_helix_e8_1p6bit    * vx,
    const float                    * vy,
    float                            cubic_gamma);

// Fused CPU reference dot product over a decoded/streaming tANS row
int ggml_vec_dot_helix_e8_tans(
    int                              n,
    float                          * s,
    const uint8_t                  * tans_stream,
    size_t                           tans_nbytes,
    ggml_helix_half_t                row_scale,
    const float                    * vy,
    const helix_e8_codebook_params * params);

#ifdef __cplusplus
}  // extern "C"
#endif
