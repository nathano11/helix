// =============================================================================
// HELIX Wave 12A: Self-Contained Zero-UB C++17 Reference Implementation
//
// Implements:
//   - Byte-exact static_assert layout validation
//   - Zero-UB IEEE-754 FP16 <-> FP32 conversion
//   - Conway-Sloane O(1) D8 and E8 = D8 U (D8 + 1/2) nearest-point quantizer
//   - E8-Shell-256 (phi-shell 3-orbit + cubic companding) quantize/dequantize
//   - E8/(3*E8) Voronoi zero-LUT 5-trits/byte quantize/dequantize
//   - Fano-plane Cayley-Dickson Spin(8) octonion rotor algebra
//   - 32-way warp-interleaved tANS decoder (exact FSE/Zstd coprime spread)
//   - E8-KV paired token dequantizer and ggml_vec_dot_helix_e8_* kernels
// =============================================================================

#include "ggml_helix_e8.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

// -----------------------------------------------------------------------------
// Compile-Time ABI & Byte-Layout Verification
// -----------------------------------------------------------------------------

static_assert(sizeof(block_helix_e8_1bit) == HELIX_E8_1BIT_BYTES,
              "block_helix_e8_1bit must be exactly 34 bytes");
static_assert(sizeof(block_helix_e8_1p6bit) == HELIX_E8_1P6BIT_BYTES,
              "block_helix_e8_1p6bit must be exactly 54 bytes");
static_assert(sizeof(block_helix_e8_tans) == HELIX_E8_TANS_HDR_BYTES,
              "block_helix_e8_tans header must be exactly 536 bytes");
static_assert(sizeof(block_helix_e8_kv) == HELIX_E8_KV_BYTES,
              "block_helix_e8_kv must be exactly 88 bytes");
static_assert(sizeof(block_helix_e8_kv_xnor) == HELIX_E8_KV_XNOR_BYTES,
              "block_helix_e8_kv_xnor must be exactly 120 bytes");

namespace {

// Prime-spaced tie-break perturbation (bit-identical to Python/Triton _VORONOI_TIE_EPS)
constexpr float kVoronoiTieEps[8] = {
    1.1e-5f, 2.3e-5f, 3.7e-5f, 5.3e-5f,
    7.1e-5f, 8.9e-5f, 10.7e-5f, 13.1e-5f,
};

// Inverse of canonical Conway-Sloane lower-triangular E8 generator G:
//   G = [[2,0,0,0,0,0,0,0], [-1,1,0..], ..., [0.5,...,0.5]]
// Used for reference E8/(3*E8) Voronoi encoding: k = round(q @ G^-1) mod 3.
constexpr double kE8GenInv[8][8] = {
    { 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
    { 0.5,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
    { 0.5,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0},
    { 0.5,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0},
    { 0.5,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0},
    { 0.5,  1.0,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0},
    { 0.5,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  0.0},
    {-3.5, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,  2.0},
};

inline uint32_t float_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float u32_to_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t read_le16(const uint8_t * p) {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) |
        (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t read_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t read_le64(const uint8_t * p) {
    return static_cast<uint64_t>(read_le32(p)) |
           (static_cast<uint64_t>(read_le32(p + 4)) << 32u);
}

inline uint32_t bit_length_u32(uint32_t v) {
    uint32_t bits = 0;
    while (v > 0u) {
        ++bits;
        v >>= 1u;
    }
    return bits;
}

inline void unpack_5trits_byte(uint8_t byte_val, uint8_t out5[5]) {
    uint32_t v = static_cast<uint32_t>(byte_val);
    out5[0] = static_cast<uint8_t>(v % 3u); v /= 3u;
    out5[1] = static_cast<uint8_t>(v % 3u); v /= 3u;
    out5[2] = static_cast<uint8_t>(v % 3u); v /= 3u;
    out5[3] = static_cast<uint8_t>(v % 3u); v /= 3u;
    out5[4] = static_cast<uint8_t>(v % 3u);
}

}  // namespace

// -----------------------------------------------------------------------------
// IEEE-754 FP16 <-> FP32 Conversion (Zero-UB, Exact Round-to-Nearest-Even)
// -----------------------------------------------------------------------------

extern "C" float ggml_helix_fp16_to_fp32(ggml_helix_half_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = static_cast<uint32_t>((h >> 10u) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);

    if (exp == 0u) {
        if (mant == 0u) {
            return u32_to_float(sign);
        }
        // Subnormal binary16
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t f_exp  = static_cast<uint32_t>(e + 127) << 23u;
        const uint32_t f_mant = m << 13u;
        return u32_to_float(sign | f_exp | f_mant);
    }
    if (exp == 31u) {
        const uint32_t f_mant = (mant != 0u) ? ((mant << 13u) | 0x00400000u) : 0u;
        return u32_to_float(sign | 0x7F800000u | f_mant);
    }
    const uint32_t f_exp  = (exp + 112u) << 23u;
    const uint32_t f_mant = mant << 13u;
    return u32_to_float(sign | f_exp | f_mant);
}

extern "C" ggml_helix_half_t ggml_helix_fp32_to_fp16(float f) {
    const uint32_t x    = float_to_u32(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16u) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    const uint32_t mant = x & 0x007FFFFFu;

    if (exp == 128) {
        // Inf or NaN
        const uint16_t nan_payload = (mant != 0u) ? static_cast<uint16_t>(0x0200u | (mant >> 13u)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | nan_payload);
    }
    if (exp > 15) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        // Underflow -> signed zero
        return sign;
    }
    if (exp < -14) {
        // Subnormal binary16 with round-to-nearest-even
        const uint32_t full_m = mant | 0x00800000u;
        const uint32_t shift  = static_cast<uint32_t>(-exp - 1);
        const uint32_t half   = 1u << (shift - 1u);
        const uint32_t rem    = full_m & ((1u << shift) - 1u);
        uint32_t rounded      = full_m >> shift;
        if (rem > half || (rem == half && (rounded & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    // Normal binary16 with round-to-nearest-even
    uint32_t h_exp  = static_cast<uint32_t>(exp + 15);
    uint32_t h_mant = mant >> 13u;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | h_mant);
}

// -----------------------------------------------------------------------------
// E8-Shell-256 Codebook Builder (112 Type-A + 128 Type-B + 16 Shell-2 Axis)
// -----------------------------------------------------------------------------

extern "C" void helix_e8_build_shell_256_codebook(
    float                          out_cb[256][8],
    const helix_e8_codebook_params * params) {
    double cb[256][8];
    std::memset(cb, 0, sizeof(cb));

    int idx = 0;
    // [0..111]: 112 Type-A integer Shell-1 roots: permutations of (+-1, +-1, 0^6)
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            for (int si = 0; si < 2; ++si) {
                const double vi = (si == 0) ? -1.0 : 1.0;
                for (int sj = 0; sj < 2; ++sj) {
                    const double vj = (sj == 0) ? -1.0 : 1.0;
                    cb[idx][i] = vi;
                    cb[idx][j] = vj;
                    ++idx;
                }
            }
        }
    }
    // [112..239]: 128 Type-B half-integer Shell-1 roots: (+-0.5)^8 with even minus count
    for (int mask = 0; mask < 256; ++mask) {
        int pop = 0;
        for (int b = 0; b < 8; ++b) {
            pop += (mask >> b) & 1;
        }
        if ((pop & 1) == 0) {
            for (int b = 0; b < 8; ++b) {
                cb[idx][b] = ((mask >> b) & 1) ? -0.5 : 0.5;
            }
            ++idx;
        }
    }
    // [240..255]: 16 Shell-2 axis anchors: permutations of (+-2, 0^7)
    for (int i = 0; i < 8; ++i) {
        cb[idx][i] = -2.0;
        ++idx;
        cb[idx][i] = 2.0;
        ++idx;
    }

    if (params != nullptr) {
        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        const double scale_a   = static_cast<double>(params->r_type_a) * inv_sqrt2;
        const double scale_b   = static_cast<double>(params->r_type_b) * inv_sqrt2;
        const double scale_ax  = static_cast<double>(params->r_axis) * 0.5;
        for (int r = 0; r < 112; ++r) {
            for (int c = 0; c < 8; ++c) cb[r][c] *= scale_a;
        }
        for (int r = 112; r < 240; ++r) {
            for (int c = 0; c < 8; ++c) cb[r][c] *= scale_b;
        }
        for (int r = 240; r < 256; ++r) {
            for (int c = 0; c < 8; ++c) cb[r][c] *= scale_ax;
        }
        const double gamma = static_cast<double>(params->cubic_gamma);
        if (gamma != 0.0) {
            for (int r = 0; r < 256; ++r) {
                for (int c = 0; c < 8; ++c) {
                    const double v = cb[r][c];
                    cb[r][c] = v * (1.0 + gamma * v * v);
                }
            }
        }
    }

    for (int r = 0; r < 256; ++r) {
        for (int c = 0; c < 8; ++c) {
            out_cb[r][c] = static_cast<float>(cb[r][c]);
        }
    }
}

// -----------------------------------------------------------------------------
// Conway-Sloane O(1) D8 and E8 Nearest-Point Quantizers
// -----------------------------------------------------------------------------

extern "C" void helix_e8_snap_d8(const float x[8], float out[8]) {
    float   f[8];
    float   diff[8];
    int32_t parity_sum = 0;
    int     worst_idx  = 0;
    float   worst_abs  = -1.0f;

    for (int i = 0; i < 8; ++i) {
        f[i]       = std::floor(x[i] + 0.5f);
        diff[i]    = x[i] - f[i];
        parity_sum += static_cast<int32_t>(f[i]);
        const float ad = std::fabs(diff[i]);
        if (ad > worst_abs) {
            worst_abs = ad;
            worst_idx = i;
        }
        out[i] = f[i];
    }
    if ((parity_sum & 1) != 0) {
        out[worst_idx] += (diff[worst_idx] >= 0.0f) ? 1.0f : -1.0f;
    }
}

extern "C" void helix_e8_snap_e8(const float x[8], float out[8]) {
    float c0[8];
    float xh[8];
    float c1[8];
    for (int i = 0; i < 8; ++i) {
        xh[i] = x[i] - 0.5f;
    }
    helix_e8_snap_d8(x, c0);
    helix_e8_snap_d8(xh, c1);
    float d0 = 0.0f;
    float d1 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        c1[i] += 0.5f;
        const float e0 = x[i] - c0[i];
        const float e1 = x[i] - c1[i];
        d0 += e0 * e0;
        d1 += e1 * e1;
    }
    for (int i = 0; i < 8; ++i) {
        out[i] = (d0 <= d1) ? c0[i] : c1[i];
    }
}

extern "C" void helix_e8_voronoi3_decode_vec8(
    const uint8_t k_trits[8],
    float         shift_val,
    float         cubic_gamma,
    float         out[8]) {
    float kf[8];
    for (int i = 0; i < 8; ++i) {
        kf[i] = static_cast<float>(k_trits[i]);
    }
    const float k7h = 0.5f * kf[7];
    float z[8];
    z[0] = 2.0f * kf[0] - kf[1] + k7h;
    z[1] = kf[1] - kf[2] + k7h;
    z[2] = kf[2] - kf[3] + k7h;
    z[3] = kf[3] - kf[4] + k7h;
    z[4] = kf[4] - kf[5] + k7h;
    z[5] = kf[5] - kf[6] + k7h;
    z[6] = kf[6] + k7h;
    z[7] = k7h;

    float u[8];
    constexpr float inv3 = 1.0f / 3.0f;
    for (int i = 0; i < 8; ++i) {
        u[i] = (z[i] + kVoronoiTieEps[i]) * inv3;
    }
    float q_e8[8];
    helix_e8_snap_e8(u, q_e8);

    for (int i = 0; i < 8; ++i) {
        float c = z[i] - 3.0f * q_e8[i] + shift_val;
        if (cubic_gamma != 0.0f) {
            c = c * (1.0f + cubic_gamma * c * c);
        }
        out[i] = c;
    }
}

// -----------------------------------------------------------------------------
// Fano-Plane Cayley-Dickson Spin(8) Octonion Algebra
// Oriented Fano triples: (1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)
// -----------------------------------------------------------------------------

extern "C" void helix_spin8_octonion_conj(const float a[8], float out[8]) {
    out[0] =  a[0];
    out[1] = -a[1];
    out[2] = -a[2];
    out[3] = -a[3];
    out[4] = -a[4];
    out[5] = -a[5];
    out[6] = -a[6];
    out[7] = -a[7];
}

extern "C" void helix_spin8_octonion_mul(const float a[8], const float b[8], float out[8]) {
    const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    const float a4 = a[4], a5 = a[5], a6 = a[6], a7 = a[7];
    const float b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    const float b4 = b[4], b5 = b[5], b6 = b[6], b7 = b[7];

    out[0] = a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7;
    out[1] = a0*b1 + a1*b0 + a2*b3 - a3*b2 + a4*b5 - a5*b4 - a6*b7 + a7*b6;
    out[2] = a0*b2 - a1*b3 + a2*b0 + a3*b1 + a4*b6 + a5*b7 - a6*b4 - a7*b5;
    out[3] = a0*b3 + a1*b2 - a2*b1 + a3*b0 + a4*b7 - a5*b6 + a6*b5 - a7*b4;
    out[4] = a0*b4 - a1*b5 - a2*b6 - a3*b7 + a4*b0 + a5*b1 + a6*b2 + a7*b3;
    out[5] = a0*b5 + a1*b4 - a2*b7 + a3*b6 - a4*b1 + a5*b0 - a6*b3 + a7*b2;
    out[6] = a0*b6 + a1*b7 + a2*b4 - a3*b5 - a4*b2 + a5*b3 + a6*b0 - a7*b1;
    out[7] = a0*b7 - a1*b6 + a2*b5 + a3*b4 - a4*b3 - a5*b2 + a6*b1 + a7*b0;
}

extern "C" void helix_spin8_sandwich(
    const float u_left[8],
    const float x[8],
    const float u_right[8],
    float       out[8]) {
    float tmp[8];
    helix_spin8_octonion_mul(u_left, x, tmp);
    if (u_right != nullptr) {
        helix_spin8_octonion_mul(tmp, u_right, out);
    } else {
        std::memcpy(out, tmp, sizeof(tmp));
    }
}

// -----------------------------------------------------------------------------
// 32-Way Warp-Interleaved tANS Table Builder & Decoder (L=1024 -> 4 KB SMEM)
// -----------------------------------------------------------------------------

extern "C" int helix_tans_build_decode_table(
    const uint16_t freqs_u16[256],
    uint16_t       table_log,
    uint32_t     * out_decode_table) {
    if (freqs_u16 == nullptr || out_decode_table == nullptr) {
        return -1;
    }
    if (table_log < 8u || table_log > 12u) {
        return -2;
    }
    const uint32_t table_size = 1u << table_log;
    const uint32_t mask       = table_size - 1u;
    uint32_t freq_sum = 0u;
    for (int s = 0; s < 256; ++s) {
        freq_sum += static_cast<uint32_t>(freqs_u16[s]);
    }
    if (freq_sum != table_size) {
        return -3;
    }

    // 1. Exact FSE/Zstd coprime symbol spread
    const uint32_t step = (table_size >> 1u) + (table_size >> 3u) + 3u;
    std::vector<uint8_t> spread(table_size, 0u);
    uint32_t pos = 0u;
    for (int s = 0; s < 256; ++s) {
        const uint32_t cnt = static_cast<uint32_t>(freqs_u16[s]);
        for (uint32_t c = 0u; c < cnt; ++c) {
            spread[pos] = static_cast<uint8_t>(s);
            pos = (pos + step) & mask;
        }
    }

    // 2. Pack uint32 decode entry: sym[7:0] | nb[11:8] | new_base[23:12]
    uint32_t next_occ[256];
    for (int s = 0; s < 256; ++s) {
        next_occ[s] = static_cast<uint32_t>(freqs_u16[s]);
    }
    for (uint32_t x = 0u; x < table_size; ++x) {
        const uint32_t s        = static_cast<uint32_t>(spread[x]);
        const uint32_t y        = next_occ[s]++;
        const uint32_t nb       = static_cast<uint32_t>(table_log) - (bit_length_u32(y) - 1u);
        const uint32_t new_base = (y << nb) - table_size;
        out_decode_table[x] =
            (s & 0xFFu) |
            ((nb & 0x0Fu) << 8u) |
            ((new_base & 0xFFFu) << 12u);
    }
    return 0;
}

extern "C" int helix_tans_decode_stream(
    const uint8_t * stream_buf,
    size_t          stream_nbytes,
    uint8_t       * out_syms,
    size_t          out_capacity) {
    if (stream_buf == nullptr || out_syms == nullptr) {
        return -1;
    }
    if (stream_nbytes < HELIX_E8_TANS_HDR_BYTES) {
        return -2;
    }

    const uint32_t magic           = read_le32(stream_buf + 0);
    const uint32_t num_symbols     = read_le32(stream_buf + 4);
    const uint16_t table_log       = read_le16(stream_buf + 8);
    const uint16_t num_lanes       = read_le16(stream_buf + 10);
    const uint32_t num_chunks      = read_le32(stream_buf + 12);
    const uint32_t max_steps_chunk = read_le32(stream_buf + 16);
    const uint32_t bitstream_words = read_le32(stream_buf + 20);

    if (magic != HELIX_TANS_MAGIC) {
        return -3;
    }
    if (table_log < 8u || table_log > 12u || num_lanes == 0u || num_chunks == 0u) {
        return -4;
    }
    if (static_cast<size_t>(num_symbols) > out_capacity) {
        return -5;
    }
    if (bitstream_words < 2u) {
        return -6;
    }

    uint16_t freqs_u16[256];
    for (int s = 0; s < 256; ++s) {
        freqs_u16[s] = read_le16(stream_buf + 24u + static_cast<size_t>(s) * 2u);
    }

    const uint32_t table_size = 1u << table_log;
    std::vector<uint32_t> decode_table(table_size, 0u);
    if (helix_tans_build_decode_table(freqs_u16, table_log, decode_table.data()) != 0) {
        return -7;
    }

    const size_t total_lanes   = static_cast<size_t>(num_chunks) * static_cast<size_t>(num_lanes);
    const size_t off_init      = HELIX_E8_TANS_HDR_BYTES;
    const size_t off_bit_offs  = off_init + total_lanes * sizeof(uint16_t);
    const size_t off_sym_cnts  = off_bit_offs + total_lanes * sizeof(uint32_t);
    const size_t off_chunk_off = off_sym_cnts + total_lanes * sizeof(uint32_t);
    const size_t off_bitstream = off_chunk_off + static_cast<size_t>(num_chunks) * sizeof(uint64_t);
    const size_t required_size = off_bitstream + static_cast<size_t>(bitstream_words) * sizeof(uint32_t);

    if (stream_nbytes < required_size) {
        return -8;
    }

    const uint8_t * p_init      = stream_buf + off_init;
    const uint8_t * p_bit_offs  = stream_buf + off_bit_offs;
    const uint8_t * p_sym_cnts  = stream_buf + off_sym_cnts;
    const uint8_t * p_chunk_off = stream_buf + off_chunk_off;
    const uint8_t * p_bitstream = stream_buf + off_bitstream;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint64_t chunk_base = read_le64(p_chunk_off + static_cast<size_t>(c) * 8u);
        for (uint32_t lane = 0u; lane < static_cast<uint32_t>(num_lanes); ++lane) {
            const size_t idx = static_cast<size_t>(c) * static_cast<size_t>(num_lanes) + lane;
            uint32_t state    = static_cast<uint32_t>(read_le16(p_init + idx * 2u));
            uint64_t bit_pos  = static_cast<uint64_t>(read_le32(p_bit_offs + idx * 4u));
            const uint32_t lane_len = read_le32(p_sym_cnts + idx * 4u);
            if (lane_len > max_steps_chunk) {
                return -9;
            }
            for (uint32_t step = 0u; step < lane_len; ++step) {
                if (state >= table_size) {
                    return -10;
                }
                const uint32_t entry    = decode_table[state];
                const uint8_t  sym      = static_cast<uint8_t>(entry & 0xFFu);
                const uint32_t nb       = (entry >> 8u) & 0x0Fu;
                const uint32_t new_base = (entry >> 12u) & 0xFFFu;

                const uint64_t w_idx = bit_pos >> 5u;
                const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31u);
                if (w_idx + 1u >= static_cast<uint64_t>(bitstream_words)) {
                    return -11;
                }
                const uint64_t w0    = static_cast<uint64_t>(read_le32(p_bitstream + w_idx * 4u));
                const uint64_t w1    = static_cast<uint64_t>(read_le32(p_bitstream + (w_idx + 1u) * 4u) & 0x00FFFFFFu);
                const uint64_t raw64 = w0 | (w1 << 32u);
                const uint64_t mask  = (nb == 0u) ? 0ULL : ((1ULL << nb) - 1ULL);
                const uint32_t bits  = static_cast<uint32_t>((raw64 >> b_off) & mask);

                const uint64_t out_pos = chunk_base + static_cast<uint64_t>(step) * num_lanes + lane;
                if (out_pos >= static_cast<uint64_t>(num_symbols)) {
                    return -12;
                }
                out_syms[out_pos] = sym;
                state   = new_base + bits;
                bit_pos += nb;
            }
        }
    }
    return 0;
}

// -----------------------------------------------------------------------------
// Reference Quantize / Dequantize: GGML_TYPE_HELIX_E8_1BIT (34 B / 256 elems)
// -----------------------------------------------------------------------------

extern "C" void quantize_row_helix_e8_1bit_ref(
    const float                    * x,
    block_helix_e8_1bit            * y,
    int64_t                          k,
    const helix_e8_codebook_params * params) {
    float cb[256][8];
    helix_e8_build_shell_256_codebook(cb, params);
    float cb_n2[256];
    for (int c = 0; c < 256; ++c) {
        float n2 = 0.0f;
        for (int j = 0; j < 8; ++j) n2 += cb[c][j] * cb[c][j];
        cb_n2[c] = n2;
    }

    const int64_t nb = k / static_cast<int64_t>(QK_HELIX_E8_1BIT);
    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * static_cast<int64_t>(QK_HELIX_E8_1BIT);
        // Compute block standard deviation for scale-invariant codebook search
        double mean = 0.0;
        for (int i = 0; i < 256; ++i) mean += static_cast<double>(xb[i]);
        mean /= 256.0;
        double var = 0.0;
        for (int i = 0; i < 256; ++i) {
            const double d = static_cast<double>(xb[i]) - mean;
            var += d * d;
        }
        const float std_v = std::fmax(1e-7f, static_cast<float>(std::sqrt(var / 255.0)));

        double dot_xc = 0.0;
        double dot_cc = 0.0;
        for (int g = 0; g < 32; ++g) {
            float vn[8];
            for (int j = 0; j < 8; ++j) vn[j] = xb[g * 8 + j] / std_v;
            int   best_c = 0;
            float best_score = std::numeric_limits<float>::infinity();
            for (int c = 0; c < 256; ++c) {
                float dot = 0.0f;
                for (int j = 0; j < 8; ++j) dot += vn[j] * cb[c][j];
                const float score = cb_n2[c] - 2.0f * dot;
                if (score < best_score) {
                    best_score = score;
                    best_c = c;
                }
            }
            y[b].qs[g] = static_cast<uint8_t>(best_c);
            for (int j = 0; j < 8; ++j) {
                const double cv = static_cast<double>(cb[best_c][j]);
                dot_xc += static_cast<double>(xb[g * 8 + j]) * cv;
                dot_cc += cv * cv;
            }
        }
        const float scale = (dot_cc > 1e-12) ? static_cast<float>(dot_xc / dot_cc) : 0.0f;
        y[b].d = ggml_helix_fp32_to_fp16(scale);
    }
}

extern "C" void dequantize_row_helix_e8_1bit(
    const block_helix_e8_1bit      * x,
    float                          * y,
    int64_t                          k,
    const helix_e8_codebook_params * params) {
    float cb[256][8];
    helix_e8_build_shell_256_codebook(cb, params);

    const int64_t nb = k / static_cast<int64_t>(QK_HELIX_E8_1BIT);
    for (int64_t b = 0; b < nb; ++b) {
        const float d = ggml_helix_fp16_to_fp32(x[b].d);
        float * yb = y + b * static_cast<int64_t>(QK_HELIX_E8_1BIT);
        for (int g = 0; g < 32; ++g) {
            const uint8_t sym = x[b].qs[g];
            for (int j = 0; j < 8; ++j) {
                yb[g * 8 + j] = d * cb[sym][j];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Reference Quantize / Dequantize: GGML_TYPE_HELIX_E8_1P6BIT (54 B / 256 elems)
// -----------------------------------------------------------------------------

extern "C" void quantize_row_helix_e8_1p6bit_ref(
    const float           * x,
    block_helix_e8_1p6bit * y,
    int64_t                 k,
    float                   alpha) {
    const float a_use = (alpha > 0.0f) ? alpha : 1.35f;
    const int64_t nb  = k / static_cast<int64_t>(QK_HELIX_E8_1P6BIT);

    for (int64_t b = 0; b < nb; ++b) {
        const float * xb = x + b * static_cast<int64_t>(QK_HELIX_E8_1P6BIT);
        double mean = 0.0;
        for (int i = 0; i < 256; ++i) mean += static_cast<double>(xb[i]);
        mean /= 256.0;
        double var = 0.0;
        for (int i = 0; i < 256; ++i) {
            const double d = static_cast<double>(xb[i]) - mean;
            var += d * d;
        }
        const float row_std = std::fmax(1e-7f, static_cast<float>(std::sqrt(var / 255.0)));
        const float scale_in = a_use * row_std;

        uint8_t trits_256[256];
        double dot_xc = 0.0;
        double dot_cc = 0.0;
        for (int g = 0; g < 32; ++g) {
            float u[8];
            for (int j = 0; j < 8; ++j) {
                u[j] = xb[g * 8 + j] / scale_in - HELIX_E8_VORONOI_SHIFT;
            }
            float q_e8[8];
            helix_e8_snap_e8(u, q_e8);

            // k_mod = round(q_e8 @ G^-1) mod 3
            uint8_t km[8];
            for (int col = 0; col < 8; ++col) {
                double acc = 0.0;
                for (int row = 0; row < 8; ++row) {
                    acc += static_cast<double>(q_e8[row]) * kE8GenInv[row][col];
                }
                int64_t ki = static_cast<int64_t>(std::llround(acc));
                int64_t r  = ki % 3;
                if (r < 0) r += 3;
                km[col] = static_cast<uint8_t>(r);
                trits_256[g * 8 + col] = km[col];
            }
            float dec[8];
            helix_e8_voronoi3_decode_vec8(km, HELIX_E8_VORONOI_SHIFT, 0.0f, dec);
            for (int j = 0; j < 8; ++j) {
                dot_xc += static_cast<double>(xb[g * 8 + j]) * static_cast<double>(dec[j]);
                dot_cc += static_cast<double>(dec[j]) * static_cast<double>(dec[j]);
            }
        }

        // Pack 256 base-3 digits into 52 bytes (5 trits/byte, weights [1, 3, 9, 27, 81])
        std::memset(y[b].trits, 0, sizeof(y[b].trits));
        constexpr uint32_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
        for (int byte_i = 0; byte_i < 52; ++byte_i) {
            uint32_t acc = 0u;
            for (int t = 0; t < 5; ++t) {
                const int pos = byte_i * 5 + t;
                if (pos < 256) {
                    acc += static_cast<uint32_t>(trits_256[pos]) * kPow3[t];
                }
            }
            y[b].trits[byte_i] = static_cast<uint8_t>(acc);
        }
        const float opt_scale = (dot_cc > 1e-12) ? static_cast<float>(dot_xc / dot_cc) : 0.0f;
        y[b].d = ggml_helix_fp32_to_fp16(opt_scale);
    }
}

extern "C" void dequantize_row_helix_e8_1p6bit(
    const block_helix_e8_1p6bit * x,
    float                       * y,
    int64_t                       k,
    float                         cubic_gamma) {
    const int64_t nb = k / static_cast<int64_t>(QK_HELIX_E8_1P6BIT);
    for (int64_t b = 0; b < nb; ++b) {
        const float d = ggml_helix_fp16_to_fp32(x[b].d);
        uint8_t trits_260[260];
        for (int byte_i = 0; byte_i < 52; ++byte_i) {
            unpack_5trits_byte(x[b].trits[byte_i], trits_260 + byte_i * 5);
        }
        float * yb = y + b * static_cast<int64_t>(QK_HELIX_E8_1P6BIT);
        for (int g = 0; g < 32; ++g) {
            float dec[8];
            helix_e8_voronoi3_decode_vec8(trits_260 + g * 8, HELIX_E8_VORONOI_SHIFT, cubic_gamma, dec);
            for (int j = 0; j < 8; ++j) {
                yb[g * 8 + j] = d * dec[j];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Paired E8-KV Token Dequantizer (54 B K + 34 B V = 88 B / kv_head / token)
// -----------------------------------------------------------------------------

extern "C" void dequantize_helix_e8_kv_token(
    const block_helix_e8_kv        * kv,
    float                            out_k[256],
    float                            out_v[256],
    const helix_e8_codebook_params * v_params) {
    dequantize_row_helix_e8_1p6bit(&kv->k, out_k, static_cast<int64_t>(QK_HELIX_E8_1P6BIT), 0.0f);
    dequantize_row_helix_e8_1bit(&kv->v, out_v, static_cast<int64_t>(QK_HELIX_E8_1BIT), v_params);
}

// -----------------------------------------------------------------------------
// GGML-Style CPU Reference Vec-Dot Kernels
// -----------------------------------------------------------------------------

extern "C" void ggml_vec_dot_helix_e8_1bit(
    int                              n,
    float                          * s,
    const block_helix_e8_1bit      * vx,
    const float                    * vy,
    const helix_e8_codebook_params * params) {
    float cb[256][8];
    helix_e8_build_shell_256_codebook(cb, params);

    const int nb = n / static_cast<int>(QK_HELIX_E8_1BIT);
    double sumf = 0.0;
    for (int b = 0; b < nb; ++b) {
        const float d = ggml_helix_fp16_to_fp32(vx[b].d);
        const float * yb = vy + b * static_cast<int>(QK_HELIX_E8_1BIT);
        double blk_dot = 0.0;
        for (int g = 0; g < 32; ++g) {
            const float * cw = cb[vx[b].qs[g]];
            for (int j = 0; j < 8; ++j) {
                blk_dot += static_cast<double>(cw[j]) * static_cast<double>(yb[g * 8 + j]);
            }
        }
        sumf += static_cast<double>(d) * blk_dot;
    }
    *s = static_cast<float>(sumf);
}

extern "C" void ggml_vec_dot_helix_e8_1p6bit(
    int                           n,
    float                       * s,
    const block_helix_e8_1p6bit * vx,
    const float                 * vy,
    float                         cubic_gamma) {
    const int nb = n / static_cast<int>(QK_HELIX_E8_1P6BIT);
    double sumf = 0.0;
    for (int b = 0; b < nb; ++b) {
        const float d = ggml_helix_fp16_to_fp32(vx[b].d);
        uint8_t trits_260[260];
        for (int byte_i = 0; byte_i < 52; ++byte_i) {
            unpack_5trits_byte(vx[b].trits[byte_i], trits_260 + byte_i * 5);
        }
        const float * yb = vy + b * static_cast<int>(QK_HELIX_E8_1P6BIT);
        double blk_dot = 0.0;
        for (int g = 0; g < 32; ++g) {
            float dec[8];
            helix_e8_voronoi3_decode_vec8(trits_260 + g * 8, HELIX_E8_VORONOI_SHIFT, cubic_gamma, dec);
            for (int j = 0; j < 8; ++j) {
                blk_dot += static_cast<double>(dec[j]) * static_cast<double>(yb[g * 8 + j]);
            }
        }
        sumf += static_cast<double>(d) * blk_dot;
    }
    *s = static_cast<float>(sumf);
}

extern "C" int ggml_vec_dot_helix_e8_tans(
    int                              n,
    float                          * s,
    const uint8_t                  * tans_stream,
    size_t                           tans_nbytes,
    ggml_helix_half_t                row_scale,
    const float                    * vy,
    const helix_e8_codebook_params * params) {
    if (s == nullptr || tans_stream == nullptr || vy == nullptr || n <= 0 || (n % 8) != 0) {
        return -1;
    }
    const size_t n_syms = static_cast<size_t>(n / 8);
    std::vector<uint8_t> syms(n_syms, 0u);
    const int rc = helix_tans_decode_stream(tans_stream, tans_nbytes, syms.data(), n_syms);
    if (rc != 0) {
        return rc;
    }
    float cb[256][8];
    helix_e8_build_shell_256_codebook(cb, params);

    double dot = 0.0;
    for (size_t g = 0; g < n_syms; ++g) {
        const float * cw = cb[syms[g]];
        for (int j = 0; j < 8; ++j) {
            dot += static_cast<double>(cw[j]) * static_cast<double>(vy[g * 8u + static_cast<size_t>(j)]);
        }
    }
    *s = static_cast<float>(static_cast<double>(ggml_helix_fp16_to_fp32(row_scale)) * dot);
    return 0;
}
