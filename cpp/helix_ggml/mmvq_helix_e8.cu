// =============================================================================
// HELIX Wave 12A: Blackwell (sm_120a / sm_121a) & Ada/Hopper (sm_89 / sm_90)
// Warp-Cooperative GEMV Kernels for E8-1bit, E8-1.6bit Voronoi, Spin(8), & tANS
//
// Register-resident decode + dot product with ZERO intermediate HBM writes:
//   - SMEM budget <= 8.0 KB / CTA (4 KB tANS LUT + 4 KB FP16 E8-Shell-256 LUT)
//   - 1 CUDA warp (32 threads) per output row, 4 warps / CTA (128 threads)
//   - In-register Fano-plane Spin(8) octonion sandwich (zero 8x8 SMEM matrix)
//   - Branchless 64-bit sliding-window 32-way warp-interleaved tANS decoder
// =============================================================================

#include "ggml_helix_e8.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;  // 128 threads / CTA

__device__ __constant__ float d_voronoi_tie_eps[8] = {
    1.1e-5f, 2.3e-5f, 3.7e-5f, 5.3e-5f,
    7.1e-5f, 8.9e-5f, 10.7e-5f, 13.1e-5f,
};

// 243 x 5 base-3 unpack LUT in constant memory (1,215 B -> zero div/mod!)
__device__ __constant__ uint8_t d_trit5_lut[243][5];

static bool g_trit5_lut_initialized = false;

static cudaError_t ensure_trit5_lut_initialized() {
    if (g_trit5_lut_initialized) {
        return cudaSuccess;
    }
    uint8_t host_lut[243][5];
    for (int v = 0; v < 243; ++v) {
        int tmp = v;
        for (int t = 0; t < 5; ++t) {
            host_lut[v][t] = static_cast<uint8_t>(tmp % 3);
            tmp /= 3;
        }
    }
    cudaError_t err = cudaMemcpyToSymbol(d_trit5_lut, host_lut, sizeof(host_lut));
    if (err == cudaSuccess) {
        g_trit5_lut_initialized = true;
    }
    return err;
}

__device__ __forceinline__ float dev_fp16_to_fp32(ggml_helix_half_t h) {
    __half hh = __ushort_as_half(h);
    return __half2float(hh);
}

// Warp-level sum reduction across all 32 lanes
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// In-register Fano-plane Cayley-Dickson octonion product: out = a * b
// Oriented Fano triples: (1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)
__device__ __forceinline__ void dev_octonion_mul(
    const float a[8],
    const float b[8],
    float       out[8]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3] - a[4]*b[4] - a[5]*b[5] - a[6]*b[6] - a[7]*b[7];
    out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2] + a[4]*b[5] - a[5]*b[4] - a[6]*b[7] + a[7]*b[6];
    out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1] + a[4]*b[6] + a[5]*b[7] - a[6]*b[4] - a[7]*b[5];
    out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0] + a[4]*b[7] - a[5]*b[6] + a[6]*b[5] - a[7]*b[4];
    out[4] = a[0]*b[4] - a[1]*b[5] - a[2]*b[6] - a[3]*b[7] + a[4]*b[0] + a[5]*b[1] + a[6]*b[2] + a[7]*b[3];
    out[5] = a[0]*b[5] + a[1]*b[4] - a[2]*b[7] + a[3]*b[6] - a[4]*b[1] + a[5]*b[0] - a[6]*b[3] + a[7]*b[2];
    out[6] = a[0]*b[6] + a[1]*b[7] + a[2]*b[4] - a[3]*b[5] - a[4]*b[2] + a[5]*b[3] + a[6]*b[0] - a[7]*b[1];
    out[7] = a[0]*b[7] - a[1]*b[6] + a[2]*b[5] + a[3]*b[4] - a[4]*b[3] - a[5]*b[2] + a[6]*b[1] + a[7]*b[0];
}

// Adjoint Spin(8) identity: <x, conj(u_L) * (w * conj(u_R))> = <(u_L * x) * u_R, w>
__device__ __forceinline__ void dev_spin8_rotate_input(
    const float u_l[8],
    const float x[8],
    const float u_r[8],
    bool        has_ur,
    float       out[8]) {
    float tmp[8];
    dev_octonion_mul(u_l, x, tmp);
    if (has_ur) {
        dev_octonion_mul(tmp, u_r, out);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = tmp[j];
    }
}

// Exact Conway-Sloane O(1) D8 snap in 8 FP32 registers
__device__ __forceinline__ void dev_snap_d8(const float x[8], float out[8]) {
    float f[8];
    float diff[8];
    int   parity = 0;
    int   worst  = 0;
    float max_ad = -1.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i]    = floorf(x[i] + 0.5f);
        diff[i] = x[i] - f[i];
        parity += __float2int_rn(f[i]);
        const float ad = fabsf(diff[i]);
        if (ad > max_ad) {
            max_ad = ad;
            worst  = i;
        }
        out[i] = f[i];
    }
    if ((parity & 1) != 0) {
        out[worst] += (diff[worst] >= 0.0f) ? 1.0f : -1.0f;
    }
}

// Exact Conway-Sloane E8 = D8 U (D8 + 0.5) snap in registers
__device__ __forceinline__ void dev_snap_e8(const float x[8], float out[8]) {
    float c0[8], xh[8], c1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xh[i] = x[i] - 0.5f;
    dev_snap_d8(x, c0);
    dev_snap_d8(xh, c1);
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c1[i] += 0.5f;
        const float e0 = x[i] - c0[i];
        const float e1 = x[i] - c1[i];
        d0 = fmaf(e0, e0, d0);
        d1 = fmaf(e1, e1, d1);
    }
    const bool pick0 = (d0 <= d1);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = pick0 ? c0[i] : c1[i];
}

// Zero-LUT E8/(3*E8) Voronoi decode of 8 base-3 digits in registers
__device__ __forceinline__ void dev_voronoi3_decode_vec8(
    const uint8_t k[8],
    float         cubic_gamma,
    float         out[8]) {
    float kf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) kf[i] = static_cast<float>(k[i]);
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

    constexpr float kInv3 = 1.0f / 3.0f;
    float u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i] = (z[i] + d_voronoi_tie_eps[i]) * kInv3;
    }
    float q[8];
    dev_snap_e8(u, q);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float c = fmaf(-3.0f, q[i], z[i]) + HELIX_E8_VORONOI_SHIFT;
        if (cubic_gamma != 0.0f) {
            c = c * fmaf(cubic_gamma, c * c, 1.0f);
        }
        out[i] = c;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Kernel 1: Warp-Cooperative E8-1bit (phi-Shell E8-256 + optional Spin(8)) GEMV
//   y[m] = sum_{b=0..nb-1} d[m,b] * <E8_CB[qs[m,b,g]], rot(x[b*256 + g*8])>
// -----------------------------------------------------------------------------

__global__ void mmvq_helix_e8_1bit_kernel(
    const block_helix_e8_1bit * __restrict__ W,
    const float               * __restrict__ x,
    const float               * __restrict__ cb_256x8,   // (256, 8) FP32 E8-Shell-256 LUT
    const float               * __restrict__ spin8_ul,   // optional (G_rows, 8) unit octonions
    const float               * __restrict__ spin8_ur,   // optional (G_rows, 8) unit octonions
    float                     * __restrict__ y,
    int64_t                                  M,
    int64_t                                  K,
    int                                      spin8_rg) {
    // 8 KB SMEM codebook -> 100% warp occupancy on Blackwell & Ada/Hopper
    __shared__ float s_cb[256][8];
    for (int idx = threadIdx.x; idx < 256 * 8; idx += blockDim.x) {
        s_cb[idx >> 3][idx & 7] = __ldg(&cb_256x8[idx]);
    }
    __syncthreads();

    const int     warp_id = threadIdx.x >> 5;
    const int     lane    = threadIdx.x & 31;
    const int64_t row     = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= M) {
        return;
    }

    float u_l[8];
    float u_r[8];
    const bool use_spin8 = (spin8_ul != nullptr && spin8_rg > 0);
    const bool has_ur    = (use_spin8 && spin8_ur != nullptr);
    if (use_spin8) {
        const int64_t rg = row / static_cast<int64_t>(spin8_rg);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            u_l[j] = __ldg(&spin8_ul[rg * 8 + j]);
            u_r[j] = has_ur ? __ldg(&spin8_ur[rg * 8 + j]) : (j == 0 ? 1.0f : 0.0f);
        }
    }

    const int64_t nb = K / static_cast<int64_t>(QK_HELIX_E8_1BIT);
    const block_helix_e8_1bit * row_w = W + row * nb;

    float acc = 0.0f;
    // Each lane processes 1 of the 32 8-D E8 vectors inside every 256-weight block
    for (int64_t b = 0; b < nb; ++b) {
        const block_helix_e8_1bit * blk = &row_w[b];
        const float   scale = dev_fp16_to_fp32(__ldg(&blk->d));
        const uint8_t sym   = __ldg(&blk->qs[lane]);

        const int64_t x_off = b * 256 + static_cast<int64_t>(lane) * 8;
        float xv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xv[j] = __ldg(&x[x_off + j]);
        }
        float xr[8];
        if (use_spin8) {
            dev_spin8_rotate_input(u_l, xv, u_r, has_ur, xr);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) xr[j] = xv[j];
        }

        float dot8 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot8 = fmaf(s_cb[sym][j], xr[j], dot8);
        }
        acc = fmaf(scale, dot8, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Warp-Cooperative E8-1.6bit Zero-LUT Voronoi GEMV
// -----------------------------------------------------------------------------

__global__ void mmvq_helix_e8_1p6bit_kernel(
    const block_helix_e8_1p6bit * __restrict__ W,
    const float                 * __restrict__ x,
    float                       * __restrict__ y,
    int64_t                                    M,
    int64_t                                    K,
    float                                      cubic_gamma) {
    const int     warp_id = threadIdx.x >> 5;
    const int     lane    = threadIdx.x & 31;
    const int64_t row     = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= M) {
        return;
    }

    const int64_t nb = K / static_cast<int64_t>(QK_HELIX_E8_1P6BIT);
    const block_helix_e8_1p6bit * row_w = W + row * nb;

    // Each warp unpacks 52 bytes -> 256 trits into a tiny 260 B per-warp SMEM scratch
    __shared__ uint8_t s_trits[kWarpsPerBlock][260];
    uint8_t * warp_trits = s_trits[warp_id];

    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const block_helix_e8_1p6bit * blk = &row_w[b];
        const float scale = dev_fp16_to_fp32(__ldg(&blk->d));

        // Cooperative 32-lane unpack of 52 bytes via __constant__ d_trit5_lut[243][5]
        for (int byte_i = lane; byte_i < 52; byte_i += 32) {
            const uint8_t bv = __ldg(&blk->trits[byte_i]);
            const int base = byte_i * 5;
#pragma unroll
            for (int t = 0; t < 5; ++t) {
                warp_trits[base + t] = d_trit5_lut[bv][t];
            }
        }
        __syncwarp();

        uint8_t k8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            k8[j] = warp_trits[lane * 8 + j];
        }
        float w8[8];
        dev_voronoi3_decode_vec8(k8, cubic_gamma, w8);

        const int64_t x_off = b * 256 + static_cast<int64_t>(lane) * 8;
        float dot8 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot8 = fmaf(w8[j], __ldg(&x[x_off + j]), dot8);
        }
        acc = fmaf(scale, dot8, acc);
        __syncwarp();
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Register-Resident 32-Way Warp-Interleaved tANS + E8-256 Fused GEMV
//   Zero intermediate HBM symbol buffer!
//   SMEM: 4,096 B uint32_t s_tans_lut[1024] + 4,096 B half s_e8_cb[256][8] = 8 KB
// -----------------------------------------------------------------------------

__global__ void mmvq_helix_e8_tans_kernel(
    const uint32_t          * __restrict__ decode_table_u32,  // (1024,) 4 KB SMEM LUT
    const uint32_t          * __restrict__ bitstream_u32,     // (W,) packed words (+2 zero pad)
    const uint16_t          * __restrict__ init_states_u16,   // (M, 32) per-row 32-lane states
    const uint32_t          * __restrict__ lane_bit_offs_u32, // (M, 32) per-row bit offsets
    const uint32_t          * __restrict__ lane_sym_cnts_u32, // (M, 32) per-row lane counts
    const ggml_helix_half_t * __restrict__ row_scales_fp16,   // (M,) FP16 row scales
    const __half            * __restrict__ cb_256x8_fp16,     // (256, 8) FP16 E8-Shell-256 LUT
    const float             * __restrict__ x,                 // (K,) FP32 input activations
    float                   * __restrict__ y,                 // (M,) FP32 output
    int64_t                                M,
    int64_t                                K) {
    __shared__ uint32_t s_tans_lut[HELIX_TANS_TABLE_SIZE];  // 4,096 B
    __shared__ __half   s_e8_cb[256][8];                    // 4,096 B

    for (int idx = threadIdx.x; idx < static_cast<int>(HELIX_TANS_TABLE_SIZE); idx += blockDim.x) {
        s_tans_lut[idx] = __ldg(&decode_table_u32[idx]);
    }
    for (int idx = threadIdx.x; idx < 256 * 8; idx += blockDim.x) {
        s_e8_cb[idx >> 3][idx & 7] = __ldg(&cb_256x8_fp16[idx]);
    }
    __syncthreads();

    const int     warp_id = threadIdx.x >> 5;
    const int     lane    = threadIdx.x & 31;
    const int64_t row     = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (row >= M) {
        return;
    }

    const int64_t lane_idx = row * 32 + lane;
    uint32_t state    = static_cast<uint32_t>(__ldg(&init_states_u16[lane_idx]));
    uint64_t bit_pos  = static_cast<uint64_t>(__ldg(&lane_bit_offs_u32[lane_idx]));
    uint32_t lane_len = __ldg(&lane_sym_cnts_u32[lane_idx]);
    const float row_scale = dev_fp16_to_fp32(__ldg(&row_scales_fp16[row]));

    float acc = 0.0f;
    for (uint32_t step = 0u; step < lane_len; ++step) {
        // 1. Register-resident 32-way tANS step (1 SMEM load + branchless 64-bit window)
        const uint32_t entry    = s_tans_lut[state];
        const uint8_t  sym      = static_cast<uint8_t>(entry & 0xFFu);
        const uint32_t nb       = (entry >> 8u) & 0x0Fu;
        const uint32_t new_base = (entry >> 12u) & 0xFFFu;

        const uint64_t w_idx = bit_pos >> 5u;
        const uint32_t b_off = static_cast<uint32_t>(bit_pos & 31u);
        const uint64_t w0    = static_cast<uint64_t>(__ldg(&bitstream_u32[w_idx]));
        const uint64_t w1    = static_cast<uint64_t>(__ldg(&bitstream_u32[w_idx + 1u]) & 0x00FFFFFFu);
        const uint64_t mask  = (nb == 0u) ? 0ULL : ((1ULL << nb) - 1ULL);
        const uint32_t bits  = static_cast<uint32_t>(((w0 | (w1 << 32u)) >> b_off) & mask);

        state   = new_base + bits;
        bit_pos += nb;

        // 2. Immediate fused E8-256 dot product in registers (zero HBM spill!)
        const int64_t sym_pos = static_cast<int64_t>(step) * 32 + lane;
        const int64_t x_off   = sym_pos * 8;
        if (x_off + 8 <= K) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(__half2float(s_e8_cb[sym][j]), __ldg(&x[x_off + j]), acc);
            }
        }
    }

    acc = warp_reduce_sum(acc) * row_scale;
    if (lane == 0) {
        y[row] = acc;
    }
}

// -----------------------------------------------------------------------------
// C-Linkage Host Launch Wrappers
// -----------------------------------------------------------------------------

extern "C" cudaError_t ggml_cuda_mmvq_helix_e8_1bit(
    const block_helix_e8_1bit * d_W,
    const float               * d_x,
    const float               * d_cb_256x8,
    const float               * d_spin8_ul,
    const float               * d_spin8_ur,
    float                     * d_y,
    int64_t                     M,
    int64_t                     K,
    int                         spin8_rg,
    cudaStream_t                stream) {
    if (M <= 0 || K <= 0 || (K % static_cast<int64_t>(QK_HELIX_E8_1BIT)) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned int>((M + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreadsPerBlock);
    mmvq_helix_e8_1bit_kernel<<<grid, block, 0, stream>>>(
        d_W, d_x, d_cb_256x8, d_spin8_ul, d_spin8_ur, d_y, M, K, spin8_rg);
    return cudaGetLastError();
}

extern "C" cudaError_t ggml_cuda_mmvq_helix_e8_1p6bit(
    const block_helix_e8_1p6bit * d_W,
    const float                 * d_x,
    float                       * d_y,
    int64_t                       M,
    int64_t                       K,
    float                         cubic_gamma,
    cudaStream_t                  stream) {
    if (M <= 0 || K <= 0 || (K % static_cast<int64_t>(QK_HELIX_E8_1P6BIT)) != 0) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err = ensure_trit5_lut_initialized();
    if (err != cudaSuccess) {
        return err;
    }
    const dim3 grid(static_cast<unsigned int>((M + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreadsPerBlock);
    mmvq_helix_e8_1p6bit_kernel<<<grid, block, 0, stream>>>(
        d_W, d_x, d_y, M, K, cubic_gamma);
    return cudaGetLastError();
}

extern "C" cudaError_t ggml_cuda_mmvq_helix_e8_tans(
    const uint32_t          * d_decode_table_u32,
    const uint32_t          * d_bitstream_u32,
    const uint16_t          * d_init_states_u16,
    const uint32_t          * d_lane_bit_offs_u32,
    const uint32_t          * d_lane_sym_cnts_u32,
    const ggml_helix_half_t * d_row_scales_fp16,
    const __half            * d_cb_256x8_fp16,
    const float             * d_x,
    float                   * d_y,
    int64_t                   M,
    int64_t                   K,
    cudaStream_t              stream) {
    if (M <= 0 || K <= 0 || (K % 8) != 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<unsigned int>((M + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const dim3 block(kThreadsPerBlock);
    mmvq_helix_e8_tans_kernel<<<grid, block, 0, stream>>>(
        d_decode_table_u32, d_bitstream_u32, d_init_states_u16,
        d_lane_bit_offs_u32, d_lane_sym_cnts_u32, d_row_scales_fp16,
        d_cb_256x8_fp16, d_x, d_y, M, K);
    return cudaGetLastError();
}
