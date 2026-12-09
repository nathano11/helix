// =============================================================================
// HELIX Wave 12A: Fused FlashAttention E8-KV Online-Dequant Decode Kernel
//
// Targets Blackwell (sm_120a / sm_121a) & Ada/Hopper (sm_89 / sm_90):
//   - Operates directly in the Hadamard domain (0 inverse FWHTs per KV token!)
//   - Online-dequantizes paired block_helix_e8_kv (54 B Voronoi K + 34 B phi-Shell V
//     = 88 B / kv_head / token at head_dim = 256) with zero HBM materialization
//   - Milakov-Gimelshein online softmax with 100M-token-safe int64_t addressing
//   - Fused 1-bit XNOR-POPCNT (__popcll) Level-2 64:1 super-block screener
// =============================================================================

#include "ggml_helix_e8.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __constant__ float d_kv_tie_eps[8] = {
    1.1e-5f, 2.3e-5f, 3.7e-5f, 5.3e-5f,
    7.1e-5f, 8.9e-5f, 10.7e-5f, 13.1e-5f,
};

__device__ __constant__ uint8_t d_kv_trit5_lut[243][5];
static bool g_kv_trit5_init = false;

static cudaError_t ensure_kv_trit5_lut() {
    if (g_kv_trit5_init) {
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
    cudaError_t err = cudaMemcpyToSymbol(d_kv_trit5_lut, host_lut, sizeof(host_lut));
    if (err == cudaSuccess) {
        g_kv_trit5_init = true;
    }
    return err;
}

__device__ __forceinline__ float kv_fp16_to_fp32(ggml_helix_half_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float kv_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void kv_snap_d8(const float x[8], float out[8]) {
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

__device__ __forceinline__ void kv_decode_voronoi3_vec8(const uint8_t k[8], float out[8]) {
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
    float u[8], uh[8], c0[8], c1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i]  = (z[i] + d_kv_tie_eps[i]) * kInv3;
        uh[i] = u[i] - 0.5f;
    }
    kv_snap_d8(u, c0);
    kv_snap_d8(uh, c1);
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c1[i] += 0.5f;
        const float e0 = u[i] - c0[i];
        const float e1 = u[i] - c1[i];
        d0 = fmaf(e0, e0, d0);
        d1 = fmaf(e1, e1, d1);
    }
    const bool pick0 = (d0 <= d1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float q = pick0 ? c0[i] : c1[i];
        out[i] = fmaf(-3.0f, q, z[i]) + HELIX_E8_VORONOI_SHIFT;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Kernel 1: Fused 1-Bit XNOR-POPCNT Level-2 64:1 Super-Block Screener
//   Grid: (ceil(n_blocks / 256), H_q), Block: 256 threads
//   Exact 100M-token-safe int64_t indexing over 4 x uint64_t sign hashes (D=256)
// -----------------------------------------------------------------------------

__global__ void fattn_helix_l2_xnor_screen_kernel(
    const uint64_t * __restrict__ q_signs,   // (H_q, 4) uint64 sign words
    const uint64_t * __restrict__ l2_signs,  // (H_kv, N_L2, 4) uint64 super-block signs
    int32_t        * __restrict__ out_match, // (H_q, N_L2) exact match count in [0..256]
    int64_t                       n_blocks,
    int                           gqa_group) {
    const int64_t q_head  = static_cast<int64_t>(blockIdx.y);
    const int64_t kv_head = q_head / static_cast<int64_t>(gqa_group);
    const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk_idx >= n_blocks) {
        return;
    }

    const int64_t q_base  = q_head * 4;
    const int64_t l2_base = (kv_head * n_blocks + blk_idx) * 4;
    int hamming = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint64_t qw = __ldg(&q_signs[q_base + w]);
        const uint64_t kw = __ldg(&l2_signs[l2_base + w]);
        hamming += __popcll(qw ^ kw);
    }
    out_match[q_head * n_blocks + blk_idx] = 256 - hamming;
}

// -----------------------------------------------------------------------------
// Kernel 2: Fused E8-KV Online-Softmax Flash-Decode (head_dim = 256)
//   Grid: (H_q,), Block: 32 threads (1 warp per query head; each lane owns 8 dims!)
//   Inputs:
//     - q_rot:       (H_q, 256) FP32 Hadamard-domain query vector
//     - sel_indices: (H_q, M_sel) int64 selected token indices (supports 100M+ tokens!)
//     - kv_cache:    (H_kv, N_kv) block_helix_e8_kv (exact 88 B/kv_head/tok!)
//     - v_cb_256x8:  (256, 8) FP32 phi-Shell E8-256 Value codebook
//   Output:
//     - out_rot:     (H_q, 256) FP32 Hadamard-domain attention output
// -----------------------------------------------------------------------------

__global__ void fattn_helix_e8kv_decode_kernel(
    const float             * __restrict__ q_rot,
    const int64_t           * __restrict__ sel_indices,
    const block_helix_e8_kv * __restrict__ kv_cache,
    const float             * __restrict__ v_cb_256x8,
    float                   * __restrict__ out_rot,
    int64_t                                n_kv_stride,
    int64_t                                m_sel,
    int                                    gqa_group,
    float                                  softmax_scale) {
    // 8 KB SMEM phi-Shell E8-256 Value codebook + 260 B trit scratch
    __shared__ float   s_v_cb[256][8];
    __shared__ uint8_t s_trits[260];

    const int lane = threadIdx.x & 31;
    for (int idx = lane; idx < 256 * 8; idx += 32) {
        s_v_cb[idx >> 3][idx & 7] = __ldg(&v_cb_256x8[idx]);
    }
    __syncwarp();

    const int64_t q_head  = static_cast<int64_t>(blockIdx.x);
    const int64_t kv_head = q_head / static_cast<int64_t>(gqa_group);
    const int64_t q_off   = q_head * 256 + static_cast<int64_t>(lane) * 8;

    // Each lane keeps its 8-D slice of q_rot and its 8-D running output accumulator in registers!
    float q8[8];
    float o8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        q8[j] = __ldg(&q_rot[q_off + j]);
        o8[j] = 0.0f;
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    const int64_t * head_sel = sel_indices + q_head * m_sel;
    const block_helix_e8_kv * head_kv = kv_cache + kv_head * n_kv_stride;

    for (int64_t t = 0; t < m_sel; ++t) {
        const int64_t tok_idx = __ldg(&head_sel[t]);
        if (tok_idx < 0 || tok_idx >= n_kv_stride) {
            continue;
        }
        const block_helix_e8_kv * kv = &head_kv[tok_idx];

        // 1. Cooperative 32-lane unpack of 52 B Voronoi K trits -> 256 trits in SMEM
        for (int byte_i = lane; byte_i < 52; byte_i += 32) {
            const uint8_t bv = __ldg(&kv->k.trits[byte_i]);
            const int base = byte_i * 5;
#pragma unroll
            for (int r = 0; r < 5; ++r) {
                s_trits[base + r] = d_kv_trit5_lut[bv][r];
            }
        }
        __syncwarp();

        // 2. Online register-resident E8/(3*E8) Key decode & dot product with q8
        uint8_t k_trit8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            k_trit8[j] = s_trits[lane * 8 + j];
        }
        float k8[8];
        kv_decode_voronoi3_vec8(k_trit8, k8);

        float partial_qk = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            partial_qk = fmaf(q8[j], k8[j], partial_qk);
        }
        const float k_scale = kv_fp16_to_fp32(__ldg(&kv->k.d));
        float qk = kv_warp_reduce_sum(partial_qk) * k_scale * softmax_scale;
        qk = __shfl_sync(0xFFFFFFFFu, qk, 0);

        // 3. Milakov-Gimelshein online softmax update
        const float m_new = fmaxf(m_max, qk);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        const float beta  = expf(qk - m_new);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;

        // 4. Online phi-Shell E8-256 Value decode & weighted accumulation into o8[0..7]
        const uint8_t v_sym   = __ldg(&kv->v.qs[lane]);
        const float   v_scale = kv_fp16_to_fp32(__ldg(&kv->v.d));
        const float   w_v     = beta * v_scale;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o8[j] = fmaf(o8[j], alpha, w_v * s_v_cb[v_sym][j]);
        }
        __syncwarp();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_rot[q_off + j] = o8[j] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// C-Linkage Host Launch Wrappers
// -----------------------------------------------------------------------------

extern "C" cudaError_t ggml_cuda_fattn_helix_l2_xnor_screen(
    const uint64_t * d_q_signs,
    const uint64_t * d_l2_signs,
    int32_t        * d_out_match,
    int              h_q,
    int64_t          n_blocks,
    int              gqa_group,
    cudaStream_t     stream) {
    if (h_q <= 0 || n_blocks <= 0 || gqa_group <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(256);
    const dim3 grid(
        static_cast<unsigned int>((n_blocks + 255) / 256),
        static_cast<unsigned int>(h_q));
    fattn_helix_l2_xnor_screen_kernel<<<grid, block, 0, stream>>>(
        d_q_signs, d_l2_signs, d_out_match, n_blocks, gqa_group);
    return cudaGetLastError();
}

extern "C" cudaError_t ggml_cuda_fattn_helix_e8kv_decode(
    const float             * d_q_rot,
    const int64_t           * d_sel_indices,
    const block_helix_e8_kv * d_kv_cache,
    const float             * d_v_cb_256x8,
    float                   * d_out_rot,
    int                       h_q,
    int64_t                   n_kv_stride,
    int64_t                   m_sel,
    int                       gqa_group,
    float                     softmax_scale,
    cudaStream_t              stream) {
    if (h_q <= 0 || n_kv_stride <= 0 || m_sel <= 0 || gqa_group <= 0) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err = ensure_kv_trit5_lut();
    if (err != cudaSuccess) {
        return err;
    }
    const dim3 grid(static_cast<unsigned int>(h_q));
    const dim3 block(32);
    fattn_helix_e8kv_decode_kernel<<<grid, block, 0, stream>>>(
        d_q_rot, d_sel_indices, d_kv_cache, d_v_cb_256x8, d_out_rot,
        n_kv_stride, m_sel, gqa_group, softmax_scale);
    return cudaGetLastError();
}
