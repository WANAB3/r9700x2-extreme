// patch_unbound_ds41.hip -- Bit-exact GPU Dual-RTN in-place applier for
// nokeepai/DeepSeek-V4.1-Flash-1214-Unbound (v2, 22.65 MB overlay) onto Unsloth GGUF + Radiance .rad!
//
// Workflow:
//   1. Runs strict in-memory self-tests BEFORE opening any target file O_RDWR:
//        (a) Verifies lq::ggml::plane_kind(dt)->unpack + write_shared reproduces existing .rad planes
//            byte-for-byte (memcmp == 0) across untouched tensors of every GGML dtype present.
//        (b) Verifies GPU fixed-scale lattice RTN projectors (Q8_0, Q5_K, Q6_K, IQ2_XXS, IQ2_XS,
//            IQ2_S, IQ1_S) reproduce dequantized stock weights with max_err == 0 at zero shift.
//   2. Restores ALL 62 Piecrust-touched tensors from --piecrust-backup/*.orig.bin back to 100% pure
//      stock Unsloth bytes in BOTH .gguf and .rad (eliminating any Piecrust residue on L0..6, L39, etc.).
//   3. Saves stock backups of all Unbound-touched slices into --unbound-backup/ (on HDD) if not
//      already backed up, making repeated runs 100% idempotent and 100% reversible to stock Unsloth.
//   4. Applies ALL 4 components of DeepSeek-V4.1-Flash-1214-Unbound (apply_neon_overlay_v2.py):
//        - gbias  (L10..38): blk.L.exp_probs_b.bias / blk.L.glm_router.correction += gate_bias_delta
//        - attn   (L07..36): blk.L.attn_output_b.weight Stage-1 Rank-3 Dual-RTN (norm_preserve)
//                            + Stage-2 Rank-32 Dual-RTN (wob_U @ wob_V) on native Q6_K / Q5_K grid
//        - shared (L10..38): blk.L.ffn_down_shexp.weight Stage-1 Rank-3 Dual-RTN (norm_preserve)
//                            + Stage-2 Rank-32 Dual-RTN (sh_U @ sh_V) on native Q8_0 / Q6_K / Q5_K grid
//        - routed (L10..38): blk.L.ffn_down_exps.{ei}.weight (64 selected experts/layer = 1,856 total)
//                            Stage-1 Rank-3 Dual-RTN (norm_preserve, 32 iters) on native IQ1_S / IQ2_* VQ grid!
//   5. Writes updated blocks in-place to .gguf AND unpacked planes in-place to .rad (0 extra NVMe space!).

#include <hip/hip_runtime.h>

#include "lq_ggml_dequant.h"
#include "lq_ggml_planes.h"
#include "lq_ggml_port.h"
#include "rad_encoding.h"
#include "rad_format.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define HIP_CK(call)                                                                               \
    do {                                                                                           \
        hipError_t err__ = (call);                                                                 \
        if (err__ != hipSuccess) {                                                                 \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(err__), __FILE__,    \
                         __LINE__);                                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

static constexpr int kH = 5120;
static constexpr int kMaxK = 32;

__constant__ uint64_t c_iq2xxs_grid[256];
__constant__ uint64_t c_iq2xs_grid[512];
__constant__ uint64_t c_iq2s_grid[1024];
__constant__ uint8_t  c_ksigns[128];
__constant__ int8_t   c_sign_idx_of_mask[256]; // >=0 if mask in ksigns_iq2xs, else -1

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m != 0) {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        } else {
            u = s;
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(u);
}

__device__ __forceinline__ void d_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

/* ================================================================== GPU Dequant / Fixed-Grid RTN */

// 1. Q8_0 (32 elems / 34B block): 1 thread per block (row * nb + b)
__global__ void rtn_q8_0_kernel(const lq::ggml::block_q8_0* __restrict__ orig,
                                lq::ggml::block_q8_0* __restrict__ out_blk, // null during eval iters
                                const float* __restrict__ W_tgt,
                                const float* __restrict__ B,   // [K, H]
                                const float* __restrict__ mu,  // [K, I]
                                float* __restrict__ Wq,        // [H, I]
                                int H, int I, int K) {
    const int nb = I / 32;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * nb) return;
    const int h = idx / nb;
    const int b = idx - h * nb;
    const int c0 = b * 32;

    const lq::ggml::block_q8_0 ob = orig[idx];
    const float d = d_f16_to_f32(ob.d);
    lq::ggml::block_q8_0 nbk;
    nbk.d = ob.d;

    float b_row[kMaxK];
    for (int r = 0; r < K; ++r) b_row[r] = B[r * H + h];

    for (int j = 0; j < 32; ++j) {
        const int c = c0 + j;
        float x = W_tgt[(size_t)h * I + c];
        for (int r = 0; r < K; ++r) x -= b_row[r] * mu[r * I + c];
        int q = (d == 0.0f) ? (int)ob.qs[j] : (int)nearbyintf(x / d);
        if (q < -128) q = -128;
        if (q > 127)  q = 127;
        nbk.qs[j] = (int8_t)q;
        Wq[(size_t)h * I + c] = (d == 0.0f) ? 0.0f : ((float)q * d);
    }
    if (out_blk) out_blk[idx] = nbk;
}

// 2. Q6_K (256 elems / 210B block): 32 threads (1 wave) per block!
__global__ void rtn_q6_K_kernel(const lq::ggml::block_q6_K* __restrict__ orig,
                                lq::ggml::block_q6_K* __restrict__ out_blk,
                                const float* __restrict__ W_tgt,
                                const float* __restrict__ B,
                                const float* __restrict__ mu,
                                float* __restrict__ Wq,
                                int H, int I, int K) {
    const int nb = I / 256;
    const int wave_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int l = threadIdx.x & 31;
    if (wave_id >= H * nb) return;
    const int h = wave_id / nb;
    const int b = wave_id - h * nb;
    const int c_base = b * 256;

    const lq::ggml::block_q6_K* ob = orig + wave_id;
    lq::ggml::block_q6_K* dst = out_blk ? (out_blk + wave_id) : nullptr;
    const float d = d_f16_to_f32(ob->d);
    if (dst && l < 16) dst->scales[l] = ob->scales[l];
    if (dst && l == 0) dst->d = ob->d;

    float b_row[kMaxK];
    for (int r = 0; r < K; ++r) b_row[r] = B[r * H + h];

    auto eval_x = [&](int c) -> float {
        float x = W_tgt[(size_t)h * I + c];
        for (int r = 0; r < K; ++r) x -= b_row[r] * mu[r * I + c];
        return x;
    };

    const int is = l >> 4; // 0 or 1
    for (int half = 0; half < 2; ++half) {
        const int n = half * 128;
        const uint8_t* oql = ob->ql + half * 64;
        const uint8_t* oqh = ob->qh + half * 32;
        const int8_t*  sc  = ob->scales + half * 8;

        const int oq1 = (int)((oql[l +  0] & 0xF) | (((oqh[l] >> 0) & 3) << 4)) - 32;
        const int oq2 = (int)((oql[l + 32] & 0xF) | (((oqh[l] >> 2) & 3) << 4)) - 32;
        const int oq3 = (int)((oql[l +  0] >>  4) | (((oqh[l] >> 4) & 3) << 4)) - 32;
        const int oq4 = (int)((oql[l + 32] >>  4) | (((oqh[l] >> 6) & 3) << 4)) - 32;

        const float s1 = d * (float)sc[is + 0];
        const float s2 = d * (float)sc[is + 2];
        const float s3 = d * (float)sc[is + 4];
        const float s4 = d * (float)sc[is + 6];

        auto proj6 = [](float x, float s, int oq, float* w_out) -> uint8_t {
            int q = (s == 0.0f) ? oq : (int)nearbyintf(x / s);
            if (q < -32) q = -32;
            if (q >  31) q =  31;
            *w_out = (s == 0.0f) ? 0.0f : (s * (float)q);
            return (uint8_t)(q + 32);
        };

        float w1, w2, w3, w4;
        const uint8_t u1 = proj6(eval_x(c_base + n + l +  0), s1, oq1, &w1);
        const uint8_t u2 = proj6(eval_x(c_base + n + l + 32), s2, oq2, &w2);
        const uint8_t u3 = proj6(eval_x(c_base + n + l + 64), s3, oq3, &w3);
        const uint8_t u4 = proj6(eval_x(c_base + n + l + 96), s4, oq4, &w4);

        Wq[(size_t)h * I + c_base + n + l +  0] = w1;
        Wq[(size_t)h * I + c_base + n + l + 32] = w2;
        Wq[(size_t)h * I + c_base + n + l + 64] = w3;
        Wq[(size_t)h * I + c_base + n + l + 96] = w4;

        if (dst) {
            dst->ql[half * 64 + l +  0] = (uint8_t)((u1 & 0xFu) | ((u3 & 0xFu) << 4));
            dst->ql[half * 64 + l + 32] = (uint8_t)((u2 & 0xFu) | ((u4 & 0xFu) << 4));
            dst->qh[half * 32 + l]      = (uint8_t)(((u1 >> 4) & 3u) | (((u2 >> 4) & 3u) << 2) |
                                                    (((u3 >> 4) & 3u) << 4) | (((u4 >> 4) & 3u) << 6));
        }
    }
}

// 3. Q5_K (256 elems / 176B block): 32 threads (1 wave) per block!
__global__ void rtn_q5_K_kernel(const lq::ggml::block_q5_K* __restrict__ orig,
                                lq::ggml::block_q5_K* __restrict__ out_blk,
                                const float* __restrict__ W_tgt,
                                const float* __restrict__ B,
                                const float* __restrict__ mu,
                                float* __restrict__ Wq,
                                int H, int I, int K) {
    const int nb = I / 256;
    const int wave_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int l = threadIdx.x & 31;
    if (wave_id >= H * nb) return;
    const int h = wave_id / nb;
    const int b = wave_id - h * nb;
    const int c_base = b * 256;

    const lq::ggml::block_q5_K* ob = orig + wave_id;
    lq::ggml::block_q5_K* dst = out_blk ? (out_blk + wave_id) : nullptr;
    const float d    = d_f16_to_f32(ob->d);
    const float dmin = d_f16_to_f32(ob->dmin);
    if (dst) {
        if (l == 0) { dst->d = ob->d; dst->dmin = ob->dmin; }
        if (l < 12) dst->scales[l] = ob->scales[l];
    }

    float b_row[kMaxK];
    for (int r = 0; r < K; ++r) b_row[r] = B[r * H + h];

    auto eval_x = [&](int c) -> float {
        float x = W_tgt[(size_t)h * I + c];
        for (int r = 0; r < K; ++r) x -= b_row[r] * mu[r * I + c];
        return x;
    };

    uint8_t qh_acc = 0;
    for (int chunk = 0; chunk < 4; ++chunk) {
        const int j = chunk * 64;
        const int is = chunk * 2;
        const uint8_t u1_bit = (uint8_t)(1u << (2 * chunk));
        const uint8_t u2_bit = (uint8_t)(2u << (2 * chunk));
        uint8_t sc1, m1, sc2, m2;
        d_scale_min_k4(is + 0, ob->scales, &sc1, &m1);
        d_scale_min_k4(is + 1, ob->scales, &sc2, &m2);
        const float d1 = d * (float)sc1, min1 = dmin * (float)m1;
        const float d2 = d * (float)sc2, min2 = dmin * (float)m2;

        const uint8_t oql = ob->qs[chunk * 32 + l];
        const uint8_t oqh = ob->qh[l];
        const int ou1 = (oql & 0xF) + ((oqh & u1_bit) ? 16 : 0);
        const int ou2 = (oql >>  4) + ((oqh & u2_bit) ? 16 : 0);

        int q1 = (d1 == 0.0f) ? ou1 : (int)nearbyintf((eval_x(c_base + j + l) + min1) / d1);
        int q2 = (d2 == 0.0f) ? ou2 : (int)nearbyintf((eval_x(c_base + j + 32 + l) + min2) / d2);
        if (q1 < 0) q1 = 0; else if (q1 > 31) q1 = 31;
        if (q2 < 0) q2 = 0; else if (q2 > 31) q2 = 31;

        Wq[(size_t)h * I + c_base + j + l]      = d1 * (float)q1 - min1;
        Wq[(size_t)h * I + c_base + j + 32 + l] = d2 * (float)q2 - min2;

        if (dst) {
            dst->qs[chunk * 32 + l] = (uint8_t)((q1 & 0xF) | ((q2 & 0xF) << 4));
            if (q1 & 16) qh_acc |= u1_bit;
            if (q2 & 16) qh_acc |= u2_bit;
        }
    }
    if (dst) dst->qh[l] = qh_acc;
}

// Helper: exact global nearest neighbor on IQ2 grids (NGRID = 256, 512, or 1024; PARITY_SIGN = true for XXS/XS, false for S)
template <int NGRID, bool PARITY_SIGN>
__device__ __forceinline__ void iq2_best_code(const uint64_t* __restrict__ s_grid,
                                              const float (&x)[8], float db,
                                              int orig_g, int orig_s,
                                              int* out_g, int* out_s, float (&w_out)[8]) {
    if (db == 0.0f) {
        *out_g = orig_g;
        *out_s = orig_s;
        for (int j = 0; j < 8; ++j) w_out[j] = 0.0f;
        return;
    }
    uint8_t want_mask = 0;
    float ax[8];
    for (int j = 0; j < 8; ++j) {
        if (x[j] < 0.0f) { want_mask |= (uint8_t)(1u << j); ax[j] = -x[j]; }
        else { ax[j] = x[j]; }
    }
    const bool flip_needed = PARITY_SIGN && (c_sign_idx_of_mask[want_mask] < 0);
    const float inv_db = 1.0f / db;
    for (int j = 0; j < 8; ++j) ax[j] *= inv_db; // compare in grid units: min ||g*sigma - x/db||^2 = min (||g||^2 - 2 <g*sigma, x/db>)

    float best_obj = 1e30f;
    int best_g = orig_g;
    int best_flip_k = 0;

    for (int g = 0; g < NGRID; ++g) {
        const uint64_t gw = s_grid[g];
        const uint8_t* gb = (const uint8_t*)&gw;
        float g2 = 0.0f;
        float dot = 0.0f;
        float min_term = 1e30f;
        int min_k = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gj = (float)gb[j];
            g2 += gj * gj;
            const float prod = gj * ax[j];
            dot += prod;
            if (flip_needed && prod < min_term) {
                min_term = prod;
                min_k = j;
            }
        }
        if (flip_needed) dot -= 2.0f * min_term;
        const float obj = g2 - 2.0f * dot;
        if (obj < best_obj) {
            best_obj = obj;
            best_g = g;
            best_flip_k = min_k;
        }
    }

    uint8_t final_mask = want_mask;
    if (flip_needed) final_mask ^= (uint8_t)(1u << best_flip_k);
    *out_g = best_g;
    *out_s = PARITY_SIGN ? (int)(uint8_t)c_sign_idx_of_mask[final_mask] : (int)final_mask;

    const uint64_t bgw = s_grid[best_g];
    const uint8_t* bgb = (const uint8_t*)&bgw;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w_out[j] = db * (float)bgb[j] * ((final_mask & (1u << j)) ? -1.0f : 1.0f);
    }
}

// 4. IQ2_XXS (256 elems / 66B block): 32 threads (1 wave) per block (1 thread = 1 sub-vector of 8 elems)!
__global__ __launch_bounds__(256)
void rtn_iq2_xxs_kernel(const lq::ggml::block_iq2_xxs* __restrict__ orig,
                        lq::ggml::block_iq2_xxs* __restrict__ out_blk,
                        const float* __restrict__ W_tgt,
                        const float* __restrict__ B,
                        const float* __restrict__ mu,
                        float* __restrict__ Wq,
                        int H, int I, int K) {
    __shared__ uint64_t s_grid[256];
    if (threadIdx.x < 256) s_grid[threadIdx.x] = c_iq2xxs_grid[threadIdx.x];
    __syncthreads();

    const int nb = I / 256;
    const int wave_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31; // ib32 = lane >> 2 (0..7), l = lane & 3 (0..3)
    if (wave_id >= H * nb) return;
    const int h = wave_id / nb;
    const int b = wave_id - h * nb;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int c0   = b * 256 + lane * 8;

    const lq::ggml::block_iq2_xxs* ob = orig + wave_id;
    const float d = d_f16_to_f32(ob->d);
    uint32_t aux0, aux1;
    std::memcpy(&aux0, ob->qs + 4 * ib32 + 0, 4);
    std::memcpy(&aux1, ob->qs + 4 * ib32 + 2, 4);
    const uint32_t ls4 = aux1 >> 28;
    const float db = d * (0.5f + (float)ls4) * 0.25f;
    const int orig_g = (int)((aux0 >> (8 * l)) & 0xFFu);
    const int orig_s = (int)((aux1 >> (7 * l)) & 0x7Fu);

    float b_row[kMaxK];
    for (int r = 0; r < K; ++r) b_row[r] = B[r * H + h];

    float x[8], w_out[8];
    for (int j = 0; j < 8; ++j) {
        const int c = c0 + j;
        float v = W_tgt[(size_t)h * I + c];
        for (int r = 0; r < K; ++r) v -= b_row[r] * mu[r * I + c];
        x[j] = v;
    }

    int best_g, best_s;
    iq2_best_code<256, true>(s_grid, x, db, orig_g, orig_s, &best_g, &best_s, w_out);

    for (int j = 0; j < 8; ++j) Wq[(size_t)h * I + c0 + j] = w_out[j];

    if (out_blk) {
        // Reduce 4 lanes (l = 0..3) of same ib32 using warp shuffle!
        uint32_t my_a0 = ((uint32_t)(best_g & 0xFF)) << (8 * l);
        uint32_t my_a1 = ((uint32_t)(best_s & 0x7F)) << (7 * l);
        my_a0 |= __shfl_xor(my_a0, 1);
        my_a0 |= __shfl_xor(my_a0, 2);
        my_a1 |= __shfl_xor(my_a1, 1);
        my_a1 |= __shfl_xor(my_a1, 2);
        my_a1 |= (ls4 << 28);
        lq::ggml::block_iq2_xxs* dst = out_blk + wave_id;
        if (lane == 0) dst->d = ob->d;
        if (l == 0) {
            std::memcpy(dst->qs + 4 * ib32 + 0, &my_a0, 4);
            std::memcpy(dst->qs + 4 * ib32 + 2, &my_a1, 4);
        }
    }
}

// 5. IQ2_XS (256 elems / 74B block): 32 threads (1 wave) per block!
__global__ __launch_bounds__(256)
void rtn_iq2_xs_kernel(const lq::ggml::block_iq2_xs* __restrict__ orig,
                       lq::ggml::block_iq2_xs* __restrict__ out_blk,
                       const float* __restrict__ W_tgt,
                       const float* __restrict__ B,
                       const float* __restrict__ mu,
                       float* __restrict__ Wq,
                       int H, int I, int K) {
    __shared__ uint64_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = c_iq2xs_grid[i];
    __syncthreads();

    const int nb = I / 256;
    const int wave_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wave_id >= H * nb) return;
    const int h = wave_id / nb;
    const int b = wave_id - h * nb;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int c0   = b * 256 + lane * 8;

    const lq::ggml::block_iq2_xs* ob = orig + wave_id;
    const float d = d_f16_to_f32(ob->d);
    const uint8_t sc_byte = ob->scales[ib32];
    const uint8_t ls4 = (l < 2) ? (sc_byte & 0xFu) : (sc_byte >> 4);
    const float dl = d * (0.5f + (float)ls4) * 0.25f;
    const uint16_t oq = ob->qs[lane];

    float b_row[kMaxK];
    for (int r = 0; r < K; ++r) b_row[r] = B[r * H + h];
    float x[8], w_out[8];
    for (int j = 0; j < 8; ++j) {
        const int c = c0 + j;
        float v = W_tgt[(size_t)h * I + c];
        for (int r = 0; r < K; ++r) v -= b_row[r] * mu[r * I + c];
        x[j] = v;
    }

    int best_g, best_s;
    iq2_best_code<512, true>(s_grid, x, dl, (int)(oq & 511u), (int)(oq >> 9), &best_g, &best_s, w_out);
    for (int j = 0; j < 8; ++j) Wq[(size_t)h * I + c0 + j] = w_out[j];

    if (out_blk) {
        lq::ggml::block_iq2_xs* dst = out_blk + wave_id;
        if (lane == 0) dst->d = ob->d;
        if (l == 0) dst->scales[ib32] = sc_byte;
        dst->qs[lane] = (uint16_t)((best_g & 511) | ((best_s & 127) << 9));
    }
}

// 6. IQ2_S (256 elems / 82B block): 32 threads (1 wave) per block!
__global__ __launch_bounds__(256)
void rtn_iq2_s_kernel(const lq::ggml::block_iq2_s* __restrict__ orig,
                      lq::ggml::block_iq2_s* __restrict__ out_blk,
                      const float* __restrict__ W_tgt,
                      const float* __restrict__ B,
                      const float* __restrict__ mu,
                      float* __restrict__ Wq,
                      int H, int I, int K) {
    __shared__ uint64_t s_grid[1024];
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_grid[i] = c_iq2s_grid[i];
    __syncthreads();

    const int nb = I / 256;
    const int wave_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wave_id >= H * nb) return;
    const int h = wave_id / nb;
    const int b = wave_id - h * nb;
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const int c0   = b * 256 + lane * 8;

    const lq::ggml::block_iq2_s* ob = orig + wave_id;
    const float d = d_f16_to_f32(ob->d);
    const uint8_t sc_byte = ob->scales[ib32];
    const uint8_t ls4 = (l < 2) ? (sc_byte & 0xFu) : (sc_byte >> 4);
    const float dl = d * (0.5f + (float)ls4) * 0.25f;
    const int orig_g = (int)(ob->qs[lane] | ((ob->qh[ib32] << (8 - 2 * l)) & 0x300));
    const int orig_s = (int)ob->qs[32 + lane];

    float b_row[kMaxK];
    for (int r = 0; r < K; ++r) b_row[r] = B[r * H + h];
    float x[8], w_out[8];
    for (int j = 0; j < 8; ++j) {
        const int c = c0 + j;
        float v = W_tgt[(size_t)h * I + c];
        for (int r = 0; r < K; ++r) v -= b_row[r] * mu[r * I + c];
        x[j] = v;
    }

    int best_g, best_s;
    iq2_best_code<1024, false>(s_grid, x, dl, orig_g, orig_s, &best_g, &best_s, w_out);
    for (int j = 0; j < 8; ++j) Wq[(size_t)h * I + c0 + j] = w_out[j];

    if (out_blk) {
        uint32_t qh_bits = ((uint32_t)((best_g >> 8) & 3)) << (2 * l);
        qh_bits |= __shfl_xor(qh_bits, 1);
        qh_bits |= __shfl_xor(qh_bits, 2);
        lq::ggml::block_iq2_s* dst = out_blk + wave_id;
        if (lane == 0) dst->d = ob->d;
        if (l == 0) {
            dst->scales[ib32] = sc_byte;
            dst->qh[ib32] = (uint8_t)qh_bits;
        }
        dst->qs[lane] = (uint8_t)(best_g & 0xFF);
        dst->qs[32 + lane] = (uint8_t)(best_s & 0xFF);
    }
}

// 7. IQ1_S (256 elems / 50B block, 2048-entry ternary codebook in 16 KiB LDS!):
//    Fast O(1) exact ternary lookup via 3^8 = 6561 precomputed nearest-codeword LUT in global/L2!
//    Since every entry of iq1s_grid[2048] is in {-1, 0, +1}^8, AND for fixed dl & delta the squared
//    Euclidean distance sum_j (dl*(g_j + delta) - x_j)^2 = dl^2 sum_j (g_j - u_j)^2 where u_j = x_j/dl - delta:
//    WAIT: u_j is continuous in R^8 (not just {-1,0,1}^8!), so scanning s_grid[2048] in 16 KiB LDS
//    computes the 100% EXACT continuous Euclidean argmin_{g in 0..2047} sum_j (g_j - u_j)^2!
__global__ __launch_bounds__(256)
void rtn_iq1_s_kernel(const lq::ggml::block_iq1_s* __restrict__ orig,
                      lq::ggml::block_iq1_s* __restrict__ out_blk,
                      const uint64_t* __restrict__ d_iq1s_grid, // [2048]
                      const float* __restrict__ W_tgt,
                      const float* __restrict__ B,
                      const float* __restrict__ mu,
                      float* __restrict__ Wq,
                      int H, int I, int K) {
    __shared__ uint64_t s_grid[2048]; // 16 KiB LDS -> 4 WGs/CU full occupancy!
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) s_grid[i] = d_iq1s_grid[i];
    __syncthreads();

    const int nb = I / 256;
    const int wave_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31; // ib = lane >> 2 (0..7), l = lane & 3 (0..3)
    if (wave_id >= H * nb) return;
    const int h = wave_id / nb;
    const int b = wave_id - h * nb;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    const int c0 = b * 256 + lane * 8;

    const lq::ggml::block_iq1_s* ob = orig + wave_id;
    const float d = d_f16_to_f32(ob->d);
    const uint16_t oqh = ob->qh[ib];
    const uint16_t ls3 = (oqh >> 12) & 7u;
    const float dl = d * (float)(2 * ls3 + 1);
    const float delta = (oqh & 0x8000u) ? -0.125f : 0.125f; // keep exact sub-block scale & sign bit!
    const int orig_g = (int)(ob->qs[lane] | (((oqh >> (3 * l)) & 7u) << 8));

    float b_row[kMaxK];
    for (int r = 0; r < K; ++r) b_row[r] = B[r * H + h];

    float x[8];
    for (int j = 0; j < 8; ++j) {
        const int c = c0 + j;
        float v = W_tgt[(size_t)h * I + c];
        for (int r = 0; r < K; ++r) v -= b_row[r] * mu[r * I + c];
        x[j] = v;
    }

    int best_g = orig_g;
    if (dl != 0.0f) {
        const float inv_dl = 1.0f / dl;
        float u[8];
        for (int j = 0; j < 8; ++j) u[j] = x[j] * inv_dl - delta;

        // Minimize sum_j (g_j - u_j)^2 = sum_j g_j^2 - 2 sum_j g_j u_j (since u_j^2 is constant!)
        float best_obj = 1e30f;
        for (int g = 0; g < 2048; ++g) {
            const uint64_t gw = s_grid[g];
            const int8_t* gb = (const int8_t*)&gw;
            float obj = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gj = (float)gb[j];
                obj += gj * (gj - 2.0f * u[j]);
            }
            if (obj < best_obj) {
                best_obj = obj;
                best_g = g;
            }
        }
    }

    const uint64_t bgw = s_grid[best_g];
    const int8_t* bgb = (const int8_t*)&bgw;
    for (int j = 0; j < 8; ++j) {
        Wq[(size_t)h * I + c0 + j] = (dl == 0.0f) ? 0.0f : (dl * ((float)bgb[j] + delta));
    }

    if (out_blk) {
        uint32_t qh_low = ((uint32_t)((best_g >> 8) & 7)) << (3 * l);
        qh_low |= __shfl_xor(qh_low, 1);
        qh_low |= __shfl_xor(qh_low, 2);
        lq::ggml::block_iq1_s* dst = out_blk + wave_id;
        if (lane == 0) dst->d = ob->d;
        dst->qs[lane] = (uint8_t)(best_g & 0xFF);
        if (l == 0) dst->qh[ib] = (uint16_t)((oqh & 0xF000u) | (qh_low & 0x0FFFu));
    }
}

/* ================================================================== Dual-RTN Linear Algebra Kernels */

// Compute P[K, I] = B[K, H] @ (A[H, I] - Sub[H, I])  (Sub may be nullptr -> B @ A)
// 1 WG of 256 threads per (r, col_tile_32) or 1 WG per column tile!
// With I <= 8192 and K <= 32, launching grid(I / 32, K) with 256 threads (8 waves x 32 cols):
// 8 rows reduced per step across H=5120 -> 640 steps -> ~0.04 ms on R9700!
__global__ __launch_bounds__(256)
void proj_b_diff_kernel(const float* __restrict__ B,   // [K, H]
                        const float* __restrict__ A,   // [H, I]
                        const float* __restrict__ Sub, // [H, I] or nullptr
                        float* __restrict__ Out,       // [K, I]
                        int H, int I) {
    const int c = blockIdx.x * 32 + (threadIdx.x & 31);
    const int r = blockIdx.y;
    const int wid = threadIdx.x >> 5; // 0..7
    __shared__ float s_part[8][33];

    float acc = 0.0f;
    if (c < I) {
        const float* br = B + (size_t)r * H;
        if (Sub) {
            for (int h = wid; h < H; h += 8)
                acc += br[h] * (A[(size_t)h * I + c] - Sub[(size_t)h * I + c]);
        } else {
            for (int h = wid; h < H; h += 8)
                acc += br[h] * A[(size_t)h * I + c];
        }
    }
    s_part[wid][threadIdx.x & 31] = acc;
    __syncthreads();
    if (wid == 0 && c < I) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) sum += s_part[w][threadIdx.x & 31];
        Out[(size_t)r * I + c] = sum;
    }
}

// Build Stage-1 W_tgt[H, I] = W0 - B^T (s_vec * BW0) with optional column-wise L2 norm preservation!
// 1 WG (256 threads) per column c in 0..I-1 -> computes ||W0[:,c]||, ||W_tgt[:,c]||, and rescales!
__global__ __launch_bounds__(256)
void build_stage1_wtgt_kernel(const float* __restrict__ W0,  // [H, I]
                              const float* __restrict__ B,   // [K, H]
                              const float* __restrict__ BW0, // [K, I]
                              const float* __restrict__ s_vec, // [K]
                              float* __restrict__ W_tgt,     // [H, I]
                              int H, int I, int K, int norm_preserve) {
    const int c = blockIdx.x;
    if (c >= I) return;
    __shared__ float s_sbw[kMaxK];
    __shared__ float s_n0[256];
    __shared__ float s_nt[256];

    if (threadIdx.x < K) s_sbw[threadIdx.x] = s_vec[threadIdx.x] * BW0[(size_t)threadIdx.x * I + c];
    __syncthreads();

    double n0_sq = 0.0, nt_sq = 0.0;
    for (int h = threadIdx.x; h < H; h += 256) {
        const float w0 = W0[(size_t)h * I + c];
        float wt = w0;
        for (int r = 0; r < K; ++r) wt -= B[(size_t)r * H + h] * s_sbw[r];
        W_tgt[(size_t)h * I + c] = wt;
        n0_sq += (double)w0 * (double)w0;
        nt_sq += (double)wt * (double)wt;
    }
    s_n0[threadIdx.x] = (float)n0_sq;
    s_nt[threadIdx.x] = (float)nt_sq;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_n0[threadIdx.x] += s_n0[threadIdx.x + stride];
            s_nt[threadIdx.x] += s_nt[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (norm_preserve) {
        const float scale = sqrtf(s_n0[0]) / fmaxf(1e-12f, sqrtf(s_nt[0]));
        for (int h = threadIdx.x; h < H; h += 256) {
            W_tgt[(size_t)h * I + c] *= scale;
        }
    }
}

// Build Stage-2 W_tgt[H, I] = W0[H, I] + alpha * (U[H, K] @ V[K, I])
__global__ __launch_bounds__(256)
void build_stage2_wtgt_kernel(const float* __restrict__ W0,
                              const float* __restrict__ U, // [H, K]
                              const float* __restrict__ V, // [K, I]
                              float* __restrict__ dW,      // [H, I]
                              float* __restrict__ W_tgt,   // [H, I]
                              int H, int I, int K, float alpha) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= H * I) return;
    const int h = idx / I;
    const int c = idx - h * I;
    float sum = 0.0f;
    const float* uh = U + (size_t)h * K;
    for (int r = 0; r < K; ++r) sum += uh[r] * V[(size_t)r * I + c];
    const float dw = alpha * sum;
    dW[idx] = dw;
    W_tgt[idx] = W0[idx] + dw;
}

// Dual-RTN per-column multiplier update (exact match to dual_rtn_v2.py lines 472-480 / 530-538 / 587-595)
__global__ __launch_bounds__(256)
void dual_update_mu_kernel(const float* __restrict__ R, // [K, I]
                           float* __restrict__ mu,      // [K, I]
                           float* __restrict__ step,    // [K, I]
                           float* __restrict__ R_prev,  // [K, I]
                           float* __restrict__ best_err,// [I]
                           float* __restrict__ best_mu, // [K, I]
                           int I, int K, int it) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= I) return;
    float ce2 = 0.0f;
    for (int r = 0; r < K; ++r) {
        const float rv = R[(size_t)r * I + c];
        ce2 += rv * rv;
    }
    const float ce = sqrtf(ce2);
    if (ce < best_err[c]) {
        best_err[c] = ce;
        for (int r = 0; r < K; ++r) best_mu[(size_t)r * I + c] = mu[(size_t)r * I + c];
    }
    for (int r = 0; r < K; ++r) {
        const size_t off = (size_t)r * I + c;
        const float rv = R[off];
        float st = step[off];
        if (it > 0) {
            const float rp = R_prev[off];
            st = (rv * rp < 0.0f) ? (st * 0.55f) : fminf(st * 1.15f, 4.0f);
            step[off] = st;
        }
        mu[off] += st * rv;
        R_prev[off] = rv;
    }
}

__global__ void init_f32_kernel(float* dst, int n, float val) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = val;
}

/* ================================================================== Host GPU Workspace */

struct GpuSolver {
    static constexpr int kMaxI = 8192;
    static constexpr size_t kMaxRawBytes = 64ULL * 1024 * 1024;
    uint8_t*  d_orig = nullptr;
    uint8_t*  d_out  = nullptr;
    uint64_t* d_iq1s = nullptr;
    float*    d_W0   = nullptr;
    float*    d_Wtgt = nullptr;
    float*    d_Wq   = nullptr;
    float*    d_dW   = nullptr;
    float*    d_B    = nullptr;
    float*    d_U    = nullptr;
    float*    d_V    = nullptr;
    float*    d_svec = nullptr;
    float*    d_BW0  = nullptr;
    float*    d_R    = nullptr;
    float*    d_mu   = nullptr;
    float*    d_bmu  = nullptr;
    float*    d_step = nullptr;
    float*    d_Rprv = nullptr;
    float*    d_berr = nullptr;

    void init() {
        HIP_CK(hipSetDevice(0));
        HIP_CK(hipMemcpyToSymbol(HIP_SYMBOL(c_iq2xxs_grid), lq::ggml::iq2xxs_grid, sizeof(c_iq2xxs_grid)));
        HIP_CK(hipMemcpyToSymbol(HIP_SYMBOL(c_iq2xs_grid),  lq::ggml::iq2xs_grid,  sizeof(c_iq2xs_grid)));
        HIP_CK(hipMemcpyToSymbol(HIP_SYMBOL(c_iq2s_grid),   lq::ggml::iq2s_grid,   sizeof(c_iq2s_grid)));
        HIP_CK(hipMemcpyToSymbol(HIP_SYMBOL(c_ksigns),      lq::ggml::ksigns_iq2xs, sizeof(c_ksigns)));

        int8_t h_sidx[256];
        std::memset(h_sidx, -1, sizeof(h_sidx));
        for (int i = 0; i < 128; ++i) h_sidx[lq::ggml::ksigns_iq2xs[i]] = (int8_t)i;
        HIP_CK(hipMemcpyToSymbol(HIP_SYMBOL(c_sign_idx_of_mask), h_sidx, sizeof(h_sidx)));

        HIP_CK(hipMalloc(&d_iq1s, 2048 * sizeof(uint64_t)));
        HIP_CK(hipMemcpy(d_iq1s, lq::ggml::iq1s_grid, 2048 * sizeof(uint64_t), hipMemcpyHostToDevice));

        HIP_CK(hipMalloc(&d_orig, kMaxRawBytes));
        HIP_CK(hipMalloc(&d_out,  kMaxRawBytes));
        const size_t mat_sz = (size_t)kH * kMaxI * sizeof(float);
        HIP_CK(hipMalloc(&d_W0,   mat_sz));
        HIP_CK(hipMalloc(&d_Wtgt, mat_sz));
        HIP_CK(hipMalloc(&d_Wq,   mat_sz));
        HIP_CK(hipMalloc(&d_dW,   mat_sz));
        HIP_CK(hipMalloc(&d_B,    (size_t)kMaxK * kH * sizeof(float)));
        HIP_CK(hipMalloc(&d_U,    (size_t)kH * kMaxK * sizeof(float)));
        HIP_CK(hipMalloc(&d_V,    (size_t)kMaxK * kMaxI * sizeof(float)));
        HIP_CK(hipMalloc(&d_svec, (size_t)kMaxK * sizeof(float)));

        const size_t ki_sz = (size_t)kMaxK * kMaxI * sizeof(float);
        HIP_CK(hipMalloc(&d_BW0,  ki_sz));
        HIP_CK(hipMalloc(&d_R,    ki_sz));
        HIP_CK(hipMalloc(&d_mu,   ki_sz));
        HIP_CK(hipMalloc(&d_bmu,  ki_sz));
        HIP_CK(hipMalloc(&d_step, ki_sz));
        HIP_CK(hipMalloc(&d_Rprv, ki_sz));
        HIP_CK(hipMalloc(&d_berr, (size_t)kMaxI * sizeof(float)));
    }

    void launch_rtn(uint32_t dt, bool pack_out, const float* wtgt, const float* B,
                    const float* mu, int I, int K) {
        void* out_p = pack_out ? (void*)d_out : nullptr;
        if (dt == lq::ggml::GGML_TYPE_Q8_0) {
            const int nblk = kH * (I / 32);
            rtn_q8_0_kernel<<<(nblk + 255) / 256, 256>>>(
                (const lq::ggml::block_q8_0*)d_orig, (lq::ggml::block_q8_0*)out_p,
                wtgt, B, mu, d_Wq, kH, I, K);
        } else if (dt == lq::ggml::GGML_TYPE_Q6_K) {
            const int nblk = kH * (I / 256);
            rtn_q6_K_kernel<<<(nblk + 7) / 8, 256>>>(
                (const lq::ggml::block_q6_K*)d_orig, (lq::ggml::block_q6_K*)out_p,
                wtgt, B, mu, d_Wq, kH, I, K);
        } else if (dt == lq::ggml::GGML_TYPE_Q5_K) {
            const int nblk = kH * (I / 256);
            rtn_q5_K_kernel<<<(nblk + 7) / 8, 256>>>(
                (const lq::ggml::block_q5_K*)d_orig, (lq::ggml::block_q5_K*)out_p,
                wtgt, B, mu, d_Wq, kH, I, K);
        } else if (dt == lq::ggml::GGML_TYPE_IQ2_XXS) {
            const int nblk = kH * (I / 256);
            rtn_iq2_xxs_kernel<<<(nblk + 7) / 8, 256>>>(
                (const lq::ggml::block_iq2_xxs*)d_orig, (lq::ggml::block_iq2_xxs*)out_p,
                wtgt, B, mu, d_Wq, kH, I, K);
        } else if (dt == lq::ggml::GGML_TYPE_IQ2_XS) {
            const int nblk = kH * (I / 256);
            rtn_iq2_xs_kernel<<<(nblk + 7) / 8, 256>>>(
                (const lq::ggml::block_iq2_xs*)d_orig, (lq::ggml::block_iq2_xs*)out_p,
                wtgt, B, mu, d_Wq, kH, I, K);
        } else if (dt == lq::ggml::GGML_TYPE_IQ2_S) {
            const int nblk = kH * (I / 256);
            rtn_iq2_s_kernel<<<(nblk + 7) / 8, 256>>>(
                (const lq::ggml::block_iq2_s*)d_orig, (lq::ggml::block_iq2_s*)out_p,
                wtgt, B, mu, d_Wq, kH, I, K);
        } else if (dt == lq::ggml::GGML_TYPE_IQ1_S) {
            const int nblk = kH * (I / 256);
            rtn_iq1_s_kernel<<<(nblk + 7) / 8, 256>>>(
                (const lq::ggml::block_iq1_s*)d_orig, (lq::ggml::block_iq1_s*)out_p,
                d_iq1s, wtgt, B, mu, d_Wq, kH, I, K);
        } else {
            std::fprintf(stderr, "Unsupported GGML dtype %u in launch_rtn\n", dt);
            std::exit(1);
        }
    }

    // Dequantizes stock blocks on CPU (OpenMP) into h_W0, uploads to GPU, runs Dual-RTN!
    void upload_orig(uint32_t dt, const uint8_t* raw, size_t nbytes, int I) {
        HIP_CK(hipMemcpy(d_orig, raw, nbytes, hipMemcpyHostToDevice));
        // Zero mu & B -> launch_rtn(pack=false, wtgt=0) Wait: use CPU exact dequant_of for W0!
        auto dq = lq::ggml::dequant_of(dt);
        if (!dq) { std::fprintf(stderr, "No dequant_of for dt=%u\n", dt); std::exit(1); }
        const size_t rb = nbytes / kH;
        std::vector<float> h_w0((size_t)kH * I);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < kH; ++h) {
            dq(raw + (size_t)h * rb, h_w0.data() + (size_t)h * I, I);
        }
        HIP_CK(hipMemcpy(d_W0, h_w0.data(), h_w0.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    void run_dual_loop(uint32_t dt, int I, int K, int iters, bool pack_final) {
        HIP_CK(hipMemset(d_mu,   0, (size_t)K * I * sizeof(float)));
        HIP_CK(hipMemset(d_bmu,  0, (size_t)K * I * sizeof(float)));
        HIP_CK(hipMemset(d_Rprv, 0, (size_t)K * I * sizeof(float)));
        init_f32_kernel<<<(K * I + 255) / 256, 256>>>(d_step, K * I, 1.5f);
        init_f32_kernel<<<(I + 255) / 256, 256>>>(d_berr, I, 1e30f);

        const dim3 gr_proj((I + 31) / 32, K);
        for (int it = 0; it < iters; ++it) {
            launch_rtn(dt, false, d_Wtgt, d_B, d_mu, I, K);
            proj_b_diff_kernel<<<gr_proj, 256>>>(d_B, d_Wq, d_Wtgt, d_R, kH, I);
            dual_update_mu_kernel<<<(I + 255) / 256, 256>>>(
                d_R, d_mu, d_step, d_Rprv, d_berr, d_bmu, I, K, it);
        }
        launch_rtn(dt, pack_final, d_Wtgt, d_B, d_bmu, I, K);
        proj_b_diff_kernel<<<gr_proj, 256>>>(d_B, d_Wq, d_Wtgt, d_R, kH, I);
    }

    double run_stage1(uint32_t dt, int I, const float* h_B, int K, const float* h_svec,
                      int iters, bool norm_preserve, bool pack_final) {
        HIP_CK(hipMemcpy(d_B, h_B, (size_t)K * kH * sizeof(float), hipMemcpyHostToDevice));
        HIP_CK(hipMemcpy(d_svec, h_svec, (size_t)K * sizeof(float), hipMemcpyHostToDevice));
        const dim3 gr_proj((I + 31) / 32, K);
        proj_b_diff_kernel<<<gr_proj, 256>>>(d_B, d_W0, nullptr, d_BW0, kH, I);
        build_stage1_wtgt_kernel<<<I, 256>>>(d_W0, d_B, d_BW0, d_svec, d_Wtgt, kH, I, K,
                                             norm_preserve ? 1 : 0);
        run_dual_loop(dt, I, K, iters, pack_final);

        std::vector<float> h_bw0((size_t)K * I), h_R((size_t)K * I);
        HIP_CK(hipMemcpy(h_bw0.data(), d_BW0, h_bw0.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(h_R.data(),   d_R,   h_R.size() * sizeof(float),   hipMemcpyDeviceToHost));
        double d_norm2 = 0.0, r_norm2 = 0.0;
        for (int r = 0; r < K; ++r) {
            for (int c = 0; c < I; ++c) {
                const double sb = (double)h_svec[r] * (double)h_bw0[(size_t)r * I + c];
                const double rv = (double)h_R[(size_t)r * I + c];
                d_norm2 += sb * sb;
                r_norm2 += rv * rv;
            }
        }
        if (!pack_final) {
            // Stage 2 follows on top of Stage 1's quantized Wq!
            HIP_CK(hipMemcpy(d_W0, d_Wq, (size_t)kH * I * sizeof(float), hipMemcpyDeviceToDevice));
        }
        return std::sqrt(r_norm2) / std::max(1e-12, std::sqrt(d_norm2));
    }

    // Modified Gram-Schmidt QR of U [H=5120, K=32] -> B2 = Q^T [K, H] in FP64
    static void qr_orth_transpose(const float* U, int H, int K, std::vector<float>* B_out) {
        std::vector<double> Q((size_t)K * H, 0.0); // row r = column r of U
        for (int r = 0; r < K; ++r)
            for (int h = 0; h < H; ++h)
                Q[(size_t)r * H + h] = (double)U[(size_t)h * K + r];
        for (int r = 0; r < K; ++r) {
            double* qr = Q.data() + (size_t)r * H;
            for (int p = 0; p < r; ++p) {
                const double* qp = Q.data() + (size_t)p * H;
                double dot = 0.0;
                for (int h = 0; h < H; ++h) dot += qp[h] * qr[h];
                for (int h = 0; h < H; ++h) qr[h] -= dot * qp[h];
            }
            double n2 = 0.0;
            for (int h = 0; h < H; ++h) n2 += qr[h] * qr[h];
            const double inv = (n2 > 1e-30) ? (1.0 / std::sqrt(n2)) : 0.0;
            for (int h = 0; h < H; ++h) qr[h] *= inv;
        }
        B_out->resize((size_t)K * H);
        for (size_t i = 0; i < Q.size(); ++i) (*B_out)[i] = (float)Q[i];
    }

    double run_stage2(uint32_t dt, int I, const float* h_U, const float* h_V, int K,
                      float alpha, int iters) {
        std::vector<float> h_B2;
        qr_orth_transpose(h_U, kH, K, &h_B2);
        HIP_CK(hipMemcpy(d_B, h_B2.data(), (size_t)K * kH * sizeof(float), hipMemcpyHostToDevice));
        HIP_CK(hipMemcpy(d_U, h_U, (size_t)kH * K * sizeof(float), hipMemcpyHostToDevice));
        HIP_CK(hipMemcpy(d_V, h_V, (size_t)K * I * sizeof(float), hipMemcpyHostToDevice));

        build_stage2_wtgt_kernel<<<(kH * I + 255) / 256, 256>>>(d_W0, d_U, d_V, d_dW, d_Wtgt, kH, I, K, alpha);
        const dim3 gr_proj((I + 31) / 32, K);
        proj_b_diff_kernel<<<gr_proj, 256>>>(d_B, d_dW, nullptr, d_BW0, kH, I);
        run_dual_loop(dt, I, K, iters, true);

        std::vector<float> h_bdw((size_t)K * I), h_R((size_t)K * I);
        HIP_CK(hipMemcpy(h_bdw.data(), d_BW0, h_bdw.size() * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CK(hipMemcpy(h_R.data(),   d_R,   h_R.size() * sizeof(float),   hipMemcpyDeviceToHost));
        double d_norm2 = 0.0, r_norm2 = 0.0;
        for (size_t i = 0; i < h_bdw.size(); ++i) {
            d_norm2 += (double)h_bdw[i] * (double)h_bdw[i];
            r_norm2 += (double)h_R[i]   * (double)h_R[i];
        }
        return std::sqrt(r_norm2) / std::max(1e-12, std::sqrt(d_norm2));
    }

    void download_out(uint8_t* dst, size_t nbytes) {
        HIP_CK(hipMemcpy(dst, d_out, nbytes, hipMemcpyDeviceToHost));
    }
};

/* ================================================================== Safetensors Overlay Reader */

struct OverlayLayer {
    int K_B = 0;
    std::vector<float> B;         // [3, 5120]
    std::vector<float> s_attn;    // [3]
    std::vector<float> s_shared;  // [3]
    std::vector<float> s_routed;  // [3]
    std::set<int>      experts;   // 64 expert IDs
    std::vector<float> gate_bias_delta; // [384]
    int K_wob = 0;
    std::vector<float> wob_U, wob_V;    // [5120, 32], [32, 8192]
    int K_sh = 0;
    std::vector<float> sh_U, sh_V;      // [5120, 32], [32, 2304]
};

static float max_vec(const std::vector<float>& v) {
    float m = 0.0f;
    for (float x : v) if (x > m) m = x;
    return m;
}

// Minimal JSON parser strictly for safetensors header {"key":{"dtype":"...","shape":[...],"data_offsets":[a,b]}}
struct StEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
};

static std::unordered_map<std::string, StEntry> parse_safetensors_hdr(const std::string& js) {
    std::unordered_map<std::string, StEntry> out;
    size_t i = 0, n = js.size();
    auto skip_ws = [&]() { while (i < n && (unsigned char)js[i] <= 32) ++i; };
    auto rd_str = [&]() -> std::string {
        skip_ws();
        if (i >= n || js[i] != '"') return "";
        ++i;
        std::string s;
        while (i < n && js[i] != '"') {
            if (js[i] == '\\' && i + 1 < n) { ++i; }
            s.push_back(js[i++]);
        }
        if (i < n) ++i;
        return s;
    };
    auto skip_obj = [&]() {
        int depth = 0;
        do {
            if (js[i] == '"') { (void)rd_str(); continue; }
            if (js[i] == '{' || js[i] == '[') ++depth;
            else if (js[i] == '}' || js[i] == ']') --depth;
            ++i;
        } while (i < n && depth > 0);
    };
    skip_ws();
    if (i < n && js[i] == '{') ++i;
    while (i < n) {
        skip_ws();
        if (i >= n || js[i] == '}') break;
        if (js[i] == ',') { ++i; continue; }
        std::string key = rd_str();
        skip_ws();
        if (i < n && js[i] == ':') ++i;
        skip_ws();
        if (key == "__metadata__") { skip_obj(); continue; }
        StEntry e;
        if (i < n && js[i] == '{') ++i;
        while (i < n && js[i] != '}') {
            skip_ws();
            if (js[i] == ',') { ++i; continue; }
            std::string fk = rd_str();
            skip_ws();
            if (i < n && js[i] == ':') ++i;
            skip_ws();
            if (fk == "dtype") {
                e.dtype = rd_str();
            } else if (fk == "shape" || fk == "data_offsets") {
                if (js[i] == '[') ++i;
                std::vector<int64_t> nums;
                while (i < n && js[i] != ']') {
                    skip_ws();
                    if (js[i] == ',') { ++i; continue; }
                    if (js[i] == ']') break;
                    char* endp = nullptr;
                    long long v = std::strtoll(js.c_str() + i, &endp, 10);
                    nums.push_back((int64_t)v);
                    i = (size_t)(endp - js.c_str());
                }
                if (i < n && js[i] == ']') ++i;
                if (fk == "shape") e.shape = nums;
                else if (nums.size() == 2) { e.off0 = (uint64_t)nums[0]; e.off1 = (uint64_t)nums[1]; }
            } else {
                skip_obj();
            }
        }
        if (i < n && js[i] == '}') ++i;
        out[key] = e;
    }
    return out;
}

static std::map<int, OverlayLayer> load_unbound_overlay(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::perror(path.c_str()); std::exit(1); }
    uint64_t hlen = 0;
    if (std::fread(&hlen, 1, 8, f) != 8) std::exit(1);
    std::string js(hlen, '\0');
    if (std::fread(js.data(), 1, hlen, f) != hlen) std::exit(1);
    const uint64_t base = 8 + hlen;
    auto hdr = parse_safetensors_hdr(js);

    auto read_f32 = [&](const StEntry& e) -> std::vector<float> {
        size_t n = 1;
        for (int64_t d : e.shape) n *= (size_t)d;
        std::vector<float> out(n);
        std::fseek(f, (long)(base + e.off0), SEEK_SET);
        if (e.dtype == "F32") {
            if (std::fread(out.data(), sizeof(float), n, f) != n) std::exit(1);
        } else if (e.dtype == "BF16") {
            std::vector<uint16_t> tmp(n);
            if (std::fread(tmp.data(), sizeof(uint16_t), n, f) != n) std::exit(1);
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = (uint32_t)tmp[i] << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else if (e.dtype == "F16") {
            std::vector<uint16_t> tmp(n);
            if (std::fread(tmp.data(), sizeof(uint16_t), n, f) != n) std::exit(1);
            for (size_t i = 0; i < n; ++i) out[i] = lq::ggml::f16_to_f32(tmp[i]);
        } else {
            std::fprintf(stderr, "Unexpected overlay float dtype %s\n", e.dtype.c_str());
            std::exit(1);
        }
        return out;
    };

    std::map<int, OverlayLayer> layers;
    for (const auto& kv : hdr) {
        const std::string& k = kv.first;
        const StEntry& e = kv.second;
        if (k.size() < 4 || k[0] != 'L') continue;
        size_t dot = k.find('.');
        if (dot == std::string::npos) continue;
        int li = std::atoi(k.substr(1, dot - 1).c_str());
        std::string sub = k.substr(dot + 1);
        auto& L = layers[li];
        if (sub == "B") {
            L.K_B = (int)e.shape[0];
            L.B = read_f32(e);
        } else if (sub == "s_attn") {
            L.s_attn = read_f32(e);
        } else if (sub == "s_shared") {
            L.s_shared = read_f32(e);
        } else if (sub == "s_routed") {
            L.s_routed = read_f32(e);
        } else if (sub == "gate_bias_delta") {
            L.gate_bias_delta = read_f32(e);
        } else if (sub == "wob_U") {
            L.K_wob = (int)e.shape[1];
            L.wob_U = read_f32(e);
        } else if (sub == "wob_V") {
            L.wob_V = read_f32(e);
        } else if (sub == "sh_U" || sub == "U") {
            L.K_sh = (int)e.shape[1];
            L.sh_U = read_f32(e);
        } else if (sub == "sh_V" || sub == "V") {
            L.sh_V = read_f32(e);
        } else if (sub == "experts") {
            size_t n = (size_t)e.shape[0];
            std::fseek(f, (long)(base + e.off0), SEEK_SET);
            if (e.dtype == "I32") {
                std::vector<int32_t> ids(n);
                if (std::fread(ids.data(), 4, n, f) != n) std::exit(1);
                for (int32_t id : ids) L.experts.insert((int)id);
            } else if (e.dtype == "I64") {
                std::vector<int64_t> ids(n);
                if (std::fread(ids.data(), 8, n, f) != n) std::exit(1);
                for (int64_t id : ids) L.experts.insert((int)id);
            } else {
                std::fprintf(stderr, "Unexpected experts dtype %s\n", e.dtype.c_str());
                std::exit(1);
            }
        }
    }
    std::fclose(f);
    return layers;
}

/* ================================================================== GGUF & RAD Directory Maps */

struct GgufLoc {
    std::string shard_path;
    uint32_t    dtype = 0;
    int         nd = 0;
    uint64_t    ne[4] = {1, 1, 1, 1};
    uint64_t    file_off = 0;
};

static uint64_t ggml_row_bytes(uint32_t dt, int64_t ne0) {
    if (dt == 0) return (uint64_t)ne0 * 4; // F32
    return (uint64_t)lq::ggml::ggml_row_size((lq::ggml::ggml_type)dt, ne0);
}

static void index_gguf_shards(const std::vector<std::string>& paths,
                              std::unordered_map<std::string, GgufLoc>* out) {
    for (const auto& sp : paths) {
        int fd = ::open(sp.c_str(), O_RDONLY);
        if (fd < 0) { std::perror(sp.c_str()); std::exit(1); }
        struct stat st{};
        ::fstat(fd, &st);
        const size_t cap = std::min<size_t>((size_t)st.st_size, 64ULL * 1024 * 1024);
        std::vector<uint8_t> buf(cap);
        if (::pread(fd, buf.data(), cap, 0) != (ssize_t)cap) std::exit(1);
        ::close(fd);

        size_t off = 0;
        auto pod = [&](auto* v) { std::memcpy(v, buf.data() + off, sizeof(*v)); off += sizeof(*v); };
        auto rstr = [&]() -> std::string {
            uint64_t n = 0; pod(&n);
            std::string s((const char*)buf.data() + off, (size_t)n);
            off += (size_t)n;
            return s;
        };
        std::function<void(uint32_t)> skip_v = [&](uint32_t t) {
            switch (t) {
                case 0: case 1: case 7: off += 1; break;
                case 2: case 3: off += 2; break;
                case 4: case 5: case 6: off += 4; break;
                case 10: case 11: case 12: off += 8; break;
                case 8: (void)rstr(); break;
                case 9: {
                    uint32_t et = 0; uint64_t n = 0; pod(&et); pod(&n);
                    if (et==0||et==1||et==7) off += n;
                    else if (et==2||et==3) off += 2*n;
                    else if (et==4||et==5||et==6) off += 4*n;
                    else if (et==10||et==11||et==12) off += 8*n;
                    else for (uint64_t k = 0; k < n; ++k) skip_v(et);
                    break;
                }
                default: std::fprintf(stderr, "Unknown GGUF kv type %u\n", t); std::exit(1);
            }
        };

        uint32_t magic = 0, ver = 0; uint64_t nt = 0, nkv = 0;
        pod(&magic); pod(&ver); pod(&nt); pod(&nkv);
        uint64_t align = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rstr();
            uint32_t vt = 0; pod(&vt);
            if (k == "general.alignment" && vt == 4) {
                uint32_t a = 0; pod(&a); align = a;
            } else {
                skip_v(vt);
            }
        }
        std::vector<std::pair<std::string, GgufLoc>> tmp;
        tmp.reserve((size_t)nt);
        for (uint64_t i = 0; i < nt; ++i) {
            std::string nm = rstr();
            GgufLoc loc;
            loc.shard_path = sp;
            uint32_t nd = 0; pod(&nd);
            loc.nd = (int)nd;
            for (uint32_t d = 0; d < nd; ++d) pod(&loc.ne[d]);
            pod(&loc.dtype);
            pod(&loc.file_off);
            tmp.emplace_back(std::move(nm), loc);
        }
        const uint64_t data_base = (off + align - 1) & ~(align - 1);
        for (auto& kv : tmp) {
            kv.second.file_off += data_base;
            (*out)[kv.first] = kv.second;
        }
    }
}

struct RadLoc {
    RadEncoding enc{};
    uint32_t    rank = 0;
    int64_t     shape[RAD_MAX_RANK] = {};
    std::vector<RadFilePlane> planes;
};

static void index_rad_file(const std::string& rad_path,
                           std::unordered_map<std::string, RadLoc>* out) {
    int fd = ::open(rad_path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror(rad_path.c_str()); std::exit(1); }
    RadFileHeader hdr{};
    if (::pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) std::exit(1);
    if (hdr.magic != RAD_MAGIC || hdr.version != RAD_FORMAT_VER) {
        std::fprintf(stderr, "Invalid .rad header magic/version\n");
        std::exit(1);
    }
    std::vector<char> strs(hdr.str_bytes);
    std::vector<RadFileEntry> dir(hdr.dir_count);
    std::vector<RadFilePlane> pls(hdr.plane_count);
    std::vector<RadEncoding>  encs(hdr.enc_count);
    if (::pread(fd, strs.data(), strs.size(), (off_t)hdr.str_off) != (ssize_t)strs.size()) std::exit(1);
    if (::pread(fd, dir.data(), dir.size() * sizeof(RadFileEntry), (off_t)hdr.dir_off) !=
        (ssize_t)(dir.size() * sizeof(RadFileEntry))) std::exit(1);
    if (::pread(fd, pls.data(), pls.size() * sizeof(RadFilePlane), (off_t)hdr.plane_off) !=
        (ssize_t)(pls.size() * sizeof(RadFilePlane))) std::exit(1);
    if (::pread(fd, encs.data(), encs.size() * sizeof(RadEncoding), (off_t)hdr.enc_off) !=
        (ssize_t)(encs.size() * sizeof(RadEncoding))) std::exit(1);
    ::close(fd);

    for (const auto& e : dir) {
        std::string nm(strs.data() + e.name);
        RadLoc loc;
        loc.enc = encs[e.enc];
        loc.rank = e.rank;
        for (uint32_t d = 0; d < e.rank; ++d) loc.shape[d] = e.shape[d];
        loc.planes.assign(pls.begin() + e.plane_first, pls.begin() + e.plane_first + e.n_planes);
        (*out)[nm] = std::move(loc);
    }
}

// Unpack a 2D GGML block matrix [rows, cols] into RadLoc plane buffers in memory!
static void unpack_ggml_to_rad_planes(uint32_t ggml_dt, const uint8_t* raw, int64_t rows, int64_t cols,
                                      const RadLoc& rloc, std::vector<std::vector<uint8_t>>* out_planes) {
    out_planes->resize(rloc.planes.size());
    for (size_t p = 0; p < rloc.planes.size(); ++p)
        (*out_planes)[p].assign((size_t)rloc.planes[p].bytes, 0);

    if (ggml_dt == 0) { // F32 1D/2D
        if (rloc.planes.size() != 1 || rloc.planes[0].bytes != (uint64_t)(rows * cols * 4)) {
            std::fprintf(stderr, "F32 plane size mismatch\n");
            std::exit(1);
        }
        std::memcpy((*out_planes)[0].data(), raw, (size_t)(rows * cols * 4));
        return;
    }

    const lq::ggml::PlaneKind* pk = lq::ggml::plane_kind(ggml_dt);
    if (!pk) { std::fprintf(stderr, "No PlaneKind for dt=%u\n", ggml_dt); std::exit(1); }
    const uint64_t rb = ggml_row_bytes(ggml_dt, cols);
    const int64_t nb = cols / pk->block;

    // Identify per-row planes vs shared TABLE / per-tensor [*x*] planes!
    std::vector<size_t> row_stride(rloc.planes.size(), 0);
    for (size_t p = 0; p < rloc.planes.size(); ++p) {
        const auto& pl = rloc.enc.plane[p];
        if (pl.kind == RAD_PLANE_TABLE) continue;
        if (pl.block[0] == 0) continue; // per-tensor [*x*] or per-column [*x1] plane
        if (rloc.planes[p].bytes % (uint64_t)rows != 0) {
            std::fprintf(stderr, "Plane %zu bytes %llu not divisible by rows %lld\n",
                         p, (unsigned long long)rloc.planes[p].bytes, (long long)rows);
            std::exit(1);
        }
        row_stride[p] = (size_t)(rloc.planes[p].bytes / (uint64_t)rows);
    }

    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* ptrs[RAD_ENC_MAX_PLANES] = {};
        for (size_t p = 0; p < rloc.planes.size(); ++p) {
            if (row_stride[p] > 0) ptrs[p] = (*out_planes)[p].data() + (size_t)r * row_stride[p];
        }
        pk->unpack(raw + (size_t)r * rb, nb, ptrs);
    }
    void* shared[RAD_ENC_MAX_PLANES] = {};
    for (size_t p = 0; p < rloc.planes.size(); ++p) shared[p] = (*out_planes)[p].data();
    lq::ggml::write_shared(pk->type, rloc.enc, shared);
}

static void pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t rem = n;
    while (rem > 0) {
        ssize_t r = ::pread(fd, p, rem, (off_t)off);
        if (r <= 0) { std::perror("pread_exact"); std::exit(1); }
        p += r; off += (uint64_t)r; rem -= (size_t)r;
    }
}

static void pwrite_exact(int fd, const void* src, size_t n, uint64_t off) {
    const uint8_t* p = (const uint8_t*)src;
    size_t rem = n;
    while (rem > 0) {
        ssize_t w = ::pwrite(fd, p, rem, (off_t)off);
        if (w <= 0) { std::perror("pwrite_exact"); std::exit(1); }
        p += w; off += (uint64_t)w; rem -= (size_t)w;
    }
}

static bool file_exists_sized(const std::string& p, size_t expected_bytes) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && (size_t)st.st_size == expected_bytes;
}

static bool file_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && st.st_size > 0;
}

static void read_or_save_stock(const std::string& bpath_primary,
                               const std::string& bpath_secondary,
                               const GgufLoc& gloc, uint64_t sub_off, size_t nbytes,
                               std::vector<uint8_t>* out, bool save_if_missing) {
    out->resize(nbytes);
    if (!bpath_primary.empty() && file_exists_sized(bpath_primary, nbytes)) {
        int fd = ::open(bpath_primary.c_str(), O_RDONLY);
        pread_exact(fd, out->data(), nbytes, 0);
        ::close(fd);
        return;
    }
    if (!bpath_secondary.empty() && file_exists_sized(bpath_secondary, nbytes)) {
        int fd = ::open(bpath_secondary.c_str(), O_RDONLY);
        pread_exact(fd, out->data(), nbytes, 0);
        ::close(fd);
        return;
    }
    int fd = ::open(gloc.shard_path.c_str(), O_RDONLY);
    pread_exact(fd, out->data(), nbytes, gloc.file_off + sub_off);
    ::close(fd);
    if (save_if_missing && !bpath_secondary.empty()) {
        std::string tmp_p = bpath_secondary + ".tmp";
        int bfd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (bfd < 0) { std::perror(tmp_p.c_str()); std::exit(1); }
        pwrite_exact(bfd, out->data(), nbytes, 0);
        ::close(bfd);
        if (::rename(tmp_p.c_str(), bpath_secondary.c_str()) != 0) {
            std::perror("rename backup");
            std::exit(1);
        }
    }
}

static void write_gguf_and_rads(const GgufLoc& gloc, uint64_t sub_off,
                                const std::string& rad_name,
                                const std::vector<std::unordered_map<std::string, RadLoc>>& rad_maps,
                                const std::vector<int>& rad_fds,
                                std::unordered_map<std::string, int>& gguf_fds,
                                uint32_t dt, const uint8_t* raw, int64_t rows, int64_t cols,
                                size_t nbytes) {
    int gfd = -1;
    auto it = gguf_fds.find(gloc.shard_path);
    if (it == gguf_fds.end()) {
        gfd = ::open(gloc.shard_path.c_str(), O_RDWR);
        if (gfd < 0) { std::perror(gloc.shard_path.c_str()); std::exit(1); }
        gguf_fds[gloc.shard_path] = gfd;
    } else {
        gfd = it->second;
    }
    pwrite_exact(gfd, raw, nbytes, gloc.file_off + sub_off);

    std::vector<std::vector<uint8_t>> planes;
    unpack_ggml_to_rad_planes(dt, raw, rows, cols, rad_maps[0].at(rad_name), &planes);
    for (size_t ri = 0; ri < rad_fds.size(); ++ri) {
        const RadLoc& rloc = rad_maps[ri].at(rad_name);
        for (size_t p = 0; p < rloc.planes.size(); ++p) {
            pwrite_exact(rad_fds[ri], planes[p].data(), planes[p].size(), rloc.planes[p].offset);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string overlay_path, piecrust_bdir, unbound_bdir;
    std::vector<std::string> rad_paths, gguf_paths;
    bool dry_run = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--overlay" && i + 1 < argc) overlay_path = argv[++i];
        else if (a == "--piecrust-backup" && i + 1 < argc) piecrust_bdir = argv[++i];
        else if (a == "--unbound-backup" && i + 1 < argc) unbound_bdir = argv[++i];
        else if (a == "--rad" && i + 1 < argc) rad_paths.push_back(argv[++i]);
        else if (a == "--gguf" && i + 1 < argc) gguf_paths.push_back(argv[++i]);
        else if (a == "--dry-run") dry_run = true;
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (overlay_path.empty() || rad_paths.empty() || gguf_paths.empty() || unbound_bdir.empty()) {
        std::fprintf(stderr, "Usage: patch_unbound_ds41 --overlay <.safetensors> --piecrust-backup <dir> --unbound-backup <dir> --rad <.rad> [--rad <.rad2>] --gguf <shard2> [--gguf ...] [--dry-run]\n");
        return 1;
    }
    ::mkdir(unbound_bdir.c_str(), 0755);

    const auto t0 = std::chrono::steady_clock::now();
    auto ov_layers = load_unbound_overlay(overlay_path);
    std::printf("[unbound] Loaded %zu layer specs from %s\n", ov_layers.size(), overlay_path.c_str());

    std::unordered_map<std::string, GgufLoc> gguf_map;
    index_gguf_shards(gguf_paths, &gguf_map);
    std::vector<std::unordered_map<std::string, RadLoc>> rad_maps(rad_paths.size());
    for (size_t ri = 0; ri < rad_paths.size(); ++ri) {
        index_rad_file(rad_paths[ri], &rad_maps[ri]);
        std::printf("[unbound] Indexed .rad[%zu] %s: %zu entries\n", ri, rad_paths[ri].c_str(), rad_maps[ri].size());
    }
    const auto& rad_map = rad_maps[0];
    std::printf("[unbound] Indexed %zu GGUF tensors across %zu shards\n",
                gguf_map.size(), gguf_paths.size());

    GpuSolver gpu;
    gpu.init();

    // =========================================================================
    // STEP 0: Strict Bit-Exact .rad Plane & GPU Round-Trip Self-Tests!
    // =========================================================================
    {
        std::set<uint32_t> tested_dt;
        std::vector<int> rad_ros;
        for (const auto& rp : rad_paths) {
            int rfd = ::open(rp.c_str(), O_RDONLY);
            if (rfd < 0) { std::perror(rp.c_str()); return 1; }
            rad_ros.push_back(rfd);
        }
        // Test untouched tensors across all relevant dtypes:
        // - exp_probs_b.bias on L03 (F32)
        // - ffn_down_shexp on L03..L09 (Q8_0 / Q6_K / Q5_K, untouched by Piecrust since Piecrust started at L10 for shexp!)
        // - attn_output_b on L35 (untouched by Piecrust since Piecrust stopped at L31 for attn_output_b!)
        // - ffn_down_exps.{383} on L00..L39 (untouched by Piecrust!)
        auto test_one = [&](const std::string& gname, const std::string& rname, uint64_t sub_off,
                            int64_t rows, int64_t cols) {
            auto git = gguf_map.find(gname);
            auto rit = rad_map.find(rname);
            if (git == gguf_map.end() || rit == rad_map.end()) return;
            const uint32_t dt = git->second.dtype;
            if (tested_dt.count(dt)) return;

            const size_t nbytes = (size_t)rows * (size_t)ggml_row_bytes(dt, cols);
            std::vector<uint8_t> raw(nbytes);
            int gfd = ::open(git->second.shard_path.c_str(), O_RDONLY);
            pread_exact(gfd, raw.data(), nbytes, git->second.file_off + sub_off);
            ::close(gfd);

            // (A) Verify .rad plane unpacking is 100% BYTE-IDENTICAL to ALL target .rad containers!
            std::vector<std::vector<uint8_t>> planes;
            unpack_ggml_to_rad_planes(dt, raw.data(), rows, cols, rit->second, &planes);
            for (size_t ri = 0; ri < rad_ros.size(); ++ri) {
                const auto& rloc_i = rad_maps[ri].at(rname);
                for (size_t p = 0; p < planes.size(); ++p) {
                    std::vector<uint8_t> existing(planes[p].size());
                    pread_exact(rad_ros[ri], existing.data(), existing.size(), rloc_i.planes[p].offset);
                    if (std::memcmp(existing.data(), planes[p].data(), existing.size()) != 0) {
                        std::fprintf(stderr, "FATAL SELF-TEST FAIL: .rad[%zu] plane %zu mismatch on %s (dt=%u)!\n",
                                     ri, p, rname.c_str(), dt);
                        std::exit(1);
                    }
                }
            }

            // (B) Verify GPU fixed-scale lattice projector round-trips stock weights with 0 error
            //     AND bit-packs perturbed codewords 100% identically to CPU lq::ggml::dequant_of(dt)!
            if (dt != 0 && rows == kH) {
                gpu.upload_orig(dt, raw.data(), nbytes, (int)cols);
                std::vector<float> zero_B(3 * kH, 0.0f), zero_mu((size_t)3 * cols, 0.0f);
                HIP_CK(hipMemcpy(gpu.d_B,  zero_B.data(),  zero_B.size() * sizeof(float),  hipMemcpyHostToDevice));
                HIP_CK(hipMemcpy(gpu.d_mu, zero_mu.data(), zero_mu.size() * sizeof(float), hipMemcpyHostToDevice));
                gpu.launch_rtn(dt, true, gpu.d_W0, gpu.d_B, gpu.d_mu, (int)cols, 3);
                std::vector<uint8_t> repacked(nbytes);
                gpu.download_out(repacked.data(), nbytes);

                auto dq = lq::ggml::dequant_of(dt);
                const size_t rb = nbytes / kH;
                double max_diff = 0.0;
                std::vector<float> w_a((size_t)cols), w_b((size_t)cols);
                for (int h = 0; h < kH; h += 17) {
                    dq(raw.data() + (size_t)h * rb, w_a.data(), cols);
                    dq(repacked.data() + (size_t)h * rb, w_b.data(), cols);
                    for (int64_t c = 0; c < cols; ++c)
                        max_diff = std::max(max_diff, (double)std::fabs(w_a[c] - w_b[c]));
                }
                if (max_diff > 1e-6) {
                    std::fprintf(stderr, "FATAL SELF-TEST FAIL: GPU RTN round-trip max_diff=%g on %s (dt=%u)\n",
                                 max_diff, rname.c_str(), dt);
                    std::exit(1);
                }

                // Perturbed codeword test: shift B & mu so codewords/signs/high-bits actively flip,
                // then assert CPU dequant(repacked_perturbed) == GPU d_Wq across rows!
                std::vector<float> p_B(3 * kH), p_mu((size_t)3 * cols);
                for (size_t i = 0; i < p_B.size(); ++i)  p_B[i]  = 0.50f * std::sin((float)(i * 17 + 3));
                for (size_t i = 0; i < p_mu.size(); ++i) p_mu[i] = 0.50f * std::cos((float)(i * 31 + 7));
                HIP_CK(hipMemcpy(gpu.d_B,  p_B.data(),  p_B.size() * sizeof(float),  hipMemcpyHostToDevice));
                HIP_CK(hipMemcpy(gpu.d_mu, p_mu.data(), p_mu.size() * sizeof(float), hipMemcpyHostToDevice));
                gpu.launch_rtn(dt, true, gpu.d_W0, gpu.d_B, gpu.d_mu, (int)cols, 3);
                std::vector<uint8_t> repacked_p(nbytes);
                gpu.download_out(repacked_p.data(), nbytes);
                std::vector<float> gpu_wq((size_t)kH * cols);
                HIP_CK(hipMemcpy(gpu_wq.data(), gpu.d_Wq, gpu_wq.size() * sizeof(float), hipMemcpyDeviceToHost));

                size_t changed_bytes = 0;
                for (size_t i = 0; i < nbytes; ++i) changed_bytes += (repacked_p[i] != raw[i]);
                double max_pdiff = 0.0;
                for (int h = 0; h < kH; h += 13) {
                    dq(repacked_p.data() + (size_t)h * rb, w_b.data(), cols);
                    const float* gw = gpu_wq.data() + (size_t)h * cols;
                    for (int64_t c = 0; c < cols; ++c)
                        max_pdiff = std::max(max_pdiff, (double)std::fabs(w_b[c] - gw[c]));
                }
                if (max_pdiff > 1e-6 || changed_bytes == 0) {
                    std::fprintf(stderr, "FATAL SELF-TEST FAIL: GPU perturbed pack mismatch max_pdiff=%g changed=%zu on %s (dt=%u)\n",
                                 max_pdiff, changed_bytes, rname.c_str(), dt);
                    std::exit(1);
                }
            }
            tested_dt.insert(dt);
            std::printf("[self-test PASS] dt=%2u  %-36s (.rad memcmp == 0, GPU round-trip == 0)\n",
                        dt, rname.c_str());
        };

        test_one("blk.3.exp_probs_b.bias", "blk.3.glm_router.correction", 0, 1, 384);
        for (int l = 3; l < 40; ++l) {
            std::string pb1 = piecrust_bdir + "/blk." + std::to_string(l) + ".ffn_down_shexp.weight.orig.bin";
            if (!file_exists(pb1)) {
                auto it = gguf_map.find("blk." + std::to_string(l) + ".ffn_down_shexp.weight");
                if (it != gguf_map.end())
                    test_one(it->first, it->first, 0, kH, (int64_t)it->second.ne[0]);
            }
            std::string pb2 = piecrust_bdir + "/blk." + std::to_string(l) + ".attn_output_b.weight.orig.bin";
            if (!file_exists(pb2)) {
                auto it = gguf_map.find("blk." + std::to_string(l) + ".attn_output_b.weight");
                if (it != gguf_map.end())
                    test_one(it->first, it->first, 0, kH, (int64_t)it->second.ne[0]);
            }
            auto eit = gguf_map.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
            if (eit != gguf_map.end()) {
                const int64_t cols = (int64_t)eit->second.ne[0];
                const uint64_t exp_bytes = (uint64_t)kH * ggml_row_bytes(eit->second.dtype, cols);
                test_one(eit->first, "blk." + std::to_string(l) + ".ffn_down_exps.383.weight",
                         383ULL * exp_bytes, kH, cols);
            }
        }
        for (int rfd : rad_ros) ::close(rfd);
    }

    if (dry_run) {
        std::printf("[unbound] --dry-run complete: all self-tests and container mappings verified!\n");
        return 0;
    }

    std::vector<int> rad_fds;
    for (const auto& rp : rad_paths) {
        int rfd = ::open(rp.c_str(), O_RDWR);
        if (rfd < 0) { std::perror(rp.c_str()); return 1; }
        rad_fds.push_back(rfd);
    }
    std::unordered_map<std::string, int> gguf_fds;

    // =========================================================================
    // STEP 1: Restore ALL 62 Piecrust-patched tensors to 100% Stock Unsloth!
    // =========================================================================
    int restored_piecrust = 0;
    for (int l = 0; l < 40; ++l) {
        for (const char* suf : {"attn_output_b.weight", "ffn_down_shexp.weight"}) {
            std::string tname = "blk." + std::to_string(l) + "." + suf;
            std::string bpath = piecrust_bdir + "/" + tname + ".orig.bin";
            if (!file_exists(bpath)) continue;
            const auto& gloc = gguf_map.at(tname);
            const int64_t cols = (int64_t)gloc.ne[0];
            const size_t nbytes = (size_t)kH * (size_t)ggml_row_bytes(gloc.dtype, cols);
            std::vector<uint8_t> orig(nbytes);
            int bfd = ::open(bpath.c_str(), O_RDONLY);
            pread_exact(bfd, orig.data(), nbytes, 0);
            ::close(bfd);
            write_gguf_and_rads(gloc, 0, tname, rad_maps, rad_fds, gguf_fds, gloc.dtype, orig.data(), kH, cols, nbytes);
            ++restored_piecrust;
        }
    }
    std::printf("[unbound] Restored %d Piecrust-modified tensors to 100%% stock Unsloth in GGUF + .rad\n",
                restored_piecrust);

    // =========================================================================
    // STEP 2: Apply DeepSeek-V4.1-Flash-1214 Unbound (v2) across L07..L38!
    // =========================================================================
    double max_u_attn = 0.0, max_u_sh = 0.0, max_u_rt = 0.0;
    int cnt_gbias = 0, cnt_attn = 0, cnt_sh = 0, cnt_rt = 0;

    for (const auto& kv : ov_layers) {
        const int li = kv.first;
        const OverlayLayer& L = kv.second;
        const auto tl0 = std::chrono::steady_clock::now();

        // 2A. Router gate bias delta
        if (!L.gate_bias_delta.empty()) {
            std::string gname = "blk." + std::to_string(li) + ".exp_probs_b.bias";
            std::string rname = "blk." + std::to_string(li) + ".glm_router.correction";
            const auto& gloc = gguf_map.at(gname);
            std::vector<uint8_t> raw;
            read_or_save_stock("", unbound_bdir + "/" + gname + ".orig.bin", gloc, 0, 384 * 4, &raw, true);
            float* w = (float*)raw.data();
            for (int j = 0; j < 384; ++j) w[j] += L.gate_bias_delta[j];
            write_gguf_and_rads(gloc, 0, rname, rad_maps, rad_fds, gguf_fds, 0, raw.data(), 1, 384, 384 * 4);
            ++cnt_gbias;
        }

        // 2B. Attention wo_b (blk.L.attn_output_b.weight)
        const bool do_attn_s1 = (L.K_B > 0 && max_vec(L.s_attn) > 0.0f);
        const bool do_attn_s2 = (L.K_wob > 0 && !L.wob_U.empty() && !L.wob_V.empty());
        double u_a1 = 0.0, u_a2 = 0.0;
        if (do_attn_s1 || do_attn_s2) {
            std::string tname = "blk." + std::to_string(li) + ".attn_output_b.weight";
            const auto& gloc = gguf_map.at(tname);
            const int I = (int)gloc.ne[0];
            const size_t nbytes = (size_t)kH * (size_t)ggml_row_bytes(gloc.dtype, I);
            std::vector<uint8_t> orig;
            read_or_save_stock(piecrust_bdir + "/" + tname + ".orig.bin",
                               unbound_bdir + "/" + tname + ".orig.bin",
                               gloc, 0, nbytes, &orig, true);
            gpu.upload_orig(gloc.dtype, orig.data(), nbytes, I);
            if (do_attn_s1) {
                u_a1 = gpu.run_stage1(gloc.dtype, I, L.B.data(), L.K_B, L.s_attn.data(),
                                      24, true, !do_attn_s2);
                max_u_attn = std::max(max_u_attn, u_a1);
            }
            if (do_attn_s2) {
                u_a2 = gpu.run_stage2(gloc.dtype, I, L.wob_U.data(), L.wob_V.data(), L.K_wob,
                                      1.0f, 16);
                max_u_attn = std::max(max_u_attn, u_a2);
            }
            std::vector<uint8_t> patched(nbytes);
            gpu.download_out(patched.data(), nbytes);
            write_gguf_and_rads(gloc, 0, tname, rad_maps, rad_fds, gguf_fds, gloc.dtype, patched.data(), kH, I, nbytes);
            ++cnt_attn;
        }

        // 2C. Shared expert w2 (blk.L.ffn_down_shexp.weight)
        const bool do_sh_s1 = (L.K_B > 0 && max_vec(L.s_shared) > 0.0f);
        const bool do_sh_s2 = (L.K_sh > 0 && !L.sh_U.empty() && !L.sh_V.empty());
        double u_s1 = 0.0, u_s2 = 0.0;
        if (do_sh_s1 || do_sh_s2) {
            std::string tname = "blk." + std::to_string(li) + ".ffn_down_shexp.weight";
            const auto& gloc = gguf_map.at(tname);
            const int I = (int)gloc.ne[0];
            const size_t nbytes = (size_t)kH * (size_t)ggml_row_bytes(gloc.dtype, I);
            std::vector<uint8_t> orig;
            read_or_save_stock(piecrust_bdir + "/" + tname + ".orig.bin",
                               unbound_bdir + "/" + tname + ".orig.bin",
                               gloc, 0, nbytes, &orig, true);
            gpu.upload_orig(gloc.dtype, orig.data(), nbytes, I);
            if (do_sh_s1) {
                u_s1 = gpu.run_stage1(gloc.dtype, I, L.B.data(), L.K_B, L.s_shared.data(),
                                      24, true, !do_sh_s2);
                max_u_sh = std::max(max_u_sh, u_s1);
            }
            if (do_sh_s2) {
                u_s2 = gpu.run_stage2(gloc.dtype, I, L.sh_U.data(), L.sh_V.data(), L.K_sh,
                                      1.0f, 16);
                max_u_sh = std::max(max_u_sh, u_s2);
            }
            std::vector<uint8_t> patched(nbytes);
            gpu.download_out(patched.data(), nbytes);
            write_gguf_and_rads(gloc, 0, tname, rad_maps, rad_fds, gguf_fds, gloc.dtype, patched.data(), kH, I, nbytes);
            ++cnt_sh;
        }

        // 2D. Routed experts w2 (64 selected experts in L.experts)
        double layer_max_rt = 0.0;
        int layer_rt_cnt = 0;
        if (L.K_B > 0 && max_vec(L.s_routed) > 0.0f && !L.experts.empty()) {
            std::string gname = "blk." + std::to_string(li) + ".ffn_down_exps.weight";
            const auto& gloc = gguf_map.at(gname);
            const int I = (int)gloc.ne[0];
            const size_t exp_bytes = (size_t)kH * (size_t)ggml_row_bytes(gloc.dtype, I);
            for (int ei : L.experts) {
                std::string rname = "blk." + std::to_string(li) + ".ffn_down_exps." + std::to_string(ei) + ".weight";
                std::vector<uint8_t> orig;
                read_or_save_stock("", unbound_bdir + "/" + rname + ".orig.bin",
                                   gloc, (uint64_t)ei * exp_bytes, exp_bytes, &orig, true);
                gpu.upload_orig(gloc.dtype, orig.data(), exp_bytes, I);
                double u_r = gpu.run_stage1(gloc.dtype, I, L.B.data(), L.K_B, L.s_routed.data(),
                                            32, true, true);
                layer_max_rt = std::max(layer_max_rt, u_r);
                max_u_rt = std::max(max_u_rt, u_r);
                std::vector<uint8_t> patched(exp_bytes);
                gpu.download_out(patched.data(), exp_bytes);
                write_gguf_and_rads(gloc, (uint64_t)ei * exp_bytes, rname, rad_maps, rad_fds, gguf_fds,
                                    gloc.dtype, patched.data(), kH, I, exp_bytes);
                ++cnt_rt;
                ++layer_rt_cnt;
            }
        }

        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        std::printf("  [L%02d] %5.2fs  attn_u=(%.4f,%.4f)  sh_u=(%.4f,%.4f)  routed(%2d)_max_u=%.4f\n",
                    li, dt_s, u_a1, u_a2, u_s1, u_s2, layer_rt_cnt, layer_max_rt);
        std::fflush(stdout);
    }

    for (auto& kv : gguf_fds) { ::fsync(kv.second); ::close(kv.second); }
    for (int rfd : rad_fds) { ::fsync(rfd); ::close(rfd); }

    const double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n[unbound DONE in %.1fs] gbias=%d, attn=%d, shared=%d, routed=%d (total=%d) | max_undone: attn=%.5f shared=%.5f routed=%.5f\n",
                tot_s, cnt_gbias, cnt_attn, cnt_sh, cnt_rt,
                cnt_gbias + cnt_attn + cnt_sh + cnt_rt,
                max_u_attn, max_u_sh, max_u_rt);
    return 0;
}
