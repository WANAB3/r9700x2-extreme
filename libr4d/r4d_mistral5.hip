// r4d_mistral5.hip -- RDNA4 (gfx1201) kernels for Mistral 5 Nano (NemoChonk-95B-A7B).
//
// Ops implemented here:
//   1. mistral5_wide_read_norm          3-stream sigmoid read + RMSNorm (+ optional dual & FWHT128 i8g)
//   2. mistral5_wide_write              3-stream init broadcast or retention + write update
//   2b. mistral5_wide_write_read_norm   fused (+ optional add) + wide_write + next wide_read_norm
//   2c. mistral5_ar_wide_write_read_norm fused 2-rank exact P2P all-reduce (+ optional add) + wide_write + wide_read_norm
//   3. mistral5_relu_sqr_clamp          clamped ReLU^2 + optional fused MXFP8(g32 ue8m0) or FWHT128 i8g
//   4. mistral5_gdp_decode              fused conv1d(k=4)+SiLU+L2norm+anchor/replay+r=3 GDP+silu(z)+RMSNorm(64)+optional FWHT128 i8g
//   5. mistral5_gdp_prefill             3-pass multi-WG barrier-free Infinity-Cache GDP prefill (+ optional FWHT128 i8g)
//   6. mistral5_kv_store                NoPE BF16 KV scatter into paged RAD_KV_FULL cache
//   7. mistral5_dsa_index_store         LayerNorm(eps=1e-6) + paged BF16 scatter into kv_idx
//   8. mistral5_dsa_score_topk          4-head ReLU Lightning Indexer score (16-query BF16 WMMA prefill) + 4-pass radix top-k
//   9. mistral5_mqa_sparse_h256         NoPE sparse/dense MQA (n_kv_head=1, head_dim=256) with split-KV, BF16 WMMA prefill, & FWHT128 i8g
//
// All kernels strictly use 1D flattened blockIdx.x (avoiding gfx1201 TTMP7 blockIdx.y hazard)
// and keep early exits inside *_run helpers so r4dchain wait/done execute uniformly on all blocks.

#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_hc.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_plugin.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

#define M5_CH_EMIT(chain, ...)                                                                     \
    ((chain) ? [&] { using CH = r4dchain; return R4D_EMIT(__VA_ARGS__); }()                        \
             : [&] { using CH = R4dUnchained; return R4D_EMIT(__VA_ARGS__); }())

inline bool m5_chain(const RadArgs* a, long rows) {
    return r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(rows);
}

typedef __bf16 m5_v8bf __attribute__((ext_vector_type(8)));
typedef float  m5_v8f  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ m5_v8f m5_wmma_bf16(uint4 a, uint4 b, m5_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(m5_v8bf, a), __builtin_bit_cast(m5_v8bf, b), c);
}

__device__ __forceinline__ float m5_xor16(float v) {
    const int x = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
}

__device__ __forceinline__ void m5_wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ uint16_t m5_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float m5_bf(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ float m5_ld_w(const void* p, long idx, int is_bf16) {
    return is_bf16 ? m5_bf(((const uint16_t*)p)[idx]) : ((const float*)p)[idx];
}
__device__ __forceinline__ float m5_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_silu(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float m5_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}
__device__ __forceinline__ float m5_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t bits = __float_as_uint(raw);
    uint32_t e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

inline long m5_row_ld(const RadTensor* t, long cols) {
    if (!t) return cols;
    if (t->rank >= 2) return (long)t->stride[t->rank - 2];
    return cols;
}

/* Rotate & symmetric int8 quantise a staged bf16 row of length n (multiple of grp = 128 or 256).
 * Bit-identical to had_quant_act_i8g (r4d_quant_act_fp8.hip). */
template <uint32_t THR>
__device__ __forceinline__ void m5_row_had_i8g(const uint16_t* row, int8_t* __restrict__ q,
                                               float* __restrict__ s, uint32_t n, uint32_t grp) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    if (grp == 128u) {
        q8_row_had_i8g<THR>(row, (signed char*)q, s, n);
        return;
    }
    const uint32_t nkb = n / 256u;
    for (uint32_t kb = wave; kb < nkb; kb += THR / 32u) {
        float v0[4], v1[4];
        const uint32_t c0 = (kb * 2u) * 128u + lane * 4u;
        const uint32_t c1 = (kb * 2u + 1u) * 128u + lane * 4u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[j] = m5_bf(row[c0 + j]);
            v1[j] = m5_bf(row[c1 + j]);
        }
        r4d_fwht_wave<128>(v0, (int)lane);
        r4d_fwht_wave<128>(v1, (int)lane);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            m = fmaxf(m, fabsf(v0[j]));
            m = fmaxf(m, fabsf(v1[j]));
        }
        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) s[kb] = sc;
        *(uint32_t*)(q + c0) = q8_pack4<true>(v0[0], v0[1], v0[2], v0[3], inv);
        *(uint32_t*)(q + c1) = q8_pack4<true>(v1[0], v1[1], v1[2], v1[3], inv);
    }
}

__device__ __forceinline__ void m5_wave_had128(const uint16_t* row128, int lane,
                                               int8_t* __restrict__ oq, float* __restrict__ os) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = m5_bf(row128[lane * 4 + j]);
    r4d_fwht_wave<128>(v, lane);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    if (lane == 0) *os = sc;
    *(uint32_t*)(oq + lane * 4) = q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
}

/* ================================================================== 1. mistral5_wide_read_norm */

struct M5WideReadArgs {
    const uint16_t* streams;
    long st_row, st_s;
    const float* wr1;
    const void* wn1;
    int wn1_bf16;
    const float* wr2;
    const void* wn2;
    int wn2_bf16;
    uint16_t* out1;  long o1_ld;
    int8_t*   oq1;   long oq1_ld;
    float*    os1;   long os1_ld;
    uint16_t* out2;  long o2_ld;
    int8_t*   oq2;   long oq2_ld;
    float*    os2;   long os2_ld;
    int M, n, dual, rot_i8, grp;
    float eps;
};

template <int DUAL, int ROT>
__device__ __forceinline__ void m5_wide_read_run(const M5WideReadArgs& a) {
    const int m = (int)blockIdx.x;
    if (m >= a.M) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    extern __shared__ uint8_t smem[];
    float* wsum = (float*)smem;
    uint16_t* lds_row = (uint16_t*)(smem + 64);

    const float r10 = m5_sigmoid(a.wr1[0]);
    const float r11 = m5_sigmoid(a.wr1[1]);
    const float r12 = m5_sigmoid(a.wr1[2]);
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
    if constexpr (DUAL) {
        r20 = m5_sigmoid(a.wr2[0]);
        r21 = m5_sigmoid(a.wr2[1]);
        r22 = m5_sigmoid(a.wr2[2]);
    }

    const uint16_t* s0 = a.streams + (long)m * a.st_row;
    const uint16_t* s1 = s0 + a.st_s;
    const uint16_t* s2 = s0 + 2 * a.st_s;

    float reg1[16], reg2[16];
    float ss1 = 0.0f, ss2 = 0.0f;
    const bool fit_reg = (a.n <= 4096);
    int ri = 0;
    for (int j = tid; j < a.n; j += 256, ++ri) {
        const float v0 = m5_bf(s0[j]), v1 = m5_bf(s1[j]), v2 = m5_bf(s2[j]);
        const float x1 = r10 * v0 + r11 * v1 + r12 * v2;
        ss1 += x1 * x1;
        if (fit_reg) reg1[ri] = x1;
        if constexpr (DUAL) {
            const float x2 = r20 * v0 + r21 * v1 + r22 * v2;
            ss2 += x2 * x2;
            if (fit_reg) reg2[ri] = x2;
        }
    }
    ss1 = r4d_wave_sum(ss1);
    if constexpr (DUAL) ss2 = r4d_wave_sum(ss2);
    if (lane == 0) {
        wsum[wave] = ss1;
        if constexpr (DUAL) wsum[8 + wave] = ss2;
    }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            t1 += wsum[w];
            if constexpr (DUAL) t2 += wsum[8 + w];
        }
        wsum[0] = rsqrtf(t1 / (float)a.n + a.eps);
        if constexpr (DUAL) wsum[1] = rsqrtf(t2 / (float)a.n + a.eps);
    }
    __syncthreads();
    const float inv1 = wsum[0];
    const float inv2 = DUAL ? wsum[1] : 0.0f;

    uint16_t* o1 = a.out1 + (long)m * a.o1_ld;
    ri = 0;
    for (int j = tid; j < a.n; j += 256, ++ri) {
        const float x1 = fit_reg ? reg1[ri]
                                 : (r10 * m5_bf(s0[j]) + r11 * m5_bf(s1[j]) + r12 * m5_bf(s2[j]));
        const uint16_t b = m5_bf16(x1 * inv1 * m5_ld_w(a.wn1, j, a.wn1_bf16));
        o1[j] = b;
        if constexpr (ROT) lds_row[j] = b;
    }
    if constexpr (ROT) {
        __syncthreads();
        m5_row_had_i8g<256>(lds_row, a.oq1 + (long)m * a.oq1_ld,
                            a.os1 + (long)m * a.os1_ld, (uint32_t)a.n, (uint32_t)a.grp);
    }
    if constexpr (DUAL) {
        if constexpr (ROT) __syncthreads();
        uint16_t* o2 = a.out2 + (long)m * a.o2_ld;
        ri = 0;
        for (int j = tid; j < a.n; j += 256, ++ri) {
            const float x2 = fit_reg ? reg2[ri]
                                     : (r20 * m5_bf(s0[j]) + r21 * m5_bf(s1[j]) + r22 * m5_bf(s2[j]));
            const uint16_t b = m5_bf16(x2 * inv2 * m5_ld_w(a.wn2, j, a.wn2_bf16));
            o2[j] = b;
            if constexpr (ROT) lds_row[j] = b;
        }
        if constexpr (ROT) {
            __syncthreads();
            m5_row_had_i8g<256>(lds_row, a.oq2 + (long)m * a.oq2_ld,
                                a.os2 + (long)m * a.os2_ld, (uint32_t)a.n, (uint32_t)a.grp);
        }
    }
}

template <int DUAL, int ROT, class CH>
__global__ __launch_bounds__(256)
void m5_wide_read_kernel(M5WideReadArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    m5_wide_read_run<DUAL, ROT>(a);
    if (CH::on) r4d_chain_done();
}

/* ================================================================== 2. mistral5_wide_write */

struct M5WideWriteArgs {
    uint16_t* streams;
    long st_row, st_s;
    const uint16_t* upd;
    long u_ld;
    const float* ww;
    const float* wr;
    int M, n, init;
    float max_forget;
};

template <int INIT>
__device__ __forceinline__ void m5_wide_write_run(const M5WideWriteArgs& a) {
    const int n8 = a.n >> 3;
    const int bpr = (n8 + 255) >> 8;
    const int bid = (int)blockIdx.x;
    const int m = bid / bpr;
    if (m >= a.M) return;
    const int j8 = (bid - m * bpr) * 256 + (int)threadIdx.x;
    if (j8 >= n8) return;
    const int j = j8 << 3;

    uint16_t* s0 = a.streams + (long)m * a.st_row + j;
    uint16_t* s1 = s0 + a.st_s;
    uint16_t* s2 = s0 + 2 * a.st_s;
    const uint4 u4 = *(const uint4*)(a.upd + (long)m * a.u_ld + j);
    if constexpr (INIT) {
        *(uint4*)s0 = u4;
        *(uint4*)s1 = u4;
        *(uint4*)s2 = u4;
        return;
    }
    const float w0 = 2.0f * m5_sigmoid(a.ww[0]);
    const float w1 = 2.0f * m5_sigmoid(a.ww[1]);
    const float w2 = 2.0f * m5_sigmoid(a.ww[2]);
    const float d0 = 1.0f - a.max_forget * m5_sigmoid(-a.wr[0]);
    const float d1 = 1.0f - a.max_forget * m5_sigmoid(-a.wr[1]);
    const float d2 = 1.0f - a.max_forget * m5_sigmoid(-a.wr[2]);

    uint16_t uv[8], v0[8], v1[8], v2[8];
    *(uint4*)uv = u4;
    *(uint4*)v0 = *(const uint4*)s0;
    *(uint4*)v1 = *(const uint4*)s1;
    *(uint4*)v2 = *(const uint4*)s2;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float uf = m5_bf(uv[k]);
        v0[k] = m5_bf16(d0 * m5_bf(v0[k]) + w0 * uf);
        v1[k] = m5_bf16(d1 * m5_bf(v1[k]) + w1 * uf);
        v2[k] = m5_bf16(d2 * m5_bf(v2[k]) + w2 * uf);
    }
    *(uint4*)s0 = *(const uint4*)v0;
    *(uint4*)s1 = *(const uint4*)v1;
    *(uint4*)s2 = *(const uint4*)v2;
}

template <int INIT, class CH>
__global__ __launch_bounds__(256)
void m5_wide_write_kernel(M5WideWriteArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    m5_wide_write_run<INIT>(a);
    if (CH::on) r4d_chain_done();
}

/* ================================================================== 2b & 2c. Fused (AR+) Wide Write + Read Norm */

__global__ __launch_bounds__(256)
void m5_add_inplace_bf16_vec8_kernel(uint16_t* __restrict__ dst, long dst_ld,
                                     const uint16_t* __restrict__ src, long src_ld,
                                     int M, int n8) {
    const int bpr = (n8 + 255) >> 8;
    const int bid = (int)blockIdx.x;
    const int m = bid / bpr;
    const int j8 = (bid - m * bpr) * 256 + (int)threadIdx.x;
    if (m < M && j8 < n8) {
        const int j = j8 << 3;
        uint16_t d8[8], s8[8];
        *(uint4*)d8 = *(const uint4*)(dst + (long)m * dst_ld + j);
        *(uint4*)s8 = *(const uint4*)(src + (long)m * src_ld + j);
#pragma unroll
        for (int i = 0; i < 8; ++i) d8[i] = m5_bf16(m5_bf(d8[i]) + m5_bf(s8[i]));
        *(uint4*)(dst + (long)m * dst_ld + j) = *(const uint4*)d8;
    }
}

__global__ __launch_bounds__(256)
void m5_add_inplace_bf16_kernel(uint16_t* __restrict__ dst, long dst_ld,
                                const uint16_t* __restrict__ src, long src_ld,
                                int M, int n) {
    const int bpr = (n + 255) >> 8;
    const int bid = (int)blockIdx.x;
    const int m = bid / bpr;
    const int j = (bid - m * bpr) * 256 + (int)threadIdx.x;
    if (m < M && j < n) {
        uint16_t& d = dst[(long)m * dst_ld + j];
        d = m5_bf16(m5_bf(d) + m5_bf(src[(long)m * src_ld + j]));
    }
}

struct M5WideWriteReadArgs {
    uint16_t*       streams; long st_row, st_s;
    uint16_t*       upd;     long u_ld;
    const uint16_t* upd2;    long u2_ld;
    const float*    ww;
    const float*    wret;
    const float*    wr1;
    const void*     wn1;     int wn1_bf16;
    const float*    wr2;
    const void*     wn2;     int wn2_bf16;
    uint16_t*       out1;    long o1_ld;
    int8_t*         oq1;     long oq1_ld;
    float*          os1;     long os1_ld;
    uint16_t*       out2;    long o2_ld;
    int8_t*         oq2;     long oq2_ld;
    float*          os2;     long os2_ld;
    int M, n, dual, rot_i8, grp;
    float max_forget, eps;
};

template <int DUAL, int ROT>
__device__ __forceinline__ void m5_wide_write_read_run(const M5WideWriteReadArgs& a) {
    const int m = (int)blockIdx.x;
    if (m >= a.M) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    extern __shared__ uint8_t smem[];
    float* wsum = (float*)smem;
    uint16_t* lds_row = (uint16_t*)(smem + 64);

    const float w0 = 2.0f * m5_sigmoid(a.ww[0]);
    const float w1 = 2.0f * m5_sigmoid(a.ww[1]);
    const float w2 = 2.0f * m5_sigmoid(a.ww[2]);
    const float d0 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[0]);
    const float d1 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[1]);
    const float d2 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[2]);

    const float r10 = m5_sigmoid(a.wr1[0]);
    const float r11 = m5_sigmoid(a.wr1[1]);
    const float r12 = m5_sigmoid(a.wr1[2]);
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
    if constexpr (DUAL) {
        r20 = m5_sigmoid(a.wr2[0]);
        r21 = m5_sigmoid(a.wr2[1]);
        r22 = m5_sigmoid(a.wr2[2]);
    }

    uint16_t* s0 = a.streams + (long)m * a.st_row;
    uint16_t* s1 = s0 + a.st_s;
    uint16_t* s2 = s0 + 2 * a.st_s;
    const uint16_t* up  = a.upd + (long)m * a.u_ld;
    const uint16_t* up2 = a.upd2 ? (a.upd2 + (long)m * a.u2_ld) : nullptr;

    float reg1[16], reg2[16];
    float ss1 = 0.0f, ss2 = 0.0f;
    const bool fit_reg = (a.n <= 4096);
    int ri = 0;
    for (int j = tid; j < a.n; j += 256, ++ri) {
        float uf = m5_bf(up[j]);
        if (up2) uf = m5_bf(m5_bf16(uf + m5_bf(up2[j])));
        const uint16_t b0 = m5_bf16(d0 * m5_bf(s0[j]) + w0 * uf);
        const uint16_t b1 = m5_bf16(d1 * m5_bf(s1[j]) + w1 * uf);
        const uint16_t b2 = m5_bf16(d2 * m5_bf(s2[j]) + w2 * uf);
        s0[j] = b0;
        s1[j] = b1;
        s2[j] = b2;
        const float v0 = m5_bf(b0), v1 = m5_bf(b1), v2 = m5_bf(b2);
        const float x1 = r10 * v0 + r11 * v1 + r12 * v2;
        ss1 += x1 * x1;
        if (fit_reg) reg1[ri] = x1;
        if constexpr (DUAL) {
            const float x2 = r20 * v0 + r21 * v1 + r22 * v2;
            ss2 += x2 * x2;
            if (fit_reg) reg2[ri] = x2;
        }
    }
    ss1 = r4d_wave_sum(ss1);
    if constexpr (DUAL) ss2 = r4d_wave_sum(ss2);
    if (lane == 0) {
        wsum[wave] = ss1;
        if constexpr (DUAL) wsum[8 + wave] = ss2;
    }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            t1 += wsum[w];
            if constexpr (DUAL) t2 += wsum[8 + w];
        }
        wsum[0] = rsqrtf(t1 / (float)a.n + a.eps);
        if constexpr (DUAL) wsum[1] = rsqrtf(t2 / (float)a.n + a.eps);
    }
    __syncthreads();
    const float inv1 = wsum[0];
    const float inv2 = DUAL ? wsum[1] : 0.0f;

    uint16_t* o1 = a.out1 + (long)m * a.o1_ld;
    ri = 0;
    for (int j = tid; j < a.n; j += 256, ++ri) {
        const float x1 = fit_reg ? reg1[ri]
                                 : (r10 * m5_bf(s0[j]) + r11 * m5_bf(s1[j]) + r12 * m5_bf(s2[j]));
        const uint16_t b = m5_bf16(x1 * inv1 * m5_ld_w(a.wn1, j, a.wn1_bf16));
        o1[j] = b;
        if constexpr (ROT) lds_row[j] = b;
    }
    if constexpr (ROT) {
        __syncthreads();
        m5_row_had_i8g<256>(lds_row, a.oq1 + (long)m * a.oq1_ld,
                            a.os1 + (long)m * a.os1_ld, (uint32_t)a.n, (uint32_t)a.grp);
    }
    if constexpr (DUAL) {
        if constexpr (ROT) __syncthreads();
        uint16_t* o2 = a.out2 + (long)m * a.o2_ld;
        ri = 0;
        for (int j = tid; j < a.n; j += 256, ++ri) {
            const float x2 = fit_reg ? reg2[ri]
                                     : (r20 * m5_bf(s0[j]) + r21 * m5_bf(s1[j]) + r22 * m5_bf(s2[j]));
            const uint16_t b = m5_bf16(x2 * inv2 * m5_ld_w(a.wn2, j, a.wn2_bf16));
            o2[j] = b;
            if constexpr (ROT) lds_row[j] = b;
        }
        if constexpr (ROT) {
            __syncthreads();
            m5_row_had_i8g<256>(lds_row, a.oq2 + (long)m * a.oq2_ld,
                                a.os2 + (long)m * a.os2_ld, (uint32_t)a.n, (uint32_t)a.grp);
        }
    }
}

template <int DUAL, int ROT, class CH>
__global__ __launch_bounds__(256)
void m5_wide_write_read_kernel(M5WideWriteReadArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    m5_wide_write_read_run<DUAL, ROT>(a);
    if (CH::on) r4d_chain_done();
}

// Coalesced 128-bit uint4 vectorized wide_write + wide_read_norm specialized for n == 3072 (384 threads = 12 waves):
// Eliminates 39.6 GB of 2-byte strided scalar traffic per 8K prefill step!
template <int DUAL, int ROT, class CH>
__global__ __launch_bounds__(384)
void m5_wide_write_read_3072_kernel(M5WideWriteReadArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    const int m = (int)blockIdx.x;
    if (m < a.M) {
        const int tid  = (int)threadIdx.x;
        const int lane = tid & 31, wave = tid >> 5;
        const int j0   = tid << 3;

        __shared__ float wsum[24];
        __shared__ uint16_t lds_row[3072];

        uint16_t u1[8];
        *(uint4*)u1 = *(const uint4*)(a.upd + (long)m * a.u_ld + j0);
        if (a.upd2) {
            uint16_t u2[8];
            *(uint4*)u2 = *(const uint4*)(a.upd2 + (long)m * a.u2_ld + j0);
#pragma unroll
            for (int i = 0; i < 8; ++i) u1[i] = m5_bf16(m5_bf(u1[i]) + m5_bf(u2[i]));
        }

        uint16_t* s0 = a.streams + (long)m * a.st_row;
        uint16_t* s1 = s0 + a.st_s;
        uint16_t* s2 = s0 + 2 * a.st_s;
        uint16_t sv0[8], sv1[8], sv2[8];
        *(uint4*)sv0 = *(const uint4*)(s0 + j0);
        *(uint4*)sv1 = *(const uint4*)(s1 + j0);
        *(uint4*)sv2 = *(const uint4*)(s2 + j0);

        float wn1_v[8], wn2_v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wn1_v[i] = m5_ld_w(a.wn1, j0 + i, a.wn1_bf16);
            if constexpr (DUAL) wn2_v[i] = m5_ld_w(a.wn2, j0 + i, a.wn2_bf16);
        }

        const float w0 = 2.0f * m5_sigmoid(a.ww[0]);
        const float w1 = 2.0f * m5_sigmoid(a.ww[1]);
        const float w2 = 2.0f * m5_sigmoid(a.ww[2]);
        const float d0 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[0]);
        const float d1 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[1]);
        const float d2 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[2]);

        const float r10 = m5_sigmoid(a.wr1[0]);
        const float r11 = m5_sigmoid(a.wr1[1]);
        const float r12 = m5_sigmoid(a.wr1[2]);
        float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
        if constexpr (DUAL) {
            r20 = m5_sigmoid(a.wr2[0]);
            r21 = m5_sigmoid(a.wr2[1]);
            r22 = m5_sigmoid(a.wr2[2]);
        }

        float x1[8], x2[8];
        float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float uf = m5_bf(u1[i]);
            sv0[i] = m5_bf16(d0 * m5_bf(sv0[i]) + w0 * uf);
            sv1[i] = m5_bf16(d1 * m5_bf(sv1[i]) + w1 * uf);
            sv2[i] = m5_bf16(d2 * m5_bf(sv2[i]) + w2 * uf);
            const float f0 = m5_bf(sv0[i]), f1 = m5_bf(sv1[i]), f2 = m5_bf(sv2[i]);
            x1[i] = r10 * f0 + r11 * f1 + r12 * f2;
            ss1 += x1[i] * x1[i];
            if constexpr (DUAL) {
                x2[i] = r20 * f0 + r21 * f1 + r22 * f2;
                ss2 += x2[i] * x2[i];
            }
        }
        *(uint4*)(s0 + j0) = *(const uint4*)sv0;
        *(uint4*)(s1 + j0) = *(const uint4*)sv1;
        *(uint4*)(s2 + j0) = *(const uint4*)sv2;

        ss1 = r4d_wave_sum(ss1);
        if constexpr (DUAL) ss2 = r4d_wave_sum(ss2);
        if (lane == 0) {
            wsum[wave] = ss1;
            if constexpr (DUAL) wsum[12 + wave] = ss2;
        }
        r4d_lds_barrier();
        if (tid == 0) {
            float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 12; ++w) {
                t1 += wsum[w];
                if constexpr (DUAL) t2 += wsum[12 + w];
            }
            wsum[0] = rsqrtf(t1 * (1.0f / 3072.0f) + a.eps);
            if constexpr (DUAL) wsum[1] = rsqrtf(t2 * (1.0f / 3072.0f) + a.eps);
        }
        r4d_lds_barrier();
        const float inv1 = wsum[0];
        const float inv2 = DUAL ? wsum[1] : 0.0f;

        uint16_t ob1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ob1[i] = m5_bf16(x1[i] * inv1 * wn1_v[i]);
        *(uint4*)(a.out1 + (long)m * a.o1_ld + j0) = *(const uint4*)ob1;
        if constexpr (ROT) {
            *(uint4*)(lds_row + j0) = *(const uint4*)ob1;
            r4d_lds_barrier();
            m5_row_had_i8g<384>(lds_row, a.oq1 + (long)m * a.oq1_ld,
                                a.os1 + (long)m * a.os1_ld, 3072u, (uint32_t)a.grp);
        }
        if constexpr (DUAL) {
            if constexpr (ROT) r4d_lds_barrier();
            uint16_t ob2[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) ob2[i] = m5_bf16(x2[i] * inv2 * wn2_v[i]);
            *(uint4*)(a.out2 + (long)m * a.o2_ld + j0) = *(const uint4*)ob2;
            if constexpr (ROT) {
                *(uint4*)(lds_row + j0) = *(const uint4*)ob2;
                r4d_lds_barrier();
                m5_row_had_i8g<384>(lds_row, a.oq2 + (long)m * a.oq2_ld,
                                    a.os2 + (long)m * a.os2_ld, 3072u, (uint32_t)a.grp);
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Register-cached 2-rank exact P2P fused (optional add) + all_reduce + wide_write + wide_read_norm
// Specialized for n == 3072: 384 threads = 12 waves, 1 int4 (8 BF16s) per thread, 1 block per row m.
template <int DUAL, int ROT, class CH>
__global__ __launch_bounds__(384)
void m5_ar_wide_write_read_reg_kernel(M5WideWriteReadArgs a,
                                      int4* peer_base, const int4* my_base,
                                      unsigned int* peer_flags, unsigned int* my_flags,
                                      unsigned int* seq_ctrs, int slot_stride16,
                                      int drain, unsigned int nbw) {
    r4d_ar_link_wake(peer_flags, nbw);
    if (CH::on) r4d_chain_wait();

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x; // 0..383
    const int lane = tid & 31, wave = tid >> 5; // wave 0..11
    const int j0 = tid << 3;
    const int k = m * 384 + tid;

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float wsum[24];
    __shared__ uint16_t lds_row[3072];

    int4* upd4 = reinterpret_cast<int4*>(a.upd);
    int4 v = upd4[k];
    if (a.upd2) {
        const int4 v2 = reinterpret_cast<const int4*>(a.upd2)[k];
        uint16_t u1[8], u2[8];
        *(int4*)u1 = v;
        *(int4*)u2 = v2;
#pragma unroll
        for (int i = 0; i < 8; ++i) u1[i] = m5_bf16(m5_bf(u1[i]) + m5_bf(u2[i]));
        v = *(const int4*)u1;
    }

    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);
    const unsigned int seq = s_seq;
    const int slot = (int)s_slot;
    int4* ps = peer_base + (size_t)slot * slot_stride16;
    const int4* ms = my_base + (size_t)slot * slot_stride16;

    uint16_t* s0 = a.streams + (long)m * a.st_row;
    uint16_t* s1 = s0 + a.st_s;
    uint16_t* s2 = s0 + 2 * a.st_s;

    uint4 s0_4{}, s1_4{}, s2_4{};
    float wn1_v[8], wn2_v[8];
    int4 m_peer = make_int4(0, 0, 0, 0);

    // Push local word to peer GPU and overlap streams + norm weight loads behind the P2P flag wait!
    r4d_ar_word_handshake_w(peer_flags, my_flags, nbw, (unsigned)slot, (unsigned)m, seq, drain,
        [&](unsigned int& hh) {
            ps[k] = v;
            hh = r4d_archk_u4(v, 4u * (unsigned)k);
        },
        [&]() {
            s0_4 = *(const uint4*)(s0 + j0);
            s1_4 = *(const uint4*)(s1 + j0);
            s2_4 = *(const uint4*)(s2 + j0);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wn1_v[i] = m5_ld_w(a.wn1, j0 + i, a.wn1_bf16);
                if constexpr (DUAL) wn2_v[i] = m5_ld_w(a.wn2, j0 + i, a.wn2_bf16);
            }
        },
        [&](unsigned int& hh) {
            m_peer = ms[k];
            hh += r4d_archk_u4(m_peer, 4u * (unsigned)k);
        });

    uint16_t loc8[8], rem8[8], red8[8];
    *(int4*)loc8 = v;
    *(int4*)rem8 = m_peer;
#pragma unroll
    for (int i = 0; i < 8; ++i) red8[i] = m5_bf16(m5_bf(loc8[i]) + m5_bf(rem8[i]));
    upd4[k] = *(const int4*)red8;

    const float w0 = 2.0f * m5_sigmoid(a.ww[0]);
    const float w1 = 2.0f * m5_sigmoid(a.ww[1]);
    const float w2 = 2.0f * m5_sigmoid(a.ww[2]);
    const float d0 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[0]);
    const float d1 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[1]);
    const float d2 = 1.0f - a.max_forget * m5_sigmoid(-a.wret[2]);

    const float r10 = m5_sigmoid(a.wr1[0]);
    const float r11 = m5_sigmoid(a.wr1[1]);
    const float r12 = m5_sigmoid(a.wr1[2]);
    float r20 = 0.0f, r21 = 0.0f, r22 = 0.0f;
    if constexpr (DUAL) {
        r20 = m5_sigmoid(a.wr2[0]);
        r21 = m5_sigmoid(a.wr2[1]);
        r22 = m5_sigmoid(a.wr2[2]);
    }

    uint16_t sv0[8], sv1[8], sv2[8];
    *(uint4*)sv0 = s0_4;
    *(uint4*)sv1 = s1_4;
    *(uint4*)sv2 = s2_4;

    float x1[8], x2[8];
    float ss1 = 0.0f, ss2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float uf = m5_bf(red8[i]);
        sv0[i] = m5_bf16(d0 * m5_bf(sv0[i]) + w0 * uf);
        sv1[i] = m5_bf16(d1 * m5_bf(sv1[i]) + w1 * uf);
        sv2[i] = m5_bf16(d2 * m5_bf(sv2[i]) + w2 * uf);
        const float f0 = m5_bf(sv0[i]), f1 = m5_bf(sv1[i]), f2 = m5_bf(sv2[i]);
        x1[i] = r10 * f0 + r11 * f1 + r12 * f2;
        ss1 += x1[i] * x1[i];
        if constexpr (DUAL) {
            x2[i] = r20 * f0 + r21 * f1 + r22 * f2;
            ss2 += x2[i] * x2[i];
        }
    }
    *(uint4*)(s0 + j0) = *(const uint4*)sv0;
    *(uint4*)(s1 + j0) = *(const uint4*)sv1;
    *(uint4*)(s2 + j0) = *(const uint4*)sv2;

    ss1 = r4d_wave_sum(ss1);
    if constexpr (DUAL) ss2 = r4d_wave_sum(ss2);
    if (lane == 0) {
        wsum[wave] = ss1;
        if constexpr (DUAL) wsum[12 + wave] = ss2;
    }
    r4d_lds_barrier();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 12; ++w) {
            t1 += wsum[w];
            if constexpr (DUAL) t2 += wsum[12 + w];
        }
        wsum[0] = rsqrtf(t1 * (1.0f / 3072.0f) + a.eps);
        if constexpr (DUAL) wsum[1] = rsqrtf(t2 * (1.0f / 3072.0f) + a.eps);
    }
    r4d_lds_barrier();
    const float inv1 = wsum[0];
    const float inv2 = DUAL ? wsum[1] : 0.0f;

    uint16_t ob1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) ob1[i] = m5_bf16(x1[i] * inv1 * wn1_v[i]);
    *(uint4*)(a.out1 + (long)m * a.o1_ld + j0) = *(const uint4*)ob1;
    if constexpr (ROT) {
        *(uint4*)(lds_row + j0) = *(const uint4*)ob1;
        r4d_lds_barrier();
        m5_row_had_i8g<384>(lds_row, a.oq1 + (long)m * a.oq1_ld,
                            a.os1 + (long)m * a.os1_ld, 3072u, (uint32_t)a.grp);
    }
    if constexpr (DUAL) {
        if constexpr (ROT) r4d_lds_barrier();
        uint16_t ob2[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ob2[i] = m5_bf16(x2[i] * inv2 * wn2_v[i]);
        *(uint4*)(a.out2 + (long)m * a.o2_ld + j0) = *(const uint4*)ob2;
        if constexpr (ROT) {
            *(uint4*)(lds_row + j0) = *(const uint4*)ob2;
            r4d_lds_barrier();
            m5_row_had_i8g<384>(lds_row, a.oq2 + (long)m * a.oq2_ld,
                                a.os2 + (long)m * a.os2_ld, 3072u, (uint32_t)a.grp);
        }
    }

    if (CH::on) r4d_chain_done();
}

/* ================================================================== 3. mistral5_relu_sqr_clamp */

struct M5ReluSqrArgs {
    const uint16_t* x; long x_ld;
    uint16_t* y_bf16;  long yb_ld;
    uint8_t*  y_q;     long yq_ld;
    float*    y_s;     long ys_ld;
    int M, n;
    float clamp, inv_clamp;
};

__device__ __forceinline__ float m5_relu_sqr_val(float x, float clamp, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    const float c = clamp * tanhf(x * inv_clamp);
    return c * c;
}

template <class CH>
__global__ __launch_bounds__(256)
void m5_relu_sqr_bf16_kernel(M5ReluSqrArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    const int bpr = (a.n + 255) >> 8;
    const int bid = (int)blockIdx.x;
    const int m = bid / bpr;
    const int j = (bid - m * bpr) * 256 + (int)threadIdx.x;
    if (m < a.M && j < a.n) {
        const float xf = m5_bf(a.x[(long)m * a.x_ld + j]);
        a.y_bf16[(long)m * a.yb_ld + j] = m5_bf16(m5_relu_sqr_val(xf, a.clamp, a.inv_clamp));
    }
    if (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(256)
void m5_relu_sqr_mxfp8_kernel(M5ReluSqrArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    const int ng = a.n >> 5;
    const int bpr = (ng + 7) >> 3;
    const int bid = (int)blockIdx.x;
    const int m = bid / bpr;
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int g = (bid - m * bpr) * 8 + wave;
    if (m < a.M && g < ng) {
        const int col = g * 32 + lane;
        const float xf = m5_bf(a.x[(long)m * a.x_ld + col]);
        const uint16_t yb = m5_bf16(m5_relu_sqr_val(xf, a.clamp, a.inv_clamp));
        if (a.y_bf16) a.y_bf16[(long)m * a.yb_ld + col] = yb;
        const float yf = m5_bf(yb);
        const float amax = r4d_wave_max(fabsf(yf));
        const float sc = amax > 0.0f ? m5_ue8m0_ceil(amax * (1.0f / 448.0f)) : 1.0f;
        const float qv = fminf(fmaxf(yf * (1.0f / sc), -448.0f), 448.0f);
        const int pk = __builtin_amdgcn_cvt_pk_fp8_f32(qv, 0.0f, 0, false);
        a.y_q[(long)m * a.yq_ld + col] = (uint8_t)(pk & 0xFF);
        if (lane == 0) a.y_s[(long)m * a.ys_ld + g] = sc;
    }
    if (CH::on) r4d_chain_done();
}

template <int SUB, class CH>
__global__ __launch_bounds__(256)
void m5_relu_sqr_i8g_kernel(M5ReluSqrArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    const int nkb = a.n / (128 * SUB);
    const int bpr = (nkb + 7) >> 3;
    const int bid = (int)blockIdx.x;
    const int m = bid / bpr;
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int kb = (bid - m * bpr) * 8 + wave;
    if (m < a.M && kb < nkb) {
        const uint16_t* xr = a.x + (long)m * a.x_ld;
        uint16_t* ybr = a.y_bf16 ? (a.y_bf16 + (long)m * a.yb_ld) : nullptr;
        int8_t* yqr = (int8_t*)(a.y_q + (long)m * a.yq_ld);
        float v[SUB][4];
        float amax = 0.0f;
#pragma unroll
        for (int s = 0; s < SUB; ++s) {
            const int c0 = (kb * SUB + s) * 128 + lane * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t yb = m5_bf16(m5_relu_sqr_val(m5_bf(xr[c0 + j]), a.clamp, a.inv_clamp));
                if (ybr) ybr[c0 + j] = yb;
                v[s][j] = m5_bf(yb);
            }
            r4d_fwht_wave<128>(v[s], lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[s][j]));
        }
        amax = r4d_wave_max(amax);
        const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) a.y_s[(long)m * a.ys_ld + kb] = sc;
#pragma unroll
        for (int s = 0; s < SUB; ++s) {
            const int c0 = (kb * SUB + s) * 128 + lane * 4;
            *(uint32_t*)(yqr + c0) = q8_pack4<true>(v[s][0], v[s][1], v[s][2], v[s][3], inv);
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== 4 & 5. mistral5_gdp_* */

static constexpr int kGdpK     = 128;
static constexpr int kGdpCS    = 3;
static constexpr int kGdpFstr  = 584;
static constexpr int kGdpTmax  = 14;
static constexpr int kGdpPfChunk = 8192;
static constexpr int kGdpPfPrepStride = 708; // q(128) + k(384) + v(192) + g_beta(4)
static constexpr int kGdpWyTok   = 16;
static constexpr int kGdpWyChunks = kGdpPfChunk / kGdpWyTok;
static constexpr float kGdpQScale = 0.08838834764831845f; // 1 / sqrt(128)

struct alignas(16) M5GdpWyChunk {
    uint16_t w_hi[48][128];
    uint16_t w_lo[48][128];
    uint16_t q_hi[16][128];
    uint16_t q_lo[16][128];
    uint16_t kt_hi[128][48];
    uint16_t kt_lo[128][48];
    uint16_t m_hi[16][48];
    uint16_t m_lo[16][48];
    float    u_mat[48][64];
    float    eg_chunk;
    float    pad[3];
};

__device__ __forceinline__ int gdp_tree_parent(const int* par, int bos, int t) {
    if (t <= 0) return -1;
    const int p = par ? par[bos + t] : -2;
    return (p < -1 || p >= t) ? (t - 1) : p;
}

__device__ __forceinline__ float gdp_ld_ab(const void* p, long idx, int is_bf16) {
    return is_bf16 ? m5_bf(((const uint16_t*)p)[idx]) : ((const float*)p)[idx];
}

struct M5GdpArgs {
    const uint16_t* qkvz;   long qkvz_ld;
    const void*     ab;     long ab_ld; int ab_bf16;
    const void*     w_conv; int wc_bf16;
    const float*    a_log;
    const float*    dt_bias;
    const void*     o_norm; int on_bf16;
    uint16_t*       cs;     long cs_seq, cs_dim, cs_tok;
    const int*      cidx;   long ci_stride;
    float*          st;     long st_slot, st_head;
    const int*      sidx;   long si_stride; int si_w;
    const int*      nacc;
    const int*      ctx_lens;
    const int*      cu;
    const int*      par;
    uint16_t*       out;    long out_ld;
    int8_t*         out_q;  long oq_ld;
    float*          out_s;  long os_ld;
    int N, H, rot_i8, grp;
    float eps, l2_eps;
};

__device__ __forceinline__ void gdp_load_state(float s[32], const float* base, int v_row, int k0) {
    const float* p = base + v_row * kGdpK + k0;
#pragma unroll
    for (int j = 0; j < 32; j += 4) {
        const float4 v = *(const float4*)(p + j);
        s[j + 0] = v.x; s[j + 1] = v.y; s[j + 2] = v.z; s[j + 3] = v.w;
    }
}

__device__ __forceinline__ void gdp_store_state(float* base, int v_row, int k0, const float s[32]) {
    float* p = base + v_row * kGdpK + k0;
#pragma unroll
    for (int j = 0; j < 32; j += 4) {
        *(float4*)(p + j) = make_float4(s[j + 0], s[j + 1], s[j + 2], s[j + 3]);
    }
}

[[maybe_unused]] __device__ __forceinline__ void gdp_replay_rec(float s[32], const float* rec, int v_row, int k0) {
    const float g = rec[579];
    const float b0 = rec[576], b1 = rec[577], b2 = rec[578];
    if (g == 0.0f && b0 == 0.0f && b1 == 0.0f && b2 == 0.0f) return;
    const float eg = expf(g);
#pragma unroll
    for (int j = 0; j < 32; ++j) s[j] *= eg;
    const float betas[3] = { b0, b1, b2 };
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const float* kp = rec + p * 128 + k0;
        const float vp = rec[384 + p * 64 + v_row];
        const float bt = betas[p];
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) dot += s[j] * kp[j];
        dot += r4d_xor_lane<1>(dot);
        dot += r4d_xor_lane<2>(dot);
        const float u = (vp - dot) * bt;
#pragma unroll
        for (int j = 0; j < 32; ++j) s[j] += u * kp[j];
    }
}

__device__ __forceinline__ int gdp_chan_global(int c, int h, int H) {
    if (c < 128) return h * 128 + c;
    if (c < 512) return H * 128 + h * 384 + (c - 128);
    return H * 512 + h * 192 + (c - 512);
}

__device__ __forceinline__ void m5_gdp_decode_run(const M5GdpArgs& a) {
    const int bid = (int)blockIdx.x;
    const int n = bid / a.H;
    const int h = bid - n * a.H;
    if (n >= a.N) return;

    const int bos = a.cu[n];
    const int T = a.cu[n + 1] - bos;
    const bool use_anchor = (a.si_w >= 6);
    if (T <= 0 && !use_anchor) return;
    if (T > kGdpTmax) return;
    const int na = a.nacc ? a.nacc[n] : 1;
    if (use_anchor && (na < 0 || na > kGdpTmax)) return;

    const int tid   = (int)threadIdx.x; // 0..511
    const int v_row = tid >> 3;         // 0..63
    const int sub   = tid & 7;          // 0..7
    const int k0    = sub << 4;         // 0..112 (16 floats per thread)

    const int sa = a.sidx[(long)n * a.si_stride + 0];
    if (sa < 0) return;
    const int sf = use_anchor ? a.sidx[(long)n * a.si_stride + 3] : sa;
    if (use_anchor && sf < 0) return;
    const bool anchor_active = use_anchor && (sf != sa);

    float* const st_anc = a.st + (long)sa * a.st_slot + (long)h * a.st_head;
    float* const st_fac = anchor_active ? (a.st + (long)sf * a.st_slot + (long)h * a.st_head) : nullptr;

    auto ld16 = [&](float dst[16], const float* base) {
        const float* p = base + v_row * kGdpK + k0;
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            const float4 v = *(const float4*)(p + j);
            dst[j + 0] = v.x; dst[j + 1] = v.y; dst[j + 2] = v.z; dst[j + 3] = v.w;
        }
    };
    auto st16 = [&](float* base, const float src[16]) {
        float* p = base + v_row * kGdpK + k0;
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            *(float4*)(p + j) = make_float4(src[j + 0], src[j + 1], src[j + 2], src[j + 3]);
        }
    };
    auto replay16 = [&](float s16[16], const float* rec) {
        const float g = rec[579];
        const float b0 = rec[576], b1 = rec[577], b2 = rec[578];
        if (g == 0.0f && b0 == 0.0f && b1 == 0.0f && b2 == 0.0f) return;
        const float eg = expf(g);
#pragma unroll
        for (int j = 0; j < 16; ++j) s16[j] *= eg;
        const float betas[3] = { b0, b1, b2 };
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float* kp = rec + p * 128 + k0;
            const float vp = rec[384 + p * 64 + v_row];
            const float bt = betas[p];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) dot += s16[j] * kp[j];
            dot += r4d_xor_lane<1>(dot);
            dot += r4d_xor_lane<2>(dot);
            dot += r4d_xor_lane<4>(dot);
            const float u = (vp - dot) * bt;
#pragma unroll
            for (int j = 0; j < 16; ++j) s16[j] += u * kp[j];
        }
    };

    float s[16];
    ld16(s, st_anc);
    if (anchor_active) {
        for (int t = 0; t < na; ++t) {
            replay16(s, st_fac + (long)t * kGdpFstr);
        }
        st16(st_anc, s);
        __syncthreads();
    }
    if (T <= 0) return;

    const int cslot = a.cidx[(long)n * a.ci_stride];
    if (cslot < 0) return;
    const int off = (a.nacc && na > 0) ? (na - 1) : 0;

    __shared__ uint16_t s_hist[kGdpCS][704];
    __shared__ uint16_t s_xin[kGdpTmax][704];
    __shared__ int      s_par[kGdpTmax];
    __shared__ float    s_q[128];
    __shared__ float    s_k[3][128];
    __shared__ float    s_v[3][64];
    __shared__ float    s_o[64];

    if (tid < T) s_par[tid] = gdp_tree_parent(a.par, bos, tid);

    float ch_w0[2], ch_w1[2], ch_w2[2], ch_w3[2];
#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        const int c = tid + ci * 512;
        if (c < 704) {
            const int cg = gdp_chan_global(c, h, a.H);
            uint16_t* csp = a.cs + (long)cslot * a.cs_seq + (long)cg * a.cs_dim;
            const uint16_t h0 = csp[(long)(off + 0) * a.cs_tok];
            const uint16_t h1 = csp[(long)(off + 1) * a.cs_tok];
            const uint16_t h2 = csp[(long)(off + 2) * a.cs_tok];
            s_hist[0][c] = h0;
            s_hist[1][c] = h1;
            s_hist[2][c] = h2;
            csp[0 * a.cs_tok] = h1;
            csp[1 * a.cs_tok] = h2;
            for (int t = 0; t < T; ++t) {
                const uint16_t xv = a.qkvz[(long)(bos + t) * a.qkvz_ld + cg];
                s_xin[t][c] = xv;
                csp[(long)(2 + t) * a.cs_tok] = xv;
            }
            ch_w0[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 0, a.wc_bf16);
            ch_w1[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 1, a.wc_bf16);
            ch_w2[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 2, a.wc_bf16);
            ch_w3[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 3, a.wc_bf16);
        }
    }
    __syncthreads();

    const float neg_exp_a = -expf(a.a_log[h]);
    const float dtb = a.dt_bias[h];
    const int z_col0 = a.H * 704 + h * 64;

    for (int t = 0; t < T; ++t) {
        if (a.par && anchor_active) {
            const int par_t = s_par[t];
            if (par_t != t - 1) {
                ld16(s, st_anc);
                if (par_t >= 0) {
                    int chain[kGdpTmax];
                    int depth = 0;
                    int cur = par_t;
                    while (cur >= 0 && depth < kGdpTmax) {
                        chain[depth++] = cur;
                        cur = s_par[cur];
                    }
                    for (int ci = depth - 1; ci >= 0; --ci) {
                        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
                        replay16(s, st_fac + (long)chain[ci] * kGdpFstr);
                    }
                }
            }
        }

        const int p1 = s_par[t];
        const int p2 = (p1 >= 0) ? s_par[p1] : -2;
        const int p3 = (p2 >= 0) ? s_par[p2] : (p2 - 1);
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int c = tid + ci * 512;
            if (c < 704) {
                const float x0 = m5_bf((p3 >= 0) ? s_xin[p3][c] : s_hist[3 + p3][c]);
                const float x1 = m5_bf((p2 >= 0) ? s_xin[p2][c] : s_hist[3 + p2][c]);
                const float x2 = m5_bf((p1 >= 0) ? s_xin[p1][c] : s_hist[3 + p1][c]);
                const float x3 = m5_bf(s_xin[t][c]);
                const float conv = x0 * ch_w0[ci] + x1 * ch_w1[ci] + x2 * ch_w2[ci] + x3 * ch_w3[ci];
                const float act = m5_silu(conv);
                if (c < 128) s_q[c] = act;
                else if (c < 512) s_k[(c - 128) >> 7][(c - 128) & 127] = act;
                else s_v[(c - 512) >> 6][(c - 512) & 63] = act;
            }
        }
        __syncthreads();

        const int wave = tid >> 5, lane = tid & 31;
        if (wave < 4) {
            float* vec = (wave == 0) ? s_q : s_k[wave - 1];
            float v4[4];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v4[j] = vec[lane * 4 + j];
                ss += v4[j] * v4[j];
            }
            ss = r4d_wave_sum(ss);
            const float inv = rsqrtf(ss + a.l2_eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) vec[lane * 4 + j] = v4[j] * inv;
        }
        __syncthreads();

        const long ab_base = (long)(bos + t) * a.ab_ld;
        const float a_val = gdp_ld_ab(a.ab, ab_base + h, a.ab_bf16);
        const float g = neg_exp_a * m5_softplus(a_val + dtb);
        const float eg = expf(g);
        float betas[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            betas[p] = m5_sigmoid(gdp_ld_ab(a.ab, ab_base + a.H + h * 3 + p, a.ab_bf16));
        }

        if (anchor_active) {
            float* rec = st_fac + (long)t * kGdpFstr;
            if (tid < 384) rec[tid] = s_k[tid >> 7][tid & 127];
            if (tid < 192) rec[384 + tid] = s_v[tid >> 6][tid & 63];
            if (tid < 3) rec[576 + tid] = betas[tid];
            if (tid == 3) rec[579] = g;
            if (a.par) __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
        }

#pragma unroll
        for (int j = 0; j < 16; ++j) s[j] *= eg;

#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float* kp = s_k[p] + k0;
            const float vp = s_v[p][v_row];
            const float bt = betas[p];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) dot += s[j] * kp[j];
            dot += r4d_xor_lane<1>(dot);
            dot += r4d_xor_lane<2>(dot);
            dot += r4d_xor_lane<4>(dot);
            const float u = (vp - dot) * bt;
#pragma unroll
            for (int j = 0; j < 16; ++j) s[j] += u * kp[j];
        }

        float odot = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) odot += s[j] * s_q[k0 + j];
        odot += r4d_xor_lane<1>(odot);
        odot += r4d_xor_lane<2>(odot);
        odot += r4d_xor_lane<4>(odot);
        if (sub == 0) {
            const float zv = m5_bf(a.qkvz[(long)(bos + t) * a.qkvz_ld + z_col0 + v_row]);
            s_o[v_row] = (odot * kGdpQScale) * m5_silu(zv);
        }
        __syncthreads();

        if (tid < 32) {
            const float o_lo = s_o[tid], o_hi = s_o[tid + 32];
            const float inv = rsqrtf((r4d_wave_sum(o_lo * o_lo) + r4d_wave_sum(o_hi * o_hi)) * (1.0f / 64.0f) + a.eps);
            a.out[(long)(bos + t) * a.out_ld + h * 64 + tid] =
                m5_bf16(o_lo * inv * m5_ld_w(a.o_norm, (long)h * 64 + tid, a.on_bf16));
            a.out[(long)(bos + t) * a.out_ld + h * 64 + tid + 32] =
                m5_bf16(o_hi * inv * m5_ld_w(a.o_norm, (long)h * 64 + tid + 32, a.on_bf16));
        }
        __syncthreads();
    }

    if (!anchor_active) {
        st16(st_anc, s);
    }
}

// 1024-thread (32-wave) dual-head 8-sublane parallel GDP decode with fused FWHT128 + i8g128 epilogue:
// threads 0..511 run head 2*hp and threads 512..1023 run head 2*hp+1 simultaneously (16 floats/lane)!
__device__ __forceinline__ void m5_gdp_decode_pair_i8_run(const M5GdpArgs& a) {
    const int half_h = a.H >> 1;
    const int bid = (int)blockIdx.x;
    const int n  = bid / half_h;
    const int hp = bid - n * half_h;
    if (n >= a.N) return;

    const int bos = a.cu[n];
    const int T = a.cu[n + 1] - bos;
    const bool use_anchor = (a.si_w >= 6);
    if (T <= 0 && !use_anchor) return;
    if (T > kGdpTmax) return;
    const int na = a.nacc ? a.nacc[n] : 1;
    if (use_anchor && (na < 0 || na > kGdpTmax)) return;

    const int gtid  = (int)threadIdx.x; // 0..1023
    const int sub_h = gtid >> 9;        // 0 or 1
    const int tid   = gtid & 511;       // 0..511
    const int h     = hp * 2 + sub_h;
    const int v_row = tid >> 3;         // 0..63
    const int sub   = tid & 7;          // 0..7
    const int k0    = sub << 4;         // 0..112 (16 floats per thread)

    const int sa = a.sidx[(long)n * a.si_stride + 0];
    if (sa < 0) return;
    const int sf = use_anchor ? a.sidx[(long)n * a.si_stride + 3] : sa;
    if (use_anchor && sf < 0) return;
    const bool anchor_active = use_anchor && (sf != sa);

    float* const st_anc = a.st + (long)sa * a.st_slot + (long)h * a.st_head;
    float* const st_fac = anchor_active ? (a.st + (long)sf * a.st_slot + (long)h * a.st_head) : nullptr;

    auto ld16 = [&](float dst[16], const float* base) {
        const float* p = base + v_row * kGdpK + k0;
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            const float4 v = *(const float4*)(p + j);
            dst[j + 0] = v.x; dst[j + 1] = v.y; dst[j + 2] = v.z; dst[j + 3] = v.w;
        }
    };
    auto st16 = [&](float* base, const float src[16]) {
        float* p = base + v_row * kGdpK + k0;
#pragma unroll
        for (int j = 0; j < 16; j += 4) {
            *(float4*)(p + j) = make_float4(src[j + 0], src[j + 1], src[j + 2], src[j + 3]);
        }
    };
    auto replay16 = [&](float s16[16], const float* rec) {
        const float g = rec[579];
        const float b0 = rec[576], b1 = rec[577], b2 = rec[578];
        if (g == 0.0f && b0 == 0.0f && b1 == 0.0f && b2 == 0.0f) return;
        const float eg = expf(g);
#pragma unroll
        for (int j = 0; j < 16; ++j) s16[j] *= eg;
        const float betas[3] = { b0, b1, b2 };
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float* kp = rec + p * 128 + k0;
            const float vp = rec[384 + p * 64 + v_row];
            const float bt = betas[p];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) dot += s16[j] * kp[j];
            dot += r4d_xor_lane<1>(dot);
            dot += r4d_xor_lane<2>(dot);
            dot += r4d_xor_lane<4>(dot);
            const float u = (vp - dot) * bt;
#pragma unroll
            for (int j = 0; j < 16; ++j) s16[j] += u * kp[j];
        }
    };

    float s[16];
    ld16(s, st_anc);
    if (anchor_active) {
        for (int t = 0; t < na; ++t) {
            replay16(s, st_fac + (long)t * kGdpFstr);
        }
        st16(st_anc, s);
        __syncthreads();
    }
    if (T <= 0) return;

    const int cslot = a.cidx[(long)n * a.ci_stride];
    if (cslot < 0) return;
    const int off = (a.nacc && na > 0) ? (na - 1) : 0;

    __shared__ uint16_t s_hist[2][kGdpCS][704];
    __shared__ uint16_t s_xin[2][kGdpTmax][704];
    __shared__ int      s_par[kGdpTmax];
    __shared__ float    s_q[2][128];
    __shared__ float    s_k[2][3][128];
    __shared__ float    s_v[2][3][64];
    __shared__ float    s_o[2][64];

    if (gtid < T) s_par[gtid] = gdp_tree_parent(a.par, bos, gtid);

    float ch_w0[2], ch_w1[2], ch_w2[2], ch_w3[2];
#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        const int c = tid + ci * 512;
        if (c < 704) {
            const int cg = gdp_chan_global(c, h, a.H);
            uint16_t* csp = a.cs + (long)cslot * a.cs_seq + (long)cg * a.cs_dim;
            const uint16_t h0 = csp[(long)(off + 0) * a.cs_tok];
            const uint16_t h1 = csp[(long)(off + 1) * a.cs_tok];
            const uint16_t h2 = csp[(long)(off + 2) * a.cs_tok];
            s_hist[sub_h][0][c] = h0;
            s_hist[sub_h][1][c] = h1;
            s_hist[sub_h][2][c] = h2;
            csp[0 * a.cs_tok] = h1;
            csp[1 * a.cs_tok] = h2;
            for (int t = 0; t < T; ++t) {
                const uint16_t xv = a.qkvz[(long)(bos + t) * a.qkvz_ld + cg];
                s_xin[sub_h][t][c] = xv;
                csp[(long)(2 + t) * a.cs_tok] = xv;
            }
            ch_w0[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 0, a.wc_bf16);
            ch_w1[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 1, a.wc_bf16);
            ch_w2[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 2, a.wc_bf16);
            ch_w3[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 3, a.wc_bf16);
        }
    }
    __syncthreads();

    const float neg_exp_a = -expf(a.a_log[h]);
    const float dtb = a.dt_bias[h];
    const int z_col0 = a.H * 704 + h * 64;

    for (int t = 0; t < T; ++t) {
        if (a.par && anchor_active) {
            const int par_t = s_par[t];
            if (par_t != t - 1) {
                ld16(s, st_anc);
                if (par_t >= 0) {
                    int chain[kGdpTmax];
                    int depth = 0;
                    int cur = par_t;
                    while (cur >= 0 && depth < kGdpTmax) {
                        chain[depth++] = cur;
                        cur = s_par[cur];
                    }
                    for (int ci = depth - 1; ci >= 0; --ci) {
                        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP);
                        replay16(s, st_fac + (long)chain[ci] * kGdpFstr);
                    }
                }
            }
        }

        const int p1 = s_par[t];
        const int p2 = (p1 >= 0) ? s_par[p1] : -2;
        const int p3 = (p2 >= 0) ? s_par[p2] : (p2 - 1);
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int c = tid + ci * 512;
            if (c < 704) {
                const float x0 = m5_bf((p3 >= 0) ? s_xin[sub_h][p3][c] : s_hist[sub_h][3 + p3][c]);
                const float x1 = m5_bf((p2 >= 0) ? s_xin[sub_h][p2][c] : s_hist[sub_h][3 + p2][c]);
                const float x2 = m5_bf((p1 >= 0) ? s_xin[sub_h][p1][c] : s_hist[sub_h][3 + p1][c]);
                const float x3 = m5_bf(s_xin[sub_h][t][c]);
                const float conv = x0 * ch_w0[ci] + x1 * ch_w1[ci] + x2 * ch_w2[ci] + x3 * ch_w3[ci];
                const float act = m5_silu(conv);
                if (c < 128) s_q[sub_h][c] = act;
                else if (c < 512) s_k[sub_h][(c - 128) >> 7][(c - 128) & 127] = act;
                else s_v[sub_h][(c - 512) >> 6][(c - 512) & 63] = act;
            }
        }
        __syncthreads();

        const int wave = tid >> 5, lane = tid & 31;
        if (wave < 4) {
            float* vec = (wave == 0) ? s_q[sub_h] : s_k[sub_h][wave - 1];
            float v4[4];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v4[j] = vec[lane * 4 + j];
                ss += v4[j] * v4[j];
            }
            ss = r4d_wave_sum(ss);
            const float inv = rsqrtf(ss + a.l2_eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) vec[lane * 4 + j] = v4[j] * inv;
        }
        __syncthreads();

        const long ab_base = (long)(bos + t) * a.ab_ld;
        const float a_val = gdp_ld_ab(a.ab, ab_base + h, a.ab_bf16);
        const float g = neg_exp_a * m5_softplus(a_val + dtb);
        const float eg = expf(g);
        float betas[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            betas[p] = m5_sigmoid(gdp_ld_ab(a.ab, ab_base + a.H + h * 3 + p, a.ab_bf16));
        }

        if (anchor_active) {
            float* rec = st_fac + (long)t * kGdpFstr;
            if (tid < 384) rec[tid] = s_k[sub_h][tid >> 7][tid & 127];
            if (tid < 192) rec[384 + tid] = s_v[sub_h][tid >> 6][tid & 63];
            if (tid < 3) rec[576 + tid] = betas[tid];
            if (tid == 3) rec[579] = g;
            if (a.par) __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
        }

#pragma unroll
        for (int j = 0; j < 16; ++j) s[j] *= eg;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float* kp = s_k[sub_h][p] + k0;
            const float vp = s_v[sub_h][p][v_row];
            const float bt = betas[p];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) dot += s[j] * kp[j];
            dot += r4d_xor_lane<1>(dot);
            dot += r4d_xor_lane<2>(dot);
            dot += r4d_xor_lane<4>(dot);
            const float u = (vp - dot) * bt;
#pragma unroll
            for (int j = 0; j < 16; ++j) s[j] += u * kp[j];
        }

        float odot = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) odot += s[j] * s_q[sub_h][k0 + j];
        odot += r4d_xor_lane<1>(odot);
        odot += r4d_xor_lane<2>(odot);
        odot += r4d_xor_lane<4>(odot);
        if (sub == 0) {
            const float zv = m5_bf(a.qkvz[(long)(bos + t) * a.qkvz_ld + z_col0 + v_row]);
            s_o[sub_h][v_row] = (odot * kGdpQScale) * m5_silu(zv);
        }
        __syncthreads();

        if (gtid < 32) {
            const float o0_lo = s_o[0][gtid], o0_hi = s_o[0][gtid + 32];
            const float o1_lo = s_o[1][gtid], o1_hi = s_o[1][gtid + 32];
            const float inv0 = rsqrtf((r4d_wave_sum(o0_lo * o0_lo) + r4d_wave_sum(o0_hi * o0_hi)) * (1.0f / 64.0f) + a.eps);
            const float inv1 = rsqrtf((r4d_wave_sum(o1_lo * o1_lo) + r4d_wave_sum(o1_hi * o1_hi)) * (1.0f / 64.0f) + a.eps);
            float v[4];
            const int sh = gtid >> 4;
            const float inv = sh ? inv1 : inv0;
            const int h_out = hp * 2 + sh;
            const int vi0 = (gtid & 15) << 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int vi = vi0 + j;
                const uint16_t b = m5_bf16(s_o[sh][vi] * inv * m5_ld_w(a.o_norm, (long)h_out * 64 + vi, a.on_bf16));
                if (a.out) a.out[(long)(bos + t) * a.out_ld + h_out * 64 + vi] = b;
                v[j] = m5_bf(b);
            }
            r4d_fwht_wave<128>(v, gtid);
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = r4d_wave_max(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (gtid == 0) *(a.out_s + (long)(bos + t) * a.os_ld + hp) = sc;
            *(uint32_t*)(a.out_q + (long)(bos + t) * a.oq_ld + hp * 128 + gtid * 4) =
                q8_pack4<true>(v[0], v[1], v[2], v[3], 1.0f / sc);
        }
        __syncthreads();
    }

    if (!anchor_active) {
        st16(st_anc, s);
    }
}

template <class CH>
__global__ __launch_bounds__(512)
void m5_gdp_decode_kernel(M5GdpArgs a) {
    if (CH::on) r4d_chain_wait();
    m5_gdp_decode_run(a);
    if (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(1024)
void m5_gdp_decode_pair_i8_kernel(M5GdpArgs a) {
    if (CH::on) r4d_chain_wait();
    m5_gdp_decode_pair_i8_run(a);
    if (CH::on) r4d_chain_done();
}

__global__ __launch_bounds__(256)
void m5_gdp_prefill_kernel(M5GdpArgs a) {
    const int bid = (int)blockIdx.x;
    const int n = bid / a.H;
    const int h = bid - n * a.H;
    if (n >= a.N) return;

    const int bos = a.cu[n];
    const int T = a.cu[n + 1] - bos;
    if (T <= 0) return;

    const int tid = (int)threadIdx.x;
    const int v_row = tid >> 2;
    const int sub   = tid & 3;
    const int k0    = sub * 32;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;

    const int sa = a.sidx[(long)n * a.si_stride + 0];
    const int cslot = a.cidx[(long)n * a.ci_stride];
    if (sa < 0 || cslot < 0) return;
    const bool warm = (a.ctx_lens && a.ctx_lens[n] > 0);

    float* const st_anc = a.st + (long)sa * a.st_slot + (long)h * a.st_head;
    float s[32];
    if (warm) {
        gdp_load_state(s, st_anc, v_row, k0);
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) s[j] = 0.0f;
    }

    float ch_h0[3], ch_h1[3], ch_h2[3];
    float ch_w0[3], ch_w1[3], ch_w2[3], ch_w3[3];
    int   ch_cg[3];
#pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
        const int c = tid + ci * 256;
        if (c < 704) {
            const int cg = gdp_chan_global(c, h, a.H);
            ch_cg[ci] = cg;
            if (warm) {
                const uint16_t* csp = a.cs + (long)cslot * a.cs_seq + (long)cg * a.cs_dim;
                ch_h0[ci] = m5_bf(csp[0 * a.cs_tok]);
                ch_h1[ci] = m5_bf(csp[1 * a.cs_tok]);
                ch_h2[ci] = m5_bf(csp[2 * a.cs_tok]);
            } else {
                ch_h0[ci] = 0.0f; ch_h1[ci] = 0.0f; ch_h2[ci] = 0.0f;
            }
            ch_w0[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 0, a.wc_bf16);
            ch_w1[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 1, a.wc_bf16);
            ch_w2[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 2, a.wc_bf16);
            ch_w3[ci] = m5_ld_w(a.w_conv, (long)cg * 4 + 3, a.wc_bf16);
        }
    }

    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_o[64];

    const float neg_exp_a = -expf(a.a_log[h]);
    const float dtb = a.dt_bias[h];
    const int z_col0 = a.H * 704 + h * 64;

    for (int t = 0; t < T; ++t) {
        const uint16_t* xrow = a.qkvz + (long)(bos + t) * a.qkvz_ld;
#pragma unroll
        for (int ci = 0; ci < 3; ++ci) {
            const int c = tid + ci * 256;
            if (c < 704) {
                const float x3 = m5_bf(xrow[ch_cg[ci]]);
                const float conv = ch_h0[ci] * ch_w0[ci] + ch_h1[ci] * ch_w1[ci]
                                 + ch_h2[ci] * ch_w2[ci] + x3 * ch_w3[ci];
                ch_h0[ci] = ch_h1[ci];
                ch_h1[ci] = ch_h2[ci];
                ch_h2[ci] = x3;
                const float act = m5_silu(conv);
                if (c < 128) s_q[c] = act;
                else if (c < 512) s_k[(c - 128) >> 7][(c - 128) & 127] = act;
                else s_v[(c - 512) >> 6][(c - 512) & 63] = act;
            }
        }
        __syncthreads();

        if (wave < 4) {
            float* vec = (wave == 0) ? s_q : s_k[wave - 1];
            float v4[4];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v4[j] = vec[lane * 4 + j];
                ss += v4[j] * v4[j];
            }
            ss = r4d_wave_sum(ss);
            const float inv = rsqrtf(ss + a.l2_eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) vec[lane * 4 + j] = v4[j] * inv;
        }
        __syncthreads();

        const long ab_base = (long)(bos + t) * a.ab_ld;
        const float a_val = gdp_ld_ab(a.ab, ab_base + h, a.ab_bf16);
        const float g = neg_exp_a * m5_softplus(a_val + dtb);
        const float eg = expf(g);
        float betas[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            betas[p] = m5_sigmoid(gdp_ld_ab(a.ab, ab_base + a.H + h * 3 + p, a.ab_bf16));
        }

#pragma unroll
        for (int j = 0; j < 32; ++j) s[j] *= eg;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float* kp = s_k[p] + k0;
            const float vp = s_v[p][v_row];
            const float bt = betas[p];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) dot += s[j] * kp[j];
            dot += r4d_xor_lane<1>(dot);
            dot += r4d_xor_lane<2>(dot);
            const float u = (vp - dot) * bt;
#pragma unroll
            for (int j = 0; j < 32; ++j) s[j] += u * kp[j];
        }

        float odot = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) odot += s[j] * s_q[k0 + j];
        odot += r4d_xor_lane<1>(odot);
        odot += r4d_xor_lane<2>(odot);
        if (sub == 0) {
            const float zv = m5_bf(xrow[z_col0 + v_row]);
            s_o[v_row] = (odot * kGdpQScale) * m5_silu(zv);
        }
        __syncthreads();

        if (tid < 32) {
            const float o_lo = s_o[tid], o_hi = s_o[tid + 32];
            const float inv = rsqrtf((r4d_wave_sum(o_lo * o_lo) + r4d_wave_sum(o_hi * o_hi)) * (1.0f / 64.0f) + a.eps);
            a.out[(long)(bos + t) * a.out_ld + h * 64 + tid] =
                m5_bf16(o_lo * inv * m5_ld_w(a.o_norm, (long)h * 64 + tid, a.on_bf16));
            a.out[(long)(bos + t) * a.out_ld + h * 64 + tid + 32] =
                m5_bf16(o_hi * inv * m5_ld_w(a.o_norm, (long)h * 64 + tid + 32, a.on_bf16));
        }
        __syncthreads();
    }

    gdp_store_state(st_anc, v_row, k0, s);
#pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
        const int c = tid + ci * 256;
        if (c < 704) {
            uint16_t* csp = a.cs + (long)cslot * a.cs_seq + (long)ch_cg[ci] * a.cs_dim;
            csp[0 * a.cs_tok] = m5_bf16(ch_h0[ci]);
            csp[1 * a.cs_tok] = m5_bf16(ch_h1[ci]);
            csp[2 * a.cs_tok] = m5_bf16(ch_h2[ci]);
        }
    }
    if (a.si_w >= 6 && tid < 4) {
        const int sf = a.sidx[(long)n * a.si_stride + 3];
        if (sf >= 0 && sf != sa) {
            float* rec0 = a.st + (long)sf * a.st_slot + (long)h * a.st_head;
            rec0[576 + tid] = 0.0f;
        }
    }
}

__global__ __launch_bounds__(256)
void m5_had_quant_rows_i8g128_kernel(const uint16_t* __restrict__ x, long x_ld,
                                     int8_t* __restrict__ oq, long oq_ld,
                                     float* __restrict__ os, long os_ld,
                                     int M, int cols) {
    const int nkb = cols >> 7;
    const int bpr = (nkb + 7) >> 3;
    const int bid = (int)blockIdx.x;
    const int m = bid / bpr;
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int kb = (bid - m * bpr) * 8 + wave;
    if (m < M && kb < nkb) {
        m5_wave_had128(x + (long)m * x_ld + kb * 128, lane,
                       oq + (long)m * oq_ld + kb * 128,
                       os + (long)m * os_ld + kb);
    }
}

// 3-pass Multi-WG Barrier-Free Infinity-Cache GDP Prefill (T >= 32, 100% FP32 bit-identical):
// Pass A: parallel conv1d + SiLU + L2-norm(q, k0..2) + exp(g) + sigmoid(beta0..2) across all (tr, h)
__global__ __launch_bounds__(256)
void m5_gdp_pf_prep_kernel(M5GdpArgs a, float* __restrict__ prep,
                           int seq_n, int t0) {
    const int bos = a.cu[seq_n];
    const int T   = a.cu[seq_n + 1] - bos;
    const int tc  = (T - t0) < kGdpPfChunk ? (T - t0) : kGdpPfChunk;
    const int bid = (int)blockIdx.x;
    const int tr = bid / a.H;
    const int h  = bid - tr * a.H;
    if (tc <= 0 || tr >= tc) return;

    const int cslot = a.cidx[(long)seq_n * a.ci_stride];
    if (cslot < 0) return;
    const bool warm = (a.ctx_lens && a.ctx_lens[seq_n] > 0);
    const int t = t0 + tr;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;

    __shared__ float s_qk[4][128];
    float* dst = prep + ((long)tr * a.H + h) * kGdpPfPrepStride;

#pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
        const int c = tid + ci * 256;
        if (c < 704) {
            const int cg = gdp_chan_global(c, h, a.H);
            float xv[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int st = t - 3 + k;
                if (st >= 0) {
                    xv[k] = m5_bf(a.qkvz[(long)(bos + st) * a.qkvz_ld + cg]);
                } else if (warm) {
                    xv[k] = m5_bf(a.cs[(long)cslot * a.cs_seq + (long)cg * a.cs_dim + (long)(3 + st) * a.cs_tok]);
                } else {
                    xv[k] = 0.0f;
                }
            }
            const float w0 = m5_ld_w(a.w_conv, (long)cg * 4 + 0, a.wc_bf16);
            const float w1 = m5_ld_w(a.w_conv, (long)cg * 4 + 1, a.wc_bf16);
            const float w2 = m5_ld_w(a.w_conv, (long)cg * 4 + 2, a.wc_bf16);
            const float w3 = m5_ld_w(a.w_conv, (long)cg * 4 + 3, a.wc_bf16);
            const float act = m5_silu(xv[0] * w0 + xv[1] * w1 + xv[2] * w2 + xv[3] * w3);
            if (c < 512) {
                s_qk[c >> 7][c & 127] = act;
            } else {
                dst[c] = act; // v[3][64] at [512..703]
            }
            // Write final 3-token conv state on the last token of the sequence (T >= 32 guaranteed)
            if (t == T - 1) {
                uint16_t* csp = a.cs + (long)cslot * a.cs_seq + (long)cg * a.cs_dim;
                csp[0 * a.cs_tok] = a.qkvz[(long)(bos + T - 3) * a.qkvz_ld + cg];
                csp[1 * a.cs_tok] = a.qkvz[(long)(bos + T - 2) * a.qkvz_ld + cg];
                csp[2 * a.cs_tok] = a.qkvz[(long)(bos + T - 1) * a.qkvz_ld + cg];
            }
        }
    }
    __syncthreads();

    if (wave < 4) {
        float* vec = s_qk[wave];
        float v4[4];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v4[j] = vec[lane * 4 + j];
            ss += v4[j] * v4[j];
        }
        ss = r4d_wave_sum(ss);
        const float inv = rsqrtf(ss + a.l2_eps);
        float* out_qk = dst + wave * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) out_qk[j] = v4[j] * inv;
    }
    if (tid == 0) {
        const long ab_base = (long)(bos + t) * a.ab_ld;
        const float a_val = gdp_ld_ab(a.ab, ab_base + h, a.ab_bf16);
        const float g = (-expf(a.a_log[h])) * m5_softplus(a_val + a.dt_bias[h]);
        dst[704] = g;
        dst[705] = m5_sigmoid(gdp_ld_ab(a.ab, ab_base + a.H + h * 3 + 0, a.ab_bf16));
        dst[706] = m5_sigmoid(gdp_ld_ab(a.ab, ab_base + a.H + h * 3 + 1, a.ab_bf16));
        dst[707] = m5_sigmoid(gdp_ld_ab(a.ab, ab_base + a.H + h * 3 + 2, a.ab_bf16));
    }
    if (t == T - 1 && a.si_w >= 6 && tid < 4) {
        const int sa = a.sidx[(long)seq_n * a.si_stride + 0];
        const int sf = a.sidx[(long)seq_n * a.si_stride + 3];
        if (sf >= 0 && sf != sa) {
            float* rec0 = a.st + (long)sf * a.st_slot + (long)h * a.st_head;
            rec0[576 + tid] = 0.0f;
        }
    }
}

// Pass B: Ultra-low-VGPR 96-WG (3.0 WGs/WGP across all 32 WGPs!) 256-thread (8-wave) exact FP32 GDP scan:
// 8 v-groups x H heads = 96 WGs, 8 v_rows/WG (1 wave = 1 v_row = 32 sub-lanes x 4 floats = 1 float4 state s!),
// parallel pre-barrier expf, and fully unrolled nt==8 inner recurrence!
__global__ __launch_bounds__(256)
void m5_gdp_pf_scan_kernel(M5GdpArgs a, const float* __restrict__ prep, float* __restrict__ oraw,
                           int seq_n, int t0) {
    const int bos = a.cu[seq_n];
    const int T   = a.cu[seq_n + 1] - bos;
    const int tc  = (T - t0) < kGdpPfChunk ? (T - t0) : kGdpPfChunk;
    const int bid = (int)blockIdx.x;
    const int h   = bid >> 3;
    const int vg  = bid & 7; // 0..7 -> 8 v_rows per 8-wave WG!
    if (tc <= 0 || h >= a.H) return;

    const int sa = a.sidx[(long)seq_n * a.si_stride + 0];
    if (sa < 0) return;
    const bool load_prev = (t0 > 0) || (a.ctx_lens && a.ctx_lens[seq_n] > 0);

    const int tid     = (int)threadIdx.x; // 0..255
    const int v_local = tid >> 5;         // 0..7 (1 wave per v_row!)
    const int lane    = tid & 31;         // 0..31 (32 sub-lanes x 4 floats = 128!)
    const int v_row   = (vg << 3) | v_local; // 0..63
    const int k0      = lane << 2;           // 0..124 (4 floats per lane)

    float* const st_anc = a.st + (long)sa * a.st_slot + (long)h * a.st_head;
    float4 s = load_prev ? *(const float4*)(st_anc + v_row * kGdpK + k0)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    __shared__ alignas(16) float s_qk[8][516];
    __shared__ float s_eg[8];
    __shared__ float s_b[8][3];
    __shared__ float s_v[8][3][8];

    const int ld_half = tid >> 7;         // 0 or 1
    const int ld_col4 = (tid & 127) << 2; // 0..508 (128 threads = full 512-float coalesced row!)

    auto step_u = [&](int tr0, int u) {
        const float eg = s_eg[u];
        s.x *= eg; s.y *= eg; s.z *= eg; s.w *= eg;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const float4 kv = *(const float4*)(&s_qk[u][128 + p * 128 + k0]);
            const float dot = r4d_wave_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
            const float uv  = (s_v[u][p][v_local] - dot) * s_b[u][p];
            s.x += uv * kv.x; s.y += uv * kv.y; s.z += uv * kv.z; s.w += uv * kv.w;
        }
        const float4 qv = *(const float4*)(&s_qk[u][k0]);
        const float odot = r4d_wave_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) {
            oraw[((long)(tr0 + u) * a.H + h) * 64 + v_row] = odot * kGdpQScale;
        }
    };

    for (int tr0 = 0; tr0 < tc; tr0 += 8) {
        const int nt = (tc - tr0 < 8) ? (tc - tr0) : 8;
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int u = (pair << 1) | ld_half;
            if (u < nt) {
                const float* pr = prep + ((long)(tr0 + u) * a.H + h) * kGdpPfPrepStride;
                *(float4*)(&s_qk[u][ld_col4]) = *(const float4*)(pr + ld_col4);
            }
        }
        if (v_local < nt) {
            const float* pr = prep + ((long)(tr0 + v_local) * a.H + h) * kGdpPfPrepStride;
            if (lane < 8) {
                const int vr = (vg << 3) | lane;
                s_v[v_local][0][lane] = pr[512 + 0 * 64 + vr];
                s_v[v_local][1][lane] = pr[512 + 1 * 64 + vr];
                s_v[v_local][2][lane] = pr[512 + 2 * 64 + vr];
            } else if (lane == 8) {
                s_eg[v_local] = expf(pr[704]);
            } else if (lane < 12) {
                s_b[v_local][lane - 9] = pr[704 + (lane - 8)];
            }
        }
        __syncthreads();

        if (nt == 8) {
#pragma unroll
            for (int u = 0; u < 8; ++u) step_u(tr0, u);
        } else {
            for (int u = 0; u < nt; ++u) step_u(tr0, u);
        }
        __syncthreads();
    }

    *(float4*)(st_anc + v_row * kGdpK + k0) = s;
}

// Pass B1 (Zero-Spill Pure-WMMA Chunkwise WY Parallel Prep, T >= 64):
// 1 WG (128 threads = 4 waves) per (16-token chunk c, head h) -> up to 1,536 parallel WGs!
// Eliminates all dynamically indexed register arrays (0 bytes of DRAM scratch spill!) and computes
// KK^T, QK^T, W = T_scaled @ K, and U = T @ V via 3-term Ozaki BF16 RDNA4 WMMA.
__global__ __launch_bounds__(128)
void m5_gdp_pf_wy_prep_kernel(M5GdpArgs a, const float* __restrict__ prep,
                              M5GdpWyChunk* __restrict__ wy_buf,
                              int seq_n, int t0) {
    const int bos = a.cu[seq_n];
    const int T   = a.cu[seq_n + 1] - bos;
    const int tc  = (T - t0) < kGdpPfChunk ? (T - t0) : kGdpPfChunk;
    const int n_chunks = (tc + 15) >> 4;
    const int bid = (int)blockIdx.x;
    const int c   = bid / a.H;
    const int h   = bid - c * a.H;
    if (tc <= 0 || c >= n_chunks) return;

    const int tr0 = c << 4;
    const int nt  = (tc - tr0 < 16) ? (tc - tr0) : 16;
    const int Mc  = nt * 3;

    const int tid  = (int)threadIdx.x; // 0..127 (also column d = tid)
    const int wave = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int hf   = lane >> 4;        // 0 or 1
    const int l16  = lane & 15;        // 0..15

    union WyStageA {
        struct {
            uint16_t k_hi[48][128];
            uint16_t k_lo[48][128];
        } k;
        struct {
            uint16_t kt_hi[128][48];
            uint16_t kt_lo[128][48];
        } kt;
    };
    union WyStageB {
        struct {
            uint16_t q_hi[16][128];
            uint16_t q_lo[16][128];
        } q;
        struct {
            float    t_f[48][49];
            uint16_t ts_hi[48][48];
            uint16_t ts_lo[48][48];
        } sol;
        struct {
            uint16_t t_hi[48][48];
            uint16_t t_lo[48][48];
            uint16_t vt_hi[64][48];
            uint16_t vt_lo[64][48];
        } tv;
    };
    __shared__ alignas(16) WyStageA s_wa;
    __shared__ alignas(16) WyStageB s_wb;
    __shared__ float s_a[48][49];
    __shared__ float s_gamma[48];
    __shared__ float s_beta[48];

    M5GdpWyChunk* wy = wy_buf + ((long)c * a.H + h);

    if (tid == 0) {
        float g_acc = 0.0f;
        for (int u = 0; u < 16; ++u) {
            if (u < nt) {
                const float* pr = prep + ((long)(tr0 + u) * a.H + h) * kGdpPfPrepStride;
                g_acc += pr[704];
                s_gamma[3 * u + 0] = g_acc;
                s_gamma[3 * u + 1] = g_acc;
                s_gamma[3 * u + 2] = g_acc;
                s_beta[3 * u + 0]  = pr[705];
                s_beta[3 * u + 1]  = pr[706];
                s_beta[3 * u + 2]  = pr[707];
            } else {
                s_gamma[3 * u + 0] = g_acc;
                s_gamma[3 * u + 1] = g_acc;
                s_gamma[3 * u + 2] = g_acc;
                s_beta[3 * u + 0]  = 0.0f;
                s_beta[3 * u + 1]  = 0.0f;
                s_beta[3 * u + 2]  = 0.0f;
            }
        }
        wy->eg_chunk = expf(s_gamma[Mc - 1]);
    }
    __syncthreads();

    const float g_last = s_gamma[Mc - 1];

    // Phase 1: Stream Q & K scalars directly to LDS + wy->{q, kt} (0 register arrays!)
    for (int u = 0; u < 16; ++u) {
        if (u < nt) {
            const float* pr = prep + ((long)(tr0 + u) * a.H + h) * kGdpPfPrepStride;
            const float qv = pr[tid];
            const uint16_t qhi = m5_bf16(qv);
            s_wb.q.q_hi[u][tid] = qhi;
            s_wb.q.q_lo[u][tid] = m5_bf16(qv - m5_bf(qhi));

            const float qd = kGdpQScale * expf(s_gamma[3 * u + 2]) * qv;
            const uint16_t qd_hi = m5_bf16(qd);
            wy->q_hi[u][tid] = qd_hi;
            wy->q_lo[u][tid] = m5_bf16(qd - m5_bf(qd_hi));

#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int m = 3 * u + p;
                const float kv = pr[128 + p * 128 + tid];
                const uint16_t khi = m5_bf16(kv);
                s_wa.k.k_hi[m][tid] = khi;
                s_wa.k.k_lo[m][tid] = m5_bf16(kv - m5_bf(khi));

                const float kend = expf(g_last - s_gamma[m]) * kv;
                const uint16_t ke_hi = m5_bf16(kend);
                wy->kt_hi[tid][m] = ke_hi;
                wy->kt_lo[tid][m] = m5_bf16(kend - m5_bf(ke_hi));
            }
        } else {
            s_wb.q.q_hi[u][tid] = 0;
            s_wb.q.q_lo[u][tid] = 0;
            wy->q_hi[u][tid] = 0;
            wy->q_lo[u][tid] = 0;
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int m = 3 * u + p;
                s_wa.k.k_hi[m][tid] = 0;
                s_wa.k.k_lo[m][tid] = 0;
                wy->kt_hi[tid][m] = 0;
                wy->kt_lo[tid][m] = 0;
            }
        }
    }
    __syncthreads();

    // 1a. Lower-triangular K @ K^T -> strictly-lower A[48, 48] via 3-term Ozaki BF16 WMMA
    static constexpr int kTriR[6] = { 0, 1, 1, 2, 2, 2 };
    static constexpr int kTriC[6] = { 0, 0, 1, 0, 1, 2 };
    for (int tile = wave; tile < 6; tile += 4) {
        const int rt = kTriR[tile];
        const int ct = kTriC[tile];
        m5_v8f acc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int d0 = 16 * kb + 8 * hf;
            const uint4 ah = *(const uint4*)(&s_wa.k.k_hi[16 * rt + l16][d0]);
            const uint4 al = *(const uint4*)(&s_wa.k.k_lo[16 * rt + l16][d0]);
            const uint4 bh = *(const uint4*)(&s_wa.k.k_hi[16 * ct + l16][d0]);
            const uint4 bl = *(const uint4*)(&s_wa.k.k_lo[16 * ct + l16][d0]);
            acc = m5_wmma_bf16(ah, bh, acc);
            acc = m5_wmma_bf16(ah, bl, acc);
            acc = m5_wmma_bf16(al, bh, acc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r   = 16 * rt + 8 * hf + e;
            const int col = 16 * ct + l16;
            s_a[r][col] = (r > col && r < Mc)
                ? (s_beta[r] * expf(s_gamma[r] - s_gamma[col]) * acc[e])
                : 0.0f;
        }
    }

    // 1b. Causal Q @ K^T -> M_QK[16, 48] via 3-term Ozaki BF16 WMMA
    if (wave < 3) {
        const int ct = wave;
        m5_v8f qk = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            const int d0 = 16 * kb + 8 * hf;
            const uint4 qh = *(const uint4*)(&s_wb.q.q_hi[l16][d0]);
            const uint4 ql = *(const uint4*)(&s_wb.q.q_lo[l16][d0]);
            const uint4 kh = *(const uint4*)(&s_wa.k.k_hi[16 * ct + l16][d0]);
            const uint4 kl = *(const uint4*)(&s_wa.k.k_lo[16 * ct + l16][d0]);
            qk = m5_wmma_bf16(qh, kh, qk);
            qk = m5_wmma_bf16(qh, kl, qk);
            qk = m5_wmma_bf16(ql, kh, qk);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int u = 8 * hf + e;
            const int n = 16 * ct + l16;
            const float mv = (u < nt && n <= 3 * u + 2)
                ? (kGdpQScale * expf(s_gamma[3 * u + 2] - s_gamma[n]) * qk[e])
                : 0.0f;
            const uint16_t mhi = m5_bf16(mv);
            wy->m_hi[u][n] = mhi;
            wy->m_lo[u][n] = m5_bf16(mv - m5_bf(mhi));
        }
    }
    __syncthreads();

    // Phase 2: Column-parallel FP32 solve (I + s_a) T = diag(beta) into s_wb.sol.t_f + stage K^T
    if (tid < 48) {
        const int col = tid;
        if (col < Mc) {
            for (int r = 0; r < col; ++r) s_wb.sol.t_f[r][col] = 0.0f;
            s_wb.sol.t_f[col][col] = s_beta[col];
            for (int r = col + 1; r < Mc; ++r) {
                float sum = 0.0f;
                for (int j = col; j < r; ++j) sum += s_a[r][j] * s_wb.sol.t_f[j][col];
                s_wb.sol.t_f[r][col] = -sum;
            }
            for (int r = Mc; r < 48; ++r) s_wb.sol.t_f[r][col] = 0.0f;
        } else {
            for (int r = 0; r < 48; ++r) s_wb.sol.t_f[r][col] = 0.0f;
        }
    }
    for (int u = 0; u < 16; ++u) {
        if (u < nt) {
            const float* pr = prep + ((long)(tr0 + u) * a.H + h) * kGdpPfPrepStride;
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int m = 3 * u + p;
                const float kv = pr[128 + p * 128 + tid];
                const uint16_t khi = m5_bf16(kv);
                s_wa.kt.kt_hi[tid][m] = khi;
                s_wa.kt.kt_lo[tid][m] = m5_bf16(kv - m5_bf(khi));
            }
        } else {
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int m = 3 * u + p;
                s_wa.kt.kt_hi[tid][m] = 0;
                s_wa.kt.kt_lo[tid][m] = 0;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 48 * 48; idx += 128) {
        const int r = idx / 48;
        const int n = idx - r * 48;
        const float tv = s_wb.sol.t_f[r][n];
        s_a[r][n] = tv;
        const float tsv = (n < Mc) ? (tv * expf(s_gamma[n])) : 0.0f;
        const uint16_t tshi = m5_bf16(tsv);
        s_wb.sol.ts_hi[r][n] = tshi;
        s_wb.sol.ts_lo[r][n] = m5_bf16(tsv - m5_bf(tshi));
    }
    __syncthreads();

    // 2b. W[48, 128] = T_scaled[48, 48] @ (K^T[128, 48])^T via 3-term Ozaki BF16 WMMA
    for (int tile = wave; tile < 24; tile += 4) {
        const int rt = tile >> 3;
        const int ct = tile & 7;
        m5_v8f wacc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            const int m_off = 16 * mt + 8 * hf;
            const uint4 tsh = *(const uint4*)(&s_wb.sol.ts_hi[16 * rt + l16][m_off]);
            const uint4 tsl = *(const uint4*)(&s_wb.sol.ts_lo[16 * rt + l16][m_off]);
            const uint4 kth = *(const uint4*)(&s_wa.kt.kt_hi[16 * ct + l16][m_off]);
            const uint4 ktl = *(const uint4*)(&s_wa.kt.kt_lo[16 * ct + l16][m_off]);
            wacc = m5_wmma_bf16(tsh, kth, wacc);
            wacc = m5_wmma_bf16(tsh, ktl, wacc);
            wacc = m5_wmma_bf16(tsl, kth, wacc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = 16 * rt + 8 * hf + e;
            const int d = 16 * ct + l16;
            const float wv = (m < Mc) ? wacc[e] : 0.0f;
            const uint16_t whi = m5_bf16(wv);
            wy->w_hi[m][d] = whi;
            wy->w_lo[m][d] = m5_bf16(wv - m5_bf(whi));
        }
    }
    __syncthreads();

    // Phase 3: Stage T & V^T into s_wb.tv, then WMMA U[48, 64] = T[48, 48] @ (V^T[64, 48])^T
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        const int r = idx / 48;
        const int n = idx - r * 48;
        const float tv = s_a[r][n];
        const uint16_t thi = m5_bf16(tv);
        s_wb.tv.t_hi[r][n] = thi;
        s_wb.tv.t_lo[r][n] = m5_bf16(tv - m5_bf(thi));
    }
    if (tid < 64) {
        for (int u = 0; u < 16; ++u) {
            if (u < nt) {
                const float* pr = prep + ((long)(tr0 + u) * a.H + h) * kGdpPfPrepStride;
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int m = 3 * u + p;
                    const float vv = pr[512 + p * 64 + tid];
                    const uint16_t vhi = m5_bf16(vv);
                    s_wb.tv.vt_hi[tid][m] = vhi;
                    s_wb.tv.vt_lo[tid][m] = m5_bf16(vv - m5_bf(vhi));
                }
            } else {
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int m = 3 * u + p;
                    s_wb.tv.vt_hi[tid][m] = 0;
                    s_wb.tv.vt_lo[tid][m] = 0;
                }
            }
        }
    }
    __syncthreads();

    for (int tile = wave; tile < 12; tile += 4) {
        const int rt = tile >> 2;
        const int ct = tile & 3;
        m5_v8f uacc = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            const int m_off = 16 * mt + 8 * hf;
            const uint4 th = *(const uint4*)(&s_wb.tv.t_hi[16 * rt + l16][m_off]);
            const uint4 tl = *(const uint4*)(&s_wb.tv.t_lo[16 * rt + l16][m_off]);
            const uint4 vh = *(const uint4*)(&s_wb.tv.vt_hi[16 * ct + l16][m_off]);
            const uint4 vl = *(const uint4*)(&s_wb.tv.vt_lo[16 * ct + l16][m_off]);
            uacc = m5_wmma_bf16(th, vh, uacc);
            uacc = m5_wmma_bf16(th, vl, uacc);
            uacc = m5_wmma_bf16(tl, vh, uacc);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = 16 * rt + 8 * hf + e;
            const int v = 16 * ct + l16;
            wy->u_mat[m][v] = (m < Mc) ? uacc[e] : 0.0f;
        }
    }
}

// Pass B2 (Chunkwise Ozaki-BF16 WMMA Scan, T >= 64):
// 4 V-tiles (16 rows each) x H heads = 48 WGs (128 threads = 4 waves/WG, 16 VGPRs state/lane).
// Advances 48 rank-1 GDP updates per chunk in 51 RDNA4 WMMA instructions (48x fewer serial steps!).
__global__ __launch_bounds__(128)
void m5_gdp_pf_wy_scan_kernel(M5GdpArgs a, const M5GdpWyChunk* __restrict__ wy_buf,
                              float* __restrict__ oraw, int seq_n, int t0) {
    const int bos = a.cu[seq_n];
    const int T   = a.cu[seq_n + 1] - bos;
    const int tc  = (T - t0) < kGdpPfChunk ? (T - t0) : kGdpPfChunk;
    const int n_chunks = (tc + 15) >> 4;
    const int bid = (int)blockIdx.x;
    const int h   = bid >> 2;
    const int vt  = bid & 3; // 0..3 -> v_row = 16*vt + 0..15
    if (tc <= 0 || h >= a.H) return;

    const int sa = a.sidx[(long)seq_n * a.si_stride + 0];
    if (sa < 0) return;
    const bool load_prev = (t0 > 0) || (a.ctx_lens && a.ctx_lens[seq_n] > 0);

    const int tid  = (int)threadIdx.x; // 0..127
    const int wave = tid >> 5;         // 0..3 -> k_col = 32*wave + 0..31
    const int lane = tid & 31;
    const int hf   = lane >> 4;        // 0 or 1
    const int l16  = lane & 15;        // 0..15

    float* const st_anc = a.st + (long)sa * a.st_slot + (long)h * a.st_head;
    m5_v8f s[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        if (load_prev) {
            const float* sp = st_anc + (16 * vt + l16) * kGdpK + 32 * wave + 16 * b + 8 * hf;
            const float4 f0 = *(const float4*)(sp + 0);
            const float4 f1 = *(const float4*)(sp + 4);
            s[b] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
        } else {
            s[b] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        }
    }

    __shared__ float s_part[4][64][17];
    __shared__ alignas(16) uint16_t s_dt_hi[16][48];
    __shared__ alignas(16) uint16_t s_dt_lo[16][48];

    for (int c = 0; c < n_chunks; ++c) {
        const int tr0 = c << 4;
        const int nt  = (tc - tr0 < 16) ? (tc - tr0) : 16;
        const int Mc  = nt * 3;
        const M5GdpWyChunk* wy = wy_buf + ((long)c * a.H + h);

        uint4 s_hi[2], s_lo[2];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint16_t hi[8], lo[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float val = s[b][e];
                const uint16_t h16 = m5_bf16(val);
                hi[e] = h16;
                lo[e] = m5_bf16(val - m5_bf(h16));
            }
            s_hi[b] = *(const uint4*)hi;
            s_lo[b] = *(const uint4*)lo;
        }

        // 1. Partial W[48, 128] @ S_vt[16, 128]^T and Q_dec[16, 128] @ S_vt[16, 128]^T
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            m5_v8f ws = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int k_off = 32 * wave + 16 * b + 8 * hf;
                const uint4 wh = *(const uint4*)(&wy->w_hi[16 * mt + l16][k_off]);
                const uint4 wl = *(const uint4*)(&wy->w_lo[16 * mt + l16][k_off]);
                ws = m5_wmma_bf16(wh, s_hi[b], ws);
                ws = m5_wmma_bf16(wh, s_lo[b], ws);
                ws = m5_wmma_bf16(wl, s_hi[b], ws);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) s_part[wave][16 * mt + 8 * hf + e][l16] = ws[e];
        }
        {
            m5_v8f qs = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int k_off = 32 * wave + 16 * b + 8 * hf;
                const uint4 qh = *(const uint4*)(&wy->q_hi[l16][k_off]);
                const uint4 ql = *(const uint4*)(&wy->q_lo[l16][k_off]);
                qs = m5_wmma_bf16(qh, s_hi[b], qs);
                qs = m5_wmma_bf16(qh, s_lo[b], qs);
                qs = m5_wmma_bf16(ql, s_hi[b], qs);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) s_part[wave][48 + 8 * hf + e][l16] = qs[e];
        }
        __syncthreads();

        // 2. Delta_vt[48, 16] = U_vt - W @ S_vt^T -> transposed 2-term Ozaki s_dt[16, 48]
        for (int idx = tid; idx < 48 * 16; idx += 128) {
            const int m = idx >> 4;
            const int v_sub = idx & 15;
            const float dval = (m < Mc)
                ? (wy->u_mat[m][16 * vt + v_sub] -
                   (s_part[0][m][v_sub] + s_part[1][m][v_sub] + s_part[2][m][v_sub] + s_part[3][m][v_sub]))
                : 0.0f;
            const uint16_t dhi = m5_bf16(dval);
            s_dt_hi[v_sub][m] = dhi;
            s_dt_lo[v_sub][m] = m5_bf16(dval - m5_bf(dhi));
        }
        __syncthreads();

        // 3a. Wave 0 computes O_vt[16, 16] = Q_dec @ S_vt^T + M_QK @ Delta_vt
        if (wave == 0) {
            m5_v8f o_acc;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int u = 8 * hf + e;
                o_acc[e] = s_part[0][48 + u][l16] + s_part[1][48 + u][l16] +
                           s_part[2][48 + u][l16] + s_part[3][48 + u][l16];
            }
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
                const int m_off = 16 * mt + 8 * hf;
                const uint4 mh = *(const uint4*)(&wy->m_hi[l16][m_off]);
                const uint4 ml = *(const uint4*)(&wy->m_lo[l16][m_off]);
                const uint4 dh = *(const uint4*)(&s_dt_hi[l16][m_off]);
                const uint4 dl = *(const uint4*)(&s_dt_lo[l16][m_off]);
                o_acc = m5_wmma_bf16(mh, dh, o_acc);
                o_acc = m5_wmma_bf16(mh, dl, o_acc);
                o_acc = m5_wmma_bf16(ml, dh, o_acc);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int u = 8 * hf + e;
                if (u < nt) {
                    oraw[((long)(tr0 + u) * a.H + h) * 64 + 16 * vt + l16] = o_acc[e];
                }
            }
        }

        // 3b. All 4 waves update S_vt <- eg_chunk * S_vt + Delta_vt^T @ K_end
        const float eg_c = wy->eg_chunk;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s[b][e] *= eg_c;
            const int k_row = 32 * wave + 16 * b + l16;
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
                const int m_off = 16 * mt + 8 * hf;
                const uint4 kh = *(const uint4*)(&wy->kt_hi[k_row][m_off]);
                const uint4 kl = *(const uint4*)(&wy->kt_lo[k_row][m_off]);
                const uint4 dh = *(const uint4*)(&s_dt_hi[l16][m_off]);
                const uint4 dl = *(const uint4*)(&s_dt_lo[l16][m_off]);
                s[b] = m5_wmma_bf16(kh, dh, s[b]);
                s[b] = m5_wmma_bf16(kh, dl, s[b]);
                s[b] = m5_wmma_bf16(kl, dh, s[b]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        float* sp = st_anc + (16 * vt + l16) * kGdpK + 32 * wave + 16 * b + 8 * hf;
        *(float4*)(sp + 0) = make_float4(s[b][0], s[b][1], s[b][2], s[b][3]);
        *(float4*)(sp + 4) = make_float4(s[b][4], s[b][5], s[b][6], s[b][7]);
    }
}

// Pass C: parallel silu(z) + RMSNorm(64) + optional FWHT128 i8g across all (tr, h)
template <int PAIR_ROT>
__global__ __launch_bounds__(128)
void m5_gdp_pf_norm_kernel(M5GdpArgs a, const float* __restrict__ oraw,
                           int seq_n, int t0) {
    const int bos = a.cu[seq_n];
    const int T   = a.cu[seq_n + 1] - bos;
    const int tc  = (T - t0) < kGdpPfChunk ? (T - t0) : kGdpPfChunk;
    if (tc <= 0) return;
    if constexpr (PAIR_ROT) {
        const int half_h = a.H >> 1;
        const int bid = (int)blockIdx.x;
        const int tr = bid / half_h;
        const int hp = bid - tr * half_h;
        if (tr >= tc) return;
        const int tid = (int)threadIdx.x; // 0..127
        const int sub_h = tid >> 6;       // 0 or 1
        const int v_row = tid & 63;       // 0..63
        const int wave  = tid >> 5;       // 0..3
        const int lane  = tid & 31;
        const int h = hp * 2 + sub_h;
        const int row = bos + t0 + tr;

        __shared__ float s_wsum[4];
        __shared__ uint16_t s_ob128[128];

        const float zv = m5_bf(a.qkvz[(long)row * a.qkvz_ld + a.H * 704 + h * 64 + v_row]);
        const float ov = oraw[((long)tr * a.H + h) * 64 + v_row] * m5_silu(zv);
        const float wsq = r4d_wave_sum(ov * ov);
        if (lane == 0) s_wsum[wave] = wsq;
        __syncthreads();

        const float inv = rsqrtf((s_wsum[sub_h * 2 + 0] + s_wsum[sub_h * 2 + 1]) * (1.0f / 64.0f) + a.eps);
        const float nw = m5_ld_w(a.o_norm, (long)h * 64 + v_row, a.on_bf16);
        const uint16_t b = m5_bf16(ov * inv * nw);
        if (a.out) a.out[(long)row * a.out_ld + h * 64 + v_row] = b;
        s_ob128[sub_h * 64 + v_row] = b;
        __syncthreads();

        if (tid < 32) {
            m5_wave_had128(s_ob128, tid,
                           a.out_q + (long)row * a.oq_ld + hp * 128,
                           a.out_s + (long)row * a.os_ld + hp);
        }
    } else {
        const int bid = (int)blockIdx.x;
        const int tr = bid / a.H;
        const int h  = bid - tr * a.H;
        if (tr >= tc) return;
        const int tid = (int)threadIdx.x;
        if (tid >= 64) return;
        const int wave = tid >> 5, lane = tid & 31;
        const int row = bos + t0 + tr;
        __shared__ float s_wsum[2];

        const float zv = m5_bf(a.qkvz[(long)row * a.qkvz_ld + a.H * 704 + h * 64 + tid]);
        const float ov = oraw[((long)tr * a.H + h) * 64 + tid] * m5_silu(zv);
        const float wsq = r4d_wave_sum(ov * ov);
        if (lane == 0) s_wsum[wave] = wsq;
        r4d_lds_barrier();
        const float inv = rsqrtf((s_wsum[0] + s_wsum[1]) * (1.0f / 64.0f) + a.eps);
        const float nw = m5_ld_w(a.o_norm, (long)h * 64 + tid, a.on_bf16);
        a.out[(long)row * a.out_ld + h * 64 + tid] = m5_bf16(ov * inv * nw);
    }
}

/* ================================================================== 6. mistral5_kv_store */

struct M5KvStoreArgs {
    const uint16_t* k; long k_ld;
    const uint16_t* v; long v_ld;
    const int*      slot_map;
    uint16_t*       kv;
    int M, kv_heads, hd, bs, n_blocks;
};

template <class CH>
__global__ __launch_bounds__(256)
void m5_kv_store_kernel(M5KvStoreArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    const int m = (int)blockIdx.x;
    if (m < a.M) {
        const int slot = a.slot_map[m];
        if (slot >= 0) {
            const int blk = slot / a.bs;
            const int off = slot - blk * a.bs;
            if (blk < a.n_blocks) {
                const int hd8 = a.hd >> 3;
                const long blk_stride = (long)a.kv_heads * a.bs * (2 * a.hd);
                const long h_stride   = (long)a.bs * (2 * a.hd);
                const long s_stride   = (long)(2 * a.hd);
                for (int idx = (int)threadIdx.x; idx < a.kv_heads * hd8; idx += 256) {
                    const int h = idx / hd8;
                    const int d8 = idx - h * hd8;
                    const int d = d8 << 3;
                    uint16_t* dst = a.kv + (long)blk * blk_stride + (long)h * h_stride + (long)off * s_stride;
                    *(uint4*)(dst + d)        = *(const uint4*)(a.k + (long)m * a.k_ld + (long)h * a.hd + d);
                    *(uint4*)(dst + a.hd + d) = *(const uint4*)(a.v + (long)m * a.v_ld + (long)h * a.hd + d);
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== 7. mistral5_dsa_index_store */

struct M5DsaIdxStoreArgs {
    const uint16_t* k_raw; long k_ld;
    const void* w_norm; int wn_bf16;
    const void* b_norm; int bn_bf16;
    const int* slot_map;
    uint16_t* kv_idx;
    const int* slot_map_box;
    uint16_t* kv_box;
    int M, bs, n_blocks, n_blocks_box;
    float eps;
};

template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_index_store_kernel(M5DsaIdxStoreArgs a) {
    if (CH::on) r4d_chain_wait_vec();
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int m = (int)blockIdx.x * 8 + wave;
    if (m < a.M) {
        const int slot = a.slot_map[m];
        if (slot >= 0) {
            const int blk = slot / a.bs;
            const int off = slot - blk * a.bs;
            if (blk < a.n_blocks) {
                const uint16_t* kr = a.k_raw + (long)m * a.k_ld;
                float v[4];
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] = m5_bf(kr[lane * 4 + j]);
                    sum += v[j];
                }
                const float mean = r4d_wave_sum(sum) * (1.0f / 128.0f);
                float var_sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float d = v[j] - mean;
                    v[j] = d;
                    var_sum += d * d;
                }
                const float inv = rsqrtf(r4d_wave_sum(var_sum) * (1.0f / 128.0f) + a.eps);
                uint16_t* dst = a.kv_idx + ((long)blk * a.bs + off) * 128L + lane * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = lane * 4 + j;
                    const float w = m5_ld_w(a.w_norm, c, a.wn_bf16);
                    const float b = m5_ld_w(a.b_norm, c, a.bn_bf16);
                    dst[j] = m5_bf16(v[j] * inv * w + b);
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Updates [mean_mid[128] BF16, float4 R32[0..3] L2 sub-ball radii] in kv_box[blk_b] (136/256 bf16s used).
// Arithmetic mean minimizes Euclidean radius; 4x32-dim Cauchy-Schwarz L2 sub-balls cut UB looseness ~3x
// and eliminate all radius WMMA / vector loads!
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_page_box_update_kernel(M5DsaIdxStoreArgs a) {
    if (CH::on) r4d_chain_wait();
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int m = (int)blockIdx.x * 8 + wave;
    if (m < a.M) {
        const int sk = a.slot_map[m];
        const int sb = a.slot_map_box[m];
        if (sk >= 0 && sb >= 0) {
            const int blk_k = sk >> 4;
            const int blk_b = sb >> 4;
            const bool first_in_run = (m == 0) || (a.slot_map[m - 1] < 0) || ((a.slot_map[m - 1] >> 4) != blk_k);
            if (first_in_run && blk_k < a.n_blocks && blk_b < a.n_blocks_box) {
                const int d0 = lane * 4;
                uint2 kv_reg[16];
                float ksum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (int off = 0; off < 16; ++off) {
                    const uint2 v = *(const uint2*)(a.kv_idx + ((long)blk_k * 16 + off) * 128L + d0);
                    kv_reg[off] = v;
                    ksum[0] += __uint_as_float((v.x & 0xFFFFu) << 16);
                    ksum[1] += __uint_as_float(v.x & 0xFFFF0000u);
                    ksum[2] += __uint_as_float((v.y & 0xFFFFu) << 16);
                    ksum[3] += __uint_as_float(v.y & 0xFFFF0000u);
                }
                uint16_t mb[4];
                float mf[4];
                float m_sq = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mb[j] = m5_bf16(ksum[j] * (1.0f / 16.0f));
                    mf[j] = m5_bf(mb[j]);
                    m_sq += mf[j] * mf[j];
                }
                m_sq += r4d_xor_lane<1>(m_sq);
                m_sq += r4d_xor_lane<2>(m_sq);
                m_sq += r4d_xor_lane<4>(m_sq);
                const float m_norm32 = sqrtf(fmaxf(0.0f, m_sq));

                float max_r2 = 0.0f;
#pragma unroll
                for (int off = 0; off < 16; ++off) {
                    const uint2 v = kv_reg[off];
                    const float d_0 = __uint_as_float((v.x & 0xFFFFu) << 16) - mf[0];
                    const float d_1 = __uint_as_float(v.x & 0xFFFF0000u)      - mf[1];
                    const float d_2 = __uint_as_float((v.y & 0xFFFFu) << 16) - mf[2];
                    const float d_3 = __uint_as_float(v.y & 0xFFFF0000u)      - mf[3];
                    float r2 = d_0 * d_0 + d_1 * d_1 + d_2 * d_2 + d_3 * d_3;
                    r2 += r4d_xor_lane<1>(r2);
                    r2 += r4d_xor_lane<2>(r2);
                    r2 += r4d_xor_lane<4>(r2);
                    max_r2 = fmaxf(max_r2, r2);
                }
                // Strict IEEE-754 upper bound including FP32/WMMA associativity margin
                const float r32 = sqrtf(fmaxf(0.0f, max_r2)) * 1.00005f + (128.0f * 1.1920929e-7f) * m_norm32;

                uint16_t* bp = a.kv_box + (long)blk_b * 256L;
                *(uint2*)(bp + d0) = *(const uint2*)mb;
                if ((lane & 7) == 0) {
                    ((float*)(bp + 128))[lane >> 3] = r32;
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== 8. mistral5_dsa_score_topk */

static constexpr int kDsaChunkM = 512;

__device__ __forceinline__ int find_seq_of_row(const int* cu, int N_seq, int m) {
    int lo = 0, hi = N_seq - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (cu[mid] <= m) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ uint32_t build_tree_anc_mask(const int* par, int bos, int t) {
    uint32_t mask = 0u;
    int cur = t;
    for (int step = 0; step < 32 && cur >= 0; ++step) {
        mask |= (1u << cur);
        if (cur == 0) break;
        const int p = par[bos + cur];
        cur = (p < -1 || p >= cur) ? (cur - 1) : p;
    }
    return mask;
}

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    if (isnan(f)) f = -INFINITY;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

struct M5DsaScoreArgs {
    const uint16_t* q_idx; long q_ld;
    const void*     w_idx; long w_ld; int w_bf16;
    const uint16_t* kv_idx;
    const int*      bt; long bt_pitch;
    const uint16_t* kv_box;
    const int*      bt_box; long bt_box_pitch;
    const int*      positions;
    const int*      cu;
    const int*      par;
    float*          scores; long sc_ld;
    int*            sel;    long sel_ld;
    int*            n_sel;
    int m0, chunk_m, M, N_seq, bs, n_blocks, n_blocks_box, topk, max_kv, n_pages_max;
    float w_scale;
};

// Stage 1a (Decode / Tree): 1 query x 64 keys per WG.
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_score_kernel(M5DsaScoreArgs a) {
    if (CH::on) r4d_chain_wait();
    const int n_kblocks = (a.max_kv + 63) >> 6;
    const int bid = (int)blockIdx.x;
    const int lm = bid / n_kblocks;
    const int kb = bid - lm * n_kblocks;
    if (lm < a.chunk_m) {
        const int m = a.m0 + lm;
        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int T_seq = a.cu[seq + 1] - bos;
        const int t = m - bos;
        const int base_pos = a.par ? a.positions[bos] : (a.positions[m] + 1);
        const uint32_t anc_mask = a.par ? build_tree_anc_mask(a.par, bos, t) : 0u;
        const int n_vis_actual = a.par ? (base_pos + __popc(anc_mask)) : (a.positions[m] + 1);
        const int n_vis_span = a.par ? (base_pos + T_seq) : (a.positions[m] + 1);

        if (n_vis_actual <= a.topk) {
            if (kb == 0 && threadIdx.x == 0) a.n_sel[m] = -1;
        } else if (kb * 64 < n_vis_span) {
            __shared__ uint16_t sq[4][128];
            __shared__ float sw[4];
            const int tid = (int)threadIdx.x;
            const uint16_t* qr = a.q_idx + (long)m * a.q_ld;
            for (int i = tid; i < 512; i += 256) sq[i >> 7][i & 127] = qr[i];
            if (tid < 4) sw[tid] = m5_ld_w(a.w_idx, (long)m * a.w_ld + tid, a.w_bf16) * a.w_scale;
            __syncthreads();

            const int k_local = tid >> 2;  // 0..63
            const int sub     = tid & 3;   // 0..3
            const int d0      = sub * 32;
            const int j = kb * 64 + k_local;
            if (j < n_vis_span) {
                bool valid = true;
                if (a.par && j >= base_pos) {
                    valid = ((anc_mask >> (j - base_pos)) & 1u) != 0u;
                }
                if (!valid) {
                    if (sub == 0) a.scores[(long)lm * a.sc_ld + j] = -INFINITY;
                } else {
                    const int blk_idx = j / a.bs;
                    const int off     = j - blk_idx * a.bs;
                    const int phys    = a.bt[(long)seq * a.bt_pitch + blk_idx];
                    if (phys < 0 || phys >= a.n_blocks) {
                        if (sub == 0) a.scores[(long)lm * a.sc_ld + j] = -INFINITY;
                    } else {
                        const uint16_t* kp = a.kv_idx + ((long)phys * a.bs + off) * 128L + d0;
                        uint16_t kv[32];
                        *(uint4*)(kv +  0) = *(const uint4*)(kp +  0);
                        *(uint4*)(kv +  8) = *(const uint4*)(kp +  8);
                        *(uint4*)(kv + 16) = *(const uint4*)(kp + 16);
                        *(uint4*)(kv + 24) = *(const uint4*)(kp + 24);
                        float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const uint16_t* qh = sq[h] + d0;
                            float s = 0.0f;
#pragma unroll
                            for (int i = 0; i < 32; ++i) s += m5_bf(qh[i]) * m5_bf(kv[i]);
                            s += r4d_xor_lane<1>(s);
                            s += r4d_xor_lane<2>(s);
                            d[h] = s;
                        }
                        if (sub == 0) {
                            const float sc = sw[0] * fmaxf(0.0f, d[0])
                                           + sw[1] * fmaxf(0.0f, d[1])
                                           + sw[2] * fmaxf(0.0f, d[2])
                                           + sw[3] * fmaxf(0.0f, d[3]);
                            a.scores[(long)lm * a.sc_ld + j] = sc;
                        }
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Stage 1b (Prefill WMMA16): 16 queries x 64 keys per 128-thread (4-wave) WG on gfx1201 BF16 WMMA!
// Cuts kv_idx HBM reads 16x + causal triangle skip cuts prefill compute in half again!
__global__ __launch_bounds__(128)
void m5_dsa_score_wmma16_kernel(M5DsaScoreArgs a) {
    const int n_kblocks = (a.max_kv + 63) >> 6;
    const int n_qtiles  = (a.chunk_m + 15) >> 4;
    const int bid = (int)blockIdx.x;
    const int qt = bid / n_kblocks;
    const int kb = bid - qt * n_kblocks;
    if (qt >= n_qtiles) return;

    const int qm0 = a.m0 + qt * 16;
    const int nq  = (a.chunk_m - qt * 16 < 16) ? (a.chunk_m - qt * 16) : 16;
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;   // 0..3 -> 16 keys per wave
    const int lane = tid & 31;
    const int hf   = lane >> 4;  // 0 or 1
    const int l16  = lane & 15;  // 0..15

    __shared__ int s_seq[16];
    __shared__ int s_pos[16];
    __shared__ int s_max_pos;
    __shared__ int s_any_sparse;
    __shared__ __align__(16) uint16_t sq[64][128];
    __shared__ float sw[16][4];

    if (tid < 16) {
        if (tid < nq) {
            const int m = qm0 + tid;
            const int pos = a.positions[m];
            s_seq[tid] = find_seq_of_row(a.cu, a.N_seq, m);
            s_pos[tid] = pos;
            if (kb == 0 && pos + 1 <= a.topk) a.n_sel[m] = -1;
        } else {
            s_seq[tid] = -1;
            s_pos[tid] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int mp = -1, any = 0;
        for (int q = 0; q < nq; ++q) {
            if (s_pos[q] + 1 > a.topk) {
                any = 1;
                if (s_pos[q] > mp) mp = s_pos[q];
            }
        }
        s_max_pos = mp;
        s_any_sparse = any;
    }
    __syncthreads();

    // Causal triangle + dense-threshold early exit: 0 HBM reads when all 16 queries are <= topk or < kb*64!
    if (!s_any_sparse || kb * 64 > s_max_pos) return;

    // Stage 16 queries x 4 heads = 64 rows x 128 BF16s (16 uint4s/row = 1024 uint4s, 8 loads/thread)
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int r  = idx >> 4;        // 0..63
        const int d8 = (idx & 15) << 3; // 0..120
        const int q  = r >> 2;
        const int h  = r & 3;
        if (q < nq) {
            *(uint4*)(&sq[r][d8]) = *(const uint4*)(a.q_idx + (long)(qm0 + q) * a.q_ld + h * 128 + d8);
        } else {
            *(uint4*)(&sq[r][d8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        const int q = tid >> 2, h = tid & 3;
        sw[q][h] = (q < nq) ? (m5_ld_w(a.w_idx, (long)(qm0 + q) * a.w_ld + h, a.w_bf16) * a.w_scale) : 0.0f;
    }
    __syncthreads();

    const int j = kb * 64 + wave * 16 + l16;
    const bool same_seq = (s_seq[0] == s_seq[nq - 1]);

    if (same_seq) {
        const int seq = s_seq[0];
        bool valid_key = false;
        uint4 kf[8];
        if (j <= s_max_pos) {
            const int blk_idx = j / a.bs;
            const int off     = j - blk_idx * a.bs;
            const int phys    = a.bt[(long)seq * a.bt_pitch + blk_idx];
            if (phys >= 0 && phys < a.n_blocks) {
                valid_key = true;
                const uint16_t* kp = a.kv_idx + ((long)phys * a.bs + off) * 128L;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kf[i] = *(const uint4*)(kp + 16 * i + 8 * hf);
                }
            }
        }
        if (!valid_key) {
#pragma unroll
            for (int i = 0; i < 8; ++i) kf[i] = make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t * 4 >= nq) break;
            m5_v8f acc = { 0, 0, 0, 0, 0, 0, 0, 0 };
            const int r_q = t * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 qf = *(const uint4*)(&sq[r_q][16 * i + 8 * hf]);
                acc = m5_wmma_bf16(qf, kf[i], acc);
            }
            const int q0 = t * 4 + 2 * hf + 0;
            const int q1 = t * 4 + 2 * hf + 1;
            if (q0 < nq && s_pos[q0] + 1 > a.topk && j <= s_pos[q0]) {
                const float sc = valid_key
                    ? (sw[q0][0] * fmaxf(0.0f, acc[0]) + sw[q0][1] * fmaxf(0.0f, acc[1]) +
                       sw[q0][2] * fmaxf(0.0f, acc[2]) + sw[q0][3] * fmaxf(0.0f, acc[3]))
                    : -INFINITY;
                a.scores[(long)(qt * 16 + q0) * a.sc_ld + j] = sc;
            }
            if (q1 < nq && s_pos[q1] + 1 > a.topk && j <= s_pos[q1]) {
                const float sc = valid_key
                    ? (sw[q1][0] * fmaxf(0.0f, acc[4]) + sw[q1][1] * fmaxf(0.0f, acc[5]) +
                       sw[q1][2] * fmaxf(0.0f, acc[6]) + sw[q1][3] * fmaxf(0.0f, acc[7]))
                    : -INFINITY;
                a.scores[(long)(qt * 16 + q1) * a.sc_ld + j] = sc;
            }
        }
    } else {
        // Multi-sequence boundary tile fallback (128 threads = 32 keys x 4 sub-lanes, 2 passes for 64 keys)
        const int sub = tid & 3;
        const int d0  = sub * 32;
        for (int pass = 0; pass < 2; ++pass) {
            const int jj = kb * 64 + pass * 32 + (tid >> 2);
            for (int q = 0; q < nq; ++q) {
                if (s_pos[q] + 1 <= a.topk || jj > s_pos[q]) continue;
                const int seq = s_seq[q];
                const int blk_idx = jj / a.bs;
                const int off     = jj - blk_idx * a.bs;
                const int phys    = a.bt[(long)seq * a.bt_pitch + blk_idx];
                if (phys < 0 || phys >= a.n_blocks) {
                    if (sub == 0) a.scores[(long)(qt * 16 + q) * a.sc_ld + jj] = -INFINITY;
                } else {
                    const uint16_t* kp = a.kv_idx + ((long)phys * a.bs + off) * 128L + d0;
                    float sc_tot = 0.0f;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float d = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) d += m5_bf(sq[q * 4 + h][d0 + i]) * m5_bf(kp[i]);
                        d += r4d_xor_lane<1>(d);
                        d += r4d_xor_lane<2>(d);
                        sc_tot += sw[q][h] * fmaxf(0.0f, d);
                    }
                    if (sub == 0) a.scores[(long)(qt * 16 + q) * a.sc_ld + jj] = sc_tot;
                }
            }
        }
    }
}

// Stage 2: Exact deterministic wave-privatized radix top-k over scores[lm, 0..n_vis_span-1].
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_radix_topk_kernel(M5DsaScoreArgs a) {
    if (CH::on) r4d_chain_wait();
    const int lm = (int)blockIdx.x;
    if (lm < a.chunk_m) {
        const int m = a.m0 + lm;
        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int T_seq = a.cu[seq + 1] - bos;
        const int t = m - bos;
        const int base_pos = a.par ? a.positions[bos] : (a.positions[m] + 1);
        const uint32_t anc_mask = a.par ? build_tree_anc_mask(a.par, bos, t) : 0u;
        const int n_vis_actual = a.par ? (base_pos + __popc(anc_mask)) : (a.positions[m] + 1);
        const int n_vis_span = a.par ? (base_pos + T_seq) : (a.positions[m] + 1);

        if (n_vis_actual <= a.topk) {
            if (threadIdx.x == 0) a.n_sel[m] = -1;
        } else {
            const int tid = (int)threadIdx.x;
            const int wave = tid >> 5, lane = tid & 31;
            const float* sc = a.scores + (long)lm * a.sc_ld;
            const bool vec4_ok = (((uintptr_t)sc & 15u) == 0u);
            const int n_vec4 = vec4_ok ? (n_vis_span & ~3) : 0;

            __shared__ uint32_t wh[8][256];
            __shared__ uint32_t s_tie[2048];
            __shared__ uint32_t s_prefix, s_mask;
            __shared__ int      s_rem, s_written, s_bcnt, s_done, s_tie_n;

            if (tid == 0) {
                s_prefix = 0u;
                s_mask = 0u;
                s_rem = a.topk;
                s_written = 0;
                s_bcnt = n_vis_span;
                s_done = 0;
            }
            __syncthreads();

            // Passes shift=24 and shift=16 using 8 wave-private histograms + float4 128-bit loads
            for (int shift = 24; shift >= 16; shift -= 8) {
                if (s_done) break;
                for (int w = 0; w < 8; ++w) wh[w][tid] = 0u;
                __syncthreads();
                const uint32_t pref = s_prefix, msk = s_mask;
                uint32_t* my_h = wh[wave];
                for (int j = tid * 4; j < n_vec4; j += 1024) {
                    const float4 v = *(const float4*)(sc + j);
                    const uint32_t k0 = f32_to_sortable_u32(v.x);
                    const uint32_t k1 = f32_to_sortable_u32(v.y);
                    const uint32_t k2 = f32_to_sortable_u32(v.z);
                    const uint32_t k3 = f32_to_sortable_u32(v.w);
                    if ((k0 & msk) == pref) atomicAdd(&my_h[(k0 >> shift) & 255u], 1u);
                    if ((k1 & msk) == pref) atomicAdd(&my_h[(k1 >> shift) & 255u], 1u);
                    if ((k2 & msk) == pref) atomicAdd(&my_h[(k2 >> shift) & 255u], 1u);
                    if ((k3 & msk) == pref) atomicAdd(&my_h[(k3 >> shift) & 255u], 1u);
                }
                for (int j = n_vec4 + tid; j < n_vis_span; j += 256) {
                    const uint32_t key = f32_to_sortable_u32(sc[j]);
                    if ((key & msk) == pref) atomicAdd(&my_h[(key >> shift) & 255u], 1u);
                }
                __syncthreads();
                const uint32_t tot_b = wh[0][tid] + wh[1][tid] + wh[2][tid] + wh[3][tid] +
                                       wh[4][tid] + wh[5][tid] + wh[6][tid] + wh[7][tid];
                __syncthreads();
                wh[0][tid] = tot_b;
                __syncthreads();
                if (tid == 0) {
                    int acc = 0, chosen = 0, c_chosen = 0;
                    for (int b = 255; b >= 0; --b) {
                        const int c = (int)wh[0][b];
                        if (acc + c >= s_rem) {
                            chosen = b;
                            c_chosen = c;
                            s_rem -= acc;
                            break;
                        }
                        acc += c;
                    }
                    s_prefix = pref | ((uint32_t)chosen << shift);
                    s_mask   = msk  | (0xFFu << shift);
                    s_bcnt   = c_chosen;
                    if (c_chosen == s_rem) {
                        // Every element in this bucket is taken: min key in bucket is s_prefix!
                        s_done = 1;
                    }
                }
                __syncthreads();
            }

            // Resolve remaining 16 bits in LDS when tie bucket fits in s_tie[2048] (>99.99% of calls!)
            if (!s_done && s_bcnt <= 2048) {
                if (tid == 0) s_tie_n = 0;
                __syncthreads();
                const uint32_t pref16 = s_prefix, msk16 = s_mask;
                for (int j = tid * 4; j < n_vec4; j += 1024) {
                    const float4 v = *(const float4*)(sc + j);
                    const uint32_t ks[4] = {
                        f32_to_sortable_u32(v.x), f32_to_sortable_u32(v.y),
                        f32_to_sortable_u32(v.z), f32_to_sortable_u32(v.w)
                    };
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if ((ks[q] & msk16) == pref16) {
                            const int idx = atomicAdd(&s_tie_n, 1);
                            if (idx < 2048) s_tie[idx] = ks[q];
                        }
                    }
                }
                for (int j = n_vec4 + tid; j < n_vis_span; j += 256) {
                    const uint32_t key = f32_to_sortable_u32(sc[j]);
                    if ((key & msk16) == pref16) {
                        const int idx = atomicAdd(&s_tie_n, 1);
                        if (idx < 2048) s_tie[idx] = key;
                    }
                }
                __syncthreads();
                const int tn = s_tie_n < 2048 ? s_tie_n : 2048;
                for (int shift = 8; shift >= 0; shift -= 8) {
                    if (s_done) break;
                    wh[0][tid] = 0u;
                    __syncthreads();
                    const uint32_t pref = s_prefix, msk = s_mask;
                    for (int i = tid; i < tn; i += 256) {
                        const uint32_t key = s_tie[i];
                        if ((key & msk) == pref) atomicAdd(&wh[0][(key >> shift) & 255u], 1u);
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0, chosen = 0, c_chosen = 0;
                        for (int b = 255; b >= 0; --b) {
                            const int c = (int)wh[0][b];
                            if (acc + c >= s_rem) {
                                chosen = b;
                                c_chosen = c;
                                s_rem -= acc;
                                break;
                            }
                            acc += c;
                        }
                        s_prefix = pref | ((uint32_t)chosen << shift);
                        s_mask   = msk  | (0xFFu << shift);
                        if (c_chosen == s_rem) s_done = 1;
                    }
                    __syncthreads();
                }
            } else if (!s_done) {
                for (int shift = 8; shift >= 0; shift -= 8) {
                    for (int w = 0; w < 8; ++w) wh[w][tid] = 0u;
                    __syncthreads();
                    const uint32_t pref = s_prefix, msk = s_mask;
                    uint32_t* my_h = wh[wave];
                    for (int j = tid; j < n_vis_span; j += 256) {
                        const uint32_t key = f32_to_sortable_u32(sc[j]);
                        if ((key & msk) == pref) atomicAdd(&my_h[(key >> shift) & 255u], 1u);
                    }
                    __syncthreads();
                    const uint32_t tot_b = wh[0][tid] + wh[1][tid] + wh[2][tid] + wh[3][tid] +
                                           wh[4][tid] + wh[5][tid] + wh[6][tid] + wh[7][tid];
                    __syncthreads();
                    wh[0][tid] = tot_b;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0, chosen = 0;
                        for (int b = 255; b >= 0; --b) {
                            const int c = (int)wh[0][b];
                            if (acc + c >= s_rem) {
                                chosen = b;
                                s_rem -= acc;
                                break;
                            }
                            acc += c;
                        }
                        s_prefix = pref | ((uint32_t)chosen << shift);
                        s_mask   = msk  | (0xFFu << shift);
                    }
                    __syncthreads();
                }
            }

            // Single-pass ascending-j emit: takes all (key > thresh) plus first eq_rem of (key == thresh)
            // when !s_done, or all (key >= thresh) when s_done! Monotonic j maximizes KV page cache hits!
            const uint32_t thresh = s_prefix;
            const bool take_all_ge = (s_done != 0);
            int* dst = a.sel + (long)m * a.sel_ld;
            __shared__ int s_wcnt[8], s_weq[8], s_eq_rem;
            if (tid == 0) s_eq_rem = s_rem;
            __syncthreads();

            for (int j0 = 0; j0 < n_vis_span; j0 += 256) {
                const int base_written = s_written;
                const int cur_eq_rem = s_eq_rem;
                const int j = j0 + tid;
                const uint32_t key = (j < n_vis_span) ? f32_to_sortable_u32(sc[j]) : 0u;
                const bool is_gt = (j < n_vis_span) && (take_all_ge ? (key >= thresh) : (key > thresh));
                const bool is_eq = (!take_all_ge) && (j < n_vis_span) && (key == thresh);
                const uint32_t m_eq = (uint32_t)__ballot(is_eq);
                if (lane == 0) s_weq[wave] = __popc(m_eq);
                __syncthreads();

                bool take = is_gt;
                if (is_eq) {
                    int eq_off = 0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (w < wave) eq_off += s_weq[w];
                    }
                    eq_off += __popc(m_eq & ((1u << lane) - 1u));
                    if (eq_off < cur_eq_rem) take = true;
                }

                const uint32_t mask = (uint32_t)__ballot(take);
                if (lane == 0) s_wcnt[wave] = __popc(mask);
                __syncthreads();
                int w_off = base_written;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < wave) w_off += s_wcnt[w];
                }
                if (take) {
                    const int pos = w_off + __popc(mask & ((1u << lane) - 1u));
                    if (pos < a.topk) dst[pos] = j;
                }
                __syncthreads();
                if (tid == 0) {
                    int tot = 0, tot_eq = 0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        tot += s_wcnt[w];
                        tot_eq += s_weq[w];
                    }
                    s_written = base_written + tot;
                    if (!take_all_ge) s_eq_rem = (cur_eq_rem > tot_eq) ? (cur_eq_rem - tot_eq) : 0;
                }
                __syncthreads();
            }

            if (tid == 0) a.n_sel[m] = (s_written < a.topk) ? s_written : a.topk;
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ---- PHOTON QSA-style Lossless Parallel Bounding-Box Branch-and-Bound for DSA (bs=16, topk<=2048) ---- */

static constexpr int kM5HierMinKvDefault = 32768;
static constexpr int kM5HierSeedPages    = 160; // 160 * 16 = 2560 seed tokens (> topk=2048)

__device__ __forceinline__ float m5_sortable_u32_to_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}

struct M5DsaHierArgs {
    M5DsaScoreArgs base;
    float*   page_ub;    long ub_ld;
    int32_t* surv_pages; long surv_ld; // [chunk_m, ub_ld] for decode, [n_qtiles, ub_ld] for WMMA16 prefill
    int32_t* n_surv;                   // [chunk_m] or [n_qtiles]
    int32_t* row_ncand;                // [chunk_m]: total candidate floats written for row lm
    int32_t* row_nsurv_tok;            // [chunk_m]: n_surv_pages * 16 for row lm
    float*   cand_sc;    long cand_ld; // [chunk_m, cand_ld]
    int      wgs_per_unit;
    int      tile_mode;                // 0 = per-row (decode/tree), 1 = per-16-query tile (WMMA16 prefill)
};

// Stage 1a-Hier (Decode / MTP Tree): 1 query x 64 page-boxes (1024 tokens) per 256-thread WG across all 128 CUs!
// Uses [mean_mid[128] BF16 + float4 R32[0..3] L2 sub-balls]: 16x smaller radius load & 3x tighter bound!
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_box_ub_decode_kernel(M5DsaHierArgs h) {
    if (CH::on) r4d_chain_wait();
    const M5DsaScoreArgs& a = h.base;
    const int n_pblocks = (a.n_pages_max + 63) >> 6;
    const int bid = (int)blockIdx.x;
    const int lm = bid / n_pblocks;
    const int pb = bid - lm * n_pblocks;
    if (lm < a.chunk_m) {
        const int m = a.m0 + lm;
        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int t = m - bos;
        const int base_pos = a.par ? a.positions[bos] : (a.positions[m] + 1);
        const uint32_t anc_mask = a.par ? build_tree_anc_mask(a.par, bos, t) : 0u;
        const int n_vis_actual = a.par ? (base_pos + __popc(anc_mask)) : (a.positions[m] + 1);
        const int n_full_pages = base_pos >> 4;

        if (n_vis_actual <= a.topk) {
            if (pb == 0 && threadIdx.x == 0) a.n_sel[m] = -1;
        } else if (pb * 64 < n_full_pages) {
            __shared__ uint16_t sq[4][128];
            __shared__ float sw[4];
            __shared__ float q_norm32[4][4];
            const int tid = (int)threadIdx.x;
            const uint16_t* qr = a.q_idx + (long)m * a.q_ld;
            for (int i = tid; i < 512; i += 256) sq[i >> 7][i & 127] = qr[i];
            if (tid < 4) sw[tid] = m5_ld_w(a.w_idx, (long)m * a.w_ld + tid, a.w_bf16) * a.w_scale;
            __syncthreads();
            if (tid < 16) {
                const int hh = tid >> 2, sub = tid & 3;
                float q2 = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const float qv = m5_bf(sq[hh][sub * 32 + i]);
                    q2 += qv * qv;
                }
                q_norm32[hh][sub] = sqrtf(q2);
            }
            __syncthreads();

            const int p_idx = pb * 64 + (tid >> 2);
            const int sub   = tid & 3;
            const int d0    = sub * 32;
            if (p_idx < n_full_pages) {
                const int phys_b = a.bt_box[(long)seq * a.bt_box_pitch + p_idx];
                if (phys_b < 0 || phys_b >= a.n_blocks_box) {
                    if (sub == 0) h.page_ub[(long)lm * h.ub_ld + p_idx] = -INFINITY;
                } else {
                    const uint16_t* bp = a.kv_box + (long)phys_b * 256L;
                    const uint16_t* mp = bp + d0;
                    const float r_sub  = ((const float*)(bp + 128))[sub];
                    uint16_t mv[32];
                    *(uint4*)(mv +  0) = *(const uint4*)(mp +  0);
                    *(uint4*)(mv +  8) = *(const uint4*)(mp +  8);
                    *(uint4*)(mv + 16) = *(const uint4*)(mp + 16);
                    *(uint4*)(mv + 24) = *(const uint4*)(mp + 24);

                    float ub_tot = 0.0f, ab_tot = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < 4; ++hh) {
                        float dm = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) dm += m5_bf(sq[hh][d0 + i]) * m5_bf(mv[i]);
                        float dr = q_norm32[hh][sub] * r_sub;
                        dm += r4d_xor_lane<1>(dm); dm += r4d_xor_lane<2>(dm);
                        dr += r4d_xor_lane<1>(dr); dr += r4d_xor_lane<2>(dr);
                        const float wh = sw[hh];
                        ub_tot += wh * fmaxf(0.0f, (wh >= 0.0f) ? (dm + dr) : (dm - dr));
                        ab_tot += fabsf(wh) * (fabsf(dm) + dr);
                    }
                    if (sub == 0) h.page_ub[(long)lm * h.ub_ld + p_idx] = ub_tot + 1e-5f * ab_tot + 1e-6f;
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Stage 1b-Hier (Prefill WMMA16): 16 queries x 64 page-boxes (1024 tokens!) per 128-thread WG on gfx1201 BF16 WMMA!
// Half the HBM and half the WMMA instructions of dual-box (only acc_m WMMA + 4-term L2 sub-ball dot)!
__global__ __launch_bounds__(128)
void m5_dsa_box_ub_wmma16_kernel(M5DsaHierArgs h) {
    const M5DsaScoreArgs& a = h.base;
    const int n_pblocks = (a.n_pages_max + 63) >> 6;
    const int n_qtiles  = (a.chunk_m + 15) >> 4;
    const int bid = (int)blockIdx.x;
    const int qt = bid / n_pblocks;
    const int pb = bid - qt * n_pblocks;
    if (qt >= n_qtiles) return;

    const int qm0 = a.m0 + qt * 16;
    const int nq  = (a.chunk_m - qt * 16 < 16) ? (a.chunk_m - qt * 16) : 16;
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int hf   = lane >> 4;
    const int l16  = lane & 15;

    __shared__ int s_seq[16];
    __shared__ int s_pos[16];
    __shared__ int s_max_full_pages;
    __shared__ int s_any_sparse;
    __shared__ __align__(16) uint16_t sq[64][128];
    __shared__ float sw[16][4];
    __shared__ float s_qn32[16][4][4];
    __shared__ float s_r32[4][16][4]; // [wave][l16][sub]

    if (tid < 16) {
        if (tid < nq) {
            const int m = qm0 + tid;
            const int pos = a.positions[m];
            s_seq[tid] = find_seq_of_row(a.cu, a.N_seq, m);
            s_pos[tid] = pos;
            if (pb == 0 && pos + 1 <= a.topk) a.n_sel[m] = -1;
        } else {
            s_seq[tid] = -1;
            s_pos[tid] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int mfp = 0, any = 0;
        for (int q = 0; q < nq; ++q) {
            if (s_pos[q] + 1 > a.topk) {
                any = 1;
                const int fp = (s_pos[q] + 1) >> 4;
                if (fp > mfp) mfp = fp;
            }
        }
        s_max_full_pages = mfp;
        s_any_sparse = any;
    }
    __syncthreads();

    if (!s_any_sparse || pb * 64 >= s_max_full_pages) return;

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int r  = idx >> 4;
        const int d8 = (idx & 15) << 3;
        const int q  = r >> 2;
        const int hh = r & 3;
        if (q < nq) {
            *(uint4*)(&sq[r][d8]) = *(const uint4*)(a.q_idx + (long)(qm0 + q) * a.q_ld + hh * 128 + d8);
        } else {
            *(uint4*)(&sq[r][d8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        const int q = tid >> 2, hh = tid & 3;
        sw[q][hh] = (q < nq) ? (m5_ld_w(a.w_idx, (long)(qm0 + q) * a.w_ld + hh, a.w_bf16) * a.w_scale) : 0.0f;
    }
    __syncthreads();

    // 128 threads = 16 queries x 4 heads x 2 halves -> compute 4 quarter-norms per (q, hh)!
    for (int idx = tid; idx < 16 * 4 * 4; idx += 128) {
        const int q   = idx >> 4;
        const int hh  = (idx >> 2) & 3;
        const int sub = idx & 3;
        float q2 = 0.0f;
        if (q < nq) {
            const int r = q * 4 + hh;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float qv = m5_bf(sq[r][sub * 32 + i]);
                q2 += qv * qv;
            }
        }
        s_qn32[q][hh][sub] = sqrtf(q2);
    }
    __syncthreads();

    const int p_idx = pb * 64 + wave * 16 + l16;
    const bool same_seq = (s_seq[0] == s_seq[nq - 1]);

    if (same_seq) {
        const int seq = s_seq[0];
        bool valid_page = false;
        uint4 mf[8];
        if (p_idx < s_max_full_pages) {
            const int phys_b = a.bt_box[(long)seq * a.bt_box_pitch + p_idx];
            if (phys_b >= 0 && phys_b < a.n_blocks_box) {
                valid_page = true;
                const uint16_t* bp = a.kv_box + (long)phys_b * 256L;
#pragma unroll
                for (int i = 0; i < 8; ++i) mf[i] = *(const uint4*)(bp + 16 * i + 8 * hf);
                if (hf == 0) *(float4*)(&s_r32[wave][l16][0]) = *(const float4*)(bp + 128);
            }
        }
        if (!valid_page) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mf[i] = make_uint4(0, 0, 0, 0);
            if (hf == 0) *(float4*)(&s_r32[wave][l16][0]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m5_wave_lds_fence();

        const float r0 = s_r32[wave][l16][0], r1 = s_r32[wave][l16][1];
        const float r2 = s_r32[wave][l16][2], r3 = s_r32[wave][l16][3];

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t * 4 >= nq) break;
            m5_v8f acc_m = { 0, 0, 0, 0, 0, 0, 0, 0 };
            const int r_q = t * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 qf = *(const uint4*)(&sq[r_q][16 * i + 8 * hf]);
                acc_m = m5_wmma_bf16(qf, mf[i], acc_m);
            }
            const int q0 = t * 4 + 2 * hf + 0;
            const int q1 = t * 4 + 2 * hf + 1;
            if (q0 < nq && s_pos[q0] + 1 > a.topk && p_idx < ((s_pos[q0] + 1) >> 4)) {
                float sc = -INFINITY;
                if (valid_page) {
                    float ub = 0.0f, ab = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < 4; ++hh) {
                        const float wh = sw[q0][hh];
                        const float dm = acc_m[hh];
                        const float dr = s_qn32[q0][hh][0] * r0 + s_qn32[q0][hh][1] * r1 +
                                         s_qn32[q0][hh][2] * r2 + s_qn32[q0][hh][3] * r3;
                        ub += wh * fmaxf(0.0f, (wh >= 0.0f) ? (dm + dr) : (dm - dr));
                        ab += fabsf(wh) * (fabsf(dm) + dr);
                    }
                    sc = ub + 1e-5f * ab + 1e-6f;
                }
                h.page_ub[(long)(qt * 16 + q0) * h.ub_ld + p_idx] = sc;
            }
            if (q1 < nq && s_pos[q1] + 1 > a.topk && p_idx < ((s_pos[q1] + 1) >> 4)) {
                float sc = -INFINITY;
                if (valid_page) {
                    float ub = 0.0f, ab = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < 4; ++hh) {
                        const float wh = sw[q1][hh];
                        const float dm = acc_m[4 + hh];
                        const float dr = s_qn32[q1][hh][0] * r0 + s_qn32[q1][hh][1] * r1 +
                                         s_qn32[q1][hh][2] * r2 + s_qn32[q1][hh][3] * r3;
                        ub += wh * fmaxf(0.0f, (wh >= 0.0f) ? (dm + dr) : (dm - dr));
                        ab += fabsf(wh) * (fabsf(dm) + dr);
                    }
                    sc = ub + 1e-5f * ab + 1e-6f;
                }
                h.page_ub[(long)(qt * 16 + q1) * h.ub_ld + p_idx] = sc;
            }
        }
    } else {
        const int sub = tid & 3;
        const int d0  = sub * 32;
        for (int pass = 0; pass < 2; ++pass) {
            const int pp = pb * 64 + pass * 32 + (tid >> 2);
            for (int q = 0; q < nq; ++q) {
                if (s_pos[q] + 1 <= a.topk || pp >= ((s_pos[q] + 1) >> 4)) continue;
                const int seq = s_seq[q];
                const int phys_b = a.bt_box[(long)seq * a.bt_box_pitch + pp];
                if (phys_b < 0 || phys_b >= a.n_blocks_box) {
                    if (sub == 0) h.page_ub[(long)(qt * 16 + q) * h.ub_ld + pp] = -INFINITY;
                } else {
                    const uint16_t* bp = a.kv_box + (long)phys_b * 256L;
                    const uint16_t* mp = bp + d0;
                    const float r_sub  = ((const float*)(bp + 128))[sub];
                    float ub_tot = 0.0f, ab_tot = 0.0f;
#pragma unroll
                    for (int hh = 0; hh < 4; ++hh) {
                        float dm = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) dm += m5_bf(sq[q * 4 + hh][d0 + i]) * m5_bf(mp[i]);
                        float dr = s_qn32[q][hh][sub] * r_sub;
                        dm += r4d_xor_lane<1>(dm); dm += r4d_xor_lane<2>(dm);
                        dr += r4d_xor_lane<1>(dr); dr += r4d_xor_lane<2>(dr);
                        const float wh = sw[q][hh];
                        ub_tot += wh * fmaxf(0.0f, (wh >= 0.0f) ? (dm + dr) : (dm - dr));
                        ab_tot += fabsf(wh) * (fabsf(dm) + dr);
                    }
                    if (sub == 0) h.page_ub[(long)(qt * 16 + q) * h.ub_ld + pp] = ub_tot + 1e-5f * ab_tot + 1e-6f;
                }
            }
        }
    }
}

// Fast 8-wave bank-conflict-free float4 radix threshold helper over float arr[0..n-1]
__device__ __forceinline__ void m5_radix_kth_f32_8wave(
    const float* arr, int n, int want,
    uint32_t wh[8][256], uint32_t* sh_pref, uint32_t* sh_msk, int* sh_rem, int* sh_done,
    uint32_t* out_thresh, int* out_eq_rem, bool* out_all_ge) {
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const bool vec4_ok = (((uintptr_t)arr & 15u) == 0u);
    const int n_vec4 = vec4_ok ? (n & ~3) : 0;

    if (tid == 0) {
        *sh_pref = 0u;
        *sh_msk  = 0u;
        *sh_rem  = want;
        *sh_done = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (*sh_done) break;
        for (int w = 0; w < 8; ++w) wh[w][tid] = 0u;
        __syncthreads();
        const uint32_t pref = *sh_pref, msk = *sh_msk;
        uint32_t* my_h = wh[wave];
        for (int j = tid * 4; j < n_vec4; j += 1024) {
            const float4 v = *(const float4*)(arr + j);
            const uint32_t k0 = f32_to_sortable_u32(v.x);
            const uint32_t k1 = f32_to_sortable_u32(v.y);
            const uint32_t k2 = f32_to_sortable_u32(v.z);
            const uint32_t k3 = f32_to_sortable_u32(v.w);
            if ((k0 & msk) == pref) atomicAdd(&my_h[(k0 >> shift) & 255u], 1u);
            if ((k1 & msk) == pref) atomicAdd(&my_h[(k1 >> shift) & 255u], 1u);
            if ((k2 & msk) == pref) atomicAdd(&my_h[(k2 >> shift) & 255u], 1u);
            if ((k3 & msk) == pref) atomicAdd(&my_h[(k3 >> shift) & 255u], 1u);
        }
        for (int j = n_vec4 + tid; j < n; j += 256) {
            const uint32_t k = f32_to_sortable_u32(arr[j]);
            if ((k & msk) == pref) atomicAdd(&my_h[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        const uint32_t tot_b = wh[0][tid] + wh[1][tid] + wh[2][tid] + wh[3][tid] +
                               wh[4][tid] + wh[5][tid] + wh[6][tid] + wh[7][tid];
        __syncthreads();
        wh[0][tid] = tot_b;
        __syncthreads();
        if (tid == 0) {
            int acc = 0, chosen = 0, c_chosen = 0;
            const int rem = *sh_rem;
            for (int b = 255; b >= 0; --b) {
                const int c = (int)wh[0][b];
                if (acc + c >= rem) {
                    chosen = b;
                    c_chosen = c;
                    *sh_rem = rem - acc;
                    break;
                }
                acc += c;
            }
            *sh_pref = pref | ((uint32_t)chosen << shift);
            *sh_msk  = msk  | (0xFFu << shift);
            if (c_chosen == *sh_rem) *sh_done = 1;
        }
        __syncthreads();
    }
    *out_thresh = *sh_pref;
    *out_eq_rem = *sh_rem;
    *out_all_ge = (*sh_done != 0);
}

// Stage 2-Hier: Select top kM5HierSeedPages (160) pages per row in ascending p order (< 6 us!).
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_pick_seed_pages_kernel(M5DsaHierArgs h) {
    if (CH::on) r4d_chain_wait();
    const M5DsaScoreArgs& a = h.base;
    const int lm = (int)blockIdx.x;
    if (lm < a.chunk_m) {
        const int m = a.m0 + lm;
        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int t = m - bos;
        const int base_pos = a.par ? a.positions[bos] : (a.positions[m] + 1);
        const uint32_t anc_mask = a.par ? build_tree_anc_mask(a.par, bos, t) : 0u;
        const int n_vis_actual = a.par ? (base_pos + __popc(anc_mask)) : (a.positions[m] + 1);
        const int n_full_pages = base_pos >> 4;
        const int tid = (int)threadIdx.x;
        const int wave = tid >> 5, lane = tid & 31;

        if (n_vis_actual <= a.topk || n_full_pages <= 0) {
            if (tid == 0) h.n_surv[lm] = 0;
        } else {
            const int want_seed = ((a.topk + 15) >> 4) + 32; // 160 pages = 2560 tokens
            const int n_seed = (want_seed < n_full_pages) ? want_seed : n_full_pages;
            int32_t* dst = h.surv_pages + (long)lm * h.surv_ld;
            if (n_seed == n_full_pages) {
                for (int p = tid; p < n_full_pages; p += 256) dst[p] = p;
                if (tid == 0) h.n_surv[lm] = n_full_pages;
            } else {
                __shared__ uint32_t wh[8][256];
                __shared__ uint32_t sh_pref, sh_msk;
                __shared__ int sh_rem, sh_done, s_wcnt[8], s_weq[8], s_written, s_eq_rem;
                const float* ub_row = h.page_ub + (long)lm * h.ub_ld;
                uint32_t thresh = 0u;
                int eq_rem = 0;
                bool all_ge = false;
                m5_radix_kth_f32_8wave(ub_row, n_full_pages, n_seed, wh,
                                       &sh_pref, &sh_msk, &sh_rem, &sh_done,
                                       &thresh, &eq_rem, &all_ge);
                if (tid == 0) { s_written = 0; s_eq_rem = eq_rem; }
                __syncthreads();
                for (int p0 = 0; p0 < n_full_pages; p0 += 256) {
                    const int base_w = s_written, cur_eq = s_eq_rem;
                    const int p = p0 + tid;
                    const uint32_t k = (p < n_full_pages) ? f32_to_sortable_u32(ub_row[p]) : 0u;
                    const bool is_gt = (p < n_full_pages) && (all_ge ? (k >= thresh) : (k > thresh));
                    const bool is_eq = (!all_ge) && (p < n_full_pages) && (k == thresh);
                    const uint32_t m_eq = (uint32_t)__ballot(is_eq);
                    if (lane == 0) s_weq[wave] = __popc(m_eq);
                    __syncthreads();
                    bool take = is_gt;
                    if (is_eq) {
                        int eq_off = 0;
#pragma unroll
                        for (int w = 0; w < 8; ++w) if (w < wave) eq_off += s_weq[w];
                        eq_off += __popc(m_eq & ((1u << lane) - 1u));
                        if (eq_off < cur_eq) take = true;
                    }
                    const uint32_t mk = (uint32_t)__ballot(take);
                    if (lane == 0) s_wcnt[wave] = __popc(mk);
                    __syncthreads();
                    int w_off = base_w;
#pragma unroll
                    for (int w = 0; w < 8; ++w) if (w < wave) w_off += s_wcnt[w];
                    if (take) {
                        const int pos = w_off + __popc(mk & ((1u << lane) - 1u));
                        if (pos < n_seed) dst[pos] = p;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        int tw = 0, te = 0;
#pragma unroll
                        for (int w = 0; w < 8; ++w) { tw += s_wcnt[w]; te += s_weq[w]; }
                        s_written = base_w + tw;
                        if (!all_ge) s_eq_rem = (cur_eq > te) ? (cur_eq - te) : 0;
                    }
                    __syncthreads();
                    if (s_written >= n_seed) break;
                }
                if (tid == 0) h.n_surv[lm] = n_seed;
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Stage 3/5a-Hier: Parallel Multi-WG scoring of surv_pages[lm, 0..n_surv[lm]-1] + tail across ALL 128 CUs!
// Grid = chunk_m * wgs_per_unit (e.g. 1020 WGs across 128 CUs!). Each WG handles 4 pages (64 tokens) per loop step.
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_score_selected_decode_kernel(M5DsaHierArgs h) {
    if (CH::on) r4d_chain_wait();
    const M5DsaScoreArgs& a = h.base;
    const int bid = (int)blockIdx.x;
    const int lm  = bid / h.wgs_per_unit;
    const int wid = bid - lm * h.wgs_per_unit;
    if (lm < a.chunk_m) {
        const int m = a.m0 + lm;
        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int T_seq = a.cu[seq + 1] - bos;
        const int t = m - bos;
        const int base_pos = a.par ? a.positions[bos] : (a.positions[m] + 1);
        const uint32_t anc_mask = a.par ? build_tree_anc_mask(a.par, bos, t) : 0u;
        const int n_vis_actual = a.par ? (base_pos + __popc(anc_mask)) : (a.positions[m] + 1);
        const int n_vis_span = a.par ? (base_pos + T_seq) : (a.positions[m] + 1);

        if (n_vis_actual > a.topk) {
            const int n_sp = h.n_surv[lm];
            const int n_full_pages = base_pos >> 4;
            const int tail_start = n_full_pages << 4;
            const int n_tail = n_vis_span - tail_start;
            const int n_sp_tok = n_sp << 4;
            const int tid = (int)threadIdx.x;

            if (wid == 0 && tid == 0) {
                h.row_nsurv_tok[lm] = n_sp_tok;
                h.row_ncand[lm]     = n_sp_tok + n_tail;
            }

            if (wid * 4 < n_sp || (wid == 0 && n_tail > 0)) {
                __shared__ uint16_t sq[4][128];
                __shared__ float sw[4];
                const uint16_t* qr = a.q_idx + (long)m * a.q_ld;
                for (int i = tid; i < 512; i += 256) sq[i >> 7][i & 127] = qr[i];
                if (tid < 4) sw[tid] = m5_ld_w(a.w_idx, (long)m * a.w_ld + tid, a.w_bf16) * a.w_scale;
                __syncthreads();

                const int qtid = tid >> 2;
                const int sub  = tid & 3;
                const int d0   = sub * 32;
                const int32_t* sp_row = h.surv_pages + (long)lm * h.surv_ld;
                float* sc_out = h.cand_sc + (long)lm * h.cand_ld;

                for (int s0 = wid * 4; s0 < n_sp; s0 += h.wgs_per_unit * 4) {
                    const int s = s0 + (qtid >> 4);
                    const int off = qtid & 15;
                    if (s < n_sp) {
                        const int pg = sp_row[s];
                        const int phys = a.bt[(long)seq * a.bt_pitch + pg];
                        if (phys < 0 || phys >= a.n_blocks) {
                            if (sub == 0) sc_out[(s << 4) + off] = -INFINITY;
                        } else {
                            const uint16_t* kp = a.kv_idx + ((long)phys * 16 + off) * 128L + d0;
                            uint16_t kv[32];
                            *(uint4*)(kv +  0) = *(const uint4*)(kp +  0);
                            *(uint4*)(kv +  8) = *(const uint4*)(kp +  8);
                            *(uint4*)(kv + 16) = *(const uint4*)(kp + 16);
                            *(uint4*)(kv + 24) = *(const uint4*)(kp + 24);
                            float sc_tot = 0.0f;
#pragma unroll
                            for (int hh = 0; hh < 4; ++hh) {
                                float d = 0.0f;
#pragma unroll
                                for (int i = 0; i < 32; ++i) d += m5_bf(sq[hh][d0 + i]) * m5_bf(kv[i]);
                                d += r4d_xor_lane<1>(d); d += r4d_xor_lane<2>(d);
                                sc_tot += sw[hh] * fmaxf(0.0f, d);
                            }
                            if (sub == 0) sc_out[(s << 4) + off] = sc_tot;
                        }
                    }
                }

                if (wid == 0 && n_tail > 0) {
                    for (int base = 0; base < n_tail; base += 64) {
                        const int t_off = base + qtid;
                        if (t_off < n_tail) {
                            const int j = tail_start + t_off;
                            bool valid = true;
                            if (a.par && j >= base_pos) valid = ((anc_mask >> (j - base_pos)) & 1u) != 0u;
                            if (!valid) {
                                if (sub == 0) sc_out[n_sp_tok + t_off] = -INFINITY;
                            } else {
                                const int pg = j >> 4, off = j & 15;
                                const int phys = a.bt[(long)seq * a.bt_pitch + pg];
                                if (phys < 0 || phys >= a.n_blocks) {
                                    if (sub == 0) sc_out[n_sp_tok + t_off] = -INFINITY;
                                } else {
                                    const uint16_t* kp = a.kv_idx + ((long)phys * 16 + off) * 128L + d0;
                                    uint16_t kv[32];
                                    *(uint4*)(kv +  0) = *(const uint4*)(kp +  0);
                                    *(uint4*)(kv +  8) = *(const uint4*)(kp +  8);
                                    *(uint4*)(kv + 16) = *(const uint4*)(kp + 16);
                                    *(uint4*)(kv + 24) = *(const uint4*)(kp + 24);
                                    float sc_tot = 0.0f;
#pragma unroll
                                    for (int hh = 0; hh < 4; ++hh) {
                                        float d = 0.0f;
#pragma unroll
                                        for (int i = 0; i < 32; ++i) d += m5_bf(sq[hh][d0 + i]) * m5_bf(kv[i]);
                                        d += r4d_xor_lane<1>(d); d += r4d_xor_lane<2>(d);
                                        sc_tot += sw[hh] * fmaxf(0.0f, d);
                                    }
                                    if (sub == 0) sc_out[n_sp_tok + t_off] = sc_tot;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// Stage 4a-Hier (Decode): Find exact topk-th seed score T_lb[lm] (< 3 us!) & compact ALL surviving pages (UB >= T_lb) in strictly ascending p!
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_filter_survivor_pages_decode_kernel(M5DsaHierArgs h) {
    if (CH::on) r4d_chain_wait();
    const M5DsaScoreArgs& a = h.base;
    const int lm = (int)blockIdx.x;
    if (lm < a.chunk_m) {
        const int m = a.m0 + lm;
        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int t = m - bos;
        const int base_pos = a.par ? a.positions[bos] : (a.positions[m] + 1);
        const uint32_t anc_mask = a.par ? build_tree_anc_mask(a.par, bos, t) : 0u;
        const int n_vis_actual = a.par ? (base_pos + __popc(anc_mask)) : (a.positions[m] + 1);
        const int n_full_pages = base_pos >> 4;
        const int tid = (int)threadIdx.x;
        const int wave = tid >> 5, lane = tid & 31;

        if (n_vis_actual > a.topk && n_full_pages > 0) {
            const int n_seed_cand = h.row_ncand[lm];
            __shared__ uint32_t wh[8][256];
            __shared__ uint32_t sh_pref, sh_msk;
            __shared__ int sh_rem, sh_done, s_wcnt[8], s_written;
            __shared__ float s_flb;

            if (n_seed_cand >= a.topk) {
                uint32_t thresh = 0u;
                int eq_rem = 0;
                bool all_ge = false;
                m5_radix_kth_f32_8wave(h.cand_sc + (long)lm * h.cand_ld, n_seed_cand, a.topk, wh,
                                       &sh_pref, &sh_msk, &sh_rem, &sh_done,
                                       &thresh, &eq_rem, &all_ge);
                if (tid == 0) s_flb = m5_sortable_u32_to_f32(thresh) - 1e-6f;
            } else {
                if (tid == 0) s_flb = -INFINITY;
            }
            if (tid == 0) s_written = 0;
            __syncthreads();

            const float f_lb = s_flb;
            const float* ub_row = h.page_ub + (long)lm * h.ub_ld;
            int32_t* dst = h.surv_pages + (long)lm * h.surv_ld;
            for (int p0 = 0; p0 < n_full_pages; p0 += 256) {
                const int base_w = s_written;
                const int p = p0 + tid;
                const bool survive = (p < n_full_pages) && (ub_row[p] >= f_lb);
                const uint32_t mk = (uint32_t)__ballot(survive);
                if (lane == 0) s_wcnt[wave] = __popc(mk);
                __syncthreads();
                int w_off = base_w;
#pragma unroll
                for (int w = 0; w < 8; ++w) if (w < wave) w_off += s_wcnt[w];
                if (survive) dst[w_off + __popc(mk & ((1u << lane) - 1u))] = p;
                __syncthreads();
                if (tid == 0) {
                    int tw = 0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) tw += s_wcnt[w];
                    s_written = base_w + tw;
                }
                __syncthreads();
            }
            if (tid == 0) h.n_surv[lm] = s_written;
        }
    }
    if (CH::on) r4d_chain_done();
}

// Stage 4b-Hier (Prefill Tile Union): Build union of surviving pages across 16 queries in tile qt so Stage 5b runs BF16 WMMA16!
__global__ __launch_bounds__(256)
void m5_dsa_filter_survivor_pages_tile16_kernel(M5DsaHierArgs h) {
    const M5DsaScoreArgs& a = h.base;
    const int qt = (int)blockIdx.x;
    const int n_qtiles = (a.chunk_m + 15) >> 4;
    if (qt >= n_qtiles) return;

    const int lm0 = qt * 16;
    const int nq  = (a.chunk_m - lm0 < 16) ? (a.chunk_m - lm0) : 16;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;

    __shared__ uint32_t wh[8][256];
    __shared__ uint32_t sh_pref, sh_msk;
    __shared__ int sh_rem, sh_done, s_wcnt[8], s_written;
    __shared__ float s_flb[16];
    __shared__ int   s_nfp[16];
    __shared__ int   s_max_fp;

    if (tid < 16) {
        if (tid < nq) {
            const int m = a.m0 + lm0 + tid;
            const int pos = a.positions[m];
            s_nfp[tid] = (pos + 1 > a.topk) ? ((pos + 1) >> 4) : 0;
        } else {
            s_nfp[tid] = 0;
        }
        s_flb[tid] = -INFINITY;
    }
    __syncthreads();
    if (tid == 0) {
        int mfp = 0;
        for (int q = 0; q < nq; ++q) if (s_nfp[q] > mfp) mfp = s_nfp[q];
        s_max_fp = mfp;
        s_written = 0;
    }
    __syncthreads();
    if (s_max_fp <= 0) {
        if (tid == 0) h.n_surv[qt] = 0;
        return;
    }

    for (int q = 0; q < nq; ++q) {
        if (s_nfp[q] <= 0) continue;
        const int lm = lm0 + q;
        const int n_seed_cand = h.row_ncand[lm];
        if (n_seed_cand >= a.topk) {
            uint32_t thresh = 0u;
            int eq_rem = 0;
            bool all_ge = false;
            m5_radix_kth_f32_8wave(h.cand_sc + (long)lm * h.cand_ld, n_seed_cand, a.topk, wh,
                                   &sh_pref, &sh_msk, &sh_rem, &sh_done,
                                   &thresh, &eq_rem, &all_ge);
            if (tid == 0) s_flb[q] = m5_sortable_u32_to_f32(thresh) - 1e-6f;
        }
        __syncthreads();
    }

    int32_t* dst = h.surv_pages + (long)qt * h.surv_ld;
    for (int p0 = 0; p0 < s_max_fp; p0 += 256) {
        const int base_w = s_written;
        const int p = p0 + tid;
        bool survive = false;
        if (p < s_max_fp) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                if (q < nq && p < s_nfp[q]) {
                    if (h.page_ub[(long)(lm0 + q) * h.ub_ld + p] >= s_flb[q]) {
                        survive = true;
                        break;
                    }
                }
            }
        }
        const uint32_t mk = (uint32_t)__ballot(survive);
        if (lane == 0) s_wcnt[wave] = __popc(mk);
        __syncthreads();
        int w_off = base_w;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w < wave) w_off += s_wcnt[w];
        if (survive) dst[w_off + __popc(mk & ((1u << lane) - 1u))] = p;
        __syncthreads();
        if (tid == 0) {
            int tw = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tw += s_wcnt[w];
            s_written = base_w + tw;
        }
        __syncthreads();
    }
    if (tid == 0) h.n_surv[qt] = s_written;
}

// Stage 5b-Hier (Prefill WMMA16 Pruned Score): 16 queries x 4 surviving pages (64 keys!) per 128-thread BF16 WMMA WG!
__global__ __launch_bounds__(128)
void m5_dsa_score_selected_wmma16_kernel(M5DsaHierArgs h) {
    const M5DsaScoreArgs& a = h.base;
    const int n_qtiles = (a.chunk_m + 15) >> 4;
    const int bid = (int)blockIdx.x;
    const int qt  = bid / h.wgs_per_unit;
    const int wid = bid - qt * h.wgs_per_unit;
    if (qt >= n_qtiles) return;

    const int lm0 = qt * 16;
    const int qm0 = a.m0 + lm0;
    const int nq  = (a.chunk_m - lm0 < 16) ? (a.chunk_m - lm0) : 16;
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;  // 0..3 -> 1 surviving page (16 tokens!) per wave!
    const int lane = tid & 31;
    const int hf   = lane >> 4;
    const int l16  = lane & 15;

    __shared__ int s_seq[16];
    __shared__ int s_pos[16];
    __shared__ int s_any_sparse;
    __shared__ __align__(16) uint16_t sq[64][128];
    __shared__ float sw[16][4];

    if (tid < 16) {
        if (tid < nq) {
            const int m = qm0 + tid;
            s_seq[tid] = find_seq_of_row(a.cu, a.N_seq, m);
            s_pos[tid] = a.positions[m];
        } else {
            s_seq[tid] = -1;
            s_pos[tid] = -1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int any = 0;
        for (int q = 0; q < nq; ++q) if (s_pos[q] + 1 > a.topk) any = 1;
        s_any_sparse = any;
    }
    __syncthreads();
    if (!s_any_sparse) return;

    const int n_sp = h.n_surv[qt];
    const int n_sp_tok = n_sp << 4;
    if (wid == 0 && tid < nq) {
        if (s_pos[tid] + 1 > a.topk) {
            const int tail_start = ((s_pos[tid] + 1) >> 4) << 4;
            const int n_tail = (s_pos[tid] + 1) - tail_start;
            h.row_nsurv_tok[lm0 + tid] = n_sp_tok;
            h.row_ncand[lm0 + tid]     = n_sp_tok + n_tail;
        }
    }

    if (wid * 4 >= n_sp && wid > 0) return;

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        const int r  = idx >> 4;
        const int d8 = (idx & 15) << 3;
        const int q  = r >> 2;
        const int hh = r & 3;
        if (q < nq) {
            *(uint4*)(&sq[r][d8]) = *(const uint4*)(a.q_idx + (long)(qm0 + q) * a.q_ld + hh * 128 + d8);
        } else {
            *(uint4*)(&sq[r][d8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 64) {
        const int q = tid >> 2, hh = tid & 3;
        sw[q][hh] = (q < nq) ? (m5_ld_w(a.w_idx, (long)(qm0 + q) * a.w_ld + hh, a.w_bf16) * a.w_scale) : 0.0f;
    }
    __syncthreads();

    const int32_t* sp_tile = h.surv_pages + (long)qt * h.surv_ld;
    const bool same_seq = (s_seq[0] == s_seq[nq - 1]);

    if (same_seq) {
        const int seq = s_seq[0];
        for (int s0 = wid * 4; s0 < n_sp; s0 += h.wgs_per_unit * 4) {
            const int s = s0 + wave;
            int pg = -1;
            bool valid_key = false;
            uint4 kf[8];
            if (s < n_sp) {
                pg = sp_tile[s];
                const int phys = a.bt[(long)seq * a.bt_pitch + pg];
                if (phys >= 0 && phys < a.n_blocks) {
                    valid_key = true;
                    const uint16_t* kp = a.kv_idx + ((long)phys * 16 + l16) * 128L;
#pragma unroll
                    for (int i = 0; i < 8; ++i) kf[i] = *(const uint4*)(kp + 16 * i + 8 * hf);
                }
            }
            if (!valid_key) {
#pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = make_uint4(0, 0, 0, 0);
            }
            if (s >= n_sp) continue;

            const int out_col = (s << 4) + l16;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t * 4 >= nq) break;
                m5_v8f acc = { 0, 0, 0, 0, 0, 0, 0, 0 };
                const int r_q = t * 16 + l16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint4 qf = *(const uint4*)(&sq[r_q][16 * i + 8 * hf]);
                    acc = m5_wmma_bf16(qf, kf[i], acc);
                }
                const int q0 = t * 4 + 2 * hf + 0;
                const int q1 = t * 4 + 2 * hf + 1;
                if (q0 < nq && s_pos[q0] + 1 > a.topk) {
                    const bool in_full = valid_key && (pg < ((s_pos[q0] + 1) >> 4));
                    const float sc = in_full
                        ? (sw[q0][0] * fmaxf(0.0f, acc[0]) + sw[q0][1] * fmaxf(0.0f, acc[1]) +
                           sw[q0][2] * fmaxf(0.0f, acc[2]) + sw[q0][3] * fmaxf(0.0f, acc[3]))
                        : -INFINITY;
                    h.cand_sc[(long)(lm0 + q0) * h.cand_ld + out_col] = sc;
                }
                if (q1 < nq && s_pos[q1] + 1 > a.topk) {
                    const bool in_full = valid_key && (pg < ((s_pos[q1] + 1) >> 4));
                    const float sc = in_full
                        ? (sw[q1][0] * fmaxf(0.0f, acc[4]) + sw[q1][1] * fmaxf(0.0f, acc[5]) +
                           sw[q1][2] * fmaxf(0.0f, acc[6]) + sw[q1][3] * fmaxf(0.0f, acc[7]))
                        : -INFINITY;
                    h.cand_sc[(long)(lm0 + q1) * h.cand_ld + out_col] = sc;
                }
            }
        }
    } else {
        const int qtid = tid >> 2; // 0..31 (2 pages per pass)
        const int sub  = tid & 3;
        const int d0   = sub * 32;
        for (int s0 = wid * 4; s0 < n_sp; s0 += h.wgs_per_unit * 4) {
            for (int pass = 0; pass < 2; ++pass) {
                const int s = s0 + pass * 2 + (qtid >> 4);
                const int off = qtid & 15;
                if (s >= n_sp) continue;
                const int pg = sp_tile[s];
                for (int q = 0; q < nq; ++q) {
                    if (s_pos[q] + 1 <= a.topk) continue;
                    float sc_tot = -INFINITY;
                    if (pg < ((s_pos[q] + 1) >> 4)) {
                        const int phys = a.bt[(long)s_seq[q] * a.bt_pitch + pg];
                        if (phys >= 0 && phys < a.n_blocks) {
                            const uint16_t* kp = a.kv_idx + ((long)phys * 16 + off) * 128L + d0;
                            sc_tot = 0.0f;
#pragma unroll
                            for (int hh = 0; hh < 4; ++hh) {
                                float d = 0.0f;
#pragma unroll
                                for (int i = 0; i < 32; ++i) d += m5_bf(sq[q * 4 + hh][d0 + i]) * m5_bf(kp[i]);
                                d += r4d_xor_lane<1>(d); d += r4d_xor_lane<2>(d);
                                sc_tot += sw[q][hh] * fmaxf(0.0f, d);
                            }
                        }
                    }
                    if (sub == 0) h.cand_sc[(long)(lm0 + q) * h.cand_ld + (s << 4) + off] = sc_tot;
                }
            }
        }
    }

    // Score partial tail tokens (< 16 tokens per query) on wid == 0
    if (wid == 0) {
        const int qtid = tid >> 2; // 0..31 -> 2 queries * 16 tail tokens per pass
        const int sub  = tid & 3;
        const int d0   = sub * 32;
        for (int q_base = 0; q_base < nq; q_base += 2) {
            const int q = q_base + (qtid >> 4);
            const int t_off = qtid & 15;
            if (q < nq && s_pos[q] + 1 > a.topk) {
                const int tail_start = ((s_pos[q] + 1) >> 4) << 4;
                const int n_tail = (s_pos[q] + 1) - tail_start;
                if (t_off < n_tail) {
                    const int j = tail_start + t_off;
                    const int pg = j >> 4, off = j & 15;
                    const int phys = a.bt[(long)s_seq[q] * a.bt_pitch + pg];
                    float sc_tot = -INFINITY;
                    if (phys >= 0 && phys < a.n_blocks) {
                        const uint16_t* kp = a.kv_idx + ((long)phys * 16 + off) * 128L + d0;
                        sc_tot = 0.0f;
#pragma unroll
                        for (int hh = 0; hh < 4; ++hh) {
                            float d = 0.0f;
#pragma unroll
                            for (int i = 0; i < 32; ++i) d += m5_bf(sq[q * 4 + hh][d0 + i]) * m5_bf(kp[i]);
                            d += r4d_xor_lane<1>(d); d += r4d_xor_lane<2>(d);
                            sc_tot += sw[q][hh] * fmaxf(0.0f, d);
                        }
                    }
                    if (sub == 0) h.cand_sc[(long)(lm0 + q) * h.cand_ld + n_sp_tok + t_off] = sc_tot;
                }
            }
        }
    }
}

// Stage 6-Hier: Ultra-fast 8-wave float4 radix top-k over ONLY row_ncand[lm] compacted floats,
// mapping slot k -> original token index j in strictly ascending j order with zero extra sorting!
template <class CH>
__global__ __launch_bounds__(256)
void m5_dsa_compact_radix_topk_kernel(M5DsaHierArgs h) {
    if (CH::on) r4d_chain_wait();
    const M5DsaScoreArgs& a = h.base;
    const int lm = (int)blockIdx.x;
    if (lm < a.chunk_m) {
        const int m = a.m0 + lm;
        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int t = m - bos;
        const int base_pos = a.par ? a.positions[bos] : (a.positions[m] + 1);
        const uint32_t anc_mask = a.par ? build_tree_anc_mask(a.par, bos, t) : 0u;
        const int n_vis_actual = a.par ? (base_pos + __popc(anc_mask)) : (a.positions[m] + 1);

        if (n_vis_actual <= a.topk) {
            if (threadIdx.x == 0) a.n_sel[m] = -1;
        } else {
            const int tid = (int)threadIdx.x;
            const int wave = tid >> 5, lane = tid & 31;
            const int n_cand = h.row_ncand[lm];
            const int n_sp_tok = h.row_nsurv_tok[lm];
            const int tail_start = (base_pos >> 4) << 4;
            const float* sc = h.cand_sc + (long)lm * h.cand_ld;
            const int32_t* sp_row = h.surv_pages + (long)(h.tile_mode ? (lm >> 4) : lm) * h.surv_ld;

            __shared__ uint32_t wh[8][256];
            __shared__ uint32_t sh_pref, sh_msk;
            __shared__ int sh_rem, sh_done, s_wcnt[8], s_weq[8], s_written, s_eq_rem;

            uint32_t thresh = 0u;
            int eq_rem = 0;
            bool take_all_ge = false;
            m5_radix_kth_f32_8wave(sc, n_cand, a.topk, wh,
                                   &sh_pref, &sh_msk, &sh_rem, &sh_done,
                                   &thresh, &eq_rem, &take_all_ge);

            int* dst = a.sel + (long)m * a.sel_ld;
            if (tid == 0) {
                s_written = 0;
                s_eq_rem  = eq_rem;
            }
            __syncthreads();

            for (int k0 = 0; k0 < n_cand; k0 += 256) {
                const int base_written = s_written;
                const int cur_eq_rem   = s_eq_rem;
                const int k = k0 + tid;
                const uint32_t key = (k < n_cand) ? f32_to_sortable_u32(sc[k]) : 0u;
                const bool is_gt = (k < n_cand) && (take_all_ge ? (key >= thresh) : (key > thresh));
                const bool is_eq = (!take_all_ge) && (k < n_cand) && (key == thresh);
                const uint32_t m_eq = (uint32_t)__ballot(is_eq);
                if (lane == 0) s_weq[wave] = __popc(m_eq);
                __syncthreads();

                bool take = is_gt;
                if (is_eq) {
                    int eq_off = 0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) if (w < wave) eq_off += s_weq[w];
                    eq_off += __popc(m_eq & ((1u << lane) - 1u));
                    if (eq_off < cur_eq_rem) take = true;
                }

                const uint32_t mask = (uint32_t)__ballot(take);
                if (lane == 0) s_wcnt[wave] = __popc(mask);
                __syncthreads();
                int w_off = base_written;
#pragma unroll
                for (int w = 0; w < 8; ++w) if (w < wave) w_off += s_wcnt[w];
                if (take) {
                    const int pos = w_off + __popc(mask & ((1u << lane) - 1u));
                    if (pos < a.topk) {
                        const int j = (k < n_sp_tok)
                                          ? ((sp_row[k >> 4] << 4) + (k & 15))
                                          : (tail_start + (k - n_sp_tok));
                        dst[pos] = j;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int tw = 0, te = 0;
#pragma unroll
                    for (int w = 0; w < 8; ++w) { tw += s_wcnt[w]; te += s_weq[w]; }
                    s_written = base_written + tw;
                    if (!take_all_ge) s_eq_rem = (cur_eq_rem > te) ? (cur_eq_rem - te) : 0;
                }
                __syncthreads();
                if (s_written >= a.topk) break;
            }
            if (tid == 0) a.n_sel[m] = a.topk;
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== 9. mistral5_mqa_sparse_h256 */

static constexpr int kMqaMaxSplits = 16;
static constexpr int kMqaSplitMaxM = 32;

struct M5MqaArgs {
    const uint16_t* q;      long q_ld;
    const uint16_t* kv;
    const int*      bt;     long bt_pitch;
    const int*      positions;
    const int*      cu;
    const int*      sel;    long sel_ld;
    const int*      n_sel;
    const int*      par;
    uint16_t*       out;    long out_ld;
    int8_t*         out_q;  long oq_ld;
    float*          out_s;  long os_ld;
    float*          part_o; // [M, S, H, 256]
    float*          part_m; // [M, S, H]
    float*          part_l; // [M, S, H]
    int M, H, N_seq, bs, n_blocks, topk, S, rot_i8;
    float scale;
};

template <int SPLIT, class CH>
__global__ __launch_bounds__(256)
void m5_mqa_sparse_kernel(M5MqaArgs a) {
    if (CH::on) r4d_chain_wait();
    const int h_groups = (a.H + 7) >> 3;
    const int total_wgs = a.M * h_groups * a.S;
    const int bid = (int)blockIdx.x;
    if (bid < total_wgs) {
        const int sp = bid % a.S;
        const int tmp = bid / a.S;
        const int hg = tmp % h_groups;
        const int m  = tmp / h_groups;
        const int h_base = hg * 8;

        const int tid  = (int)threadIdx.x;
        const int wave = tid >> 5;   // 0..7 -> Q head h_base + wave
        const int lane = tid & 31;   // 0..31 -> dims [lane*8 .. lane*8+7]
        const int h = h_base + wave;
        const bool h_valid = (h < a.H);

        const int seq = find_seq_of_row(a.cu, a.N_seq, m);
        const int bos = a.cu[seq];
        const int t   = m - bos;

        const bool use_sel = (a.sel && a.n_sel && a.n_sel[m] >= 0);
        int base_pos = 0;
        int n_anc = 0;
        __shared__ int s_anc[32];
        int K_tot = 0;

        if (use_sel) {
            K_tot = a.n_sel[m];
        } else if (a.par) {
            base_pos = a.positions[bos];
            if (tid == 0) {
                int tmp_a[32];
                int d = 0, cur = t;
                while (cur >= 0 && d < 32) {
                    tmp_a[d++] = cur;
                    if (cur == 0) break;
                    const int p = a.par[bos + cur];
                    cur = (p < -1 || p >= cur) ? (cur - 1) : p;
                }
                for (int i = 0; i < d; ++i) s_anc[i] = tmp_a[d - 1 - i];
                s_anc[31] = d;
            }
            __syncthreads();
            n_anc = s_anc[31];
            K_tot = base_pos + n_anc;
        } else {
            K_tot = a.positions[m] + 1;
        }

        const int k_lo = (K_tot * sp) / a.S;
        const int k_hi = (K_tot * (sp + 1)) / a.S;

        float qv[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if (h_valid) {
            const uint16_t* qp = a.q + (long)m * a.q_ld + (long)h * 256 + lane * 8;
            uint16_t qb[8];
            *(uint4*)qb = *(const uint4*)qp;
#pragma unroll
            for (int j = 0; j < 8; ++j) qv[j] = m5_bf(qb[j]) * a.scale;
        }

        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        float m_max = -INFINITY;
        float l_sum = 0.0f;

        __shared__ uint16_t sk[16][256];
        __shared__ uint16_t sv[16][256];
        __shared__ int s_phys[16];
        __shared__ int s_off[16];

        const int* sel_row = use_sel ? (a.sel + (long)m * a.sel_ld) : nullptr;
        const int* bt_row  = a.bt + (long)seq * a.bt_pitch;

        for (int kb = k_lo; kb < k_hi; kb += 16) {
            const int nt = (k_hi - kb < 16) ? (k_hi - kb) : 16;
            if (tid < nt) {
                const int idx = kb + tid;
                int kv_pos;
                if (use_sel) kv_pos = sel_row[idx];
                else if (a.par) kv_pos = (idx < base_pos) ? idx : (base_pos + s_anc[idx - base_pos]);
                else kv_pos = idx;
                const int blk_idx = kv_pos / a.bs;
                s_off[tid]  = kv_pos - blk_idx * a.bs;
                s_phys[tid] = (kv_pos >= 0 && blk_idx < a.bt_pitch) ? bt_row[blk_idx] : -1;
            }
            __syncthreads();

            for (int ti = wave; ti < nt; ti += 8) {
                const int phys = s_phys[ti];
                if (phys >= 0 && phys < a.n_blocks) {
                    const uint16_t* kvp = a.kv + ((long)phys * a.bs + s_off[ti]) * 512L;
                    *(uint4*)(sk[ti] + lane * 8) = *(const uint4*)(kvp + lane * 8);
                    *(uint4*)(sv[ti] + lane * 8) = *(const uint4*)(kvp + 256 + lane * 8);
                } else {
                    const uint4 z = make_uint4(0, 0, 0, 0);
                    *(uint4*)(sk[ti] + lane * 8) = z;
                    *(uint4*)(sv[ti] + lane * 8) = z;
                }
            }
            __syncthreads();

            if (h_valid) {
                for (int ti = 0; ti < nt; ++ti) {
                    uint16_t kb8[8], vb8[8];
                    *(uint4*)kb8 = *(const uint4*)(sk[ti] + lane * 8);
                    *(uint4*)vb8 = *(const uint4*)(sv[ti] + lane * 8);
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) dot += qv[j] * m5_bf(kb8[j]);
                    dot = r4d_wave_sum(dot);
                    const float m_new = fmaxf(m_max, dot);
                    const float alpha = (m_max > -1e30f) ? expf(m_max - m_new) : 0.0f;
                    const float p = expf(dot - m_new);
                    l_sum = l_sum * alpha + p;
                    m_max = m_new;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * m5_bf(vb8[j]);
                }
            }
            __syncthreads();
        }

        if (h_valid) {
            if constexpr (!SPLIT) {
                const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                uint16_t ob[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) ob[j] = m5_bf16(acc[j] * inv);
                if (a.out) {
                    *(uint4*)(a.out + (long)m * a.out_ld + (long)h * 256 + lane * 8) = *(const uint4*)ob;
                }
                if (a.rot_i8 && a.out_q && a.out_s) {
                    // Reuse sk[wave][0..255] (dead after kb loop!) for zero-extra-LDS wave FWHT128!
                    *(uint4*)(sk[wave] + lane * 8) = *(const uint4*)ob;
                    m5_wave_lds_fence();
                    m5_wave_had128(sk[wave] +   0, lane,
                                   a.out_q + (long)m * a.oq_ld + (long)h * 256 +   0,
                                   a.out_s + (long)m * a.os_ld + (long)h * 2 + 0);
                    m5_wave_had128(sk[wave] + 128, lane,
                                   a.out_q + (long)m * a.oq_ld + (long)h * 256 + 128,
                                   a.out_s + (long)m * a.os_ld + (long)h * 2 + 1);
                }
            } else {
                const long base = ((long)m * a.S + sp) * a.H + h;
                float* po = a.part_o + base * 256L + lane * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) po[j] = acc[j];
                if (lane == 0) {
                    a.part_m[base] = m_max;
                    a.part_l[base] = l_sum;
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

template <class CH>
__global__ __launch_bounds__(256)
void m5_mqa_merge_kernel(M5MqaArgs a) {
    if (CH::on) r4d_chain_wait();
    __shared__ uint16_t s_ob[8][256];
    const int wave = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int mh = (int)blockIdx.x * 8 + wave;
    if (mh < a.M * a.H) {
        const int m = mh / a.H;
        const int h = mh - m * a.H;
        float m_max = -INFINITY;
        for (int sp = 0; sp < a.S; ++sp) {
            const long idx = ((long)m * a.S + sp) * a.H + h;
            if (a.part_l[idx] > 0.0f) m_max = fmaxf(m_max, a.part_m[idx]);
        }
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        float l_sum = 0.0f;
        for (int sp = 0; sp < a.S; ++sp) {
            const long idx = ((long)m * a.S + sp) * a.H + h;
            const float ls = a.part_l[idx];
            if (ls > 0.0f) {
                const float w = expf(a.part_m[idx] - m_max);
                l_sum += ls * w;
                const float* po = a.part_o + idx * 256L + lane * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] += po[j] * w;
            }
        }
        const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint16_t ob[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) ob[j] = m5_bf16(acc[j] * inv);
        if (a.out) {
            *(uint4*)(a.out + (long)m * a.out_ld + (long)h * 256 + lane * 8) = *(const uint4*)ob;
        }
        if (a.rot_i8 && a.out_q && a.out_s) {
            *(uint4*)(s_ob[wave] + lane * 8) = *(const uint4*)ob;
            m5_wave_lds_fence();
            m5_wave_had128(s_ob[wave] +   0, lane,
                           a.out_q + (long)m * a.oq_ld + (long)h * 256 +   0,
                           a.out_s + (long)m * a.os_ld + (long)h * 2 + 0);
            m5_wave_had128(s_ob[wave] + 128, lane,
                           a.out_q + (long)m * a.oq_ld + (long)h * 256 + 128,
                           a.out_s + (long)m * a.os_ld + (long)h * 2 + 1);
        }
    }
    if (CH::on) r4d_chain_done();
}

// Prefill BF16 WMMA Sparse/Dense MQA (M >= 16, H <= 16, S == 1, !a.par):
// 64 threads = 2 waves per token m (wave 0 owns d=0..127, wave 1 owns d=128..255),
// 2-term Ozaki BF16 P = P_hi + P_lo for near-FP32 accuracy + optional fused FWHT128 i8g128!
__global__ __launch_bounds__(64)
void m5_mqa_sparse_wmma_kernel(M5MqaArgs a) {
    const int m = (int)blockIdx.x;
    if (m >= a.M) return;

    const int tid  = (int)threadIdx.x; // 0..63
    const int wave = tid >> 5;         // 0 (d=0..127) or 1 (d=128..255)
    const int lane = tid & 31;
    const int hf   = lane >> 4;        // 0 or 1
    const int l16  = lane & 15;        // 0..15
    const int d_base = wave * 128;

    const int seq = find_seq_of_row(a.cu, a.N_seq, m);
    const bool use_sel = (a.sel && a.n_sel && a.n_sel[m] >= 0);
    const int K_tot = use_sel ? a.n_sel[m] : (a.positions[m] + 1);

    uint4 qf[8];
    if (l16 < a.H) {
        const uint16_t* qp = a.q + (long)m * a.q_ld + (long)l16 * 256 + d_base;
#pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = *(const uint4*)(qp + 16 * i + 8 * hf);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = make_uint4(0, 0, 0, 0);
    }

    m5_v8f acc[8];
#pragma unroll
    for (int dc = 0; dc < 8; ++dc) acc[dc] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    __shared__ float s_scores[2][16][16];
    __shared__ __align__(16) uint16_t s_vt[2][16][136];
    __shared__ int s_phys[16];
    __shared__ int s_off[16];

    const int* sel_row = use_sel ? (a.sel + (long)m * a.sel_ld) : nullptr;
    const int* bt_row  = a.bt + (long)seq * a.bt_pitch;

    for (int kb = 0; kb < K_tot; kb += 16) {
        const int nt = (K_tot - kb < 16) ? (K_tot - kb) : 16;
        if (tid < 16) {
            if (tid < nt) {
                const int idx = kb + tid;
                const int kv_pos = use_sel ? sel_row[idx] : idx;
                const int blk_idx = kv_pos / a.bs;
                s_off[tid]  = kv_pos - blk_idx * a.bs;
                s_phys[tid] = (kv_pos >= 0 && blk_idx < a.bt_pitch) ? bt_row[blk_idx] : -1;
            } else {
                s_off[tid] = 0;
                s_phys[tid] = -1;
            }
        }
        r4d_lds_barrier();

        // 1. S_part^T = K_half[16, 128] @ Q_half[16, 128]^T
        uint4 kf[8];
        const int phys_k = s_phys[l16];
        if (l16 < nt && phys_k >= 0 && phys_k < a.n_blocks) {
            const uint16_t* kp = a.kv + ((long)phys_k * a.bs + s_off[l16]) * 512L + d_base;
#pragma unroll
            for (int i = 0; i < 8; ++i) kf[i] = *(const uint4*)(kp + 16 * i + 8 * hf);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) kf[i] = make_uint4(0, 0, 0, 0);
        }

        m5_v8f sp = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int i = 0; i < 8; ++i) sp = m5_wmma_bf16(kf[i], qf[i], sp);
#pragma unroll
        for (int e = 0; e < 8; ++e) s_scores[wave][8 * hf + e][l16] = sp[e];

        // Also stage V_half[16, 128] into s_vt[wave] before the single LDS barrier!
#pragma unroll
        for (int r = 0; r < 16; r += 2) {
            const int kk = r + hf;
            const int d0 = l16 * 8;
            const int pv = s_phys[kk];
            if (kk < nt && pv >= 0 && pv < a.n_blocks) {
                const uint16_t* vp = a.kv + ((long)pv * a.bs + s_off[kk]) * 512L + 256 + d_base + d0;
                *(uint4*)(&s_vt[wave][kk][d0]) = *(const uint4*)vp;
            } else {
                *(uint4*)(&s_vt[wave][kk][d0]) = make_uint4(0, 0, 0, 0);
            }
        }
        r4d_lds_barrier();

        // 2. Online softmax across 16 keys for head h = l16
        float sc[8];
        float local_max = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int kk = 8 * hf + e;
            const bool kv_ok = (kk < nt && s_phys[kk] >= 0 && s_phys[kk] < a.n_blocks && l16 < a.H);
            sc[e] = kv_ok ? (s_scores[0][kk][l16] + s_scores[1][kk][l16]) * a.scale : -INFINITY;
            local_max = fmaxf(local_max, sc[e]);
        }
        const float tile_max = fmaxf(local_max, m5_xor16(local_max));
        const float m_new = fmaxf(m_max, tile_max);
        const float alpha = (m_max > -1e30f && m_new > -1e30f) ? expf(m_max - m_new) : 0.0f;

        if (alpha != 1.0f) {
#pragma unroll
            for (int dc = 0; dc < 8; ++dc)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[dc][e] *= alpha;
        }
        l_sum *= alpha;
        m_max = m_new;

        uint16_t phi_b[8], plo_b[8];
        float p_sum = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float pf = (sc[e] > -1e30f && m_new > -1e30f) ? expf(sc[e] - m_new) : 0.0f;
            p_sum += pf;
            const uint16_t hi = m5_bf16(pf);
            phi_b[e] = hi;
            plo_b[e] = m5_bf16(pf - m5_bf(hi));
        }
        l_sum += p_sum + m5_xor16(p_sum);
        const uint4 phi = *(const uint4*)phi_b;
        const uint4 plo = *(const uint4*)plo_b;

        // 3. O_half^T += V_half^T @ (P_hi + P_lo)^T
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const int dim_col = 16 * dc + l16;
            uint16_t vt8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) vt8[e] = s_vt[wave][8 * hf + e][dim_col];
            const uint4 vfrag = *(const uint4*)vt8;
            acc[dc] = m5_wmma_bf16(vfrag, phi, acc[dc]);
            acc[dc] = m5_wmma_bf16(vfrag, plo, acc[dc]);
        }
        r4d_lds_barrier();
    }

    const float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (l16 < a.H) {
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            uint16_t ob[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) ob[e] = m5_bf16(acc[dc][e] * inv);
            const int col0 = 16 * dc + 8 * hf;
            if (a.out) {
                *(uint4*)(a.out + (long)m * a.out_ld + (long)l16 * 256 + d_base + col0) = *(const uint4*)ob;
            }
            if (a.rot_i8 && a.out_q && a.out_s) {
                *(uint4*)(&s_vt[wave][l16][col0]) = *(const uint4*)ob;
            }
        }
    }
    if (a.rot_i8 && a.out_q && a.out_s) {
        m5_wave_lds_fence();
        for (int h = 0; h < a.H; ++h) {
            m5_wave_had128(&s_vt[wave][h][0], lane,
                           a.out_q + (long)m * a.oq_ld + (long)h * 256 + d_base,
                           a.out_s + (long)m * a.os_ld + (long)h * 2 + wave);
        }
    }
}

}  // namespace

/* ================================================================== C entry points */

extern "C" int r4d_rad_mistral5_wide_read_norm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* st  = r4d_opt(a, 0);
    const RadTensor* wr1 = r4d_opt(a, 1);
    const RadTensor* wn1 = r4d_opt(a, 2);
    const RadTensor* wr2 = r4d_opt(a, 3);
    const RadTensor* wn2 = r4d_opt(a, 4);
    const RadTensor* o1  = r4d_opt(a, 5);
    const RadTensor* oq1 = r4d_opt(a, 6);
    const RadTensor* os1 = r4d_opt(a, 7);
    const RadTensor* o2  = r4d_opt(a, 8);
    const RadTensor* oq2 = r4d_opt(a, 9);
    const RadTensor* os2 = r4d_opt(a, 10);
    if (!st || !wr1 || !wn1 || !o1) return RAD_E_INVAL;
    const int n = (int)r4d_geti_or(a, "n", o1->shape[o1->rank - 1]);
    const int dual = (int)r4d_geti_or(a, "dual", 0);
    const int rot  = (int)r4d_geti_or(a, "rot_i8", 0);
    const int grp  = (int)r4d_geti_or(a, "group", 128);
    const float eps = (float)r4d_getf(a, "eps", 1e-5);
    const int M = (int)o1->shape[0];
    if (M < 1 || n < 128 || (n & 127) || n > 16384 || (grp != 128 && grp != 256) || (rot && (n % grp)))
        return RAD_E_SHAPE;
    if (st->dtype != RAD_BF16 || o1->dtype != RAD_BF16 || wr1->dtype != RAD_F32) return RAD_E_DTYPE;
    if (wn1->dtype != RAD_F32 && wn1->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (dual && (!wr2 || !wn2 || !o2 || wr2->dtype != RAD_F32 || o2->dtype != RAD_BF16))
        return RAD_E_INVAL;
    if (rot && (!oq1 || !os1 || oq1->dtype != RAD_I8 || os1->dtype != RAD_F32)) return RAD_E_INVAL;
    if (dual && rot && (!oq2 || !os2 || oq2->dtype != RAD_I8 || os2->dtype != RAD_F32))
        return RAD_E_INVAL;

    M5WideReadArgs p{};
    p.streams = (const uint16_t*)st->data;
    p.st_row  = st->rank == 3 ? (long)st->stride[0] : (long)(3 * n);
    p.st_s    = st->rank == 3 ? (long)st->stride[1] : (long)n;
    p.wr1 = (const float*)wr1->data;
    p.wn1 = wn1->data; p.wn1_bf16 = (wn1->dtype == RAD_BF16);
    p.out1 = (uint16_t*)o1->data; p.o1_ld = m5_row_ld(o1, n);
    if (rot) {
        p.oq1 = (int8_t*)oq1->data; p.oq1_ld = m5_row_ld(oq1, n);
        p.os1 = (float*)os1->data;  p.os1_ld = m5_row_ld(os1, n / grp);
    }
    if (dual) {
        p.wr2 = (const float*)wr2->data;
        p.wn2 = wn2->data; p.wn2_bf16 = (wn2->dtype == RAD_BF16);
        p.out2 = (uint16_t*)o2->data; p.o2_ld = m5_row_ld(o2, n);
        if (rot) {
            p.oq2 = (int8_t*)oq2->data; p.oq2_ld = m5_row_ld(oq2, n);
            p.os2 = (float*)os2->data;  p.os2_ld = m5_row_ld(os2, n / grp);
        }
    }
    p.M = M; p.n = n; p.dual = dual; p.rot_i8 = rot; p.grp = grp; p.eps = eps;

    const size_t smem = 64 + (rot ? (size_t)n * sizeof(uint16_t) : 0);
    const bool ch = m5_chain(a, M);
    const dim3 gr((unsigned)M), bl(256);
    if (!dual && !rot) return ch ? r4d_emit(stream, m5_wide_read_kernel<0, 0, r4dchain>, gr, bl, (uint32_t)smem, p)
                                 : r4d_emit(stream, m5_wide_read_kernel<0, 0, R4dUnchained>, gr, bl, (uint32_t)smem, p);
    if (!dual &&  rot) return ch ? r4d_emit(stream, m5_wide_read_kernel<0, 1, r4dchain>, gr, bl, (uint32_t)smem, p)
                                 : r4d_emit(stream, m5_wide_read_kernel<0, 1, R4dUnchained>, gr, bl, (uint32_t)smem, p);
    if ( dual && !rot) return ch ? r4d_emit(stream, m5_wide_read_kernel<1, 0, r4dchain>, gr, bl, (uint32_t)smem, p)
                                 : r4d_emit(stream, m5_wide_read_kernel<1, 0, R4dUnchained>, gr, bl, (uint32_t)smem, p);
    return ch ? r4d_emit(stream, m5_wide_read_kernel<1, 1, r4dchain>, gr, bl, (uint32_t)smem, p)
              : r4d_emit(stream, m5_wide_read_kernel<1, 1, R4dUnchained>, gr, bl, (uint32_t)smem, p);
}

extern "C" int r4d_rad_mistral5_wide_write(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* st  = r4d_opt(a, 0);
    const RadTensor* upd = r4d_opt(a, 1);
    const RadTensor* ww  = r4d_opt(a, 2);
    const RadTensor* wr  = r4d_opt(a, 3);
    if (!st || !upd) return RAD_E_INVAL;
    const int init = (int)r4d_geti_or(a, "init", 0);
    const int n = (int)r4d_geti_or(a, "n", upd->shape[upd->rank - 1]);
    const int M = (int)upd->shape[0];
    const float max_forget = (float)r4d_getf(a, "max_forget", 0.1);
    if (M < 1 || n < 8 || (n & 7)) return RAD_E_SHAPE;
    if (st->dtype != RAD_BF16 || upd->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!init && (!ww || !wr || ww->dtype != RAD_F32 || wr->dtype != RAD_F32)) return RAD_E_INVAL;

    M5WideWriteArgs p{};
    p.streams = (uint16_t*)st->data;
    p.st_row  = st->rank == 3 ? (long)st->stride[0] : (long)(3 * n);
    p.st_s    = st->rank == 3 ? (long)st->stride[1] : (long)n;
    p.upd = (const uint16_t*)upd->data; p.u_ld = m5_row_ld(upd, n);
    p.ww = ww ? (const float*)ww->data : nullptr;
    p.wr = wr ? (const float*)wr->data : nullptr;
    p.M = M; p.n = n; p.init = init; p.max_forget = max_forget;

    const int bpr = ((n >> 3) + 255) >> 8;
    const bool ch = m5_chain(a, M);
    const dim3 gr((unsigned)(M * bpr)), bl(256);
    if (init) return ch ? r4d_emit(stream, m5_wide_write_kernel<1, r4dchain>, gr, bl, 0u, p)
                        : r4d_emit(stream, m5_wide_write_kernel<1, R4dUnchained>, gr, bl, 0u, p);
    return ch ? r4d_emit(stream, m5_wide_write_kernel<0, r4dchain>, gr, bl, 0u, p)
              : r4d_emit(stream, m5_wide_write_kernel<0, R4dUnchained>, gr, bl, 0u, p);
}

static int parse_wwrn_common(const RadArgs* a, M5WideWriteReadArgs* p) {
    if (!a || a->n_t < 10) return RAD_E_INVAL;
    const RadTensor* st   = r4d_opt(a, 0);
    const RadTensor* upd  = r4d_opt(a, 1);
    const RadTensor* upd2 = r4d_opt(a, 2);
    const RadTensor* ww   = r4d_opt(a, 3);
    const RadTensor* wret = r4d_opt(a, 4);
    const RadTensor* wr1  = r4d_opt(a, 5);
    const RadTensor* wn1  = r4d_opt(a, 6);
    const RadTensor* wr2  = r4d_opt(a, 7);
    const RadTensor* wn2  = r4d_opt(a, 8);
    const RadTensor* o1   = r4d_opt(a, 9);
    const RadTensor* oq1  = r4d_opt(a, 10);
    const RadTensor* os1  = r4d_opt(a, 11);
    const RadTensor* o2   = r4d_opt(a, 12);
    const RadTensor* oq2  = r4d_opt(a, 13);
    const RadTensor* os2  = r4d_opt(a, 14);
    if (!st || !upd || !ww || !wret || !wr1 || !wn1 || !o1) return RAD_E_INVAL;

    const int n    = (int)r4d_geti_or(a, "n", o1->shape[o1->rank - 1]);
    const int dual = (int)r4d_geti_or(a, "dual", 0);
    const int rot  = (int)r4d_geti_or(a, "rot_i8", 0);
    const int grp  = (int)r4d_geti_or(a, "group", 128);
    const int M    = (int)o1->shape[0];
    if (M < 1 || n < 128 || (n & 127) || n > 16384 || (grp != 128 && grp != 256) || (rot && (n % grp)))
        return RAD_E_SHAPE;
    if (st->dtype != RAD_BF16 || upd->dtype != RAD_BF16 || o1->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (upd2 && upd2->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (ww->dtype != RAD_F32 || wret->dtype != RAD_F32 || wr1->dtype != RAD_F32) return RAD_E_DTYPE;
    if (wn1->dtype != RAD_F32 && wn1->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (dual && (!wr2 || !wn2 || !o2 || wr2->dtype != RAD_F32 || o2->dtype != RAD_BF16 ||
                 (wn2->dtype != RAD_F32 && wn2->dtype != RAD_BF16)))
        return RAD_E_INVAL;
    if (rot && (!oq1 || !os1 || oq1->dtype != RAD_I8 || os1->dtype != RAD_F32)) return RAD_E_INVAL;
    if (dual && rot && (!oq2 || !os2 || oq2->dtype != RAD_I8 || os2->dtype != RAD_F32))
        return RAD_E_INVAL;

    *p = M5WideWriteReadArgs{};
    p->streams = (uint16_t*)st->data;
    p->st_row  = st->rank == 3 ? (long)st->stride[0] : (long)(3 * n);
    p->st_s    = st->rank == 3 ? (long)st->stride[1] : (long)n;
    p->upd     = (uint16_t*)upd->data; p->u_ld = m5_row_ld(upd, n);
    p->upd2    = upd2 ? (const uint16_t*)upd2->data : nullptr;
    p->u2_ld   = upd2 ? m5_row_ld(upd2, n) : n;
    p->ww      = (const float*)ww->data;
    p->wret    = (const float*)wret->data;
    p->wr1     = (const float*)wr1->data;
    p->wn1     = wn1->data; p->wn1_bf16 = (wn1->dtype == RAD_BF16);
    p->out1    = (uint16_t*)o1->data; p->o1_ld = m5_row_ld(o1, n);
    if (rot) {
        p->oq1 = (int8_t*)oq1->data; p->oq1_ld = m5_row_ld(oq1, n);
        p->os1 = (float*)os1->data;  p->os1_ld = m5_row_ld(os1, n / grp);
    }
    if (dual) {
        p->wr2 = (const float*)wr2->data;
        p->wn2 = wn2->data; p->wn2_bf16 = (wn2->dtype == RAD_BF16);
        p->out2 = (uint16_t*)o2->data; p->o2_ld = m5_row_ld(o2, n);
        if (rot) {
            p->oq2 = (int8_t*)oq2->data; p->oq2_ld = m5_row_ld(oq2, n);
            p->os2 = (float*)os2->data;  p->os2_ld = m5_row_ld(os2, n / grp);
        }
    }
    p->M = M; p->n = n; p->dual = dual; p->rot_i8 = rot; p->grp = grp;
    p->max_forget = (float)r4d_getf(a, "max_forget", 0.1);
    p->eps        = (float)r4d_getf(a, "eps", 1e-5);
    return RAD_OK;
}

extern "C" int r4d_mistral5_add_inplace_bf16(const RadTensor* dst, const RadTensor* src, RadStream stream) {
    if (!dst || !src || dst->dtype != RAD_BF16 || src->dtype != RAD_BF16) return RAD_E_INVAL;
    const int M = (int)dst->shape[0];
    const int n = (int)dst->shape[dst->rank - 1];
    if (M < 1 || n < 1) return RAD_E_SHAPE;
    const long d_ld = m5_row_ld(dst, n);
    const long s_ld = m5_row_ld(src, n);
    if ((n & 7) == 0 && (d_ld & 7) == 0 && (s_ld & 7) == 0 &&
        (((uintptr_t)dst->data & 15u) == 0u) && (((uintptr_t)src->data & 15u) == 0u)) {
        const int n8 = n >> 3;
        const int bpr = (n8 + 255) >> 8;
        return R4D_EMIT(stream, m5_add_inplace_bf16_vec8_kernel, dim3((unsigned)(M * bpr)), dim3(256), 0,
                        (uint16_t*)dst->data, d_ld, (const uint16_t*)src->data, s_ld, M, n8);
    }
    const int bpr = (n + 255) >> 8;
    return R4D_EMIT(stream, m5_add_inplace_bf16_kernel, dim3((unsigned)(M * bpr)), dim3(256), 0,
                    (uint16_t*)dst->data, d_ld,
                    (const uint16_t*)src->data, s_ld, M, n);
}

extern "C" int r4d_rad_mistral5_wide_write_read_norm(const RadArgs* a, RadStream stream) {
    M5WideWriteReadArgs p{};
    const int rc = parse_wwrn_common(a, &p);
    if (rc != RAD_OK) return rc;
    const bool ch = m5_chain(a, p.M);
    const bool aligned16 = (p.n == 3072) &&
                           ((p.st_row & 7) == 0) && ((p.st_s & 7) == 0) && ((p.u_ld & 7) == 0) &&
                           (!p.upd2 || (p.u2_ld & 7) == 0) && ((p.o1_ld & 7) == 0) &&
                           (!p.dual || (p.o2_ld & 7) == 0) &&
                           (((uintptr_t)p.streams & 15u) == 0u) && (((uintptr_t)p.upd & 15u) == 0u) &&
                           (!p.upd2 || (((uintptr_t)p.upd2 & 15u) == 0u)) &&
                           (((uintptr_t)p.out1 & 15u) == 0u) &&
                           (!p.dual || (((uintptr_t)p.out2 & 15u) == 0u));
    if (aligned16) {
        const dim3 gr((unsigned)p.M), bl(384);
        if (!p.dual && !p.rot_i8) return ch ? r4d_emit(stream, m5_wide_write_read_3072_kernel<0, 0, r4dchain>, gr, bl, 0u, p)
                                            : r4d_emit(stream, m5_wide_write_read_3072_kernel<0, 0, R4dUnchained>, gr, bl, 0u, p);
        if (!p.dual &&  p.rot_i8) return ch ? r4d_emit(stream, m5_wide_write_read_3072_kernel<0, 1, r4dchain>, gr, bl, 0u, p)
                                            : r4d_emit(stream, m5_wide_write_read_3072_kernel<0, 1, R4dUnchained>, gr, bl, 0u, p);
        if ( p.dual && !p.rot_i8) return ch ? r4d_emit(stream, m5_wide_write_read_3072_kernel<1, 0, r4dchain>, gr, bl, 0u, p)
                                            : r4d_emit(stream, m5_wide_write_read_3072_kernel<1, 0, R4dUnchained>, gr, bl, 0u, p);
        return ch ? r4d_emit(stream, m5_wide_write_read_3072_kernel<1, 1, r4dchain>, gr, bl, 0u, p)
                  : r4d_emit(stream, m5_wide_write_read_3072_kernel<1, 1, R4dUnchained>, gr, bl, 0u, p);
    }
    const size_t smem = 64 + (p.rot_i8 ? (size_t)p.n * sizeof(uint16_t) : 0);
    const dim3 gr((unsigned)p.M), bl(256);
    if (!p.dual && !p.rot_i8) return ch ? r4d_emit(stream, m5_wide_write_read_kernel<0, 0, r4dchain>, gr, bl, (uint32_t)smem, p)
                                        : r4d_emit(stream, m5_wide_write_read_kernel<0, 0, R4dUnchained>, gr, bl, (uint32_t)smem, p);
    if (!p.dual &&  p.rot_i8) return ch ? r4d_emit(stream, m5_wide_write_read_kernel<0, 1, r4dchain>, gr, bl, (uint32_t)smem, p)
                                        : r4d_emit(stream, m5_wide_write_read_kernel<0, 1, R4dUnchained>, gr, bl, (uint32_t)smem, p);
    if ( p.dual && !p.rot_i8) return ch ? r4d_emit(stream, m5_wide_write_read_kernel<1, 0, r4dchain>, gr, bl, (uint32_t)smem, p)
                                        : r4d_emit(stream, m5_wide_write_read_kernel<1, 0, R4dUnchained>, gr, bl, (uint32_t)smem, p);
    return ch ? r4d_emit(stream, m5_wide_write_read_kernel<1, 1, r4dchain>, gr, bl, (uint32_t)smem, p)
              : r4d_emit(stream, m5_wide_write_read_kernel<1, 1, R4dUnchained>, gr, bl, (uint32_t)smem, p);
}

extern "C" int r4d_mistral5_ar_wwrn_p2p(const RadArgs* a, RadStream stream,
                                        long peer_scratch, long my_scratch,
                                        long peer_flags, long my_flags,
                                        long seq_ctrs, long slot_stride16,
                                        int max_blocks, int drain) {
    M5WideWriteReadArgs p{};
    const int rc = parse_wwrn_common(a, &p);
    if (rc != RAD_OK) return rc;
    if (p.n != 3072 || p.M > 64 || p.M > max_blocks) return RAD_E_SHAPE;

    const bool ch = m5_chain(a, p.M);
    const dim3 gr((unsigned)p.M), bl(384);
    int4* pb = (int4*)(uintptr_t)peer_scratch;
    const int4* mb = (const int4*)(uintptr_t)my_scratch;
    unsigned int* pf = (unsigned int*)(uintptr_t)peer_flags;
    unsigned int* mf = (unsigned int*)(uintptr_t)my_flags;
    unsigned int* sc = (unsigned int*)(uintptr_t)seq_ctrs;
    const int ss16 = (int)slot_stride16;
    const unsigned int nbw = (unsigned int)max_blocks;

    if (!p.dual && !p.rot_i8)
        return ch ? r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<0, 0, r4dchain>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw)
                  : r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<0, 0, R4dUnchained>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw);
    if (!p.dual &&  p.rot_i8)
        return ch ? r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<0, 1, r4dchain>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw)
                  : r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<0, 1, R4dUnchained>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw);
    if ( p.dual && !p.rot_i8)
        return ch ? r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<1, 0, r4dchain>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw)
                  : r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<1, 0, R4dUnchained>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw);
    return ch ? r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<1, 1, r4dchain>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw)
              : r4d_emit(stream, m5_ar_wide_write_read_reg_kernel<1, 1, R4dUnchained>, gr, bl, 0u, p, pb, mb, pf, mf, sc, ss16, drain, nbw);
}

extern "C" int r4d_rad_mistral5_relu_sqr_clamp(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* x   = r4d_opt(a, 0);
    const RadTensor* yb  = r4d_opt(a, 1);
    const RadTensor* yq  = r4d_opt(a, 2);
    const RadTensor* ys  = r4d_opt(a, 3);
    if (!x || x->dtype != RAD_BF16) return RAD_E_INVAL;
    const char* mode = r4d_gets(a, "out_mode");
    if (!mode) mode = "bf16";
    const int M = (int)x->shape[0];
    const int n = (int)r4d_geti_or(a, "n", x->shape[x->rank - 1]);
    const float clamp = (float)r4d_getf(a, "clamp", 16.0);
    if (M < 1 || n < 32 || (n & 31) || !(clamp > 0.0f)) return RAD_E_SHAPE;

    M5ReluSqrArgs p{};
    p.x = (const uint16_t*)x->data; p.x_ld = m5_row_ld(x, n);
    p.y_bf16 = yb ? (uint16_t*)yb->data : nullptr; p.yb_ld = yb ? m5_row_ld(yb, n) : n;
    p.y_q = yq ? (uint8_t*)yq->data : nullptr;
    p.y_s = ys ? (float*)ys->data : nullptr;
    p.M = M; p.n = n; p.clamp = clamp; p.inv_clamp = 1.0f / clamp;

    const bool ch = m5_chain(a, M);
    if (!std::strcmp(mode, "bf16")) {
        if (!yb || yb->dtype != RAD_BF16) return RAD_E_INVAL;
        const int bpr = (n + 255) >> 8;
        return M5_CH_EMIT(ch, stream, m5_relu_sqr_bf16_kernel<CH>,
                          dim3((unsigned)(M * bpr)), dim3(256), 0, p);
    }
    if (!std::strcmp(mode, "mxfp8")) {
        if (!yq || !ys || yq->dtype != RAD_F8E4M3 || ys->dtype != RAD_F32) return RAD_E_INVAL;
        p.yq_ld = m5_row_ld(yq, n);
        p.ys_ld = m5_row_ld(ys, n >> 5);
        const int bpr = ((n >> 5) + 7) >> 3;
        return M5_CH_EMIT(ch, stream, m5_relu_sqr_mxfp8_kernel<CH>,
                          dim3((unsigned)(M * bpr)), dim3(256), 0, p);
    }
    if (!std::strcmp(mode, "i8g128")) {
        if ((n & 127) || !yq || !ys || yq->dtype != RAD_I8 || ys->dtype != RAD_F32) return RAD_E_INVAL;
        p.yq_ld = m5_row_ld(yq, n);
        p.ys_ld = m5_row_ld(ys, n >> 7);
        const int bpr = ((n >> 7) + 7) >> 3;
        return ch ? r4d_emit(stream, m5_relu_sqr_i8g_kernel<1, r4dchain>, dim3((unsigned)(M * bpr)), dim3(256), 0u, p)
                  : r4d_emit(stream, m5_relu_sqr_i8g_kernel<1, R4dUnchained>, dim3((unsigned)(M * bpr)), dim3(256), 0u, p);
    }
    if (!std::strcmp(mode, "i8g256")) {
        if ((n & 255) || !yq || !ys || yq->dtype != RAD_I8 || ys->dtype != RAD_F32) return RAD_E_INVAL;
        p.yq_ld = m5_row_ld(yq, n);
        p.ys_ld = m5_row_ld(ys, n >> 8);
        const int bpr = ((n >> 8) + 7) >> 3;
        return ch ? r4d_emit(stream, m5_relu_sqr_i8g_kernel<2, r4dchain>, dim3((unsigned)(M * bpr)), dim3(256), 0u, p)
                  : r4d_emit(stream, m5_relu_sqr_i8g_kernel<2, R4dUnchained>, dim3((unsigned)(M * bpr)), dim3(256), 0u, p);
    }
    return RAD_E_UNSUPPORTED;
}

static int parse_gdp_common(const RadArgs* a, bool is_prefill, M5GdpArgs* p) {
    const int min_t = is_prefill ? 13 : 14;
    if (!a || a->n_t < min_t) return RAD_E_INVAL;
    const RadTensor* qkvz = r4d_opt(a, 0);
    const RadTensor* ab   = r4d_opt(a, 1);
    const RadTensor* wc   = r4d_opt(a, 2);
    const RadTensor* alog = r4d_opt(a, 3);
    const RadTensor* dtb  = r4d_opt(a, 4);
    const RadTensor* on   = r4d_opt(a, 5);
    const RadTensor* cs   = r4d_opt(a, 6);
    const RadTensor* cidx = r4d_opt(a, 7);
    const RadTensor* st   = r4d_opt(a, 8);
    const RadTensor* sidx = r4d_opt(a, 9);
    const RadTensor* t10  = r4d_opt(a, 10);
    const RadTensor* cu   = r4d_opt(a, 11);
    const RadTensor* par  = is_prefill ? nullptr : r4d_opt(a, 12);
    const int out_idx     = is_prefill ? 12 : 13;
    const RadTensor* out  = r4d_opt(a, out_idx);
    const RadTensor* oq   = r4d_opt(a, out_idx + 1);
    const RadTensor* os   = r4d_opt(a, out_idx + 2);
    if (!qkvz || !ab || !wc || !alog || !dtb || !on || !cs || !cidx || !st || !sidx || !cu || !out)
        return RAD_E_INVAL;

    const int H = (int)r4d_geti_or(a, "n_head", alog->shape[0]);
    const int rot = (int)r4d_geti_or(a, "rot_i8", 0);
    const int grp = (int)r4d_geti_or(a, "group", 128);
    if (H < 1 || H > 256) return RAD_E_SHAPE;
    const int N = (int)(r4d_numel(cu) - 1);
    if (N < 1) return RAD_E_SHAPE;
    if (qkvz->dtype != RAD_BF16 || cs->dtype != RAD_BF16 || out->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (st->dtype != RAD_F32 || alog->dtype != RAD_F32 || dtb->dtype != RAD_F32) return RAD_E_DTYPE;
    if (ab->dtype != RAD_BF16 && ab->dtype != RAD_F32) return RAD_E_DTYPE;
    if (wc->dtype != RAD_F32 && wc->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (on->dtype != RAD_F32 && on->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rot) {
        if (grp != 128 || (H & 1) != 0 || !oq || !os || oq->dtype != RAD_I8 || os->dtype != RAD_F32)
            return RAD_E_INVAL;
    }

    *p = M5GdpArgs{};
    p->qkvz = (const uint16_t*)qkvz->data; p->qkvz_ld = m5_row_ld(qkvz, H * 768);
    p->ab   = ab->data; p->ab_ld = m5_row_ld(ab, H * 4); p->ab_bf16 = (ab->dtype == RAD_BF16);
    p->w_conv = wc->data; p->wc_bf16 = (wc->dtype == RAD_BF16);
    p->a_log = (const float*)alog->data;
    p->dt_bias = (const float*)dtb->data;
    p->o_norm = on->data; p->on_bf16 = (on->dtype == RAD_BF16);
    p->cs = (uint16_t*)cs->data;
    p->cs_seq = cs->rank == 3 ? (long)cs->stride[0] : (long)cs->shape[1] * cs->shape[2];
    p->cs_dim = cs->rank == 3 ? (long)cs->stride[1] : (long)cs->shape[2];
    p->cs_tok = cs->rank == 3 ? (long)cs->stride[2] : 1L;
    p->cidx = (const int*)cidx->data;
    p->ci_stride = cidx->rank >= 2 ? (long)cidx->stride[0] : 1L;
    p->st = (float*)st->data;
    p->st_slot = (long)st->stride[0];
    p->st_head = (long)st->stride[1];
    p->sidx = (const int*)sidx->data;
    p->si_stride = sidx->rank >= 2 ? (long)sidx->stride[0] : 1L;
    p->si_w = sidx->rank >= 2 ? (int)sidx->shape[1] : 1;
    if (is_prefill) {
        p->ctx_lens = t10 ? (const int*)t10->data : nullptr;
    } else {
        p->nacc = t10 ? (const int*)t10->data : nullptr;
        p->par  = par ? (const int*)par->data : nullptr;
    }
    p->cu = (const int*)cu->data;
    p->out = (uint16_t*)out->data; p->out_ld = m5_row_ld(out, H * 64);
    if (rot) {
        p->out_q = (int8_t*)oq->data; p->oq_ld = m5_row_ld(oq, H * 64);
        p->out_s = (float*)os->data;  p->os_ld = m5_row_ld(os, (H * 64) / 128);
    }
    p->N = N; p->H = H; p->rot_i8 = rot; p->grp = grp;
    p->eps = (float)r4d_getf(a, "eps", 1e-5);
    p->l2_eps = (float)r4d_getf(a, "l2_eps", 1e-6);
    return RAD_OK;
}

extern "C" int r4d_rad_mistral5_gdp_decode(const RadArgs* a, RadStream stream) {
    M5GdpArgs p{};
    const int rc = parse_gdp_common(a, false, &p);
    if (rc != RAD_OK) return rc;
    const bool ch = m5_chain(a, (long)p.N * r4d_geti_or(a, "q_len", 1));
    if (p.rot_i8) {
        return M5_CH_EMIT(ch, stream, m5_gdp_decode_pair_i8_kernel<CH>,
                          dim3((unsigned)(p.N * (p.H >> 1))), dim3(1024), 0, p);
    }
    return M5_CH_EMIT(ch, stream, m5_gdp_decode_kernel<CH>,
                      dim3((unsigned)(p.N * p.H)), dim3(512), 0, p);
}

extern "C" int64_t r4d_rad_mistral5_gdp_prefill_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long H = r4d_geti_or(a, "n_head", 12);
    if (H < 1) H = 1;
    static const bool use_wy_s = []() {
        const char* e = std::getenv("RADIANCE_M5_USE_WY");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    const int64_t b_prep = ((int64_t)kGdpPfChunk * H * kGdpPfPrepStride * (int64_t)sizeof(float) + 255) & ~255LL;
    const int64_t b_oraw = ((int64_t)kGdpPfChunk * H * 64 * (int64_t)sizeof(float) + 255) & ~255LL;
    const int64_t b_wy   = use_wy_s ? (((int64_t)kGdpWyChunks * H * (int64_t)sizeof(M5GdpWyChunk) + 255) & ~255LL) : 0;
    return b_prep + b_oraw + b_wy;
}

extern "C" int r4d_rad_mistral5_gdp_prefill(const RadArgs* a, RadStream stream) {
    M5GdpArgs p{};
    const int rc = parse_gdp_common(a, true, &p);
    if (rc != RAD_OK) return rc;

    const RadTensor* out = r4d_opt(a, 12);
    const int M_tot = (int)out->shape[0];
    // Note: RAD_RANGE("M", 1, max_tok) passes band ceiling max_tok in a->p, NOT runtime M_tot!
    // Always bound M_pf by M_tot so chunk_0 (2K/4K) and tail chunks (< max_tok) never fall back!
    const int M_pf  = M_tot;
    const int64_t b_prep = (((int64_t)kGdpPfChunk * p.H * kGdpPfPrepStride * 4) + 255) & ~255LL;
    const int64_t b_oraw = (((int64_t)kGdpPfChunk * p.H * 64 * 4) + 255) & ~255LL;
    const int64_t b_wy   = (((int64_t)kGdpWyChunks * p.H * (int64_t)sizeof(M5GdpWyChunk)) + 255) & ~255LL;
    static const bool use_wy = []() {
        const char* e = std::getenv("RADIANCE_M5_USE_WY");
        return e && *e && std::strcmp(e, "0") != 0;
    }();

    if (p.N == 1 && M_pf >= 32 && M_pf <= M_tot && a->scratch && a->scratch_bytes >= b_prep + b_oraw) {
        float* prep_buf = (float*)a->scratch;
        float* oraw_buf = (float*)((uint8_t*)a->scratch + b_prep);
        M5GdpWyChunk* wy_buf = (use_wy && a->scratch_bytes >= b_prep + b_oraw + b_wy)
            ? (M5GdpWyChunk*)((uint8_t*)a->scratch + b_prep + b_oraw)
            : nullptr;
        const bool do_wy = use_wy && wy_buf != nullptr && M_pf >= 64;
        for (int t0 = 0; t0 < M_pf; t0 += kGdpPfChunk) {
            const int tc_grid = std::min(kGdpPfChunk, M_pf - t0);
            int r1 = R4D_EMIT(stream, m5_gdp_pf_prep_kernel,
                              dim3((unsigned)(tc_grid * p.H)), dim3(256), 0,
                              p, prep_buf, 0, t0);
            if (r1 != RAD_OK) return r1;
            if (do_wy) {
                const int n_chunks = (tc_grid + 15) >> 4;
                int rw1 = R4D_EMIT(stream, m5_gdp_pf_wy_prep_kernel,
                                   dim3((unsigned)(n_chunks * p.H)), dim3(128), 0,
                                   p, prep_buf, wy_buf, 0, t0);
                if (rw1 != RAD_OK) return rw1;
                int rw2 = R4D_EMIT(stream, m5_gdp_pf_wy_scan_kernel,
                                   dim3((unsigned)(p.H * 4)), dim3(128), 0,
                                   p, wy_buf, oraw_buf, 0, t0);
                if (rw2 != RAD_OK) return rw2;
            } else {
                int r2 = R4D_EMIT(stream, m5_gdp_pf_scan_kernel,
                                  dim3((unsigned)(p.H * 8)), dim3(256), 0,
                                  p, prep_buf, oraw_buf, 0, t0);
                if (r2 != RAD_OK) return r2;
            }
            int r3 = p.rot_i8
                ? r4d_emit(stream, m5_gdp_pf_norm_kernel<1>,
                           dim3((unsigned)(tc_grid * (p.H >> 1))), dim3(128), 0u,
                           p, oraw_buf, 0, t0)
                : r4d_emit(stream, m5_gdp_pf_norm_kernel<0>,
                           dim3((unsigned)(tc_grid * p.H)), dim3(128), 0u,
                           p, oraw_buf, 0, t0);
            if (r3 != RAD_OK) return r3;
        }
        return RAD_OK;
    }

    int rc_pf = R4D_EMIT(stream, m5_gdp_prefill_kernel,
                         dim3((unsigned)(p.N * p.H)), dim3(256), 0, p);
    if (rc_pf != RAD_OK || !p.rot_i8) return rc_pf;
    const int nkb = (p.H * 64) >> 7;
    const int bpr = (nkb + 7) >> 3;
    return R4D_EMIT(stream, m5_had_quant_rows_i8g128_kernel,
                    dim3((unsigned)(M_tot * bpr)), dim3(256), 0,
                    p.out, p.out_ld, p.out_q, p.oq_ld, p.out_s, p.os_ld, M_tot, p.H * 64);
}

extern "C" int r4d_rad_mistral5_kv_store(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* k  = r4d_opt(a, 0);
    const RadTensor* v  = r4d_opt(a, 1);
    const RadTensor* sm = r4d_opt(a, 2);
    const RadTensor* kv = r4d_opt(a, 3);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || kv->dtype != RAD_BF16 || sm->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (kv->rank != 4) return RAD_E_SHAPE;
    const int M  = (int)r4d_numel(sm);
    const int kv_heads = (int)kv->shape[1];
    const int bs = (int)kv->shape[2];
    const int hd = (int)(kv->shape[3] / 2);
    if (M < 1 || kv_heads < 1 || bs < 1 || hd < 8 || (hd & 7) || kv->shape[3] != 2 * hd)
        return RAD_E_SHAPE;

    M5KvStoreArgs p{};
    p.k = (const uint16_t*)k->data; p.k_ld = m5_row_ld(k, kv_heads * hd);
    p.v = (const uint16_t*)v->data; p.v_ld = m5_row_ld(v, kv_heads * hd);
    p.slot_map = (const int*)sm->data;
    p.kv = (uint16_t*)kv->data;
    p.M = M; p.kv_heads = kv_heads; p.hd = hd; p.bs = bs; p.n_blocks = (int)kv->shape[0];

    const bool ch = m5_chain(a, M);
    return M5_CH_EMIT(ch, stream, m5_kv_store_kernel<CH>, dim3((unsigned)M), dim3(256), 0, p);
}

extern "C" int r4d_rad_mistral5_dsa_index_store(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* kr = r4d_opt(a, 0);
    const RadTensor* wn = r4d_opt(a, 1);
    const RadTensor* bn = r4d_opt(a, 2);
    const RadTensor* sm = r4d_opt(a, 3);
    const RadTensor* kv = r4d_opt(a, 4);
    const RadTensor* smb = r4d_opt(a, 5);
    const RadTensor* kvb = r4d_opt(a, 6);
    if (!kr || !wn || !bn || !sm || !kv) return RAD_E_INVAL;
    if (kr->dtype != RAD_BF16 || kv->dtype != RAD_BF16 || sm->dtype != RAD_I32) return RAD_E_DTYPE;
    if ((wn->dtype != RAD_F32 && wn->dtype != RAD_BF16) ||
        (bn->dtype != RAD_F32 && bn->dtype != RAD_BF16)) return RAD_E_DTYPE;
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[3] != 128) return RAD_E_SHAPE;
    const bool hb = (r4d_geti_or(a, "hier_box", 0) != 0) && smb && kvb;
    if (hb) {
        if (smb->dtype != RAD_I32 || kvb->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (kv->shape[2] != 16 || kvb->rank != 4 || kvb->shape[1] != 1 ||
            kvb->shape[2] != 16 || kvb->shape[3] != 16)
            return RAD_E_SHAPE;
    }
    const int M = (int)r4d_numel(sm);
    if (M < 1) return RAD_E_SHAPE;

    M5DsaIdxStoreArgs p{};
    p.k_raw = (const uint16_t*)kr->data; p.k_ld = m5_row_ld(kr, 128);
    p.w_norm = wn->data; p.wn_bf16 = (wn->dtype == RAD_BF16);
    p.b_norm = bn->data; p.bn_bf16 = (bn->dtype == RAD_BF16);
    p.slot_map = (const int*)sm->data;
    p.kv_idx = (uint16_t*)kv->data;
    p.slot_map_box = hb ? (const int*)smb->data : nullptr;
    p.kv_box = hb ? (uint16_t*)kvb->data : nullptr;
    p.M = M; p.bs = (int)kv->shape[2]; p.n_blocks = (int)kv->shape[0];
    p.n_blocks_box = hb ? (int)kvb->shape[0] : 0;
    p.eps = (float)r4d_getf(a, "eps", 1e-6);

    const bool ch = m5_chain(a, M);
    int rc = M5_CH_EMIT(ch, stream, m5_dsa_index_store_kernel<CH>,
                        dim3((unsigned)((M + 7) >> 3)), dim3(256), 0, p);
    if (rc != RAD_OK || !hb) return rc;
    return M5_CH_EMIT(ch, stream, m5_dsa_page_box_update_kernel<CH>,
                      dim3((unsigned)((M + 7) >> 3)), dim3(256), 0, p);
}

static int m5_hier_min_kv() {
    static const int v = []() -> int {
        const char* e = std::getenv("RADIANCE_M5_DSA_HIER_MIN");
        return (e && *e) ? std::atoi(e) : kM5HierMinKvDefault;
    }();
    return v;
}

extern "C" int64_t r4d_rad_mistral5_dsa_score_topk_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = r4d_geti_or(a, "M", kDsaChunkM);
    if (M < 1) M = 1;
    if (M > kDsaChunkM) M = kDsaChunkM;
    long long max_ctx = r4d_geti_or(a, "max_ctx", 0);
    if (a->n_t >= 4 && a->t[3].data && a->t[3].rank >= 2 && a->t[2].rank == 4) {
        const long long bt_kv = a->t[3].shape[1] * a->t[2].shape[2];
        if (bt_kv > max_ctx) max_ctx = bt_kv;
    }
    if (max_ctx < 1) return 0;
    const long long hb = r4d_geti_or(a, "hier_box", 0);
    const long long bs = r4d_geti_or(a, "block_size", 16);
    const long long topk = r4d_geti_or(a, "topk", 2048);
    const int hmin = m5_hier_min_kv();
    if (hb != 0 && bs == 16 && topk <= 2048 && hmin > 0 && max_ctx >= hmin) {
        const long long brute_kv = ((long long)hmin + 63LL) & ~63LL;
        const int64_t brute_need = (int64_t)(M * brute_kv * (long long)sizeof(float));
        const long long n_pages  = (max_ctx + 15LL) >> 4;
        const long long ub_ld    = (n_pages + 63LL) & ~63LL;
        const long long cand_ld  = (max_ctx + 64LL + 63LL) & ~63LL;
        const long long row_bytes = (2LL * ub_ld + cand_ld + 16LL) * 4LL;
        constexpr long long kMaxDsaScratchBytes = 256LL << 20;
        const long long cap_m = std::max<long long>(16, kMaxDsaScratchBytes / row_bytes);
        const long long m_use = std::min(M, cap_m);
        const int64_t hier_need = (int64_t)(m_use * row_bytes + 4096LL);
        return std::max<int64_t>(brute_need, hier_need);
    }
    const long long aligned_kv = (max_ctx + 63) & ~63LL;
    constexpr long long kMaxDsaScratchBytes = 256LL << 20; // cap scratch at 256 MiB even at 1M ctx!
    const long long cap_m = std::max<long long>(16, kMaxDsaScratchBytes / (aligned_kv * (long long)sizeof(float)));
    if (M > cap_m) M = cap_m;
    return (int64_t)(M * aligned_kv * (long long)sizeof(float));
}

extern "C" int r4d_rad_mistral5_dsa_score_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* qi  = r4d_opt(a, 0);
    const RadTensor* wi  = r4d_opt(a, 1);
    const RadTensor* kv  = r4d_opt(a, 2);
    const RadTensor* bt  = r4d_opt(a, 3);
    const RadTensor* pos = r4d_opt(a, 4);
    const RadTensor* cu  = r4d_opt(a, 5);
    const RadTensor* par = r4d_opt(a, 6);
    const RadTensor* sel = r4d_opt(a, 7);
    const RadTensor* nsl = r4d_opt(a, 8);
    const RadTensor* kvb = r4d_opt(a, 10);
    const RadTensor* btb = r4d_opt(a, 11);
    if (!qi || !wi || !kv || !bt || !pos || !cu || !sel || !nsl) return RAD_E_INVAL;
    if (qi->dtype != RAD_BF16 || kv->dtype != RAD_BF16 ||
        (wi->dtype != RAD_BF16 && wi->dtype != RAD_F32) ||
        bt->dtype != RAD_I32 || pos->dtype != RAD_I32 || cu->dtype != RAD_I32 ||
        sel->dtype != RAD_I32 || nsl->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[3] != 128) return RAD_E_SHAPE;

    const int M = (int)qi->shape[0];
    const int N_seq = (int)(r4d_numel(cu) - 1);
    const int bs = (int)kv->shape[2];
    const int topk = (int)r4d_geti_or(a, "topk", 2048);
    int max_kv = (int)(bt->shape[1] * bs);
    if (a->kv_used_max_h > 0 && a->kv_used_max_h < max_kv) max_kv = a->kv_used_max_h;
    if (M < 1 || N_seq < 1 || topk < 1 || max_kv < 1) return RAD_E_SHAPE;

    const int hmin = m5_hier_min_kv();
    const bool use_hier = (r4d_geti_or(a, "hier_box", 0) != 0) && kvb && btb &&
                          kvb->dtype == RAD_BF16 && btb->dtype == RAD_I32 &&
                          kvb->rank == 4 && kvb->shape[1] == 1 && kvb->shape[2] == 16 && kvb->shape[3] == 16 &&
                          bs == 16 && topk <= 2048 && hmin > 0 && max_kv >= hmin;

    if (use_hier) {
        const int n_pages_max = (max_kv + 15) >> 4;
        const long ub_ld   = (long)((n_pages_max + 63) & ~63);
        const long cand_ld = (long)((max_kv + 64 + 63) & ~63);
        const long row_bytes = (2L * ub_ld + cand_ld + 16L) * 4L;
        const int chunk_cap = (a->scratch_bytes > 4096) ? (int)((a->scratch_bytes - 4096) / row_bytes) : 0;
        if (!a->scratch || chunk_cap < 1) return RAD_E_NOMEM;
        int step_m = std::min(std::min(M, kDsaChunkM), chunk_cap);
        if (step_m > 16) step_m &= ~15; // keep WMMA16 tile alignment across chunks

        uint8_t* sp_ptr = (uint8_t*)a->scratch;
        const auto bump = [&](size_t bytes) -> void* {
            void* r = sp_ptr;
            sp_ptr += (bytes + 255u) & ~size_t(255u);
            return r;
        };

        M5DsaHierArgs h{};
        h.ub_ld      = ub_ld;
        h.surv_ld    = ub_ld;
        h.cand_ld    = cand_ld;
        h.page_ub    = (float*)bump((size_t)step_m * (size_t)ub_ld * sizeof(float));
        h.surv_pages = (int32_t*)bump((size_t)step_m * (size_t)ub_ld * sizeof(int32_t));
        h.cand_sc    = (float*)bump((size_t)step_m * (size_t)cand_ld * sizeof(float));
        h.n_surv        = (int32_t*)bump((size_t)step_m * sizeof(int32_t));
        h.row_ncand     = (int32_t*)bump((size_t)step_m * sizeof(int32_t));
        h.row_nsurv_tok = (int32_t*)bump((size_t)step_m * sizeof(int32_t));

        M5DsaScoreArgs& p = h.base;
        p.q_idx = (const uint16_t*)qi->data; p.q_ld = m5_row_ld(qi, 512);
        p.w_idx = wi->data; p.w_ld = m5_row_ld(wi, 4); p.w_bf16 = (wi->dtype == RAD_BF16);
        p.kv_idx = (const uint16_t*)kv->data;
        p.bt = (const int*)bt->data; p.bt_pitch = bt->rank >= 2 ? (long)bt->stride[0] : (long)bt->shape[0];
        p.kv_box = (const uint16_t*)kvb->data;
        p.bt_box = (const int*)btb->data;
        p.bt_box_pitch = btb->rank >= 2 ? (long)btb->stride[0] : (long)btb->shape[0];
        p.positions = (const int*)pos->data;
        p.cu = (const int*)cu->data;
        p.par = par ? (const int*)par->data : nullptr;
        p.scores = h.page_ub; p.sc_ld = ub_ld;
        p.sel = (int*)sel->data; p.sel_ld = m5_row_ld(sel, topk);
        p.n_sel = (int*)nsl->data;
        p.M = M; p.N_seq = N_seq; p.bs = bs;
        p.n_blocks = (int)kv->shape[0];
        p.n_blocks_box = (int)kvb->shape[0];
        p.topk = topk; p.max_kv = max_kv; p.n_pages_max = n_pages_max;
        p.w_scale = 1.0f / std::sqrt(512.0f);

        const bool ch = m5_chain(a, M) && (M <= step_m);
        const int n_pblocks = (n_pages_max + 63) >> 6;
        const bool align16 = (((uintptr_t)p.q_idx & 15u) == 0u) && ((p.q_ld & 7L) == 0L) &&
                             (((uintptr_t)p.kv_box & 15u) == 0u) && (((uintptr_t)p.kv_idx & 15u) == 0u);

        for (int m0 = 0; m0 < M; m0 += step_m) {
            p.m0 = m0;
            p.chunk_m = std::min(step_m, M - m0);
            const bool wmma_pf = (!ch && !p.par && p.chunk_m >= 16 && align16);
            int rc = RAD_OK;

            // 1) Page-box Upper Bound across all 128 CUs
            if (wmma_pf) {
                const int n_qtiles = (p.chunk_m + 15) >> 4;
                rc = R4D_EMIT(stream, m5_dsa_box_ub_wmma16_kernel,
                              dim3((unsigned)(n_qtiles * n_pblocks)), dim3(128), 0, h);
            } else {
                rc = M5_CH_EMIT(ch, stream, m5_dsa_box_ub_decode_kernel<CH>,
                                dim3((unsigned)(p.chunk_m * n_pblocks)), dim3(256), 0, h);
            }
            if (rc != RAD_OK) return rc;

            // 2) Pick top 160 seed pages per row & parallel-score them across all 128 CUs to get exact T_lb
            h.tile_mode = 0;
            rc = M5_CH_EMIT(ch, stream, m5_dsa_pick_seed_pages_kernel<CH>,
                            dim3((unsigned)p.chunk_m), dim3(256), 0, h);
            if (rc != RAD_OK) return rc;

            const int seed_tiles = (kM5HierSeedPages + 3) >> 2; // 40 4-page tiles
            h.wgs_per_unit = std::max(1, std::min(seed_tiles, 1024 / std::max(1, p.chunk_m)));
            rc = M5_CH_EMIT(ch, stream, m5_dsa_score_selected_decode_kernel<CH>,
                            dim3((unsigned)(p.chunk_m * h.wgs_per_unit)), dim3(256), 0, h);
            if (rc != RAD_OK) return rc;

            // 3) Filter all surviving pages (UB >= T_lb) in strictly ascending page order & parallel-score
            const int max_page_tiles = std::max(1, (n_pages_max + 3) >> 2);
            if (wmma_pf) {
                const int n_qtiles = (p.chunk_m + 15) >> 4;
                h.tile_mode = 1;
                rc = R4D_EMIT(stream, m5_dsa_filter_survivor_pages_tile16_kernel,
                              dim3((unsigned)n_qtiles), dim3(256), 0, h);
                if (rc != RAD_OK) return rc;
                h.wgs_per_unit = std::max(1, std::min(max_page_tiles, 8192 / std::max(1, n_qtiles)));
                rc = R4D_EMIT(stream, m5_dsa_score_selected_wmma16_kernel,
                              dim3((unsigned)(n_qtiles * h.wgs_per_unit)), dim3(128), 0, h);
            } else {
                h.tile_mode = 0;
                rc = M5_CH_EMIT(ch, stream, m5_dsa_filter_survivor_pages_decode_kernel<CH>,
                                dim3((unsigned)p.chunk_m), dim3(256), 0, h);
                if (rc != RAD_OK) return rc;
                h.wgs_per_unit = std::max(1, std::min(max_page_tiles, 8192 / std::max(1, p.chunk_m)));
                rc = M5_CH_EMIT(ch, stream, m5_dsa_score_selected_decode_kernel<CH>,
                                dim3((unsigned)(p.chunk_m * h.wgs_per_unit)), dim3(256), 0, h);
            }
            if (rc != RAD_OK) return rc;

            // 4) Compact 8-wave float4 radix top-k over ONLY surviving candidate scores (monotonic ascending j!)
            rc = M5_CH_EMIT(ch, stream, m5_dsa_compact_radix_topk_kernel<CH>,
                            dim3((unsigned)p.chunk_m), dim3(256), 0, h);
            if (rc != RAD_OK) return rc;
        }
        return RAD_OK;
    }

    const long sc_ld = (long)((max_kv + 63) & ~63);
    const int chunk_cap = (int)(a->scratch_bytes / (sc_ld * (long)sizeof(float)));
    if (!a->scratch || chunk_cap < 1) return RAD_E_NOMEM;
    const int step_m = std::min(std::min(M, kDsaChunkM), chunk_cap);

    M5DsaScoreArgs p{};
    p.q_idx = (const uint16_t*)qi->data; p.q_ld = m5_row_ld(qi, 512);
    p.w_idx = wi->data; p.w_ld = m5_row_ld(wi, 4); p.w_bf16 = (wi->dtype == RAD_BF16);
    p.kv_idx = (const uint16_t*)kv->data;
    p.bt = (const int*)bt->data; p.bt_pitch = bt->rank >= 2 ? (long)bt->stride[0] : (long)bt->shape[0];
    p.positions = (const int*)pos->data;
    p.cu = (const int*)cu->data;
    p.par = par ? (const int*)par->data : nullptr;
    p.scores = (float*)a->scratch; p.sc_ld = sc_ld;
    p.sel = (int*)sel->data; p.sel_ld = m5_row_ld(sel, topk);
    p.n_sel = (int*)nsl->data;
    p.M = M; p.N_seq = N_seq; p.bs = bs; p.n_blocks = (int)kv->shape[0];
    p.topk = topk; p.max_kv = max_kv;
    p.w_scale = 1.0f / std::sqrt(512.0f);

    const bool ch = m5_chain(a, M) && (M <= step_m);
    const int n_kblocks = (max_kv + 63) >> 6;
    const bool align16 = (((uintptr_t)p.q_idx & 15u) == 0u) && ((p.q_ld & 7L) == 0L) &&
                         (((uintptr_t)p.kv_idx & 15u) == 0u);

    for (int m0 = 0; m0 < M; m0 += step_m) {
        p.m0 = m0;
        p.chunk_m = std::min(step_m, M - m0);
        int rc = RAD_OK;
        if (!ch && !p.par && p.chunk_m >= 16 && align16) {
            const int n_qtiles = (p.chunk_m + 15) >> 4;
            rc = R4D_EMIT(stream, m5_dsa_score_wmma16_kernel,
                          dim3((unsigned)(n_qtiles * n_kblocks)), dim3(128), 0, p);
        } else {
            rc = M5_CH_EMIT(ch, stream, m5_dsa_score_kernel<CH>,
                            dim3((unsigned)(p.chunk_m * n_kblocks)), dim3(256), 0, p);
        }
        if (rc != RAD_OK) return rc;
        rc = M5_CH_EMIT(ch, stream, m5_dsa_radix_topk_kernel<CH>,
                        dim3((unsigned)p.chunk_m), dim3(256), 0, p);
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

extern "C" int64_t r4d_rad_mistral5_mqa_sparse_h256_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = r4d_geti_or(a, "M", kMqaSplitMaxM);
    if (M < 1) M = 1;
    if (M > kMqaSplitMaxM) M = kMqaSplitMaxM;
    long long H = r4d_geti_or(a, "n_head", 16);
    if (H < 1) H = 1;
    const int64_t total_sh = M * kMqaMaxSplits * H;
    const int64_t b_o = total_sh * 256 * (int64_t)sizeof(float);
    const int64_t b_ml = total_sh * 2 * (int64_t)sizeof(float);
    return ((b_o + 255) & ~255LL) + ((b_ml + 255) & ~255LL);
}

extern "C" int r4d_rad_mistral5_mqa_sparse_h256(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* q   = r4d_opt(a, 0);
    const RadTensor* kv  = r4d_opt(a, 1);
    const RadTensor* bt  = r4d_opt(a, 2);
    const RadTensor* pos = r4d_opt(a, 3);
    const RadTensor* cu  = r4d_opt(a, 4);
    const RadTensor* sel = r4d_opt(a, 5);
    const RadTensor* nsl = r4d_opt(a, 6);
    const RadTensor* par = r4d_opt(a, 7);
    const RadTensor* out = r4d_opt(a, 8);
    const RadTensor* oq  = r4d_opt(a, 9);
    const RadTensor* os  = r4d_opt(a, 10);
    if (!q || !kv || !bt || !pos || !cu || !out) return RAD_E_INVAL;
    if (q->dtype != RAD_BF16 || kv->dtype != RAD_BF16 || out->dtype != RAD_BF16 ||
        bt->dtype != RAD_I32 || pos->dtype != RAD_I32 || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[3] != 512) return RAD_E_SHAPE;

    const int M = (int)q->shape[0];
    const int H = (int)r4d_geti_or(a, "n_head", 8);
    const int rot = (int)r4d_geti_or(a, "rot_i8", 0);
    const int grp = (int)r4d_geti_or(a, "group", 128);
    const int N_seq = (int)(r4d_numel(cu) - 1);
    const int bs = (int)kv->shape[2];
    const int topk = (int)r4d_geti_or(a, "topk", 2048);
    if (M < 1 || H < 1 || H > 32 || N_seq < 1 || bs < 1) return RAD_E_SHAPE;
    if (rot && (grp != 128 || !oq || !os || oq->dtype != RAD_I8 || os->dtype != RAD_F32))
        return RAD_E_INVAL;

    int S = 1;
    if (M <= kMqaSplitMaxM && a->scratch) {
        const int want_s = (M <= 4) ? 16 : (M <= 16 ? 8 : 4);
        const int64_t total_sh = (int64_t)M * want_s * H;
        const int64_t b_o  = ((total_sh * 256 * 4) + 255) & ~255LL;
        const int64_t b_ml = ((total_sh * 2 * 4) + 255) & ~255LL;
        if (a->scratch_bytes >= b_o + b_ml) S = want_s;
    }

    M5MqaArgs p{};
    p.q = (const uint16_t*)q->data; p.q_ld = m5_row_ld(q, H * 256);
    p.kv = (const uint16_t*)kv->data;
    p.bt = (const int*)bt->data; p.bt_pitch = bt->rank >= 2 ? (long)bt->stride[0] : (long)bt->shape[0];
    p.positions = (const int*)pos->data;
    p.cu = (const int*)cu->data;
    p.sel = sel ? (const int*)sel->data : nullptr;
    p.sel_ld = sel ? m5_row_ld(sel, topk) : topk;
    p.n_sel = nsl ? (const int*)nsl->data : nullptr;
    p.par = par ? (const int*)par->data : nullptr;
    p.out = (uint16_t*)out->data; p.out_ld = m5_row_ld(out, H * 256);
    if (rot) {
        p.out_q = (int8_t*)oq->data; p.oq_ld = m5_row_ld(oq, H * 256);
        p.out_s = (float*)os->data;  p.os_ld = m5_row_ld(os, H * 2);
    }
    p.M = M; p.H = H; p.N_seq = N_seq; p.bs = bs; p.n_blocks = (int)kv->shape[0];
    p.topk = topk; p.S = S; p.rot_i8 = rot;
    p.scale = (float)r4d_getf(a, "scale", 0.0625);

    const int h_groups = (H + 7) >> 3;
    const bool ch = m5_chain(a, M);
    const bool align16 = (((uintptr_t)p.q & 15u) == 0u) && ((p.q_ld & 7L) == 0L) &&
                         (((uintptr_t)p.kv & 15u) == 0u) &&
                         (((uintptr_t)p.out & 15u) == 0u) && ((p.out_ld & 7L) == 0L);

    if (S == 1) {
        if (!ch && !p.par && M >= 33 && H <= 16 && align16) {
            return R4D_EMIT(stream, m5_mqa_sparse_wmma_kernel, dim3((unsigned)M), dim3(64), 0, p);
        }
        return ch ? r4d_emit(stream, m5_mqa_sparse_kernel<0, r4dchain>, dim3((unsigned)(M * h_groups)), dim3(256), 0u, p)
                  : r4d_emit(stream, m5_mqa_sparse_kernel<0, R4dUnchained>, dim3((unsigned)(M * h_groups)), dim3(256), 0u, p);
    }
    const int64_t total_sh = (int64_t)M * S * H;
    const int64_t b_o = ((total_sh * 256 * (int64_t)sizeof(float)) + 255) & ~255LL;
    p.part_o = (float*)a->scratch;
    p.part_m = (float*)((uint8_t*)a->scratch + b_o);
    p.part_l = p.part_m + total_sh;

    const int rc = ch ? r4d_emit(stream, m5_mqa_sparse_kernel<1, r4dchain>, dim3((unsigned)(M * h_groups * S)), dim3(256), 0u, p)
                      : r4d_emit(stream, m5_mqa_sparse_kernel<1, R4dUnchained>, dim3((unsigned)(M * h_groups * S)), dim3(256), 0u, p);
    if (rc != RAD_OK) return rc;
    return M5_CH_EMIT(ch, stream, m5_mqa_merge_kernel<CH>,
                      dim3((unsigned)((M * H + 7) >> 3)), dim3(256), 0, p);
}
