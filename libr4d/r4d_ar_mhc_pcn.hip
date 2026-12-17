// r4d_ar_mhc_pcn.hip -- ar_mhc_post_collapse_rmsnorm: four-rank exact all-reduce fused with
// DeepSeek-V4.1's mhc_post_collapse_rmsnorm (`mhc_post -> mhc_collapse -> rmsnorm`) in one launch.
// The exact-wire form also runs at three ranks (r4d_ar_mhc_pcn_3rank), same kernels at WS = 3.
//
// Why this exists: DeepSeek-V4.1 runs `all_reduce(x)` immediately before `mhc_post_collapse_rmsnorm`
// 84 times per forward pass (after attention and after MoE in every layer). `out` ([M, hc*n]) is
// 4x wider than `x` ([M, n]), so all-reduce-first (one-shot at M<=4 / two-shot tail at M>=5)
// carries far fewer interconnect bytes than split-reduce + all-gather while keeping the reduced sum
// in `x` byte-for-byte identical to the standalone pair.
//
// In both modes:
//   * The reduction folds the 4 ranks in ascending rank order in fp32 from 0.0f (`r4d_ar_to_f` ->
//     `r4d_ar_from_f`), storing the exact standalone `all_reduce` bf16 word into `x`.
//   * One-shot wide (`ar_mhc_pcn_wide_kernel`, nb blocks of r4d_act_threads(M, n) threads): each block
//     owns whole rows `[r0, r1)`, pushes via P2P, takes one `r4d_ar_handshake<4>`, calls
//     `r4d_ar_link_landed`, folds each row into `x` AND an LDS row buffer (avoiding any VRAM
//     re-read of `x` and needing only `lds_barrier()`), then runs the exact `post_collapse_norm`
//     arithmetic (`f32_to_bf16` for `out` and `y`, NaN-quieted RNE `pcn_bf16` for `xc`, and
//     `pcn_block_sum` wave-by-wave reduction).
//   * Two-shot tail (`ar_mhc_pcn_tail_kernel`, nbt transport blocks + M epilogue blocks of 1024
//     threads for M in [5, 32]): blocks `[0, nbt)` run the exact two-shot over `x`, release the
//     link gate, write all shards to `x`, and release `tail[0]`; blocks `[nbt, nbt + M)` wait for
//     `tail[0] >= nbt`, acquire, and run `post_collapse_norm` on row `b - nbt`.
//
// Byte-identical to `all_reduce` (exact bf16) + `mhc_post_collapse_rmsnorm` across all outputs.
// Also provides wire 6 (ti8) 2-shot kernels for `ar_mhc_post_collapse_rmsnorm` and `ar_mhc_post`.
#include "r4d.h"
#include <dlfcn.h>
#include "r4d_common.h"
#include "r4d_ar_seq.h"
#include "r4d_ar_wide.h"
#include "r4d_ar_ti8.h"
#include "r4d_chain.h"
#include <cstdint>

namespace {

constexpr uint32_t kPcnWave = 32;

// rad_f32_to_bf16 / r4d_ds41_elem.hip ds_bf16: RNE with quieted NaNs.
__device__ __forceinline__ uint16_t pcn_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float pc2_rne_bf16_f(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pc2_pk_bf16_fast(float a, float b) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}
__device__ __forceinline__ uint32_t pc2_bf16_pair_f32(float a, float b, float& af, float& bf) {
    uint32_t ua = __float_as_uint(a), ub = __float_as_uint(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    af = __uint_as_float(ua & 0xffff0000u);
    bf = __uint_as_float(ub & 0xffff0000u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

// Identical to r4d_ds41_elem.hip fz_block_sum: wave sum butterfly, then waves 0..NW-1 in order.
template <uint32_t NW>
__device__ __forceinline__ float pcn_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kPcnWave - 1), wave = threadIdx.x / kPcnWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

template <int WS>
__device__ __forceinline__ int4 pcn_fold_word8(const int4* const (&src)[WS], size_t idx) {
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        const int4 v = src[r][idx];
        const __hip_bfloat16* pv = reinterpret_cast<const __hip_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += r4d_ar_to_f(pv[j]);
    }
    int4 o;
    __hip_bfloat16* po = reinterpret_cast<__hip_bfloat16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; ++j) r4d_ar_from_f(acc[j], po[j]);
    return o;
}

template <bool WF32, uint32_t THR, int HCM, int KCOLS>
__device__ __forceinline__ void ar_mhc_pcn_row_impl(
    const uint16_t* __restrict__ xir, const uint16_t* __restrict__ hr,
    const float* __restrict__ po_r, const float* __restrict__ cb_r, uint16_t* __restrict__ orow,
    const float* __restrict__ pr_r, long pst, uint16_t* __restrict__ xr, const void* __restrict__ w,
    uint16_t* __restrict__ yr, uint32_t n, int hc, float eps, float wadd, float mult,
    float* lds_sum) {
    constexpr int kCols = KCOLS;
    float pj[HCM], pk[HCM], cb[HCM][HCM];
#pragma unroll
    for (int k = 0; k < HCM; ++k) {
        const int kk = k < hc ? k : hc - 1;
        pj[k] = pr_r[(long)kk * pst];
        pk[k] = po_r[kk];
#pragma unroll
        for (int j = 0; j < HCM; ++j) cb[j][k] = cb_r[(j < hc ? j : hc - 1) * hc + kk];
    }
    const bool one = n <= (uint32_t)kCols * THR;
    float xv[kCols], gv[kCols];
    float ss = 0.0f;
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kCols * THR) {
        uint32_t hv[kCols][HCM], xi[kCols];
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
#pragma unroll
            for (int j = 0; j < HCM; ++j) hv[c][j] = hr[(long)(j < hc ? j : hc - 1) * n + i];
            xi[c] = xir[i];
            gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < HCM; ++k) {
                if (k >= hc) continue;
                float u = 0.0f;
#pragma unroll
                for (int j = 0; j < HCM; ++j)
                    if (j < hc) u += cb[j][k] * bf16_to_f32((uint16_t)hv[c][j]);
                u += pk[k] * bf16_to_f32((uint16_t)xi[c]);
                const uint16_t o = f32_to_bf16(u);
                if (i < n) orow[(long)k * n + i] = o;
                v += pj[k] * bf16_to_f32(o);
            }
            const uint16_t b = pcn_bf16(v);
            xv[c] = bf16_to_f32(b);
            if (i < n) {
                xr[i] = b;
                ss += xv[c] * xv[c];
            }
        }
    }
    ss = pcn_block_sum<THR / kPcnWave>(ss, lds_sum);
    const float s = rsqrtf(ss / (float)n + eps);
    if (one) {
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = threadIdx.x + (uint32_t)c * THR;
            if (i < n) yr[i] = f32_to_bf16(xv[c] * s * (gv[c] + wadd) * mult);
        }
        return;
    }
#pragma unroll 1
    for (uint32_t i0 = threadIdx.x; i0 < n; i0 += (uint32_t)kCols * THR) {
        uint16_t xb[kCols];
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = min(i0 + (uint32_t)c * THR, n - 1);
            xb[c] = xr[i];
            gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        }
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint32_t i = i0 + (uint32_t)c * THR;
            if (i < n) yr[i] = f32_to_bf16(bf16_to_f32(xb[c]) * s * (gv[c] + wadd) * mult);
        }
    }
}

template <bool WF32, uint32_t THR, int HCM>
__device__ __forceinline__ void ar_mhc_pcn_row(
    const uint16_t* __restrict__ xir, const uint16_t* __restrict__ hr,
    const float* __restrict__ po_r, const float* __restrict__ cb_r, uint16_t* __restrict__ orow,
    const float* __restrict__ pr_r, long pst, uint16_t* __restrict__ xr, const void* __restrict__ w,
    uint16_t* __restrict__ yr, uint32_t n, int hc, float eps, float wadd, float mult,
    float* lds_sum) {
    if constexpr (HCM <= 4) {
        if (n <= 4u * THR) {
            ar_mhc_pcn_row_impl<WF32, THR, HCM, 4>(xir, hr, po_r, cb_r, orow, pr_r, pst, xr, w, yr,
                                                   n, hc, eps, wadd, mult, lds_sum);
            return;
        }
    }
    ar_mhc_pcn_row_impl<WF32, THR, HCM, (HCM <= 4 ? 5 : 4)>(xir, hr, po_r, cb_r, orow, pr_r, pst,
                                                            xr, w, yr, n, hc, eps, wadd, mult, lds_sum);
}

#define R4D_ARMHC_ARGS_DECL                                                                        \
    uint16_t *__restrict__ x, const uint16_t *__restrict__ h, long hp,                             \
    const float *__restrict__ post, long ptp, const float *__restrict__ comb, long cbp,            \
    uint16_t *__restrict__ out, long op, const float *__restrict__ pre, long pp, long pst,         \
    uint16_t *__restrict__ xc, uint32_t xc_ld, const void *__restrict__ w,                         \
    uint16_t *__restrict__ y, uint32_t y_ld, R4DArWidePeers<int4, WS - 1> peers,                   \
    const int4 *__restrict__ my_base, unsigned int *__restrict__ my_flags,                         \
    unsigned int *__restrict__ seq_ctrs, int M, uint32_t n, int hc, float eps, float wadd,         \
    float mult, int slot_stride16, int rank, int drain, int acq, int pub, long long *gate,         \
    unsigned int *gate_ctr

#define R4D_ARMHC_ARGS_PASS                                                                        \
    x, h, hp, post, ptp, comb, cbp, out, op, pre, pp, pst, xc, xc_ld, w, y, y_ld, peers, my_base,  \
    my_flags, seq_ctrs, M, n, hc, eps, wadd, mult, slot_stride16, rank, drain, acq, pub, gate,     \
    gate_ctr

template <bool WF32, uint32_t THR, int HCM, int WS>
__device__ __forceinline__ void ar_mhc_pcn_wide_body(R4D_ARMHC_ARGS_DECL) {
    constexpr int NPEERS = WS - 1;
    extern __shared__ __attribute__((aligned(16))) uint16_t x_lds[];
    __shared__ float lds_sum[THR / kPcnWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    const long long gate_word = r4d_ar_link_word(gate, tid);

    constexpr unsigned int kSeqNbw = (WS == 2) ? 512u : (unsigned int)R4D_AR_WIDE_MAX_BLOCKS;
    r4d_ar_seq_take(seq_ctrs, kSeqNbw, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] +
                ((WS == 2) ? (size_t)parity : ((size_t)parity * WS + rank)) * (size_t)slot_stride16;
    const int wpr = (int)(n >> 3);
    const int4* const in4 = (const int4*)x;
    if constexpr (HCM <= 4) {
        if (r1 - r0 == 1 && n <= 4u * THR && wpr <= (int)THR) {
            const int row = r0;
            const size_t idx = (size_t)row * wpr + tid;
            const bool have_w = (int)tid < wpr;
            int4 my_v = {};
            if (have_w) {
                my_v = in4[idx];
#pragma unroll
                for (int p = 0; p < NPEERS; ++p) ps[p][idx] = my_v;
            }
            const unsigned int fval = (WS == 2) ? s : (2u * s);
            r4d_ar_drain(drain);
            __syncthreads();
            if (tid == 0) {
                if (drain == 2) __threadfence_system();
                if (pub) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#pragma unroll
                    for (int p = 0; p < NPEERS; ++p)
                        r4d_ar_store_sys_rlx(&peers.flags[p][WS == 2 ? (size_t)b : ((size_t)b * WS + rank)], fval);
                } else {
#pragma unroll
                    for (int p = 0; p < NPEERS; ++p)
                        r4d_ar_store_sys_rel(&peers.flags[p][WS == 2 ? (size_t)b : ((size_t)b * WS + rank)], fval);
                }
            }
            // Overlap window: load h (32 KiB/row) + w (16 KiB) + comb/post/pre and compute exact
            // 0-ULP u_base[4][HCM] while peer P2P stores & flags traverse PCIe Gen5.
            const uint16_t* const hr = h + (long)row * hp;
            const float* const po_r = post + (long)row * ptp;
            const float* const cb_r = comb + (long)row * cbp;
            const float* const pr_r = pre + (long)row * pp;
            float pj[HCM], pk[HCM], cb[HCM][HCM];
#pragma unroll
            for (int k = 0; k < HCM; ++k) {
                const int kk = k < hc ? k : hc - 1;
                pj[k] = pr_r[(long)kk * pst];
                pk[k] = po_r[kk];
#pragma unroll
                for (int j = 0; j < HCM; ++j) cb[j][k] = cb_r[(j < hc ? j : hc - 1) * hc + kk];
            }
            uint32_t hv[4][HCM];
            float gv[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t i = min(tid + (uint32_t)c * THR, n - 1);
#pragma unroll
                for (int j = 0; j < HCM; ++j) hv[c][j] = hr[(long)(j < hc ? j : hc - 1) * n + i];
                gv[c] = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
            }
            float u_base[4][HCM];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int k = 0; k < HCM; ++k) {
                    float u = 0.0f;
#pragma unroll
                    for (int j = 0; j < HCM; ++j)
                        if (j < hc) u += cb[j][k] * bf16_to_f32((uint16_t)hv[c][j]);
                    u_base[c][k] = u;
                }
            }
            if ((int)tid < NPEERS) {
                const unsigned int* f = &my_flags[WS == 2 ? (size_t)b : ((size_t)b * WS + peers.rank[tid])];
                unsigned long long z = 0;
                while ((int)(r4d_ar_load_sys_rlx(f) - fval) < 0) {
                    __builtin_amdgcn_s_sleep(2);
                    if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
                }
            }
            __syncthreads();
            r4d_ar_acquire(acq);
            r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

            int4* const lds4 = (int4*)x_lds;
            if (have_w) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                auto add_i4 = [&](int4 v) {
                    const uint32_t ux = (uint32_t)v.x, uy = (uint32_t)v.y, uz = (uint32_t)v.z, uw = (uint32_t)v.w;
                    a0 += bf16_to_f32((uint16_t)(ux & 0xffffu)); a1 += bf16_to_f32((uint16_t)(ux >> 16));
                    a2 += bf16_to_f32((uint16_t)(uy & 0xffffu)); a3 += bf16_to_f32((uint16_t)(uy >> 16));
                    a4 += bf16_to_f32((uint16_t)(uz & 0xffffu)); a5 += bf16_to_f32((uint16_t)(uz >> 16));
                    a6 += bf16_to_f32((uint16_t)(uw & 0xffffu)); a7 += bf16_to_f32((uint16_t)(uw >> 16));
                };
#pragma unroll
                for (int r = 0; r < WS; ++r) {
                    const int4 v = (r == rank)
                        ? my_v
                        : (my_base + ((WS == 2) ? (size_t)parity : ((size_t)parity * WS + r)) * (size_t)slot_stride16)[idx];
                    add_i4(v);
                }
                auto pk2 = [](float f0, float f1) -> int {
                    __hip_bfloat16 b0, b1;
                    r4d_ar_from_f(f0, b0);
                    r4d_ar_from_f(f1, b1);
                    const uint16_t u0 = __builtin_bit_cast(uint16_t, b0);
                    const uint16_t u1 = __builtin_bit_cast(uint16_t, b1);
                    return (int)((uint32_t)u0 | ((uint32_t)u1 << 16));
                };
                const int4 o = make_int4(pk2(a0, a1), pk2(a2, a3), pk2(a4, a5), pk2(a6, a7));
                ((int4*)(x + (size_t)row * n))[tid] = o;
                lds4[tid] = o;
            }
            lds_barrier();

            uint16_t* const orow = out + (long)row * op;
            uint16_t* const xr = xc + (size_t)row * xc_ld;
            uint16_t* const yr = y + (size_t)row * y_ld;
            uint32_t xi[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t i = min(tid + (uint32_t)c * THR, n - 1);
                xi[c] = x_lds[i];
            }
            float xv[4];
            float ss = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t i = tid + (uint32_t)c * THR;
                const float xif = bf16_to_f32((uint16_t)xi[c]);
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < HCM; ++k) {
                    if (k >= hc) continue;
                    const float u = u_base[c][k] + pk[k] * xif;
                    const uint16_t o = f32_to_bf16(u);
                    if (i < n) orow[(long)k * n + i] = o;
                    v += pj[k] * bf16_to_f32(o);
                }
                const uint16_t ob = pcn_bf16(v);
                xv[c] = bf16_to_f32(ob);
                if (i < n) {
                    xr[i] = ob;
                    ss += xv[c] * xv[c];
                }
            }
            ss = pcn_block_sum<THR / kPcnWave>(ss, lds_sum);
            const float invs = rsqrtf(ss / (float)n + eps);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t i = tid + (uint32_t)c * THR;
                if (i < n) yr[i] = f32_to_bf16(xv[c] * invs * (gv[c] + wadd) * mult);
            }
            return;
        }
    }
    for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR) {
        const int4 v = in4[k];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }

    r4d_ar_handshake<WS>(peers, my_flags, b, rank, (WS == 2) ? s : (2u * s), drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

    const int4* src4[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r)
        src4[r] = r == rank ? (const int4*)x
                            : my_base +
                              ((WS == 2) ? (size_t)parity : ((size_t)parity * WS + r)) * (size_t)slot_stride16;
    int4* const lds4 = (int4*)x_lds;
    for (int row = r0; row < r1; ++row) {
        int4* const xr4 = (int4*)(x + (size_t)row * n);
        for (int k = (int)tid; k < wpr; k += (int)THR) {
            const int4 o = pcn_fold_word8<WS>(src4, (size_t)row * wpr + k);
            xr4[k] = o;
            lds4[k] = o;
        }
        lds_barrier();
        ar_mhc_pcn_row<WF32, THR, HCM>(
            x_lds, h + (long)row * hp, post + (long)row * ptp, comb + (long)row * cbp,
            out + (long)row * op, pre + (long)row * pp, pst, xc + (size_t)row * xc_ld, w,
            y + (size_t)row * y_ld, n, hc, eps, wadd, mult, lds_sum);
        if (row + 1 < r1) __syncthreads();
    }
}

// Sequence/parity take across all `nbt + ep` blocks of tail/ti8 launches: every block advances its
// shared parity words in lockstep with r4d_ar_seq_take while only collective blocks b < nbt advance
// handshake counters ctrs[b].
__device__ __forceinline__ void post_seq_take_nbt(unsigned int* __restrict__ ctrs,
                                                  unsigned int nbw, int nbt,
                                                  unsigned int& s_seq, unsigned int& s_slot) {
    const unsigned int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    const unsigned int pt = nt > 32u ? 32u : 0u;
    if (b < (unsigned int)nbt && tid == 0) s_seq = atomicAdd(&ctrs[b], 1u) + 1u;
    if (tid == pt) s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) atomicAdd(&par[j], 1u);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Shared two-shot tiered-int8 all-reduce body for collective blocks b < nbt.
template <uint32_t THR, int WS>
__device__ __forceinline__ void mhc_ti8_collect(
    uint16_t* __restrict__ x, R4DArWidePeers<int4, WS - 1> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ tail, int tid, int b, int nbt,
    unsigned int s, int parity, int rank, int n_groups, long slot_stride_bytes, long b_off_bytes,
    int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr, long long gate_word) {
    constexpr int NPEERS = WS - 1;
    constexpr int nt = (int)THR;
    const int gbase = n_groups / WS, grem = n_groups % WS;
    const int sg = gbase + (grem ? 1 : 0);
    const int rec_off = TI8_REC_OFF * sg, sc_off = TI8_SC_OFF * sg;
    const int gpb = (sg + nbt - 1) / nbt;
    const int gA = b * gpb, gB = (gA + gpb < sg) ? (gA + gpb) : sg;
    const char* const my_cbase = (const char*)my_base;

    char* pslot[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        pslot[p] = (char*)peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride_bytes;

    for (int p = 0; p < NPEERS; ++p) {
        const int owner = peers.rank[p];
        const int glen = gbase + (owner < grem ? 1 : 0);
        const int gE = gB < glen ? gB : glen;
        const __hip_bfloat16* const src =
            (const __hip_bfloat16*)x +
            (size_t)(owner * gbase + (owner < grem ? owner : grem)) * TI8_GROUP;
        for (int k = 4 * gA + tid; k < 4 * gE; k += nt) {
            const int lig = k & 3;
            const int g = k >> 2;
            uint2 codes;
            unsigned int rec;
            __half scale;
            ti8_encode_group<__hip_bfloat16>(src + (size_t)k * TI8_EPL, lig, &codes, &rec, &scale);
            ((uint2*)pslot[p])[k] = codes;
            if (lig == 0) {
                ((unsigned int*)(pslot[p] + rec_off))[g] = rec;
                ((__half*)(pslot[p] + sc_off))[g] = scale;
            }
        }
    }
    r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s - 1u, drain, acq, pub);

    const size_t my_off = (size_t)(rank * gbase + (rank < grem ? rank : grem)) * TI8_GROUP;
    const __hip_bfloat16* const my_in = (const __hip_bfloat16*)x + my_off;
    __hip_bfloat16* const my_out = (__hip_bfloat16*)x + my_off;
    const int my_glen = gbase + (rank < grem ? 1 : 0);
    const int gM = gB < my_glen ? gB : my_glen;
    for (int k = 4 * gA + tid; k < 4 * gM; k += nt) {
        const int lig = k & 3;
        const int g = k >> 2;
        float acc[TI8_EPL];
#pragma unroll
        for (int i = 0; i < TI8_EPL; ++i) acc[i] = 0.0f;
        for (int r = 0; r < WS; ++r) {
            float v[TI8_EPL];
            if (r == rank) {
                ti8_load8(my_in + (size_t)k * TI8_EPL, v);
            } else {
                const char* const base =
                    my_cbase + ((size_t)parity * WS + r) * (size_t)slot_stride_bytes;
                const uint2 c = ((const uint2*)base)[k];
                const unsigned int rc = ((const unsigned int*)(base + rec_off))[g];
                const float scl = __half2float(((const __half*)(base + sc_off))[g]);
                ti8_decode_group<__hip_bfloat16>(c, rc, scl, lig, v);
            }
#pragma unroll
            for (int i = 0; i < TI8_EPL; ++i) acc[i] += v[i];
        }
        uint2 codes;
        unsigned int rc2;
        __half scl2;
        ti8_encode_group_v<__hip_bfloat16>(acc, lig, &codes, &rc2, &scl2);
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
            char* const bB = pslot[p] + b_off_bytes;
            ((uint2*)bB)[k] = codes;
            if (lig == 0) {
                ((unsigned int*)(bB + rec_off))[g] = rc2;
                ((__half*)(bB + sc_off))[g] = scl2;
            }
        }
        float v2[TI8_EPL];
        ti8_decode_group<__hip_bfloat16>(codes, rc2, __half2float(scl2), lig, v2);
        ti8_store8(my_out + (size_t)k * TI8_EPL, v2);
    }
    r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nbt, (unsigned int)tid);

    for (int p = 0; p < NPEERS; ++p) {
        const int owner = peers.rank[p];
        const char* const baseB =
            my_cbase + ((size_t)parity * WS + owner) * (size_t)slot_stride_bytes + b_off_bytes;
        __hip_bfloat16* const dst =
            (__hip_bfloat16*)x +
            (size_t)(owner * gbase + (owner < grem ? owner : grem)) * TI8_GROUP;
        const int glen = gbase + (owner < grem ? 1 : 0);
        const int gE = gB < glen ? gB : glen;
        for (int k = 4 * gA + tid; k < 4 * gE; k += nt) {
            const int lig = k & 3;
            const int g = k >> 2;
            const uint2 c = ((const uint2*)baseB)[k];
            const unsigned int rc2 = ((const unsigned int*)(baseB + rec_off))[g];
            const float scl = __half2float(((const __half*)(baseB + sc_off))[g]);
            float v[TI8_EPL];
            ti8_decode_group<__hip_bfloat16>(c, rc2, scl, lig, v);
            ti8_store8(dst + (size_t)k * TI8_EPL, v);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __hip_atomic_fetch_add(&tail[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

__device__ __forceinline__ int4 pcn_fold_word8_pair(int4 a, int4 b) {
    const int4 src[2] = { a, b };
    const int4* sp[2] = { &src[0], &src[1] };
    return pcn_fold_word8<2>(sp, 0);
}
/* 2-rank prefill fast path (M >= 64, hc <= 4, n <= 5120, 4-bf16 aligned):
 * Clean single-handshake 256-block x 256-thread kernel (4 blocks/CU) with SCOPE_SYS peer loads
 * (zero L0 cache flush!) and NT x4 stores, plus vectorized 64-bit GDDR6 loads/stores. */
template <bool WF32>
__global__ __launch_bounds__(256) void ar_mhc_pcn_wide_2rank_pf_kernel(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ h, long hp,
    const float* __restrict__ post, long ptp, const float* __restrict__ comb, long cbp,
    uint16_t* __restrict__ out, long op, const float* __restrict__ pre, long pp, long pst,
    uint16_t* __restrict__ xc, uint32_t xc_ld, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint32_t y_ld, R4DArWidePeers<int4, 1> peers,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs, int M, uint32_t n, int hc, float eps, float wadd,
    float mult, int slot_stride16, int rank, int drain, int acq, int pub, long long* gate,
    unsigned int* gate_ctr) {
    extern __shared__ __attribute__((aligned(16))) uint16_t x_lds[];
    __shared__ float lds_sum[8];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    const long long gate_word = r4d_ar_link_word(gate, tid);

    r4d_ar_seq_take(seq_ctrs, 512u, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const int wpr = (int)(n >> 3);
    int4* const x4 = (int4*)x;
    int4* const peer_s = peers.scratch[0] + (size_t)parity * (size_t)slot_stride16;
    const int4* const my_s = my_base + (size_t)parity * (size_t)slot_stride16;

    /* Push all owned rows once, then preload w from GDDR6 while waiting on peer's 1 flag! */
    for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += 256) peer_s[k] = x4[k];
    if (drain == 1) __threadfence_system();
    else asm volatile("s_wait_storecnt 0x0" ::: "memory");
    __syncthreads();
    if (tid == 0) {
        if (drain == 2) __threadfence_system();
        if (pub) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
            r4d_ar_store_sys_rlx(&peers.flags[0][(size_t)b], s);
        } else {
            r4d_ar_store_sys_rel(&peers.flags[0][(size_t)b], s);
        }
    }

    const uint32_t n4 = n >> 2;
    float gv[5][4];
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const uint32_t i4 = tid + (uint32_t)c * 256u;
        if (i4 < n4) {
            if constexpr (WF32) {
                const float4 fv = ((const float4*)w)[i4];
                gv[c][0] = fv.x; gv[c][1] = fv.y; gv[c][2] = fv.z; gv[c][3] = fv.w;
            } else {
                const uint64_t bv = ((const uint64_t*)w)[i4];
                gv[c][0] = bf16_to_f32((uint16_t)(bv));
                gv[c][1] = bf16_to_f32((uint16_t)(bv >> 16));
                gv[c][2] = bf16_to_f32((uint16_t)(bv >> 32));
                gv[c][3] = bf16_to_f32((uint16_t)(bv >> 48));
            }
        }
    }

    if (tid == 0) {
        const unsigned int* f = &my_flags[(size_t)b];
        unsigned long long z = 0;
        while ((int)(r4d_ar_load_sys_rlx(f) - s) < 0) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    r4d_ar_acquire(acq);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

    int4* const lds4 = (int4*)x_lds;
    const uint64_t* const xlds4 = (const uint64_t*)x_lds;
    const long hp4 = hp >> 2, op4 = op >> 2;
    const uint32_t xcld4 = xc_ld >> 2, yld4 = y_ld >> 2;

    for (int row = r0; row < r1; ++row) {
        const size_t rbase = (size_t)row * (size_t)wpr;
        for (int k = (int)tid; k < wpr; k += 256) {
            const int4 loc = x4[rbase + k];
            const int4 rem = my_s[rbase + k];
            const int4 o = (rank == 0) ? pcn_fold_word8_pair(loc, rem)
                                       : pcn_fold_word8_pair(rem, loc);
            x4[rbase + k] = o;
            lds4[k] = o;
        }
        lds_barrier();

        float pk[4], pj[4], cb[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int kk = k < hc ? k : hc - 1;
            pk[k] = post[(long)row * ptp + kk];
            pj[k] = pre[(long)row * pp + (long)kk * pst];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                cb[j][k] = comb[(long)row * cbp + (long)(j < hc ? j : hc - 1) * hc + kk];
        }
        const uint64_t* const hr4 = (const uint64_t*)h + (long)row * hp4;
        uint64_t* const orow4 = (uint64_t*)out + (long)row * op4;
        uint64_t* const xcr4 = (uint64_t*)xc + (size_t)row * xcld4;
        uint64_t* const yr4 = (uint64_t*)y + (size_t)row * yld4;

        float xv[5][4];
        float ss = 0.0f;
#pragma unroll
        for (int c = 0; c < 5; ++c) {
            const uint32_t i4 = tid + (uint32_t)c * 256u;
            if (i4 < n4) {
                uint64_t hq[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    hq[j] = hr4[(long)(j < hc ? j : hc - 1) * n4 + i4];
                const uint64_t xq = xlds4[i4];
                float v4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (k >= hc) continue;
                    uint64_t opk = 0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int sh = q * 16;
                        float u = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (j < hc) u += cb[j][k] * bf16_to_f32((uint16_t)(hq[j] >> sh));
                        u += pk[k] * bf16_to_f32((uint16_t)(xq >> sh));
                        const uint16_t ob = f32_to_bf16(u);
                        opk |= (uint64_t)ob << sh;
                        v4[q] += pj[k] * bf16_to_f32(ob);
                    }
                    orow4[(long)k * n4 + i4] = opk;
                }
                uint64_t xcpk = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint16_t bq = pcn_bf16(v4[q]);
                    xcpk |= (uint64_t)bq << (q * 16);
                    const float xf = bf16_to_f32(bq);
                    xv[c][q] = xf;
                    ss += xf * xf;
                }
                xcr4[i4] = xcpk;
            }
        }
        ss = pcn_block_sum<8>(ss, lds_sum);
        const float invs = rsqrtf(ss / (float)n + eps);
#pragma unroll
        for (int c = 0; c < 5; ++c) {
            const uint32_t i4 = tid + (uint32_t)c * 256u;
            if (i4 < n4) {
                uint64_t ypk = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint16_t yb = f32_to_bf16(xv[c][q] * invs * (gv[c][q] + wadd) * mult);
                    ypk |= (uint64_t)yb << (q * 16);
                }
                yr4[i4] = ypk;
            }
        }
        if (row + 1 < r1) lds_barrier();
    }
}


typedef int r4d_pcn_i32x4 __attribute__((ext_vector_type(4)));

// Single-launch 2-rank Producer-Consumer ar_mhc_post_collapse_rmsnorm (NP=8 P2P pushers +
// NC=56 GDDR6 PCN consumers, 32 ring slots x 128 rows = 4096 rows inside existing 2x2048-row
// IPC scratch with ZERO extra VRAM). Strictly 0-ULP bit-identical to standalone all_reduce +
// mhc_post_collapse_rmsnorm.
namespace {

struct ObPc2State {
    unsigned int* stripe_done = nullptr;  // 4 * 512 ping-pong buffer (8 KiB): [0..1]=in, [2..3]=out
    const void* x_in = nullptr;
    size_t x_bytes = 0;
    const void* scr = nullptr;
    size_t scr_bytes = 0;
    const void* y_out = nullptr;
    void* main_stream = nullptr;
    int M = 0;
    unsigned int expected_tiles = 0;
    unsigned int seq = 0;
    unsigned int dirty_mask = 0;
    bool active = false;
    bool inited = false;
    // Output stripe-done state (PC2 -> downstream BF16 GEMMs such as next-layer q_a)
    const void* out_y = nullptr;
    void* out_stream = nullptr;
    unsigned int* out_buf = nullptr;
    int out_M = 0;
    int out_D = 0;
    unsigned int out_seq = 0;
    unsigned int out_dirty_mask = 0;
    bool out_active = false;
};

constexpr int kObPc2MaxDev = 8;
constexpr int kObPc2MaxStripes = 512;
ObPc2State g_ob_pc2[kObPc2MaxDev];

inline bool ob_pc2_enabled() {
    static const int v = []() -> int {
        const char* e = std::getenv("RADIANCE_OB_PC2_OVERLAP");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    return v != 0;
}

inline bool ptr_ranges_overlap(const void* a, size_t ab, const void* b, size_t bb) {
    if (!a || !b || ab == 0 || bb == 0) return false;
    const uintptr_t a0 = (uintptr_t)a, a1 = a0 + ab;
    const uintptr_t b0 = (uintptr_t)b, b1 = b0 + bb;
    return a0 < b1 && b0 < a1;
}

}  // namespace

extern "C" void r4d_ob_pc2_ensure_init() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kObPc2MaxDev) return;
    ObPc2State& st = g_ob_pc2[dev];
    if (st.inited) return;
    const size_t bytes = 4u * (size_t)kObPc2MaxStripes * sizeof(unsigned int);
    if (hipMalloc(&st.stripe_done, bytes) != hipSuccess) {
        st.stripe_done = nullptr;
        return;
    }
    if (hipMemset(st.stripe_done, 0, bytes) != hipSuccess) {
        (void)hipFree(st.stripe_done);
        st.stripe_done = nullptr;
        return;
    }
    st.dirty_mask = 0u;
    st.inited = true;
}

namespace {
inline bool pc2_out_pipe_enabled() {
    static const int v = []() -> int {
        const char* e = std::getenv("RADIANCE_PC2_OUT_PIPE");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    return v != 0;
}
}  // namespace

extern "C" const unsigned int* r4d_pc2_out_try_wait(const void* x, int M, int K, void* stream) {
    if (!x || M < 128 || K <= 0 || !pc2_out_pipe_enabled()) return nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kObPc2MaxDev) return nullptr;
    const ObPc2State& st = g_ob_pc2[dev];
    if (!st.out_active || !st.out_buf || !st.out_y || st.out_stream == stream) return nullptr;
    if (K != st.out_D) return nullptr;
    const uintptr_t base = (uintptr_t)st.out_y;
    const uintptr_t ptr = (uintptr_t)x;
    if (ptr < base) return nullptr;
    const size_t stripe_bytes = 128u * (size_t)K * 2u;
    const size_t off_b = (size_t)(ptr - base);
    if ((off_b % stripe_bytes) != 0u) return nullptr;
    const size_t st0 = off_b / stripe_bytes;
    const size_t nst = (size_t)((M + 127) / 128);
    const size_t tot_st = (size_t)((st.out_M + 127) / 128);
    if (st0 + nst > tot_st || st0 + nst > (size_t)kObPc2MaxStripes) return nullptr;
    return st.out_buf + st0;
}

extern "C" void r4d_pc2_out_disarm() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kObPc2MaxDev) return;
    g_ob_pc2[dev].out_active = false;
}

extern "C" void r4d_ob_pc2_cancel() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kObPc2MaxDev) return;
    g_ob_pc2[dev].active = false;
}

extern "C" unsigned int* r4d_ob_pc2_begin(const void* x_in, size_t x_bytes,
                                          const void* scr, size_t scr_bytes,
                                          const void* y_out, int M,
                                          unsigned int expected_tiles, void* stream) {
    if (!ob_pc2_enabled() || M < 4096 || M > kObPc2MaxStripes * 128 || expected_tiles == 0) {
        r4d_ob_pc2_cancel();
        return nullptr;
    }
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kObPc2MaxDev) return nullptr;
    ObPc2State& st = g_ob_pc2[dev];
    st.active = false;
    /* Never call hipMalloc mid-step (triggers AMDKFD_IOC_SVM fence stall while peer/lane1 runs). */
    if (!st.inited || !st.stripe_done) return nullptr;
    st.seq++;
    const unsigned int cur = st.seq & 1u;
    unsigned int* const buf = st.stripe_done + (size_t)cur * (size_t)kObPc2MaxStripes;
    if ((st.dirty_mask & (1u << cur)) != 0u) {
        if (hipMemsetAsync(buf, 0, (size_t)kObPc2MaxStripes * sizeof(unsigned int),
                           (hipStream_t)stream) != hipSuccess)
            return nullptr;
    }
    st.dirty_mask |= (1u << cur);
    st.main_stream = stream;
    st.x_in = x_in;
    st.x_bytes = x_bytes;
    st.scr = scr;
    st.scr_bytes = scr_bytes;
    st.y_out = y_out;
    st.M = M;
    st.expected_tiles = expected_tiles;
    st.out_active = false;
    st.active = true;
    return buf;
}

template <bool WF32, int HCM, bool WAIT_PROD = false, int MAX_IT = 3, int NP = 8, int BPS = 8, int NT = 256>
__global__ __launch_bounds__(NT) void ar_mhc_pcn_2rank_pc_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ h, long hp,
    const float* __restrict__ post, long ptp, const float* __restrict__ comb, long cbp,
    uint16_t* __restrict__ out, long op, const float* __restrict__ pre, long pp, long pst,
    uint16_t* __restrict__ xc, uint32_t xc_ld, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint32_t y_ld,
    int4* peer_ring, const int4* my_ring,
    unsigned int* peer_flags, unsigned int* my_flags, unsigned int* seq_ctrs,
    int M, uint32_t n, int hc, float eps, float wadd, float mult,
    int rank, int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr,
    const unsigned int* stripe_done, unsigned int* clear_buf, unsigned int expected_tiles,
    unsigned int* out_stripe_done, unsigned int* clear_out_buf) {
    constexpr int STRIPE_ROWS = 128, NSLOTS = 32, NW = NT / 32;
    __shared__ float lds_sum[2][NW];
    const int b = (int)blockIdx.x, nb = (int)gridDim.x, tid = (int)threadIdx.x;
    const int n8 = (int)(n >> 3);
    const int nstripes = (M + STRIPE_ROWS - 1) / STRIPE_ROWS;
    const int slot_w = STRIPE_ROWS * n8;
    const int4* const x4 = (const int4*)x;

    // Disjoint flag & sequence windows: my_flags[448..479]=ready, [480..511]=free;
    // seq_ctrs[1024]=gate_ctr, [1025..1026]=tail_ctr,
    // seq_ctrs[1040..1119]=per-block device-resident PC2 base_seq (up to 80 blocks, replay-safe!),
    // seq_ctrs[1120..1151]=my_stripe_done.
    __shared__ unsigned int s_base_seq;
    if (tid == 0) {
        s_base_seq = atomicAdd(&seq_ctrs[2 * 512 + 16 + b], (unsigned int)nstripes + 1u) + 1u;
    }
    __syncthreads();
    const unsigned int base_seq = s_base_seq;
    unsigned int* const peer_ready = peer_flags + 448;
    unsigned int* const my_ready   = my_flags   + 448;
    unsigned int* const peer_free  = peer_flags + 480;
    unsigned int* const my_free    = my_flags   + 480;
    unsigned int* const my_done    = seq_ctrs   + 2 * 512 + 96;

    if (b == 0) {
        if constexpr (WAIT_PROD) {
            if (clear_buf) {
                for (int ci = tid; ci < 512; ci += NT) clear_buf[ci] = 0u;
            }
        }
        if (clear_out_buf) {
            for (int ci = tid; ci < 512; ci += NT) clear_out_buf[ci] = 0u;
        }
    }
    const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);

    if (b < NP) {
        for (int st = b; st < nstripes; st += NP) {
            const int slot = st % NSLOTS;
            const int r0 = st * STRIPE_ROWS;
            const int r1 = (r0 + STRIPE_ROWS < M) ? (r0 + STRIPE_ROWS) : M;
            if (st >= NSLOTS) {
                const unsigned int need_free = base_seq + (unsigned int)(st - NSLOTS);
                if (tid == 0) {
                    unsigned long long z = 0;
                    while ((int)(r4d_ar_load_sys_rlx(&my_free[slot]) - need_free) < 0) {
                        __builtin_amdgcn_s_sleep(2);
                        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
                    }
                }
                __syncthreads();
            }
            if constexpr (WAIT_PROD) {
                if (tid == 0) {
                    unsigned long long z = 0;
                    while (__hip_atomic_load(&stripe_done[st], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < expected_tiles) {
                        __builtin_amdgcn_s_sleep(2);
                        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
                    }
                }
                __syncthreads();
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            }
            const int nw = (r1 - r0) * n8;
            const int4* const src = x4 + (size_t)r0 * (size_t)n8;
            int4* const dst = peer_ring + (size_t)slot * (size_t)slot_w;
            for (int k = tid; k < nw; k += NT) {
                const r4d_pcn_i32x4 v = __builtin_nontemporal_load((const r4d_pcn_i32x4*)(src + k));
                __builtin_nontemporal_store(v, (r4d_pcn_i32x4*)(dst + k));
            }
            if (drain == 1) __threadfence_system();
            else if (drain == 3) asm volatile("s_wait_storecnt 0x0" ::: "memory");
            __syncthreads();
            if (tid == 0) {
                const unsigned int nrdy = base_seq + (unsigned int)st;
                if (drain == 2) __threadfence_system();
                if (pub) {
                    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
                    r4d_ar_store_sys_rlx(&peer_ready[slot], nrdy);
                } else {
                    r4d_ar_store_sys_rel(&peer_ready[slot], nrdy);
                }
            }
        }
        const int tail_start = (nstripes > NSLOTS) ? (nstripes - NSLOTS) : 0;
        for (int st = tail_start; st < nstripes; ++st) {
            if ((st % NP) == b) {
                const int slot = st % NSLOTS;
                const unsigned int nf = base_seq + (unsigned int)st;
                if (tid == 0) {
                    unsigned long long z = 0;
                    while ((int)(r4d_ar_load_sys_rlx(&my_free[slot]) - nf) < 0) {
                        __builtin_amdgcn_s_sleep(2);
                        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
                    }
                }
                __syncthreads();
            }
        }
    } else {
        const int cb = b - NP;
        const int nc = nb - NP;
        const int ng = nc / BPS;
        const int g = cb / BPS;
        const int lidx = cb % BPS;
        if (g < ng) {
            float gv_c[MAX_IT][8];
#pragma unroll
            for (int it = 0; it < MAX_IT; ++it) {
                const int idx = tid + it * NT;
                if (idx < n8) {
                    if constexpr (WF32) {
                        const float4 w0 = ((const float4*)w)[idx * 2];
                        const float4 w1 = ((const float4*)w)[idx * 2 + 1];
                        gv_c[it][0] = w0.x + wadd; gv_c[it][1] = w0.y + wadd;
                        gv_c[it][2] = w0.z + wadd; gv_c[it][3] = w0.w + wadd;
                        gv_c[it][4] = w1.x + wadd; gv_c[it][5] = w1.y + wadd;
                        gv_c[it][6] = w1.z + wadd; gv_c[it][7] = w1.w + wadd;
                    } else {
                        const uint4 wv = ((const uint4*)w)[idx];
                        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            gv_c[it][2 * p + 0] = __uint_as_float((ww[p] & 0xffffu) << 16) + wadd;
                            gv_c[it][2 * p + 1] = __uint_as_float(ww[p] & 0xffff0000u) + wadd;
                        }
                    }
                }
            }
            for (int st = g; st < nstripes; st += ng) {
                const int slot = st % NSLOTS;
                const int r0 = st * STRIPE_ROWS;
                const int r1 = (r0 + STRIPE_ROWS < M) ? (r0 + STRIPE_ROWS) : M;
                const unsigned int nrdy = base_seq + (unsigned int)st;
                if (tid == 0) {
                    unsigned long long z = 0;
                    while ((int)(r4d_ar_load_sys_rlx(&my_ready[slot]) - nrdy) < 0) {
                        __builtin_amdgcn_s_sleep(2);
                        if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
                    }
                }
                __syncthreads();
                if constexpr (WAIT_PROD) {
                    if (tid == 0) {
                        unsigned long long z = 0;
                        while (__hip_atomic_load(&stripe_done[st], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < expected_tiles) {
                            __builtin_amdgcn_s_sleep(2);
                            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
                        }
                    }
                    __syncthreads();
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                }
                if (acq) __threadfence_system();
                const int rows = r1 - r0;
                const int mr0 = r0 + (rows * lidx) / BPS;
                const int mr1 = r0 + (rows * (lidx + 1)) / BPS;
                const int4* const sb = my_ring + (size_t)slot * (size_t)slot_w;
                for (int row = mr0; row < mr1; ++row) {
                    const float* const po_r = post + (long)row * ptp;
                    const float* const cb_r = comb + (long)row * cbp;
                    const float* const pr_r = pre + (long)row * pp;
                    float pj[HCM], pk[HCM], cbm[HCM][HCM];
#pragma unroll
                    for (int k = 0; k < HCM; ++k) {
                        const int kk = k < hc ? k : hc - 1;
                        pj[k] = pr_r[(long)kk * pst];
                        pk[k] = po_r[kk];
#pragma unroll
                        for (int j = 0; j < HCM; ++j) cbm[j][k] = cb_r[(j < hc ? j : hc - 1) * hc + kk];
                    }
                    const uint4* const hr = (const uint4*)(h + (long)row * hp);
                    uint4* const orow = (uint4*)(out + (long)row * op);
                    uint4* const xcr = (uint4*)(xc + (size_t)row * (size_t)xc_ld);
                    uint4* const yr = (uint4*)(y + (size_t)row * (size_t)y_ld);
                    const int4* const xr = x4 + (size_t)row * (size_t)n8;
                    const int4* const rem_r = sb + (size_t)(row - r0) * (size_t)n8;
                    uint4 xreg[MAX_IT];
                    float ss = 0.0f;
#pragma unroll
                    for (int it = 0; it < MAX_IT; ++it) {
                        const int idx = tid + it * NT;
                        if (idx >= n8) continue;
                        const r4d_pcn_i32x4 loc_t = __builtin_nontemporal_load((const r4d_pcn_i32x4*)(xr + idx));
                        const r4d_pcn_i32x4 rem_t = __builtin_nontemporal_load((const r4d_pcn_i32x4*)(rem_r + idx));
                        const int4 loc = *(const int4*)&loc_t;
                        const int4 rem = *(const int4*)&rem_t;
                        const int4 a_v = (rank == 0) ? loc : rem;
                        const int4 b_v = (rank == 0) ? rem : loc;
                        const uint32_t ua[4] = {(uint32_t)a_v.x, (uint32_t)a_v.y, (uint32_t)a_v.z, (uint32_t)a_v.w};
                        const uint32_t ub[4] = {(uint32_t)b_v.x, (uint32_t)b_v.y, (uint32_t)b_v.z, (uint32_t)b_v.w};

                        uint32_t hw[HCM][4];
#pragma unroll
                        for (int j = 0; j < HCM; ++j) {
                            const r4d_pcn_i32x4 hv_t = __builtin_nontemporal_load(
                                (const r4d_pcn_i32x4*)(&hr[(size_t)(j < hc ? j : hc - 1) * (size_t)n8 + (size_t)idx]));
                            const uint4 hv = *(const uint4*)&hv_t;
                            hw[j][0] = hv.x; hw[j][1] = hv.y; hw[j][2] = hv.z; hw[j][3] = hv.w;
                        }
                        uint32_t ow[HCM][4];
                        uint32_t xw[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x0 = pc2_rne_bf16_f(__uint_as_float((ua[p] & 0xffffu) << 16) +
                                                            __uint_as_float((ub[p] & 0xffffu) << 16));
                            const float x1 = pc2_rne_bf16_f(__uint_as_float(ua[p] & 0xffff0000u) +
                                                            __uint_as_float(ub[p] & 0xffff0000u));
                            float h0f[HCM], h1f[HCM];
#pragma unroll
                            for (int j = 0; j < HCM; ++j) {
                                h0f[j] = __uint_as_float((hw[j][p] & 0xffffu) << 16);
                                h1f[j] = __uint_as_float(hw[j][p] & 0xffff0000u);
                            }
                            float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
                            for (int k = 0; k < HCM; ++k) {
                                if (k < hc) {
                                    float u0 = 0.0f, u1 = 0.0f;
#pragma unroll
                                    for (int j = 0; j < HCM; ++j) {
                                        if (j < hc) {
                                            u0 += cbm[j][k] * h0f[j];
                                            u1 += cbm[j][k] * h1f[j];
                                        }
                                    }
                                    u0 += pk[k] * x0;
                                    u1 += pk[k] * x1;
                                    float ob0f, ob1f;
                                    ow[k][p] = pc2_bf16_pair_f32(u0, u1, ob0f, ob1f);
                                    v0 += pj[k] * ob0f;
                                    v1 += pj[k] * ob1f;
                                }
                            }
                            float xf0, xf1;
                            xw[p] = pc2_bf16_pair_f32(v0, v1, xf0, xf1);
                            ss += xf0 * xf0 + xf1 * xf1;
                        }
#pragma unroll
                        for (int k = 0; k < HCM; ++k) {
                            if (k < hc) {
                                const uint4 ov = make_uint4(ow[k][0], ow[k][1], ow[k][2], ow[k][3]);
                                __builtin_nontemporal_store(*(const r4d_pcn_i32x4*)&ov,
                                    (r4d_pcn_i32x4*)(&orow[(size_t)k * (size_t)n8 + (size_t)idx]));
                            }
                        }
                        const uint4 xo = make_uint4(xw[0], xw[1], xw[2], xw[3]);
                        __builtin_nontemporal_store(*(const r4d_pcn_i32x4*)&xo, (r4d_pcn_i32x4*)(&xcr[idx]));
                        xreg[it] = xo;
                    }
                    ss = pcn_block_sum<NW>(ss, lds_sum[row & 1]);
                    const float invs = rsqrtf(ss / (float)n + eps);
#pragma unroll
                    for (int it = 0; it < MAX_IT; ++it) {
                        const int idx = tid + it * NT;
                        if (idx >= n8) continue;
                        const uint32_t xw[4] = {xreg[it].x, xreg[it].y, xreg[it].z, xreg[it].w};
                        uint32_t yw[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float y0 = __uint_as_float((xw[p] & 0xffffu) << 16) * invs * gv_c[it][2 * p + 0] * mult;
                            const float y1 = __uint_as_float(xw[p] & 0xffff0000u) * invs * gv_c[it][2 * p + 1] * mult;
                            yw[p] = pc2_pk_bf16_fast(y0, y1);
                        }
                        yr[idx] = make_uint4(yw[0], yw[1], yw[2], yw[3]);
                    }
                }
                __threadfence();
                __syncthreads();
                if (tid == 0) {
                    const unsigned int done = __hip_atomic_fetch_add(
                        &my_done[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
                    if (done % (unsigned int)BPS == 0u) {
                        if (out_stripe_done) {
                            __hip_atomic_store(&out_stripe_done[st], 1u, __ATOMIC_RELEASE,
                                               __HIP_MEMORY_SCOPE_AGENT);
                        }
                        if (pub) {
                            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
                            r4d_ar_store_sys_rlx(&peer_free[slot], nrdy);
                        } else {
                            r4d_ar_store_sys_rel(&peer_free[slot], nrdy);
                        }
                    }
                }
            }
        }
        r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nc, (unsigned int)tid);
    }
}


template <bool WF32, uint32_t THR, int HCM, int WS>
__global__ __launch_bounds__(THR) void ar_mhc_pcn_wide_kernel(R4D_ARMHC_ARGS_DECL) {
    ar_mhc_pcn_wide_body<WF32, THR, HCM, WS>(R4D_ARMHC_ARGS_PASS);
}

template <bool WF32, uint32_t THR, int HCM, int WS>
__global__ __launch_bounds__(THR) void r4dchain_ar_mhc_pcn_wide(R4D_ARMHC_ARGS_DECL) {
    r4d_chain_wait();
    ar_mhc_pcn_wide_body<WF32, THR, HCM, WS>(R4D_ARMHC_ARGS_PASS);
    r4d_chain_done();
}

template <bool WF32, int HCM, int WS>
__device__ __forceinline__ void ar_mhc_pcn_tail_body(
    R4D_ARMHC_ARGS_DECL, unsigned int* __restrict__ tail, int nbt) {
    constexpr uint32_t THR = 1024;
    constexpr int NPEERS = WS - 1;
    __shared__ float lds_sum[THR / kPcnWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, ep = (int)gridDim.x - nbt, tid = (int)threadIdx.x, nt = (int)THR;

    post_seq_take_nbt(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, nbt, s_seq, s_slot);

    if (b < nbt) {
        const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
        const unsigned int s = s_seq;
        const int parity = (int)s_slot;
        int4* const x4 = (int4*)x;
        const int n16 = (int)(((long)M * n) >> 3);
        const int base = n16 / WS, rem = n16 % WS;
        const int sh_max = base + (rem ? 1 : 0);
#define R4D_MPTT_OFF(o) ((o) * base + ((o) < rem ? (o) : rem))
#define R4D_MPTT_LEN(o) (base + ((o) < rem ? 1 : 0))
        const int wd = (sh_max + nbt - 1) / nbt;
        const int w0 = b * wd;
        int w1 = w0 + wd;
        if (w1 > sh_max) w1 = sh_max;
        int4* pa[NPEERS];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p)
            pa[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
        for (int p = 0; p < NPEERS; ++p) {
            const int owner = peers.rank[p];
            const int4* src = x4 + (size_t)R4D_MPTT_OFF(owner);
            int4* dst = pa[p];
            const int lim = w1 < R4D_MPTT_LEN(owner) ? w1 : R4D_MPTT_LEN(owner);
            for (int k = w0 + tid; k < lim; k += nt) dst[k] = src[k];
        }
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s - 1u, drain, acq, pub);
        const int4* src[WS];
#pragma unroll
        for (int r = 0; r < WS; ++r)
            src[r] = (r == rank) ? (x4 + (size_t)R4D_MPTT_OFF(rank))
                                 : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
        int4* my_out = x4 + (size_t)R4D_MPTT_OFF(rank);
        const int my_lim = w1 < R4D_MPTT_LEN(rank) ? w1 : R4D_MPTT_LEN(rank);
        for (int k = w0 + tid; k < my_lim; k += nt) {
            const int4 o = pcn_fold_word8<WS>(src, (size_t)k);
            my_out[k] = o;
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;
        }
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
        r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nbt, (unsigned int)tid);
        for (int p = 0; p < NPEERS; ++p) {
            const int owner = peers.rank[p];
            const int4* srcB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;
            int4* dst = x4 + (size_t)R4D_MPTT_OFF(owner);
            const int lim = w1 < R4D_MPTT_LEN(owner) ? w1 : R4D_MPTT_LEN(owner);
            for (int k = w0 + tid; k < lim; k += nt) dst[k] = srcB[k];
        }
#undef R4D_MPTT_OFF
#undef R4D_MPTT_LEN
        __syncthreads();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_fetch_add(&tail[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        if (tid == 0) {
            unsigned long long z = 0;
            while (__hip_atomic_load(&tail[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   (unsigned int)nbt) {
                __builtin_amdgcn_s_sleep(1);
                if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (int row = b - nbt; row < M; row += ep) {
            ar_mhc_pcn_row<WF32, THR, HCM>(
                x + (size_t)row * n, h + (long)row * hp, post + (long)row * ptp,
                comb + (long)row * cbp, out + (long)row * op, pre + (long)row * pp, pst,
                xc + (size_t)row * xc_ld, w, y + (size_t)row * y_ld, n, hc, eps, wadd, mult,
                lds_sum);
            if (row + ep < M) __syncthreads();
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned int prev =
                __hip_atomic_fetch_add(&tail[1], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == (unsigned int)ep) {
                __hip_atomic_store(&tail[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&tail[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

template <bool WF32, int HCM, int WS>
__global__ __launch_bounds__(1024) void ar_mhc_pcn_tail_kernel(
    R4D_ARMHC_ARGS_DECL, unsigned int* __restrict__ tail, int nbt) {
    ar_mhc_pcn_tail_body<WF32, HCM, WS>(R4D_ARMHC_ARGS_PASS, tail, nbt);
}

template <bool WF32, int HCM, int WS>
__global__ __launch_bounds__(1024) void r4dchain_ar_mhc_pcn_tail(
    R4D_ARMHC_ARGS_DECL, unsigned int* __restrict__ tail, int nbt) {
    r4d_chain_wait();
    ar_mhc_pcn_tail_body<WF32, HCM, WS>(R4D_ARMHC_ARGS_PASS, tail, nbt);
    r4d_chain_done();
}

template <bool WF32, int HCM, int WS>
__device__ __forceinline__ void ar_mhc_pcn_tail_ti8_body(
    R4D_ARMHC_ARGS_DECL, unsigned int* __restrict__ tail, int nbt, int n_groups,
    long slot_stride_bytes, long b_off_bytes) {
    constexpr uint32_t THR = 512;
    __shared__ float lds_sum[THR / kPcnWave];
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, ep = (int)gridDim.x - nbt, tid = (int)threadIdx.x;
    (void)slot_stride16;

    post_seq_take_nbt(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, nbt, s_seq, s_slot);

    if (b < nbt) {
        const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
        mhc_ti8_collect<THR, WS>(
            x, peers, my_base, my_flags, tail, tid, b, nbt, s_seq, (int)s_slot, rank,
            n_groups, slot_stride_bytes, b_off_bytes, drain, acq, pub, gate, gate_ctr, gate_word);
    } else {
        if (tid == 0) {
            unsigned long long z = 0;
            while (__hip_atomic_load(&tail[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
                   (unsigned int)nbt) {
                __builtin_amdgcn_s_sleep(1);
                if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (int row = b - nbt; row < M; row += ep) {
            ar_mhc_pcn_row<WF32, THR, HCM>(
                x + (size_t)row * n, h + (long)row * hp, post + (long)row * ptp,
                comb + (long)row * cbp, out + (long)row * op, pre + (long)row * pp, pst,
                xc + (size_t)row * xc_ld, w, y + (size_t)row * y_ld, n, hc, eps, wadd, mult,
                lds_sum);
            if (row + ep < M) __syncthreads();
        }
        __syncthreads();
        if (tid == 0) {
            const unsigned int prev =
                __hip_atomic_fetch_add(&tail[1], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == (unsigned int)ep) {
                __hip_atomic_store(&tail[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&tail[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

template <bool WF32, int HCM, int WS>
__global__ __launch_bounds__(512) void ar_mhc_pcn_ti8_kernel(
    R4D_ARMHC_ARGS_DECL, unsigned int* __restrict__ tail, int nbt, int n_groups,
    long slot_stride_bytes, long b_off_bytes) {
    ar_mhc_pcn_tail_ti8_body<WF32, HCM, WS>(
        R4D_ARMHC_ARGS_PASS, tail, nbt, n_groups, slot_stride_bytes, b_off_bytes);
}

template <bool WF32, int HCM, int WS>
__global__ __launch_bounds__(512) void r4dchain_ar_mhc_pcn_ti8(
    R4D_ARMHC_ARGS_DECL, unsigned int* __restrict__ tail, int nbt, int n_groups,
    long slot_stride_bytes, long b_off_bytes) {
    r4d_chain_wait();
    ar_mhc_pcn_tail_ti8_body<WF32, HCM, WS>(
        R4D_ARMHC_ARGS_PASS, tail, nbt, n_groups, slot_stride_bytes, b_off_bytes);
    r4d_chain_done();
}

#undef R4D_ARMHC_ARGS_PASS
#undef R4D_ARMHC_ARGS_DECL

}  // namespace

#define R4D_AMP_REST_DECL                                                                          \
    long my_scratch, long my_flags, long seq_ctrs, long slot_stride16, long x, long h, long hp,    \
    long post, long ptp, long comb, long cbp, long out, long op, long pre, long pp, long pst,      \
    long xc, long xc_ld, long w, int w_f32, long y, long y_ld, int M, int n, int hc, float eps,    \
    float wadd, float mult, int rank, long stream, int nblocks, int drain, int acq, int pub,       \
    long gate, long gate_ctr, long tail_ctr, int tail_nbt, int chain
#define R4D_AMP_REST_PASS                                                                          \
    my_scratch, my_flags, seq_ctrs, slot_stride16, x, h, hp, post, ptp, comb, cbp, out, op, pre,   \
    pp, pst, xc, xc_ld, w, w_f32, y, y_ld, M, n, hc, eps, wadd, mult, rank, stream, nblocks,       \
    drain, acq, pub, gate, gate_ctr, tail_ctr, tail_nbt, chain

/* The exact launcher at WS ranks: `ps` / `pf` are the WS - 1 peers in ascending global rank with
 * this rank removed. */
template <int WS>
static int ar_mhc_pcn_launch(const long* ps, const long* pf, R4D_AMP_REST_DECL) {
    constexpr int NPEERS = WS - 1;
    if (!x || !h || !post || !comb || !out || !pre || !xc || !w || !y) return -1;
    if (!my_scratch || !my_flags || !seq_ctrs) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || M > (WS == 2 ? 65536 : 32) || n <= 0 || n > 16384 || hc < 2 || hc > 8) return -2;
    if (n % 16) return -3;
    if (!xc_ld) xc_ld = n;
    if (!y_ld) y_ld = n;
    static const int pc2_en = []() -> int {
        const char* e = std::getenv("RADIANCE_AR_PCN_PC2");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    const bool pc2_ok = (WS == 2) && pc2_en != 0 && M >= 512 && hc <= 4 && n <= 5120 &&
                        (n % 16) == 0 && (slot_stride16 >= 2048L * (long)(n / 8)) &&
                        (hp % 8) == 0 && (op % 8) == 0 && (xc_ld % 8) == 0 && (y_ld % 8) == 0 &&
                        (((uintptr_t)h & 15u) == 0) && (((uintptr_t)out & 15u) == 0) &&
                        (((uintptr_t)xc & 15u) == 0) && (((uintptr_t)y & 15u) == 0) &&
                        (((uintptr_t)w & 15u) == 0);
    if (!pc2_ok && (M > (WS == 2 ? 2048 : 32) || (long)M * n / 8 > slot_stride16)) return -7;

    R4DArWidePeers<int4, NPEERS> peers{};
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps[i] || !pf[i]) return -1;
        peers.scratch[i] = (int4*)ps[i];
        peers.flags[i] = (unsigned int*)pf[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }

    if constexpr (WS == 2) {
        if (pc2_ok) {
            try {
                const long slot_bytes = 2L * slot_stride16 * 16;
                const long flag_bytes = 512L * (long)sizeof(unsigned int);
                const long seq_bytes = (2L * 512L + 128L) * (long)sizeof(unsigned int);
                r4d_ar_check_extent(my_scratch, slot_bytes, "ar_mhc_post_collapse_rmsnorm", "my_scratch");
                r4d_ar_check_extent(my_flags, flag_bytes, "ar_mhc_post_collapse_rmsnorm", "my_flags");
                r4d_ar_check_extent(seq_ctrs, seq_bytes, "ar_mhc_post_collapse_rmsnorm", "seq_ctrs");
                r4d_ar_check_extent(ps[0], slot_bytes, "ar_mhc_post_collapse_rmsnorm", "peer scratch");
                r4d_ar_check_extent(pf[0], flag_bytes, "ar_mhc_post_collapse_rmsnorm", "peer flags");
            } catch (...) {
                return -8;
            }
            int dev = 0;
            bool do_ob_ov = false;
            unsigned int* wait_buf = nullptr;
            unsigned int* clear_buf = nullptr;
            unsigned int exp_tiles = 0u;
            unsigned int* out_buf = nullptr;
            unsigned int* clear_out_buf = nullptr;
            if (hipGetDevice(&dev) == hipSuccess && dev >= 0 && dev < kObPc2MaxDev) {
                ObPc2State* ost = &g_ob_pc2[dev];
                const bool was_act = ost->active;
                ost->active = false;
                ost->out_active = false;
                if (was_act && ost->y_out == (const void*)x && ost->M == M &&
                    ost->main_stream != (void*)stream && ost->stripe_done != nullptr) {
                    const size_t out_b = ((size_t)(M - 1) * (size_t)op + (size_t)hc * (size_t)n) * 2u;
                    const size_t xc_b = ((size_t)(M - 1) * (size_t)xc_ld + (size_t)n) * 2u;
                    const size_t y_b = ((size_t)(M - 1) * (size_t)y_ld + (size_t)n) * 2u;
                    const bool ov_x = ptr_ranges_overlap(ost->x_in, ost->x_bytes, (const void*)out, out_b) ||
                                      ptr_ranges_overlap(ost->x_in, ost->x_bytes, (const void*)xc, xc_b) ||
                                      ptr_ranges_overlap(ost->x_in, ost->x_bytes, (const void*)y, y_b);
                    const bool ov_s = ptr_ranges_overlap(ost->scr, ost->scr_bytes, (const void*)out, out_b) ||
                                      ptr_ranges_overlap(ost->scr, ost->scr_bytes, (const void*)xc, xc_b) ||
                                      ptr_ranges_overlap(ost->scr, ost->scr_bytes, (const void*)y, y_b);
                    if (!ov_x && !ov_s) {
                        const unsigned int cur = ost->seq & 1u;
                        wait_buf = ost->stripe_done + (size_t)cur * (size_t)kObPc2MaxStripes;
                        clear_buf = ost->stripe_done + (size_t)(cur ^ 1u) * (size_t)kObPc2MaxStripes;
                        ost->dirty_mask &= ~(1u << (cur ^ 1u));
                        exp_tiles = ost->expected_tiles;
                        do_ob_ov = true;
                    } else {
                        static int s_alias_logged = 0;
                        if (!s_alias_logged) {
                            s_alias_logged = 1;
                            std::fprintf(stderr,
                                "[r4d] ob_pc2 overlap skipped due to arena alias (ov_x=%d ov_s=%d)\n",
                                (int)ov_x, (int)ov_s);
                        }
                    }
                }
                if (pc2_out_pipe_enabled() && ost->inited && ost->stripe_done != nullptr &&
                    M >= 4096 && M <= kObPc2MaxStripes * 128 && y_ld == (long)n) {
                    ost->out_seq++;
                    const unsigned int ocur = ost->out_seq & 1u;
                    if ((ost->out_dirty_mask & (1u << ocur)) == 0u) {
                        out_buf = ost->stripe_done + (size_t)(2u + ocur) * (size_t)kObPc2MaxStripes;
                        clear_out_buf = ost->stripe_done + (size_t)(2u + (ocur ^ 1u)) * (size_t)kObPc2MaxStripes;
                        ost->out_dirty_mask |= (1u << ocur);
                        ost->out_dirty_mask &= ~(1u << (ocur ^ 1u));
                        ost->out_y = (const void*)y;
                        ost->out_M = M;
                        ost->out_D = (int)n;
                        ost->out_stream = (void*)stream;
                        ost->out_buf = out_buf;
                        ost->out_active = true;
                    }
                }
            }
            static const unsigned kPc2Blocks = []() -> unsigned {
                const char* e = std::getenv("RADIANCE_PC2_BLOCKS");
                int v = (e && *e) ? std::atoi(e) : 64;
                if (v < 16) v = 16;
                if (v > 80) v = 80;
                v = 8 + ((v - 8) / 8) * 8;
                return (unsigned)v;
            }();
#define R4D_PC2_LAUNCH(WF_, WP_, WB_, CB_, ET_)                                                      \
            hipLaunchKernelGGL((ar_mhc_pcn_2rank_pc_kernel<WF_, 4, WP_, 3, 8, 8, 256>),              \
                               dim3(kPc2Blocks), dim3(256u), 0, (hipStream_t)stream,                 \
                               (const uint16_t*)x, (const uint16_t*)h, hp, (const float*)post, ptp,  \
                               (const float*)comb, cbp, (uint16_t*)out, op, (const float*)pre,       \
                               pp, pst, (uint16_t*)xc, (uint32_t)xc_ld, (const void*)w,              \
                               (uint16_t*)y, (uint32_t)y_ld, (int4*)ps[0],                           \
                               (const int4*)my_scratch, (unsigned int*)pf[0],                        \
                               (unsigned int*)my_flags, (unsigned int*)seq_ctrs, M,                  \
                               (uint32_t)n, hc, eps, wadd, mult, rank, drain, acq, pub,              \
                               (long long*)gate, (unsigned int*)gate_ctr,                            \
                               WB_, CB_, ET_, out_buf, clear_out_buf)
            if (do_ob_ov) {
                if (w_f32) R4D_PC2_LAUNCH(true,  true, wait_buf, clear_buf, exp_tiles);
                else       R4D_PC2_LAUNCH(false, true, wait_buf, clear_buf, exp_tiles);
            } else {
                if (w_f32) R4D_PC2_LAUNCH(true,  false, (const unsigned int*)nullptr, (unsigned int*)nullptr, 0u);
                else       R4D_PC2_LAUNCH(false, false, (const unsigned int*)nullptr, (unsigned int*)nullptr, 0u);
            }
#undef R4D_PC2_LAUNCH
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
    }
    const bool pf2_ok = (WS == 2) && M >= 256 && hc <= 4 && n <= 5120 && (n % 16) == 0 &&
                        (hp % 4) == 0 && (op % 4) == 0 && (xc_ld % 4) == 0 && (y_ld % 4) == 0 &&
                        (((uintptr_t)h & 7u) == 0) && (((uintptr_t)out & 7u) == 0) &&
                        (((uintptr_t)xc & 7u) == 0) && (((uintptr_t)y & 7u) == 0) &&
                        (((uintptr_t)w & (w_f32 ? 15u : 7u)) == 0);
    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    static const int pf2_blk_cap = []() -> int {
        const char* e = std::getenv("RADIANCE_AR_PCN_PF_BLOCKS");
        if (e && *e) { int v = std::atoi(e); return v > 0 ? v : 256; }
        return 256;
    }();
    const int nb_lim = pf2_ok ? (M / 4 < pf2_blk_cap ? (M / 4 > 1 ? M / 4 : 1) : pf2_blk_cap) : R4D_AR_WIDE_MAX_BLOCKS;
    if (nb > nb_lim) nb = nb_lim;
    try {
        const long slot_bytes = (WS == 2 ? 2L : 2L * WS) * slot_stride16 * 16;
        const long flag_bytes = (long)nb * (WS == 2 ? 1L : (long)WS) * (long)sizeof(unsigned int);
        const long seq_nbw = WS == 2 ? 512L : (long)R4D_AR_WIDE_MAX_BLOCKS;
        r4d_ar_check_extent(my_scratch, slot_bytes, "ar_mhc_post_collapse_rmsnorm", "my_scratch");
        r4d_ar_check_extent(my_flags, flag_bytes, "ar_mhc_post_collapse_rmsnorm", "my_flags");
        r4d_ar_check_extent(seq_ctrs, 2L * seq_nbw * (long)sizeof(unsigned int),
                            "ar_mhc_post_collapse_rmsnorm", "seq_ctrs");
        for (int i = 0; i < NPEERS; ++i) {
            r4d_ar_check_extent(ps[i], slot_bytes, "ar_mhc_post_collapse_rmsnorm", "peer scratch");
            r4d_ar_check_extent(pf[i], flag_bytes, "ar_mhc_post_collapse_rmsnorm", "peer flags");
        }
    } catch (...) {
        return -8;
    }

    const bool chain_ok = chain != 0 && r4d_chain_rows_ok(M);
    const int thr = r4d_act_threads(M, n);
    const long n16 = ((long)M * n) >> 3;
    const long sh_max = n16 / WS + (n16 % WS ? 1 : 0);
    if (WS != 2 && tail_nbt > 0 && tail_ctr && thr == 1024 && M <= 32 &&
        tail_nbt + M <= R4D_AR_WIDE_MAX_BLOCKS && 2L * sh_max <= slot_stride16) {
        try {
            r4d_ar_check_extent(my_flags, (long)tail_nbt * WS * (long)sizeof(unsigned int),
                                "ar_mhc_post_collapse_rmsnorm", "my_flags");
            r4d_ar_check_extent(tail_ctr, 2L * (long)sizeof(unsigned int),
                                "ar_mhc_post_collapse_rmsnorm", "tail counters");
            for (int i = 0; i < NPEERS; ++i)
                r4d_ar_check_extent(pf[i], (long)tail_nbt * WS * (long)sizeof(unsigned int),
                                    "ar_mhc_post_collapse_rmsnorm", "peer flags");
        } catch (...) {
            return -8;
        }
#define R4D_AMPT_L(FN)                                                                             \
        hipLaunchKernelGGL(FN,                                                                     \
                           dim3((uint32_t)(tail_nbt + M)), dim3(1024), 0, (hipStream_t)stream,     \
                           (uint16_t*)x, (const uint16_t*)h, hp, (const float*)post, ptp,          \
                           (const float*)comb, cbp, (uint16_t*)out, op, (const float*)pre, pp,     \
                           pst, (uint16_t*)xc, (uint32_t)xc_ld, (const void*)w, (uint16_t*)y,      \
                           (uint32_t)y_ld, peers, (const int4*)my_scratch, (unsigned int*)my_flags,\
                           (unsigned int*)seq_ctrs, M, (uint32_t)n, hc, eps, wadd, mult,           \
                           (int)slot_stride16, rank, drain, acq, pub, (long long*)gate,            \
                           (unsigned int*)gate_ctr, (unsigned int*)tail_ctr, tail_nbt)
#define R4D_AMPT_K(WF, HM)                                                                         \
        do { if (chain_ok) R4D_AMPT_L((r4dchain_ar_mhc_pcn_tail<WF, HM, WS>));                     \
             else          R4D_AMPT_L((ar_mhc_pcn_tail_kernel<WF, HM, WS>)); } while (0)
#define R4D_AMPT_W(WF)                                                                             \
        do { if (hc <= 4) R4D_AMPT_K(WF, 4); else R4D_AMPT_K(WF, 8); } while (0)
        if (w_f32) R4D_AMPT_W(true);
        else       R4D_AMPT_W(false);
#undef R4D_AMPT_W
#undef R4D_AMPT_K
#undef R4D_AMPT_L
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    const size_t lds = (size_t)n * sizeof(uint16_t);
    if constexpr (WS == 2) {
        if (pf2_ok && !chain_ok) {
            if (w_f32) {
                hipLaunchKernelGGL((ar_mhc_pcn_wide_2rank_pf_kernel<true>),
                                   dim3((uint32_t)nb), dim3(256u), lds, (hipStream_t)stream,
                                   (uint16_t*)x, (const uint16_t*)h, hp, (const float*)post, ptp,
                                   (const float*)comb, cbp, (uint16_t*)out, op, (const float*)pre,
                                   pp, pst, (uint16_t*)xc, (uint32_t)xc_ld, (const void*)w,
                                   (uint16_t*)y, (uint32_t)y_ld, peers, (const int4*)my_scratch,
                                   (unsigned int*)my_flags, (unsigned int*)seq_ctrs, M, (uint32_t)n,
                                   hc, eps, wadd, mult, (int)slot_stride16, rank, drain, acq, pub,
                                   (long long*)gate, (unsigned int*)gate_ctr);
            } else {
                hipLaunchKernelGGL((ar_mhc_pcn_wide_2rank_pf_kernel<false>),
                                   dim3((uint32_t)nb), dim3(256u), lds, (hipStream_t)stream,
                                   (uint16_t*)x, (const uint16_t*)h, hp, (const float*)post, ptp,
                                   (const float*)comb, cbp, (uint16_t*)out, op, (const float*)pre,
                                   pp, pst, (uint16_t*)xc, (uint32_t)xc_ld, (const void*)w,
                                   (uint16_t*)y, (uint32_t)y_ld, peers, (const int4*)my_scratch,
                                   (unsigned int*)my_flags, (unsigned int*)seq_ctrs, M, (uint32_t)n,
                                   hc, eps, wadd, mult, (int)slot_stride16, rank, drain, acq, pub,
                                   (long long*)gate, (unsigned int*)gate_ctr);
            }
            return hipGetLastError() == hipSuccess ? 0 : -4;
        }
    }
#define R4D_AMPW_L(FN, T)                                                                          \
    hipLaunchKernelGGL(FN,                                                                         \
                       dim3((uint32_t)nb), dim3(T), lds, (hipStream_t)stream, (uint16_t*)x,        \
                       (const uint16_t*)h, hp, (const float*)post, ptp, (const float*)comb, cbp,   \
                       (uint16_t*)out, op, (const float*)pre, pp, pst, (uint16_t*)xc,              \
                       (uint32_t)xc_ld, (const void*)w, (uint16_t*)y, (uint32_t)y_ld, peers,       \
                       (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,  \
                       M, (uint32_t)n, hc, eps, wadd, mult, (int)slot_stride16, rank, drain, acq,  \
                       pub, (long long*)gate, (unsigned int*)gate_ctr)
#define R4D_AMPW_K(WF, T, HM)                                                                      \
    do { if (chain_ok) R4D_AMPW_L((r4dchain_ar_mhc_pcn_wide<WF, T, HM, WS>), T);                   \
         else          R4D_AMPW_L((ar_mhc_pcn_wide_kernel<WF, T, HM, WS>), T); } while (0)
#define R4D_AMPW_T(WF, HM)                                                                         \
    do { if (thr == 1024)     R4D_AMPW_K(WF, 1024, HM);                                            \
         else if (thr == 512) R4D_AMPW_K(WF, 512, HM);                                             \
         else                 R4D_AMPW_K(WF, 256, HM); } while (0)
#define R4D_AMPW_W(WF)                                                                             \
    do { if (hc <= 4) R4D_AMPW_T(WF, 4); else R4D_AMPW_T(WF, 8); } while (0)
    if (w_f32) R4D_AMPW_W(true);
    else       R4D_AMPW_W(false);
#undef R4D_AMPW_W
#undef R4D_AMPW_T
#undef R4D_AMPW_K
#undef R4D_AMPW_L
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_ar_mhc_pcn_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                    long peer_flags0, long peer_flags1, long peer_flags2,
                                    R4D_AMP_REST_DECL) {
    const long ps[3] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[3] = { peer_flags0, peer_flags1, peer_flags2 };
    return ar_mhc_pcn_launch<4>(ps, pf, R4D_AMP_REST_PASS);
}

extern "C" int r4d_ar_mhc_pcn_2rank(long peer_scratch0, long peer_flags0, R4D_AMP_REST_DECL) {
    const long ps[1] = { peer_scratch0 };
    const long pf[1] = { peer_flags0 };
    return ar_mhc_pcn_launch<2>(ps, pf, R4D_AMP_REST_PASS);
}
extern "C" int r4d_ar_mhc_pcn_3rank(long peer_scratch0, long peer_scratch1, long peer_flags0,
                                    long peer_flags1, R4D_AMP_REST_DECL) {
    const long ps[2] = { peer_scratch0, peer_scratch1 };
    const long pf[2] = { peer_flags0, peer_flags1 };
    return ar_mhc_pcn_launch<3>(ps, pf, R4D_AMP_REST_PASS);
}
#undef R4D_AMP_REST_PASS
#undef R4D_AMP_REST_DECL

extern "C" int r4d_ar_mhc_pcn_4rank_ti8(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                        long peer_flags0, long peer_flags1, long peer_flags2,
                                        long my_scratch, long my_flags, long seq_ctrs,
                                        long slot_bytes, long x, long h, long hp, long post,
                                        long ptp, long comb, long cbp, long out, long op,
                                        long pre, long pp, long pst, long xc, long xc_ld,
                                        long w, int w_f32, long y, long y_ld, int M, int n,
                                        int hc, float eps, float wadd, float mult, int rank,
                                        long stream, int nbt, int drain, int acq, int pub,
                                        long gate, long gate_ctr, long tail_ctr, int chain) {
    constexpr int WS = 4, NPEERS = WS - 1;
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    if (!x || !h || !post || !comb || !out || !pre || !xc || !w || !y) return -1;
    if (!my_scratch || !my_flags || !seq_ctrs || !tail_ctr) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || M > 32 || n < 128 || n > 16384 || hc < 2 || hc > 8) return -2;
    if ((n % 32) != 0 || (((long)M * n) % 128) != 0) return -3;
    if (!xc_ld) xc_ld = n;
    if (!y_ld) y_ld = n;

    R4DArWidePeers<int4, NPEERS> peers{};
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps[i] || !pf[i]) return -1;
        peers.scratch[i] = (int4*)ps[i];
        peers.flags[i] = (unsigned int*)pf[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }

    const int n_groups = (int)(((long)M * n) / TI8_GROUP);
    const int gbase = n_groups / WS, grem = n_groups % WS;
    const int sg = gbase + (grem ? 1 : 0);
    const long b_off = ((long)TI8_GROUP_BYTES * sg + 15L) & ~15L;
    if (2L * b_off > slot_bytes) return -7;

    int nb = nbt < 1 ? 1 : nbt;
    if (sg > 0 && nb > sg) nb = sg;
    if (nb >= R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS - 1;
    const int ep = (nb + M <= R4D_AR_WIDE_MAX_BLOCKS) ? M : (R4D_AR_WIDE_MAX_BLOCKS - nb);
    if (ep < 1) return -2;

    try {
        const long total_slot_bytes = 2L * WS * slot_bytes;
        const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
        r4d_ar_check_extent(my_scratch, total_slot_bytes, "ar_mhc_post_collapse_rmsnorm", "my_scratch");
        r4d_ar_check_extent(my_flags, flag_bytes, "ar_mhc_post_collapse_rmsnorm", "my_flags");
        r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_mhc_post_collapse_rmsnorm", "seq_ctrs");
        r4d_ar_check_extent(tail_ctr, 2L * (long)sizeof(unsigned int),
                            "ar_mhc_post_collapse_rmsnorm", "tail counters");
        for (int i = 0; i < NPEERS; ++i) {
            r4d_ar_check_extent(ps[i], total_slot_bytes, "ar_mhc_post_collapse_rmsnorm", "peer scratch");
            r4d_ar_check_extent(pf[i], flag_bytes, "ar_mhc_post_collapse_rmsnorm", "peer flags");
        }
    } catch (...) {
        return -8;
    }

    const bool chain_ok = chain != 0 && r4d_chain_rows_ok(M);
#define R4D_AMP6_L(FN)                                                                             \
    hipLaunchKernelGGL(FN,                                                                         \
                       dim3((uint32_t)(nb + ep)), dim3(512u), 0, (hipStream_t)stream,              \
                       (uint16_t*)x, (const uint16_t*)h, hp, (const float*)post, ptp,              \
                       (const float*)comb, cbp, (uint16_t*)out, op, (const float*)pre, pp, pst,    \
                       (uint16_t*)xc, (uint32_t)xc_ld, (const void*)w, (uint16_t*)y,               \
                       (uint32_t)y_ld, peers, (const int4*)my_scratch, (unsigned int*)my_flags,    \
                       (unsigned int*)seq_ctrs, M, (uint32_t)n, hc, eps, wadd, mult, 0, rank,      \
                       drain, acq, pub, (long long*)gate, (unsigned int*)gate_ctr,                 \
                       (unsigned int*)tail_ctr, nb, n_groups, slot_bytes, b_off)
#define R4D_AMP6_K(WF, HM)                                                                         \
    do { if (chain_ok) R4D_AMP6_L((r4dchain_ar_mhc_pcn_ti8<WF, HM, WS>));                          \
         else          R4D_AMP6_L((ar_mhc_pcn_ti8_kernel<WF, HM, WS>)); } while (0)
#define R4D_AMP6_W(WF)                                                                             \
    do { if (hc <= 4) R4D_AMP6_K(WF, 4); else R4D_AMP6_K(WF, 8); } while (0)
    if (w_f32) R4D_AMP6_W(true);
    else       R4D_AMP6_W(false);
#undef R4D_AMP6_W
#undef R4D_AMP6_K
#undef R4D_AMP6_L
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// =================================================================================================
// ar_mhc_post: four-rank all_reduce(x) (wire=0 exact or wire=6 ti8) fused with mhc_post.
// Trunk junctions before Engram layers (blk.0 and blk.13 in DeepSeek-V4.1); init/host_init/fini
// and RadArgs entry points live in r4d_ar_entry.hip on the shared ArInst.
// =================================================================================================

namespace {

template <int HCM>
__device__ __forceinline__ void post_load_gates(const float* __restrict__ po_r,
                                                const float* __restrict__ cb_r, int hc,
                                                float (&pk)[HCM], float (&cb)[HCM][HCM]) {
#pragma unroll
    for (int k = 0; k < HCM; ++k) {
        const int kk = k < hc ? k : hc - 1;
        pk[k] = po_r[kk];
#pragma unroll
        for (int j = 0; j < HCM; ++j)
            cb[j][k] = cb_r[(j < hc ? j : hc - 1) * hc + kk];
    }
}

template <int HCM>
__device__ __forceinline__ void post_store_word8(const int4 xv, const uint16_t* __restrict__ hr,
                                                 uint16_t* __restrict__ orow, uint32_t n, int hc,
                                                 const float (&pk)[HCM],
                                                 const float (&cb)[HCM][HCM], int k,
                                                 bool aligned16) {
    union {
        int4 v;
        uint16_t u[8];
    } xu;
    xu.v = xv;
    if (aligned16) {
        const int wpr = (int)(n >> 3);
        union {
            int4 v;
            uint16_t u[8];
        } hu[HCM];
#pragma unroll
        for (int j = 0; j < HCM; ++j)
            if (j < hc) hu[j].v = ((const int4*)hr)[(size_t)j * wpr + k];
#pragma unroll
        for (int d = 0; d < HCM; ++d) {
            if (d >= hc) continue;
            union {
                int4 v;
                uint16_t u[8];
            } ou;
            const float pkd = pk[d];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                float u = 0.0f;
#pragma unroll
                for (int j = 0; j < HCM; ++j)
                    if (j < hc) u += cb[j][d] * bf16_to_f32(hu[j].u[c]);
                u += pkd * bf16_to_f32(xu.u[c]);
                ou.u[c] = f32_to_bf16(u);
            }
            ((int4*)orow)[(size_t)d * wpr + k] = ou.v;
        }
        return;
    }
    const uint32_t i0 = (uint32_t)k << 3;
    uint16_t hv[HCM][8];
#pragma unroll
    for (int j = 0; j < HCM; ++j)
        if (j < hc)
#pragma unroll
            for (int c = 0; c < 8; ++c) hv[j][c] = hr[(size_t)j * n + i0 + c];
#pragma unroll
    for (int d = 0; d < HCM; ++d) {
        if (d >= hc) continue;
        const float pkd = pk[d];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float u = 0.0f;
#pragma unroll
            for (int j = 0; j < HCM; ++j)
                if (j < hc) u += cb[j][d] * bf16_to_f32(hv[j][c]);
            u += pkd * bf16_to_f32(xu.u[c]);
            orow[(size_t)d * n + i0 + c] = f32_to_bf16(u);
        }
    }
}

template <int HCM, uint32_t THR>
__device__ __forceinline__ void post_epilogue_wait_and_write(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ h, long hp,
    const float* __restrict__ post, long ptp, const float* __restrict__ comb, long cbp,
    uint16_t* __restrict__ out, long op, unsigned int* __restrict__ tail, int M, uint32_t n,
    int hc, int nbt) {
    const int b = (int)blockIdx.x, ep = (int)gridDim.x - nbt, tid = (int)threadIdx.x;
    if (tid == 0) {
        unsigned long long z = 0;
        while (__hip_atomic_load(&tail[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) <
               (unsigned int)nbt) {
            __builtin_amdgcn_s_sleep(1);
            if (++z > R4D_AR_SPIN_MAX) __builtin_trap();
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const int wpr = (int)(n >> 3);
    for (int row = b - nbt; row < M; row += ep) {
        float pk[HCM], cb[HCM][HCM];
        post_load_gates<HCM>(post + (long)row * ptp, comb + (long)row * cbp, hc, pk, cb);
        const uint16_t* const hr = h + (long)row * hp;
        uint16_t* const orow = out + (long)row * op;
        const bool aligned16 = (((uintptr_t)hr | (uintptr_t)orow) & 15u) == 0;
        const int4* const xr4 = (const int4*)(x + (size_t)row * n);
        for (int k = tid; k < wpr; k += (int)THR)
            post_store_word8<HCM>(xr4[k], hr, orow, n, hc, pk, cb, k, aligned16);
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev =
            __hip_atomic_fetch_add(&tail[1], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (unsigned int)ep) {
            __hip_atomic_store(&tail[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&tail[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

#define R4D_AMP_POST_DECL                                                                          \
    uint16_t *__restrict__ x, const uint16_t *__restrict__ h, long hp,                             \
    const float *__restrict__ post, long ptp, const float *__restrict__ comb, long cbp,            \
    uint16_t *__restrict__ out, long op, R4DArWidePeers<int4, WS - 1> peers,                       \
    const int4 *__restrict__ my_base, unsigned int *__restrict__ my_flags,                         \
    unsigned int *__restrict__ seq_ctrs, int M, uint32_t n, int hc, int slot_stride16, int rank,   \
    int drain, int acq, int pub, long long *gate, unsigned int *gate_ctr

#define R4D_AMP_POST_PASS                                                                          \
    x, h, hp, post, ptp, comb, cbp, out, op, peers, my_base, my_flags, seq_ctrs, M, n, hc,         \
    slot_stride16, rank, drain, acq, pub, gate, gate_ctr

template <uint32_t THR, int HCM, int WS>
__device__ __forceinline__ void ar_mhc_post_wide_body(R4D_AMP_POST_DECL) {
    constexpr int NPEERS = WS - 1;
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, nb = (int)gridDim.x;
    const uint32_t tid = threadIdx.x;
    const int r0 = (int)(((long)b * M) / nb), r1 = (int)(((long)(b + 1) * M) / nb);
    const long long gate_word = r4d_ar_link_word(gate, tid);

    r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    int4* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p)
        ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
    const int wpr = (int)(n >> 3);
    const int4* const in4 = (const int4*)x;
    for (int k = r0 * wpr + (int)tid; k < r1 * wpr; k += (int)THR) {
        const int4 v = in4[k];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }

    r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
    r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nb, tid);

    const int4* src4[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r)
        src4[r] = r == rank ? (const int4*)x
                            : my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16;
    for (int row = r0; row < r1; ++row) {
        float pk[HCM], cb[HCM][HCM];
        post_load_gates<HCM>(post + (long)row * ptp, comb + (long)row * cbp, hc, pk, cb);
        int4* const xr4 = (int4*)(x + (size_t)row * n);
        const uint16_t* const hr = h + (long)row * hp;
        uint16_t* const orow = out + (long)row * op;
        const bool aligned16 = (((uintptr_t)hr | (uintptr_t)orow) & 15u) == 0;
        for (int k = (int)tid; k < wpr; k += (int)THR) {
            const int4 o = pcn_fold_word8<WS>(src4, (size_t)row * wpr + k);
            xr4[k] = o;
            post_store_word8<HCM>(o, hr, orow, n, hc, pk, cb, k, aligned16);
        }
    }
}

template <uint32_t THR, int HCM, int WS>
__global__ __launch_bounds__(THR) void ar_mhc_post_4rank_kernel(R4D_AMP_POST_DECL) {
    ar_mhc_post_wide_body<THR, HCM, WS>(R4D_AMP_POST_PASS);
}

template <uint32_t THR, int HCM, int WS>
__global__ __launch_bounds__(THR) void r4dchain_ar_mhc_post_4rank_wide(R4D_AMP_POST_DECL) {
    r4d_chain_wait();
    ar_mhc_post_wide_body<THR, HCM, WS>(R4D_AMP_POST_PASS);
    r4d_chain_done();
}

template <int HCM, int WS>
__device__ __forceinline__ void ar_mhc_post_tail_exact_body(
    R4D_AMP_POST_DECL, unsigned int* __restrict__ tail, int nbt) {
    constexpr uint32_t THR = 1024;
    constexpr int NPEERS = WS - 1;
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x, nt = (int)THR;
    (void)slot_stride16;

    post_seq_take_nbt(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, nbt, s_seq, s_slot);

    if (b < nbt) {
        const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
        const unsigned int s = s_seq;
        const int parity = (int)s_slot;
        int4* const x4 = (int4*)x;
        const int n16 = (int)(((long)M * n) >> 3);
        const int base = n16 / WS, rem = n16 % WS;
        const int sh_max = base + (rem ? 1 : 0);
#define R4D_AMPE_OFF(o) ((o) * base + ((o) < rem ? (o) : rem))
#define R4D_AMPE_LEN(o) (base + ((o) < rem ? 1 : 0))
        const int wd = (sh_max + nbt - 1) / nbt;
        const int w0 = b * wd;
        int w1 = w0 + wd;
        if (w1 > sh_max) w1 = sh_max;
        int4* pa[NPEERS];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p)
            pa[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;
        for (int p = 0; p < NPEERS; ++p) {
            const int owner = peers.rank[p];
            const int4* src = x4 + (size_t)R4D_AMPE_OFF(owner);
            int4* dst = pa[p];
            const int lim = w1 < R4D_AMPE_LEN(owner) ? w1 : R4D_AMPE_LEN(owner);
            for (int k = w0 + tid; k < lim; k += nt) dst[k] = src[k];
        }
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s - 1u, drain, acq, pub);
        const int4* src[WS];
#pragma unroll
        for (int r = 0; r < WS; ++r)
            src[r] = (r == rank) ? (x4 + (size_t)R4D_AMPE_OFF(rank))
                                 : (my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16);
        int4* const my_out = x4 + (size_t)R4D_AMPE_OFF(rank);
        const int my_lim = w1 < R4D_AMPE_LEN(rank) ? w1 : R4D_AMPE_LEN(rank);
        for (int k = w0 + tid; k < my_lim; k += nt) {
            const int4 o = pcn_fold_word8<WS>(src, (size_t)k);
            my_out[k] = o;
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;
        }
        r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
        r4d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)nbt, (unsigned int)tid);
        for (int p = 0; p < NPEERS; ++p) {
            const int owner = peers.rank[p];
            const int4* srcB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;
            int4* dst = x4 + (size_t)R4D_AMPE_OFF(owner);
            const int lim = w1 < R4D_AMPE_LEN(owner) ? w1 : R4D_AMPE_LEN(owner);
            for (int k = w0 + tid; k < lim; k += nt) dst[k] = srcB[k];
        }
#undef R4D_AMPE_OFF
#undef R4D_AMPE_LEN
        __syncthreads();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __hip_atomic_fetch_add(&tail[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        post_epilogue_wait_and_write<HCM, THR>(
            x, h, hp, post, ptp, comb, cbp, out, op, tail, M, n, hc, nbt);
    }
}

template <int HCM, int WS>
__global__ __launch_bounds__(1024) void ar_mhc_post_4rank_tail_kernel(
    R4D_AMP_POST_DECL, unsigned int* __restrict__ tail, int nbt) {
    ar_mhc_post_tail_exact_body<HCM, WS>(R4D_AMP_POST_PASS, tail, nbt);
}

template <int HCM, int WS>
__global__ __launch_bounds__(1024) void r4dchain_ar_mhc_post_4rank_tail(
    R4D_AMP_POST_DECL, unsigned int* __restrict__ tail, int nbt) {
    r4d_chain_wait();
    ar_mhc_post_tail_exact_body<HCM, WS>(R4D_AMP_POST_PASS, tail, nbt);
    r4d_chain_done();
}

template <int HCM, int WS>
__device__ __forceinline__ void ar_mhc_post_tail_ti8_body(
    R4D_AMP_POST_DECL, unsigned int* __restrict__ tail, int nbt, int n_groups,
    long slot_stride_bytes, long b_off_bytes) {
    constexpr uint32_t THR = 512;
    __shared__ unsigned int s_seq, s_slot;
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    (void)slot_stride16;

    post_seq_take_nbt(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, nbt, s_seq, s_slot);

    if (b < nbt) {
        const long long gate_word = r4d_ar_link_word(gate, (unsigned int)tid);
        mhc_ti8_collect<THR, WS>(
            x, peers, my_base, my_flags, tail, tid, b, nbt, s_seq, (int)s_slot, rank,
            n_groups, slot_stride_bytes, b_off_bytes, drain, acq, pub, gate, gate_ctr, gate_word);
    } else {
        post_epilogue_wait_and_write<HCM, THR>(
            x, h, hp, post, ptp, comb, cbp, out, op, tail, M, n, hc, nbt);
    }
}

template <int HCM, int WS>
__global__ __launch_bounds__(512) void ar_mhc_post_4rank_ti8_kernel(
    R4D_AMP_POST_DECL, unsigned int* __restrict__ tail, int nbt, int n_groups,
    long slot_stride_bytes, long b_off_bytes) {
    ar_mhc_post_tail_ti8_body<HCM, WS>(R4D_AMP_POST_PASS, tail, nbt, n_groups,
                                       slot_stride_bytes, b_off_bytes);
}

template <int HCM, int WS>
__global__ __launch_bounds__(512) void r4dchain_ar_mhc_post_4rank_ti8(
    R4D_AMP_POST_DECL, unsigned int* __restrict__ tail, int nbt, int n_groups,
    long slot_stride_bytes, long b_off_bytes) {
    r4d_chain_wait();
    ar_mhc_post_tail_ti8_body<HCM, WS>(R4D_AMP_POST_PASS, tail, nbt, n_groups,
                                       slot_stride_bytes, b_off_bytes);
    r4d_chain_done();
}

#undef R4D_AMP_POST_PASS
#undef R4D_AMP_POST_DECL

}  // namespace

template <int WS>
static int ar_mhc_post_wide_impl(const long* ps, const long* pf, long my_scratch, long my_flags,
                                 long seq_ctrs, long slot_stride16, long x, long h, long hp,
                                 long post, long ptp, long comb, long cbp, long out, long op,
                                 int M, int n, int hc, int rank, long stream, int nblocks,
                                 int drain, int acq, int pub, long gate, long gate_ctr,
                                 long tail_ctr, int tail_nbt, int chain) {
    constexpr int NPEERS = WS - 1;
    if (!x || !h || !post || !comb || !out) return -1;
    if (!my_scratch || !my_flags || !seq_ctrs) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || M > 32 || n <= 0 || n > 16384 || (n % 16) != 0 || hc < 2 || hc > 8) return -2;
    if ((long)M * n / 8 > slot_stride16) return -7;

    R4DArWidePeers<int4, NPEERS> peers{};
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps[i] || !pf[i]) return -1;
        peers.scratch[i] = (int4*)ps[i];
        peers.flags[i] = (unsigned int*)pf[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }

    int nb = nblocks < 1 ? 1 : nblocks;
    if (nb > M) nb = M;
    if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
    try {
        const long slot_bytes = 2L * WS * slot_stride16 * 16;
        const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
        r4d_ar_check_extent(my_scratch, slot_bytes, "ar_mhc_post", "my_scratch");
        r4d_ar_check_extent(my_flags, flag_bytes, "ar_mhc_post", "my_flags");
        r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_mhc_post", "seq_ctrs");
        for (int i = 0; i < NPEERS; ++i) {
            r4d_ar_check_extent(ps[i], slot_bytes, "ar_mhc_post", "peer_scratch");
            r4d_ar_check_extent(pf[i], flag_bytes, "ar_mhc_post", "peer_flags");
        }
    } catch (...) {
        return -8;
    }

    const bool chain_ok = chain != 0 && r4d_chain_rows_ok(M);
    const long words16 = ((long)M * n) >> 3;
    const long sh_max = words16 / WS + (words16 % WS ? 1L : 0L);
    if (tail_nbt > 0 && tail_ctr && M >= 5 && M <= 32 && tail_nbt < R4D_AR_WIDE_MAX_BLOCKS &&
        2L * sh_max <= slot_stride16) {
        const int ep = (tail_nbt + M <= R4D_AR_WIDE_MAX_BLOCKS) ? M
                                                                 : (R4D_AR_WIDE_MAX_BLOCKS - tail_nbt);
        if (ep < 1) return -2;
        try {
            r4d_ar_check_extent(my_flags, (long)tail_nbt * WS * (long)sizeof(unsigned int),
                                "ar_mhc_post", "my_flags");
            r4d_ar_check_extent(tail_ctr, 2L * (long)sizeof(unsigned int),
                                "ar_mhc_post", "tail counters");
            for (int i = 0; i < NPEERS; ++i)
                r4d_ar_check_extent(pf[i], (long)tail_nbt * WS * (long)sizeof(unsigned int),
                                    "ar_mhc_post", "peer_flags");
        } catch (...) {
            return -8;
        }
#define R4D_POSTT_L(FN)                                                                            \
        hipLaunchKernelGGL(FN,                                                                     \
                           dim3((uint32_t)(tail_nbt + ep)), dim3(1024u), 0, (hipStream_t)stream,   \
                           (uint16_t*)x, (const uint16_t*)h, hp, (const float*)post, ptp,          \
                           (const float*)comb, cbp, (uint16_t*)out, op, peers,                     \
                           (const int4*)my_scratch, (unsigned int*)my_flags,                       \
                           (unsigned int*)seq_ctrs, M, (uint32_t)n, hc, (int)slot_stride16, rank,  \
                           drain, acq, pub, (long long*)gate, (unsigned int*)gate_ctr,             \
                           (unsigned int*)tail_ctr, tail_nbt)
#define R4D_POSTT_K(HM)                                                                            \
        do { if (chain_ok) R4D_POSTT_L((r4dchain_ar_mhc_post_4rank_tail<HM, WS>));                 \
             else          R4D_POSTT_L((ar_mhc_post_4rank_tail_kernel<HM, WS>)); } while (0)
        if (hc <= 4) R4D_POSTT_K(4);
        else         R4D_POSTT_K(8);
#undef R4D_POSTT_K
#undef R4D_POSTT_L
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }

    const int thr = r4d_act_threads(M, n);
#define R4D_POSTW_L(FN, T)                                                                         \
    hipLaunchKernelGGL(FN,                                                                         \
                       dim3((uint32_t)nb), dim3(T), 0, (hipStream_t)stream, (uint16_t*)x,          \
                       (const uint16_t*)h, hp, (const float*)post, ptp, (const float*)comb, cbp,   \
                       (uint16_t*)out, op, peers, (const int4*)my_scratch,                         \
                       (unsigned int*)my_flags, (unsigned int*)seq_ctrs, M, (uint32_t)n, hc,       \
                       (int)slot_stride16, rank, drain, acq, pub, (long long*)gate,                \
                       (unsigned int*)gate_ctr)
#define R4D_POSTW_K(T, HM)                                                                         \
    do { if (chain_ok) R4D_POSTW_L((r4dchain_ar_mhc_post_4rank_wide<T, HM, WS>), T);               \
         else          R4D_POSTW_L((ar_mhc_post_4rank_kernel<T, HM, WS>), T); } while (0)
#define R4D_POSTW_T(HM)                                                                            \
    do { if (thr == 1024)     R4D_POSTW_K(1024, HM);                                               \
         else if (thr == 512) R4D_POSTW_K(512, HM);                                                \
         else                 R4D_POSTW_K(256, HM); } while (0)
    if (hc <= 4) R4D_POSTW_T(4);
    else         R4D_POSTW_T(8);
#undef R4D_POSTW_T
#undef R4D_POSTW_K
#undef R4D_POSTW_L
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_ar_mhc_post_4rank(long peer_scratch0, long peer_scratch1, long peer_scratch2,
                                     long peer_flags0, long peer_flags1, long peer_flags2,
                                     long my_scratch, long my_flags, long seq_ctrs,
                                     long slot_stride16, long x, long h, long hp, long post,
                                     long ptp, long comb, long cbp, long out, long op, int M,
                                     int n, int hc, int rank, long stream, int nblocks,
                                     int drain, int acq, int pub, long gate, long gate_ctr,
                                     long tail_ctr, int tail_nbt, int chain) {
    const long ps[3] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[3] = { peer_flags0, peer_flags1, peer_flags2 };
    return ar_mhc_post_wide_impl<4>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, x, h,
                                    hp, post, ptp, comb, cbp, out, op, M, n, hc, rank, stream,
                                    nblocks, drain, acq, pub, gate, gate_ctr, tail_ctr, tail_nbt,
                                    chain);
}

extern "C" int r4d_ar_mhc_post_3rank(long peer_scratch0, long peer_scratch1, long peer_flags0,
                                     long peer_flags1, long my_scratch, long my_flags,
                                     long seq_ctrs, long slot_stride16, long x, long h, long hp,
                                     long post, long ptp, long comb, long cbp, long out, long op,
                                     int M, int n, int hc, int rank, long stream, int nblocks,
                                     int drain, int acq, int pub, long gate, long gate_ctr,
                                     long tail_ctr, int tail_nbt, int chain) {
    const long ps[2] = { peer_scratch0, peer_scratch1 };
    const long pf[2] = { peer_flags0, peer_flags1 };
    return ar_mhc_post_wide_impl<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, x, h,
                                    hp, post, ptp, comb, cbp, out, op, M, n, hc, rank, stream,
                                    nblocks, drain, acq, pub, gate, gate_ctr, tail_ctr, tail_nbt,
                                    chain);
}

extern "C" int r4d_ar_mhc_post_4rank_ti8(long peer_scratch0, long peer_scratch1,
                                         long peer_scratch2, long peer_flags0,
                                         long peer_flags1, long peer_flags2, long my_scratch,
                                         long my_flags, long seq_ctrs, long slot_bytes, long x,
                                         long h, long hp, long post, long ptp, long comb,
                                         long cbp, long out, long op, int M, int n, int hc,
                                         int rank, long stream, int nbt, int drain, int acq,
                                         int pub, long gate, long gate_ctr, long tail_ctr,
                                         int chain) {
    constexpr int WS = 4, NPEERS = WS - 1;
    const long ps[NPEERS] = { peer_scratch0, peer_scratch1, peer_scratch2 };
    const long pf[NPEERS] = { peer_flags0, peer_flags1, peer_flags2 };
    if (!x || !h || !post || !comb || !out) return -1;
    if (!my_scratch || !my_flags || !seq_ctrs || !tail_ctr) return -1;
    if (gate && !gate_ctr) return -1;
    if (rank < 0 || rank >= WS) return -1;
    if (M <= 0 || M > 32 || n < 128 || n > 16384 || (n % 32) != 0 ||
        (((long)M * n) % 128) != 0 || hc < 2 || hc > 8)
        return -2;

    R4DArWidePeers<int4, NPEERS> peers{};
    for (int i = 0; i < NPEERS; ++i) {
        if (!ps[i] || !pf[i]) return -1;
        peers.scratch[i] = (int4*)ps[i];
        peers.flags[i] = (unsigned int*)pf[i];
        peers.rank[i] = i < rank ? i : i + 1;
    }

    const int n_groups = (int)(((long)M * n) / TI8_GROUP);
    const int gbase = n_groups / WS, grem = n_groups % WS;
    const int sg = gbase + (grem ? 1 : 0);
    const long b_off = ((long)TI8_GROUP_BYTES * sg + 15L) & ~15L;
    if (2L * b_off > slot_bytes) return -7;

    int nb = nbt < 1 ? 1 : nbt;
    if (sg > 0 && nb > sg) nb = sg;
    if (nb >= R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS - 1;
    const int ep = (nb + M <= R4D_AR_WIDE_MAX_BLOCKS) ? M : (R4D_AR_WIDE_MAX_BLOCKS - nb);
    if (ep < 1) return -2;

    try {
        const long total_slot_bytes = 2L * WS * slot_bytes;
        const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
        r4d_ar_check_extent(my_scratch, total_slot_bytes, "ar_mhc_post", "my_scratch");
        r4d_ar_check_extent(my_flags, flag_bytes, "ar_mhc_post", "my_flags");
        r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                            "ar_mhc_post", "seq_ctrs");
        r4d_ar_check_extent(tail_ctr, 2L * (long)sizeof(unsigned int),
                            "ar_mhc_post", "tail counters");
        for (int i = 0; i < NPEERS; ++i) {
            r4d_ar_check_extent(ps[i], total_slot_bytes, "ar_mhc_post", "peer_scratch");
            r4d_ar_check_extent(pf[i], flag_bytes, "ar_mhc_post", "peer_flags");
        }
    } catch (...) {
        return -8;
    }

    const bool chain_ok = chain != 0 && r4d_chain_rows_ok(M);
#define R4D_POST6_L(FN)                                                                            \
    hipLaunchKernelGGL(FN,                                                                         \
                       dim3((uint32_t)(nb + ep)), dim3(512u), 0, (hipStream_t)stream,              \
                       (uint16_t*)x, (const uint16_t*)h, hp, (const float*)post, ptp,              \
                       (const float*)comb, cbp, (uint16_t*)out, op, peers,                         \
                       (const int4*)my_scratch, (unsigned int*)my_flags, (unsigned int*)seq_ctrs,  \
                       M, (uint32_t)n, hc, 0, rank, drain, acq, pub, (long long*)gate,             \
                       (unsigned int*)gate_ctr, (unsigned int*)tail_ctr, nb, n_groups, slot_bytes, \
                       b_off)
#define R4D_POST6_K(HM)                                                                            \
    do { if (chain_ok) R4D_POST6_L((r4dchain_ar_mhc_post_4rank_ti8<HM, WS>));                      \
         else          R4D_POST6_L((ar_mhc_post_4rank_ti8_kernel<HM, WS>)); } while (0)
    if (hc <= 4) R4D_POST6_K(4);
    else         R4D_POST6_K(8);
#undef R4D_POST6_K
#undef R4D_POST6_L
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
