// r4d_qsa_hier_bf16.hip -- Phase 5A multi-seq windowing + Phase 5C PHOTON 2-level hierarchical QSA:
//   qsa_win_cu     -- clamp batch cu_seqlens into [0, win] for a plane_rows window
//   qsa_l2_build   -- on-the-fly L2 super-block bounding box (l2_mid, l2_rad) over G=16 L1 blocks
//   qsa_l2_score   -- BF16 WMMA ReLU box upper bound UB(q, S) = inv * sum_h relu(q_h.mid + |q_h|.rad)
//   qsa_l2_refine  -- coarse-to-fine top-N_sup + optional provably bit-exact branch-and-bound refine

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_gdn_wmma.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kBins    = 256;
constexpr int kCandCap = 1536;  // streaming LDS candidate pool (12 KiB for key+blk)
constexpr int kMaxTopK = 1024;

__device__ __forceinline__ uint16_t h_f2bf_rne(float f) {
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Round a non-negative f32 UP to bf16 so bf2f(res) >= f strictly.
__device__ __forceinline__ uint16_t h_f2bf_ceil_nonneg(float f) {
    if (f <= 0.0f) return 0u;
    const uint32_t u = __float_as_uint(f);
    uint32_t hi = u >> 16;
    if ((u & 0xFFFFu) != 0u) ++hi;
    if (hi > 0x7F7Fu) hi = 0x7F7Fu;
    return (uint16_t)hi;
}

__device__ __forceinline__ uint32_t h_key_nonneg(float s, int32_t pg) {
    if (pg < 0 || !isfinite(s) || s < 0.0f) return 0u;
    return (__float_as_uint(s) & 0x7FFFFFFFu) + 1u;
}

__device__ __forceinline__ float h_key_to_f32(uint32_t k) {
    if (k == 0u) return 0.0f;
    return __uint_as_float(k - 1u);
}

__device__ __forceinline__ uint32_t wave_suffix_u32(uint32_t v, int lane) {
    uint32_t x = v;
    for (int d = 1; d < kWave; d <<= 1) {
        const uint32_t y = __shfl_down(x, d, kWave);
        if (lane + d < kWave) x += y;
    }
    return x;
}

__device__ __forceinline__ void counts_before_8(const uint32_t* wsum, int wave,
                                                uint32_t* before, uint32_t* tot) {
    uint32_t b = 0u, s = 0u;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        if (w < wave) b += wsum[w];
        s += wsum[w];
    }
    *before = b;
    *tot = s;
    __syncthreads();
}

__device__ __forceinline__ void bin_suffix_256(const uint32_t* hist, uint32_t* suf, uint32_t* wsum) {
    const int t = (int)threadIdx.x;
    const int lane = t & (kWave - 1), wave = t >> 5;
    const uint32_t v = hist[t];
    const uint32_t x = wave_suffix_u32(v, lane);
    if (lane == 0) wsum[wave] = x;
    __syncthreads();
    uint32_t above = 0u;
#pragma unroll
    for (int w = 0; w < kWaves; ++w)
        if (w > wave) above += wsum[w];
    suf[t] = x + above;
    __syncthreads();
}

__device__ __forceinline__ void lds_kth_256(const uint32_t* keys, int cnt, uint32_t want,
                                            uint32_t* hist, uint32_t* suf, uint32_t* wsum,
                                            uint32_t* sh_T, uint32_t* sh_need,
                                            uint32_t* out_T, uint32_t* out_need) {
    const int t = (int)threadIdx.x;
    uint32_t fixed = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int i = t; i < cnt; i += kThreads) {
            const uint32_t k = keys[i];
            if (k != 0u && (k & mask) == (fixed & mask))
                atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        bin_suffix_256(hist, suf, wsum);
        if (t == 0) { *sh_T = fixed; *sh_need = want - suf[0]; }
        __syncthreads();
        const uint32_t after = (t + 1 < kBins) ? suf[t + 1] : 0u;
        if (suf[t] >= want && after < want) {
            *sh_T    = fixed | ((uint32_t)t << shift);
            *sh_need = want - after;
        }
        __syncthreads();
        const bool every = (shift == 24 && suf[0] <= want);
        fixed = every ? 0u : *sh_T;
        want  = every ? 0u : *sh_need;
        if (every) break;
    }
    *out_T = fixed;
    *out_need = want;
}

__device__ __forceinline__ void bitonic_sort_pairs(uint32_t* keys, uint32_t* blks, int N) {
    const int t = (int)threadIdx.x;
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < N; i += kThreads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const uint32_t bi = blks[i], bx = blks[ixj];
                    const bool swap_it = asc ? (bi > bx) : (bi < bx);
                    if (swap_it) {
                        blks[i] = bx; blks[ixj] = bi;
                        const uint32_t ki = keys[i];
                        keys[i] = keys[ixj]; keys[ixj] = ki;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ========================================================================= 1. qsa_win_cu

template <class CH>
__global__ __launch_bounds__(64) void qsa_win_cu_kernel(
    const int32_t* __restrict__ cu, const int32_t* __restrict__ meta,
    int32_t* __restrict__ wcu, int nseq) {
    if (CH::on) r4d_chain_wait();
    const int w0  = meta[0];
    const int win = meta[1];
    for (int i = (int)threadIdx.x; i <= nseq; i += 64) {
        int v = cu[i] - w0;
        if (v < 0) v = 0;
        if (v > win) v = win;
        wcu[i] = v;
    }
    if (CH::on) r4d_chain_done();
}

// ========================================================================= 2. qsa_l2_build

template <class CH>
__global__ __launch_bounds__(kThreads) void qsa_l2_build_kernel(
    const uint16_t* __restrict__ bk,
    const int32_t* __restrict__ bt,
    const int32_t* __restrict__ nc,
    uint16_t* __restrict__ l2_mid,
    uint16_t* __restrict__ l2_rad,
    int n, int group, int nb, int nb2, int bk_ld, int mid_ld, int rad_ld) {
    if (CH::on) r4d_chain_wait();

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wave = (int)threadIdx.x >> 5;
    const int sb   = (int)blockIdx.x * kWaves + wave;
    if (sb < nb2) {
        const int nlive = nc[0] < nb ? nc[0] : nb;
        const int b0 = sb * group;
        const int b1 = (b0 + group) < nlive ? (b0 + group) : nlive;
        const int vpl = n / kWave;  // 4 for n=128
        float kmin[8], kmax[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { kmin[j] = 1e30f; kmax[j] = -1e30f; }
        int any = 0;
        for (int b = b0; b < b1; ++b) {
            const int pg = bt[b];
            if (pg < 0) continue;
            any = 1;
            const uint16_t* kp = bk + (size_t)pg * bk_ld + lane * vpl;
            if (vpl == 4) {
                const uint2 v = *(const uint2*)kp;
                float f[4];
                f[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
                f[1] = __uint_as_float(v.x & 0xFFFF0000u);
                f[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
                f[3] = __uint_as_float(v.y & 0xFFFF0000u);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    kmin[j] = fminf(kmin[j], f[j]);
                    kmax[j] = fmaxf(kmax[j], f[j]);
                }
            } else {
                for (int j = 0; j < vpl; ++j) {
                    const float fv = bf2f(kp[j]);
                    kmin[j] = fminf(kmin[j], fv);
                    kmax[j] = fmaxf(kmax[j], fv);
                }
            }
        }
        uint16_t* mp = l2_mid + (size_t)sb * mid_ld + lane * vpl;
        uint16_t* rp = l2_rad + (size_t)sb * rad_ld + lane * vpl;
        if (!any) {
            const uint16_t neg1 = h_f2bf_rne(-1.0f);
            for (int j = 0; j < vpl; ++j) { mp[j] = 0u; rp[j] = neg1; }
        } else {
            for (int j = 0; j < vpl; ++j) {
                const float mid = 0.5f * (kmax[j] + kmin[j]);
                const uint16_t mb = h_f2bf_rne(mid);
                const float mf = bf2f(mb);
                const float rad = fmaxf(fabsf(kmax[j] - mf), fabsf(kmin[j] - mf));
                mp[j] = mb;
                rp[j] = h_f2bf_ceil_nonneg(rad);
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// ========================================================================= 3. qsa_l2_score (WMMA)

constexpr int kMxWaves = 4;
constexpr int kMxQ     = 16;
constexpr int kMxKS    = 8;

__device__ __forceinline__ v8bf abs_v8bf(v8bf a) {
    v8bf r;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned short u = __builtin_bit_cast(unsigned short, a[i]);
        u &= 0x7FFFu;
        r[i] = __builtin_bit_cast(__bf16, u);
    }
    return r;
}

template <int HEADS, class CH>
__global__ __launch_bounds__(kMxWaves * kWave) void qsa_l2_score_mx_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ l2_mid,
    const unsigned short* __restrict__ l2_rad,
    const int32_t* __restrict__ nc,
    float* __restrict__ out,
    int M, int nb2, int group, int tpw, int q_ld, int mid_ld, int rad_ld, int out_ld) {
    if (CH::on) r4d_chain_wait();

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wave = (int)threadIdx.x >> 5;
    const int half = lane >> 4, col = lane & 15;
    const int m0   = (int)blockIdx.y * kMxQ;
    const int wb0  = ((int)blockIdx.x * kMxWaves + wave) * tpw * 16;
    const int nsb_raw = (nc[0] + group - 1) / group;
    const int nsb  = nsb_raw < nb2 ? nsb_raw : nb2;

    if (m0 < M && wb0 < nsb) {
        const float inv = rsqrtf((float)(kMxKS * 16));
        v8bf qf[HEADS][kMxKS], qaf[HEADS][kMxKS];
        {
            const int qr = (m0 + col < M) ? (m0 + col) : (M - 1);
            const unsigned short* qp = q + (size_t)qr * q_ld + 4 * half;
#pragma unroll
            for (int h = 0; h < HEADS; ++h)
#pragma unroll
                for (int ks = 0; ks < kMxKS; ++ks) {
                    qf[h][ks]  = fragP(qp + h * kMxKS * 16 + ks * 16);
                    qaf[h][ks] = abs_v8bf(qf[h][ks]);
                }
        }
        const int row  = m0 + col;
        const bool live = row < M;
        const int bend = (wb0 + tpw * 16 < nsb) ? (wb0 + tpw * 16) : nsb;

        for (int b0 = wb0; b0 < bend; b0 += 16) {
            const int sb = (b0 + col < bend) ? (b0 + col) : (bend - 1);
            const unsigned short* mp = l2_mid + (size_t)sb * mid_ld + 4 * half;
            const unsigned short* rp = l2_rad + (size_t)sb * rad_ld + 4 * half;
            const bool is_dead = (b0 + col >= bend) || (bf2f(l2_rad[(size_t)sb * rad_ld]) < 0.0f);
            const unsigned dead_mask = (unsigned)__ballot(is_dead) & 0xFFFFu;

            v8bf mf[kMxKS], rf[kMxKS];
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks) {
                mf[ks] = fragP(mp + ks * 16);
                rf[ks] = fragP(rp + ks * 16);
            }
            v8f acc_m[HEADS], acc_r[HEADS];
#pragma unroll
            for (int h = 0; h < HEADS; ++h)
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc_m[h][e] = 0.0f; acc_r[h][e] = 0.0f; }
#pragma unroll
            for (int ks = 0; ks < kMxKS; ++ks)
#pragma unroll
                for (int h = 0; h < HEADS; ++h) {
                    acc_m[h] = mma(mf[ks], qf[h][ks], acc_m[h]);
                    acc_r[h] = mma(rf[ks], qaf[h][ks], acc_r[h]);
                }
            if (!live) continue;
            float* op = out + (size_t)row * out_ld + b0 + 8 * half;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = 8 * half + e;
                if (b0 + idx >= bend) break;
                if ((dead_mask >> idx) & 1u) {
                    op[e] = -INFINITY;
                } else {
                    float s = 0.0f;
#pragma unroll
                    for (int h = 0; h < HEADS; ++h) s += fmaxf(acc_m[h][e] + acc_r[h][e], 0.0f);
                    const float ub = s * inv;
                    op[e] = ub + 1e-4f * ub + 1e-5f;
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// ========================================================================= 4. qsa_l2_refine

__device__ __forceinline__ void compact_cands_256(
    uint32_t* cand_k, uint32_t* cand_b, int* io_cnt, int topk,
    uint32_t* hist, uint32_t* suf, uint32_t* wsum, uint32_t* sh_T, uint32_t* sh_need,
    uint32_t* tmp_k, uint32_t* tmp_b, uint32_t* out_T_lb) {
    const int cnt = *io_cnt;
    if (cnt <= topk) { *out_T_lb = 0u; return; }
    const int t = (int)threadIdx.x;
    const int lane = t & (kWave - 1), wave = t >> 5;

    uint32_t T = 0u, need = 0u;
    lds_kth_256(cand_k, cnt, (uint32_t)topk, hist, suf, wsum, sh_T, sh_need, &T, &need);
    if (T == 0u) { *out_T_lb = 0u; return; }

    uint32_t n_hi = 0u, n_eq = 0u;
    for (int i0 = 0; i0 < cnt; i0 += kThreads) {
        const int i = i0 + t;
        const uint32_t k = (i < cnt) ? cand_k[i] : 0u;
        const bool is_hi = (k > T);
        const bool is_eq = (k == T);
        const unsigned long long mh = __ballot(is_hi), me = __ballot(is_eq);
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
        __syncthreads();
        uint32_t bh, th; counts_before_8(wsum, wave, &bh, &th);
        const uint32_t hp = n_hi + bh + (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
        if (is_hi && hp < (uint32_t)kCandCap) { tmp_k[hp] = k; tmp_b[hp] = cand_b[i]; }
        n_hi += th;
        __syncthreads();
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
        __syncthreads();
        uint32_t be, te; counts_before_8(wsum, wave, &be, &te);
        const uint32_t ep = n_eq + be + (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
        if (is_eq && (n_hi + ep) < (uint32_t)kCandCap) {
            const uint32_t slot = (uint32_t)kCandCap - 1u - ep;
            tmp_k[slot] = k; tmp_b[slot] = cand_b[i];
        }
        n_eq += te;
        __syncthreads();
    }
    for (int i = t; i < (int)n_hi; i += kThreads) {
        cand_k[i] = tmp_k[i]; cand_b[i] = tmp_b[i];
    }
    __syncthreads();

    if (need > 0u && n_eq > 0u) {
        const uint32_t take_eq = (need < n_eq) ? need : n_eq;
        if (n_eq > take_eq) {
            for (int i = t; i < (int)n_eq; i += kThreads) {
                const uint32_t src = (uint32_t)kCandCap - 1u - (uint32_t)i;
                cand_k[(int)n_hi + i] = tmp_k[src];
                cand_b[(int)n_hi + i] = tmp_b[src];
            }
            __syncthreads();
            int sort_n = 1;
            while (sort_n < (int)n_eq) sort_n <<= 1;
            if (sort_n <= kMaxTopK) {
                for (int i = t; i < sort_n; i += kThreads) {
                    if (i < (int)n_eq) { tmp_k[i] = cand_k[(int)n_hi + i]; tmp_b[i] = cand_b[(int)n_hi + i]; }
                    else { tmp_k[i] = 0u; tmp_b[i] = 0xFFFFFFFFu; }
                }
                __syncthreads();
                bitonic_sort_pairs(tmp_k, tmp_b, sort_n);
                for (int i = t; i < (int)take_eq; i += kThreads) {
                    cand_k[(int)n_hi + i] = tmp_k[i];
                    cand_b[(int)n_hi + i] = tmp_b[i];
                }
                __syncthreads();
            } else {
                for (int i = t; i < (int)n_eq; i += kThreads)
                    tmp_k[i] = 0xFFFFFFFFu - cand_b[(int)n_hi + i];
                __syncthreads();
                uint32_t bT = 0u, bneed = 0u;
                lds_kth_256(tmp_k, (int)n_eq, take_eq, hist, suf, wsum, sh_T, sh_need, &bT, &bneed);
                uint32_t out_e = 0u;
                for (int i0 = 0; i0 < (int)n_eq; i0 += kThreads) {
                    const int i = i0 + t;
                    const bool keep = (i < (int)n_eq) && (tmp_k[i] >= bT);
                    const unsigned long long mk = __ballot(keep);
                    if (lane == 0) wsum[wave] = (uint32_t)__popcll(mk);
                    __syncthreads();
                    uint32_t bk, tk; counts_before_8(wsum, wave, &bk, &tk);
                    const uint32_t pos = out_e + bk + (uint32_t)__popcll(mk & ((1ull << lane) - 1ull));
                    if (keep && pos < take_eq) tmp_b[pos] = cand_b[(int)n_hi + i];
                    out_e += tk;
                    __syncthreads();
                }
                for (int i = t; i < (int)take_eq; i += kThreads) {
                    cand_k[(int)n_hi + i] = T;
                    cand_b[(int)n_hi + i] = tmp_b[i];
                }
                __syncthreads();
            }
        } else {
            for (int i = t; i < (int)take_eq; i += kThreads) {
                const uint32_t src = (uint32_t)kCandCap - 1u - (uint32_t)i;
                cand_k[(int)n_hi + i] = tmp_k[src];
                cand_b[(int)n_hi + i] = tmp_b[src];
            }
            __syncthreads();
        }
        *io_cnt = (int)(n_hi + take_eq);
    } else {
        *io_cnt = (int)n_hi;
    }
    *out_T_lb = T;
}

template <int HEADS, class CH>
__global__ __launch_bounds__(kThreads) void qsa_l2_refine_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ bk,
    const int32_t* __restrict__ bt_bk,
    const int32_t* __restrict__ bt_at,
    const int32_t* __restrict__ nc,
    const int32_t* __restrict__ pos,
    const float* __restrict__ ub,
    int32_t* __restrict__ sel,
    int32_t* __restrict__ nsel,
    int32_t* __restrict__ seqused,
    int M, int nb, int nb2, int topk, int ratio, int group, int n_sup, int exact,
    int q_ld, int bk_ld, int ub_ld, int o_ld) {
    if (CH::on) r4d_chain_wait();

    __shared__ uint32_t cand_k[kCandCap], cand_b[kCandCap];
    __shared__ uint32_t tmp_k[kCandCap],  tmp_b[kCandCap];
    __shared__ uint32_t hist[kBins], suf[kBins], wsum[kWaves];
    __shared__ uint32_t sb_buf[512];
    __shared__ uint32_t sh_T, sh_need;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & (kWave - 1);
    const int wave = t >> 5;

    if (m < M) {
        const int p = pos ? pos[m] : 0;
        int nlive = nc[0] < nb ? nc[0] : nb;
        const int own = (p + 1) / ratio;
        if (own < nlive) nlive = own;

        int32_t* ou = sel + (size_t)m * o_ld;

        if (nlive <= topk) {
            uint32_t out_n = 0u;
            for (int b0 = 0; b0 < nlive; b0 += kThreads) {
                const int b = b0 + t;
                const int32_t pg_at = (b < nlive) ? bt_at[b] : -1;
                const int32_t pg_bk = (b < nlive) ? bt_bk[b] : -1;
                const bool live = (b < nlive) && (pg_at >= 0) && (pg_bk >= 0);
                const unsigned long long ml = __ballot(live);
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(ml);
                __syncthreads();
                uint32_t bef, tot; counts_before_8(wsum, wave, &bef, &tot);
                const uint32_t slot = out_n + bef + (uint32_t)__popcll(ml & ((1ull << lane) - 1ull));
                if (live && slot < (uint32_t)topk) ou[slot] = pg_at;
                out_n += tot;
                __syncthreads();
            }
            if (t == 0) {
                uint32_t out = out_n;
                const int32_t part = (nlive < nb && (p + 1) % ratio != 0) ? bt_at[nlive] : -1;
                if (part >= 0) ou[out++] = part;
                for (uint32_t i = out; i < (uint32_t)(topk + 1); ++i) ou[i] = -1;
                nsel[m] = (int32_t)out;
                seqused[m] = (out == 0u) ? 0 : (int32_t)((out - 1u) * (uint32_t)ratio + (uint32_t)(p % ratio) + 1u);
            }
        } else {
            constexpr int VPL = 4;
            const float inv = rsqrtf(128.0f);
            float qv[HEADS][VPL];
#pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                const uint16_t* qp = q + (size_t)m * q_ld + (size_t)h * 128 + lane * VPL;
                const uint2 v = *(const uint2*)qp;
                qv[h][0] = __uint_as_float((v.x & 0xFFFFu) << 16);
                qv[h][1] = __uint_as_float(v.x & 0xFFFF0000u);
                qv[h][2] = __uint_as_float((v.y & 0xFFFFu) << 16);
                qv[h][3] = __uint_as_float(v.y & 0xFFFF0000u);
            }

            const int nsb_raw = (nlive + group - 1) / group;
            const int nsb = nsb_raw < nb2 ? nsb_raw : nb2;
            const float* ub_row = ub + (size_t)m * ub_ld;

            uint32_t U_cut = 0u, U_need = 0u;
            bool all_sb = (nsb <= n_sup);
            if (!all_sb) {
                uint32_t fixed = 0u, want = (uint32_t)n_sup;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist[t] = 0u;
                    __syncthreads();
                    const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                    for (int sb = t; sb < nsb; sb += kThreads) {
                        const uint32_t k = h_key_nonneg(ub_row[sb], 0);
                        if (k != 0u && (k & mask) == (fixed & mask))
                            atomicAdd(&hist[(k >> shift) & 255u], 1u);
                    }
                    __syncthreads();
                    bin_suffix_256(hist, suf, wsum);
                    if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
                    __syncthreads();
                    const uint32_t after = (t + 1 < kBins) ? suf[t + 1] : 0u;
                    if (suf[t] >= want && after < want) {
                        sh_T    = fixed | ((uint32_t)t << shift);
                        sh_need = want - after;
                    }
                    __syncthreads();
                    if (shift == 24 && suf[0] <= want) { all_sb = true; break; }
                    fixed = sh_T; want = sh_need;
                }
                if (!all_sb) { U_cut = fixed; U_need = want; }
            }

            int cand_cnt = 0;
            uint32_t T_lb = 0u;

            auto score_sb_batch = [&](int nbatch) {
                const int total_b = nbatch * group;
                for (int idx0 = 0; idx0 < total_b; idx0 += kWaves) {
                    const int idx = idx0 + wave;
                    uint32_t my_k = 0u;
                    int my_b = -1;
                    if (idx < total_b) {
                        const int sb = (int)sb_buf[idx / group];
                        const int b  = sb * group + (idx % group);
                        if (b >= 0 && b < nlive) {
                            const int32_t pg_bk = bt_bk[b];
                            const int32_t pg_at = bt_at[b];
                            if (pg_bk >= 0 && pg_at >= 0) {
                                const uint16_t* kp = bk + (size_t)pg_bk * bk_ld + lane * VPL;
                                const uint2 kv2 = *(const uint2*)kp;
                                float kv[4];
                                kv[0] = __uint_as_float((kv2.x & 0xFFFFu) << 16);
                                kv[1] = __uint_as_float(kv2.x & 0xFFFF0000u);
                                kv[2] = __uint_as_float((kv2.y & 0xFFFFu) << 16);
                                kv[3] = __uint_as_float(kv2.y & 0xFFFF0000u);
                                float s = 0.0f;
#pragma unroll
                                for (int h = 0; h < HEADS; ++h) {
                                    float d = fmaf(qv[h][0], kv[0], fmaf(qv[h][1], kv[1], fmaf(qv[h][2], kv[2], qv[h][3] * kv[3])));
                                    d = r4d_wave_sum(d);
                                    s += fmaxf(d, 0.0f);
                                }
                                my_k = h_key_nonneg(s * inv, pg_at);
                                my_b = b;
                            }
                        }
                    }
                    const bool keep = (lane == 0) && (my_k != 0u) && (my_k >= T_lb);
                    if (lane == 0) wsum[wave] = keep ? 1u : 0u;
                    __syncthreads();
                    uint32_t bef, tot; counts_before_8(wsum, wave, &bef, &tot);
                    if (keep && (cand_cnt + (int)bef) < kCandCap) {
                        cand_k[cand_cnt + (int)bef] = my_k;
                        cand_b[cand_cnt + (int)bef] = (uint32_t)my_b;
                    }
                    cand_cnt += (int)tot;
                    __syncthreads();
                    if (cand_cnt >= kCandCap - kWaves) {
                        compact_cands_256(cand_k, cand_b, &cand_cnt, topk, hist, suf, wsum,
                                          &sh_T, &sh_need, tmp_k, tmp_b, &T_lb);
                    }
                }
            };

            // Pass 1: score top-n_sup super-blocks
            uint32_t eq_seen = 0u;
            int nbatch = 0;
            for (int sb0 = 0; sb0 < nsb; sb0 += kThreads) {
                const int sb = sb0 + t;
                const uint32_t uk = (sb < nsb) ? h_key_nonneg(ub_row[sb], 0) : 0u;
                const bool hi = (sb < nsb) && (uk != 0u) && (all_sb || uk > U_cut);
                const bool eq = (sb < nsb) && !all_sb && (uk == U_cut);
                const unsigned long long me = __ballot(eq);
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
                __syncthreads();
                uint32_t be, te; counts_before_8(wsum, wave, &be, &te);
                const uint32_t er = eq_seen + be + (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
                eq_seen += te;
                const bool take = hi || (eq && er < U_need);
                const unsigned long long mt = __ballot(take);
                if (lane == 0) wsum[wave] = (uint32_t)__popcll(mt);
                __syncthreads();
                uint32_t bt_off, tt; counts_before_8(wsum, wave, &bt_off, &tt);
                const uint32_t slot = (uint32_t)nbatch + bt_off + (uint32_t)__popcll(mt & ((1ull << lane) - 1ull));
                if (take && slot < 512u)
                    sb_buf[slot] = (uint32_t)sb;
                nbatch += (int)tt;
                __syncthreads();
                if (nbatch >= 128 || sb0 + kThreads >= nsb) {
                    if (nbatch > 0) { score_sb_batch(nbatch); nbatch = 0; }
                }
            }
            if (cand_cnt > topk) {
                compact_cands_256(cand_k, cand_b, &cand_cnt, topk, hist, suf, wsum,
                                  &sh_T, &sh_need, tmp_k, tmp_b, &T_lb);
            }

            // Pass 2 (EXACT mode only): scan remaining super-blocks with UB >= f_lb_safe
            if (exact && !all_sb) {
                uint32_t eq_seen2 = 0u;
                nbatch = 0;
                for (int sb0 = 0; sb0 < nsb; sb0 += kThreads) {
                    const float f_lb_safe = (cand_cnt >= topk && T_lb > 0u)
                                                ? fmaxf(0.0f, h_key_to_f32(T_lb) - 1e-4f)
                                                : 0.0f;
                    const int sb = sb0 + t;
                    const float ubf = (sb < nsb) ? ub_row[sb] : -INFINITY;
                    const uint32_t uk = (sb < nsb) ? h_key_nonneg(ubf, 0) : 0u;
                    const bool hi = (sb < nsb) && (uk != 0u) && (uk > U_cut);
                    const bool eq = (sb < nsb) && (uk == U_cut);
                    const unsigned long long me = __ballot(eq);
                    if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
                    __syncthreads();
                    uint32_t be, te; counts_before_8(wsum, wave, &be, &te);
                    const uint32_t er = eq_seen2 + be + (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
                    eq_seen2 += te;
                    const bool already = hi || (eq && er < U_need);
                    const bool survive = (sb < nsb) && !already && (uk != 0u) && (ubf >= f_lb_safe);
                    const unsigned long long ms = __ballot(survive);
                    if (lane == 0) wsum[wave] = (uint32_t)__popcll(ms);
                    __syncthreads();
                    uint32_t bs, ts; counts_before_8(wsum, wave, &bs, &ts);
                    const uint32_t slot = (uint32_t)nbatch + bs + (uint32_t)__popcll(ms & ((1ull << lane) - 1ull));
                    if (survive && slot < 512u)
                        sb_buf[slot] = (uint32_t)sb;
                    nbatch += (int)ts;
                    __syncthreads();
                    if (nbatch >= 128 || sb0 + kThreads >= nsb) {
                        if (nbatch > 0) { score_sb_batch(nbatch); nbatch = 0; }
                    }
                }
                if (cand_cnt > topk) {
                    compact_cands_256(cand_k, cand_b, &cand_cnt, topk, hist, suf, wsum,
                                      &sh_T, &sh_need, tmp_k, tmp_b, &T_lb);
                }
            }

            // Final exact emit matching qsa_select order: above T_lb first (blk asc), then ties (blk asc)
            int sort_n = 1;
            while (sort_n < cand_cnt) sort_n <<= 1;
            if (sort_n > kMaxTopK) sort_n = kMaxTopK;
            for (int i = t; i < sort_n; i += kThreads) {
                if (i < cand_cnt) {
                    const uint32_t k = cand_k[i];
                    const uint32_t b = cand_b[i];
                    const uint32_t sort_key = ((T_lb != 0u && k == T_lb) ? 0x40000000u : 0u) | (b & 0x3FFFFFFFu);
                    tmp_k[i] = k;
                    tmp_b[i] = sort_key;
                } else {
                    tmp_k[i] = 0u;
                    tmp_b[i] = 0xFFFFFFFFu;
                }
            }
            __syncthreads();
            bitonic_sort_pairs(tmp_k, tmp_b, sort_n);

            const int n_emit = (cand_cnt < topk) ? cand_cnt : topk;
            for (int i = t; i < n_emit; i += kThreads) {
                const uint32_t b = tmp_b[i] & 0x3FFFFFFFu;
                ou[i] = bt_at[b];
            }
            __syncthreads();
            if (t == 0) {
                uint32_t out = (uint32_t)n_emit;
                const int32_t part = (nlive < nb && (p + 1) % ratio != 0) ? bt_at[nlive] : -1;
                if (part >= 0) ou[out++] = part;
                for (uint32_t i = out; i < (uint32_t)(topk + 1); ++i) ou[i] = -1;
                nsel[m] = (int32_t)out;
                seqused[m] = (out == 0u) ? 0 : (int32_t)((out - 1u) * (uint32_t)ratio + (uint32_t)(p % ratio) + 1u);
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

}  // namespace

// ========================================================================= ABI entry points

extern "C" int r4d_rad_qsa_win_cu(const RadArgs* a, RadStream stream) {
    const RadTensor* cu   = r4d_opt(a, 0);
    const RadTensor* meta = r4d_opt(a, 1);
    const RadTensor* wcu  = r4d_opt(a, 2);
    if (!cu || !meta || !wcu) return R4D_NO(RAD_E_INVAL);
    const int nseq = (int)cu->shape[0] - 1;
    if (nseq < 1 || meta->shape[0] < 2 || wcu->shape[0] < nseq + 1) return R4D_NO(RAD_E_SHAPE);
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
    return ch ? R4D_EMIT(stream, (qsa_win_cu_kernel<r4dchain>), dim3(1), dim3(64), 0,
                         (const int32_t*)r4d_addr(cu), (const int32_t*)r4d_addr(meta),
                         (int32_t*)r4d_addr(wcu), nseq)
              : R4D_EMIT(stream, (qsa_win_cu_kernel<R4dUnchained>), dim3(1), dim3(64), 0,
                         (const int32_t*)r4d_addr(cu), (const int32_t*)r4d_addr(meta),
                         (int32_t*)r4d_addr(wcu), nseq);
}

extern "C" int r4d_rad_qsa_l2_build(const RadArgs* a, RadStream stream) {
    const RadTensor* bk  = r4d_opt(a, 0);
    const RadTensor* bt  = r4d_opt(a, 1);
    const RadTensor* nc  = r4d_opt(a, 2);
    const RadTensor* mid = r4d_opt(a, 3);
    const RadTensor* rad = r4d_opt(a, 4);
    if (!bk || !bt || !nc || !mid || !rad) return R4D_NO(RAD_E_INVAL);
    const int n     = (int)r4d_geti_or(a, "n", 128);
    const int group = (int)r4d_geti_or(a, "group", 16);
    const int nb    = (int)bt->shape[1];
    const int nb2   = (int)mid->shape[0];
    if (n <= 0 || (n % kWave) != 0 || n > 256 || group < 2 || nb < 1 || nb2 < 1) return R4D_NO(RAD_E_SHAPE);
    const unsigned grid = (unsigned)((nb2 + kWaves - 1) / kWaves);
    long long bk_ld = r4d_row_pitch(bk), mid_ld = r4d_row_pitch(mid), rad_ld = r4d_row_pitch(rad);
    if (bk_ld < 0 || mid_ld < 0 || rad_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (!bk_ld) bk_ld = n;
    if (!mid_ld) mid_ld = n;
    if (!rad_ld) rad_ld = n;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
#define EMIT_B(CH_) \
    R4D_EMIT(stream, (qsa_l2_build_kernel<CH_>), dim3(grid), dim3(kThreads), 0, \
             (const uint16_t*)r4d_addr(bk), (const int32_t*)r4d_addr(bt), (const int32_t*)r4d_addr(nc), \
             (uint16_t*)r4d_addr(mid), (uint16_t*)r4d_addr(rad), \
             n, group, nb, nb2, (int)bk_ld, (int)mid_ld, (int)rad_ld)
    const int rc = ch ? EMIT_B(r4dchain) : EMIT_B(R4dUnchained);
#undef EMIT_B
    return rc;
}

extern "C" int r4d_rad_qsa_l2_score(const RadArgs* a, RadStream stream) {
    const RadTensor* q   = r4d_opt(a, 0);
    const RadTensor* mid = r4d_opt(a, 1);
    const RadTensor* rad = r4d_opt(a, 2);
    const RadTensor* nc  = r4d_opt(a, 3);
    const RadTensor* out = r4d_opt(a, 4);
    if (!q || !mid || !rad || !nc || !out) return R4D_NO(RAD_E_INVAL);
    const int M     = (int)out->shape[0];
    const int nb2   = (int)out->shape[1];
    const int n     = (int)r4d_geti_or(a, "n", 128);
    const int heads = (int)r4d_geti_or(a, "heads", 4);
    const int group = (int)r4d_geti_or(a, "group", 16);
    if (n != 128 || heads != 4 || M < 1 || nb2 < 1 || group < 2) return R4D_NO(RAD_E_UNSUPPORTED);
    const int nmg = (M + kMxQ - 1) / kMxQ;
    const int nbt = (nb2 + 15) / 16;
    int tpw = (int)((long long)nbt * nmg / 4096);
    if (tpw < 4) tpw = 4;
    const int nbg = (nbt + kMxWaves * tpw - 1) / (kMxWaves * tpw);
    long long q_ld = r4d_row_pitch(q), mid_ld = r4d_row_pitch(mid), rad_ld = r4d_row_pitch(rad), out_ld = r4d_row_pitch(out);
    if (q_ld < 0 || mid_ld < 0 || rad_ld < 0 || out_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (!q_ld) q_ld = heads * n;
    if (!mid_ld) mid_ld = n;
    if (!rad_ld) rad_ld = n;
    if (!out_ld) out_ld = nb2;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
#define EMIT_S(CH_) \
    R4D_EMIT(stream, (qsa_l2_score_mx_kernel<4, CH_>), dim3((unsigned)nbg, (unsigned)nmg), dim3(kMxWaves * kWave), 0, \
             (const unsigned short*)r4d_addr(q), (const unsigned short*)r4d_addr(mid), \
             (const unsigned short*)r4d_addr(rad), (const int32_t*)r4d_addr(nc), (float*)r4d_addr(out), \
             M, nb2, group, tpw, (int)q_ld, (int)mid_ld, \
             (int)rad_ld, (int)out_ld)
    const int rc = ch ? EMIT_S(r4dchain) : EMIT_S(R4dUnchained);
#undef EMIT_S
    return rc;
}

extern "C" int r4d_rad_qsa_l2_refine(const RadArgs* a, RadStream stream) {
    const RadTensor* q    = r4d_opt(a, 0);
    const RadTensor* bk   = r4d_opt(a, 1);
    const RadTensor* bt   = r4d_opt(a, 2);
    const RadTensor* atbt = r4d_opt(a, 3);
    const RadTensor* nc   = r4d_opt(a, 4);
    const RadTensor* pos  = r4d_opt(a, 5);
    const RadTensor* ub   = r4d_opt(a, 6);
    const RadTensor* sel  = r4d_opt(a, 7);
    const RadTensor* nsel = r4d_opt(a, 8);
    const RadTensor* sequ = r4d_opt(a, 9);
    if (!q || !bk || !bt || !atbt || !nc || !pos || !ub || !sel || !nsel || !sequ) return R4D_NO(RAD_E_INVAL);
    const int M     = (int)sel->shape[0];
    const int n     = (int)r4d_geti_or(a, "n", 128);
    const int heads = (int)r4d_geti_or(a, "heads", 4);
    const int nb    = (int)bt->shape[1];
    const int nb2   = (int)ub->shape[1];
    const int topk  = (int)r4d_geti_or(a, "topk", 512);
    const int ratio = (int)r4d_geti_or(a, "ratio", 4);
    const int group = (int)r4d_geti_or(a, "group", 16);
    const int n_sup = (int)r4d_geti_or(a, "n_sup", 512);
    const int exact = (int)r4d_geti_or(a, "exact", 1);
    if (n != 128 || heads != 4 || M < 1 || nb < 1 || nb2 < 1 || topk < 1 || topk > kMaxTopK || ratio < 1 || group < 2)
        return R4D_NO(RAD_E_UNSUPPORTED);
    long long q_ld = r4d_row_pitch(q), bk_ld = r4d_row_pitch(bk), ub_ld = r4d_row_pitch(ub), o_ld = r4d_row_pitch(sel);
    if (q_ld < 0 || bk_ld < 0 || ub_ld < 0 || o_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (!q_ld) q_ld = heads * n;
    if (!bk_ld) bk_ld = n;
    if (!ub_ld) ub_ld = nb2;
    if (!o_ld) o_ld = topk + 1;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0;
#define EMIT_R(CH_) \
    R4D_EMIT(stream, (qsa_l2_refine_kernel<4, CH_>), dim3((unsigned)M), dim3(kThreads), 0, \
             (const uint16_t*)r4d_addr(q), (const uint16_t*)r4d_addr(bk), \
             (const int32_t*)r4d_addr(bt), (const int32_t*)r4d_addr(atbt), \
             (const int32_t*)r4d_addr(nc), (const int32_t*)r4d_addr(pos), \
             (const float*)r4d_addr(ub), (int32_t*)r4d_addr(sel), \
             (int32_t*)r4d_addr(nsel), (int32_t*)r4d_addr(sequ), \
             M, nb, nb2, topk, ratio, group, n_sup, exact, \
             (int)q_ld, (int)bk_ld, \
             (int)ub_ld, (int)o_ld)
    const int rc = ch ? EMIT_R(r4dchain) : EMIT_R(R4dUnchained);
#undef EMIT_R
    return rc;
}
