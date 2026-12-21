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
constexpr int kTreeMaxFullBk  = 17;  // max completed ancestor QSA blocks for T <= 64 (ratio = 4)
constexpr int kTreeMaxKvPages = 18;  // max virtual KV pages per tree node (17 full + 1 partial)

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
    uint64_t* __restrict__ l2_tag,
    int n, int group, int nb, int nb2, int bk_ld, int mid_ld, int rad_ld) {
    if (CH::on) r4d_chain_wait();

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wave = (int)threadIdx.x >> 5;
    const int sb   = (int)blockIdx.x * kWaves + wave;
    if (sb < nb2) {
        const int nlive = nc[0] < nb ? nc[0] : nb;
        const int b0 = sb * group;
        const int b1 = (b0 + group) < nlive ? (b0 + group) : nlive;
        uint64_t tag = 0ULL;
        if (l2_tag && group == 16 && n >= 128 && (b1 - b0) == 16) {
            const int pg_l = (lane < 16) ? bt[b0 + lane] : 0;
            const bool all_ok = ((unsigned)__ballot(lane < 16 && pg_l < 0) & 0xFFFFu) == 0u;
            if (all_ok) {
                uint64_t h = 0ULL;
                if (lane < 16) {
                    const uint64_t hdr = *(const uint64_t*)(bk + (size_t)pg_l * bk_ld + lane * 8);
                    uint64_t z = hdr ^ ((uint64_t)(uint32_t)pg_l * 0x9e3779b97f4a7c15ULL) ^
                                 ((uint64_t)(lane + 1) * 0xbf58476d1ce4e5b9ULL);
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    h = z ^ (z >> 31);
                }
#pragma unroll
                for (int d = 8; d >= 1; d >>= 1) {
                    const uint32_t lo = __shfl_xor((uint32_t)h, d, kWave);
                    const uint32_t hi = __shfl_xor((uint32_t)(h >> 32), d, kWave);
                    h ^= ((uint64_t)hi << 32) | (uint64_t)lo;
                }
                tag = (h == 0ULL) ? 1ULL : h;
            }
        }
        const bool hit = (tag != 0ULL && l2_tag[sb] == tag);
        if (!hit) {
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
                if (l2_tag && lane == 0) l2_tag[sb] = 0ULL;
            } else {
                for (int j = 0; j < vpl; ++j) {
                    const float mid = 0.5f * (kmax[j] + kmin[j]);
                    const uint16_t mb = h_f2bf_rne(mid);
                    const float mf = bf2f(mb);
                    const float rad = fmaxf(fabsf(kmax[j] - mf), fabsf(kmin[j] - mf));
                    mp[j] = mb;
                    rp[j] = h_f2bf_ceil_nonneg(rad);
                }
                if (l2_tag && lane == 0) l2_tag[sb] = tag;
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
    const uint16_t* __restrict__ tree_bk,
    int M, int nb, int nb2, int topk, int ratio, int group, int n_sup, int exact,
    int q_ld, int bk_ld, int ub_ld, int o_ld, int tbk_ld) {
    if (CH::on) r4d_chain_wait();

    __shared__ uint32_t cand_k[kCandCap], cand_b[kCandCap];
    __shared__ uint32_t tmp_k[kCandCap],  tmp_b[kCandCap];
    __shared__ uint32_t hist[kBins], suf[kBins], wsum[kWaves];
    __shared__ uint32_t sb_buf[512];
    __shared__ uint32_t sh_T, sh_need, sh_bin_cnt, sh_stash_cnt;

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & (kWave - 1);
    const int wave = t >> 5;

    if (m < M) {
        const int p = pos ? pos[m] : 0;
        const int b_base = nc[0] < nb ? nc[0] : nb;
        const int own = (p + 1) / ratio;
        const int nlive = own < b_base ? own : b_base;
        int n_anc_full = (tree_bk && own > b_base) ? (own - b_base) : 0;
        if (n_anc_full > kTreeMaxFullBk) n_anc_full = kTreeMaxFullBk;
        const int nlive_tot = nlive + n_anc_full;

        auto resolve_at_pg = [&](int b) -> int32_t {
            if (b < nlive) return bt_at[b];
            if (tree_bk && b >= b_base && (b - b_base) < kTreeMaxKvPages)
                return -(2 + m * kTreeMaxKvPages + (b - b_base));
            return -1;
        };
        auto resolve_part_pg = [&]() -> int32_t {
            if ((p + 1) % ratio == 0) return -1;
            if (tree_bk) {
                return (own >= b_base && (own - b_base) < kTreeMaxKvPages)
                           ? -(2 + m * kTreeMaxKvPages + (own - b_base))
                           : ((own < nb) ? bt_at[own] : -1);
            }
            return (nlive < nb) ? bt_at[nlive] : -1;
        };

        int32_t* ou = sel + (size_t)m * o_ld;

        if (nlive_tot <= topk) {
            uint32_t out_n = 0u;
            for (int b0 = 0; b0 < nlive_tot; b0 += kThreads) {
                const int b = b0 + t;
                int32_t pg_at = -1;
                bool live = false;
                if (b < nlive) {
                    pg_at = bt_at[b];
                    const int32_t pg_bk = bt_bk[b];
                    live = (pg_at >= 0) && (pg_bk >= 0);
                } else if (b < nlive_tot) {
                    pg_at = resolve_at_pg(b);
                    live = (pg_at != -1);
                }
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
                const int32_t part = resolve_part_pg();
                if (part != -1) ou[out++] = part;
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
                uint32_t fixed = 0u, want = (uint32_t)n_sup, prev_bin_cnt = 0xFFFFFFFFu;
                int stash_n = -1;
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist[t] = 0u;
                    const bool do_stash = (stash_n < 0 && prev_bin_cnt <= (uint32_t)kCandCap);
                    if (t == 0) {
                        sh_bin_cnt = 0xFFFFFFFFu;
                        if (do_stash) sh_stash_cnt = 0u;
                    }
                    __syncthreads();
                    const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
                    if (stash_n >= 0) {
                        for (int i = t; i < stash_n; i += kThreads) {
                            const uint32_t k = tmp_k[i];
                            if ((k & mask) == (fixed & mask))
                                atomicAdd(&hist[(k >> shift) & 255u], 1u);
                        }
                    } else {
                        for (int sb = t; sb < nsb; sb += kThreads) {
                            const uint32_t k = h_key_nonneg(ub_row[sb], 0);
                            if (k != 0u && (k & mask) == (fixed & mask)) {
                                atomicAdd(&hist[(k >> shift) & 255u], 1u);
                                if (do_stash) {
                                    const uint32_t ps = atomicAdd(&sh_stash_cnt, 1u);
                                    if (ps < (uint32_t)kCandCap) tmp_k[ps] = k;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (do_stash && sh_stash_cnt <= (uint32_t)kCandCap)
                        stash_n = (int)sh_stash_cnt;
                    bin_suffix_256(hist, suf, wsum);
                    if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
                    __syncthreads();
                    const uint32_t after = (t + 1 < kBins) ? suf[t + 1] : 0u;
                    if (suf[t] >= want && after < want) {
                        sh_T       = fixed | ((uint32_t)t << shift);
                        sh_need    = want - after;
                        sh_bin_cnt = suf[t] - after;
                    }
                    __syncthreads();
                    if (shift == 24 && suf[0] <= want) { all_sb = true; break; }
                    fixed = sh_T; want = sh_need; prev_bin_cnt = sh_bin_cnt;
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
            if (n_anc_full > 0) {
                for (int jb0 = 0; jb0 < n_anc_full; jb0 += kWaves) {
                    const int jb = jb0 + wave;
                    uint32_t my_k = 0u;
                    int my_b = -1;
                    if (jb < n_anc_full) {
                        const uint16_t* kp = tree_bk + (size_t)(m * kTreeMaxFullBk + jb) * tbk_ld + lane * VPL;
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
                        my_k = h_key_nonneg(s * inv, 0);
                        my_b = b_base + jb;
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
                ou[i] = resolve_at_pg((int)b);
            }
            __syncthreads();
            if (t == 0) {
                uint32_t out = (uint32_t)n_emit;
                const int32_t part = resolve_part_pg();
                if (part != -1) ou[out++] = part;
                for (uint32_t i = out; i < (uint32_t)(topk + 1); ++i) ou[i] = -1;
                nsel[m] = (int32_t)out;
                seqused[m] = (out == 0u) ? 0 : (int32_t)((out - 1u) * (uint32_t)ratio + (uint32_t)(p % ratio) + 1u);
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// ========================================================================= 5. qsa_tree_prep

template <int NW>
__device__ __forceinline__ float qtp_block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const int lane = (int)(threadIdx.x & (kWave - 1));
    const int wave = (int)(threadIdx.x >> 5);
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += lds[w];
    return s;
}

template <bool WF32, int RATIO, class CH>
__global__ __launch_bounds__(128) void qsa_tree_prep_kernel(
    const uint16_t* __restrict__ k,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ tpar,
    const uint16_t* __restrict__ state,
    const int32_t* __restrict__ sidx,
    const void* __restrict__ w_norm,
    const uint16_t* __restrict__ kv_full,
    const int32_t* __restrict__ atbt,
    const int32_t* __restrict__ slot_map,
    uint16_t* __restrict__ tree_bk,
    uint16_t* __restrict__ tree_kv,
    const uint16_t* __restrict__ q_in,
    float* __restrict__ score_out,
    int M, int ring, int slots, int rd, int head_dim, int kv_heads,
    float eps, float wadd, float theta, float rdiv,
    int k_ld, int s_slot, int s_row, int nb_at,
    long kv_blk_stride, long kv_hd_stride, int kv_pages, int tbk_ld,
    int q_ld, int score_ld, int score_cols, int b_off,
    const int32_t* __restrict__ cu, int nseq, int sidx_ld, int atbt_ld) {
    if (CH::on) r4d_chain_wait();

    __shared__ int32_t s_anc[64];
    __shared__ float   ym[128];
    __shared__ float   rds[4];
    __shared__ float   rds4[4][4];

    const int m = (int)blockIdx.x;
    const int c = (int)threadIdx.x;
    if (m < M) {
        int s = 0, t0 = 0, t1 = M;
        if (cu && nseq > 1) {
            int lo = 0, hi = nseq;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (cu[mid] <= m) lo = mid;
                else              hi = mid;
            }
            s  = lo;
            t0 = cu[s];
            t1 = cu[s + 1];
        }
        const int qlen = t1 - t0;
        const int p0   = pos[t0];
        const int pm   = pos[m];
        int d = pm - p0;
        if (d < 0) d = 0;
        if (d > 63) d = 63;
        if (c == 0) {
            int cur = m;
            for (int j = d; j >= 0; --j) {
                s_anc[j] = (cur >= t0 && cur < t1) ? cur : t0;
                const int rel = (cur >= t0 && cur < t1) ? tpar[cur] : -1;
                cur = (rel >= 0 && rel < qlen) ? (t0 + rel) : t0;
            }
        }
        __syncthreads();

        const int32_t* atbt_s = atbt + (size_t)s * atbt_ld;
        const int b_base = (p0 + 1) / RATIO;
        const int b_last = pm / RATIO;
        int n_blk = b_last - b_base + 1;
        if (n_blk < 0) n_blk = 0;
        if (n_blk > kTreeMaxKvPages) n_blk = kTreeMaxKvPages;

        const int row_elems = 2 * head_dim;
        const int row_v4    = row_elems / 8;
        for (int jb = 0; jb < n_blk; ++jb) {
            const int b = b_base + jb;
            const int dst_pg = m * kTreeMaxKvPages + jb;
            for (int r = 0; r < RATIO; ++r) {
                const int q_pos = b * RATIO + r;
                int src_pg = -1, src_off = 0;
                if (q_pos < p0) {
                    src_pg  = (b >= 0 && b < nb_at) ? atbt_s[b] : -1;
                    src_off = r;
                } else if (q_pos <= pm) {
                    const int anc = s_anc[q_pos - p0];
                    const int sl  = slot_map[anc];
                    if (sl >= 0) { src_pg = sl / RATIO; src_off = sl % RATIO; }
                }
                for (int kh = 0; kh < kv_heads; ++kh) {
                    int4* dst4 = (int4*)(tree_kv + (size_t)dst_pg * kv_blk_stride +
                                         (size_t)kh * kv_hd_stride + (size_t)r * row_elems);
                    if (src_pg >= 0 && src_pg < kv_pages) {
                        const int4* src4 = (const int4*)(kv_full + (size_t)src_pg * kv_blk_stride +
                                                         (size_t)kh * kv_hd_stride +
                                                         (size_t)src_off * row_elems);
                        for (int i = c; i < row_v4; i += 128) dst4[i] = src4[i];
                    } else {
                        for (int i = c; i < row_v4; i += 128) dst4[i] = make_int4(0, 0, 0, 0);
                    }
                }
            }
        }

        int n_anc_full = (pm + 1) / RATIO - b_base;
        if (n_anc_full < 0) n_anc_full = 0;
        if (n_anc_full > kTreeMaxFullBk) n_anc_full = kTreeMaxFullBk;
        if (n_anc_full > 0) {
            const int si = sidx[s * sidx_ld];
            const float gain = (WF32 ? ((const float*)w_norm)[c]
                                     : bf16_to_f32(((const uint16_t*)w_norm)[c])) + wadd;
            const int half = rd >> 1;
            const int pair = c < half ? c : (c - half);
            const float inv_freq = (c < rd) ? (1.0f / powf(theta, (float)(2 * pair) / (float)rd)) : 0.0f;
            float qf0 = 0.0f, qf1 = 0.0f, qf2 = 0.0f, qf3 = 0.0f;
            if (q_in && score_out) {
                const uint16_t* qm = q_in + (size_t)m * q_ld;
                qf0 = bf16_to_f32(qm[0 * 128 + c]);
                qf1 = bf16_to_f32(qm[1 * 128 + c]);
                qf2 = bf16_to_f32(qm[2 * 128 + c]);
                qf3 = bf16_to_f32(qm[3 * 128 + c]);
            }

            for (int jb = 0; jb < n_anc_full; ++jb) {
                const int first = (b_base + jb) * RATIO;
                float sum = 0.0f;
#pragma unroll
                for (int r = 0; r < RATIO; ++r) {
                    const int q_pos = first + r;
                    const uint16_t* src_p = nullptr;
                    if (q_pos >= p0) {
                        src_p = k + (size_t)s_anc[q_pos - p0] * k_ld;
                    } else if (si >= 0 && si < slots) {
                        src_p = state + (size_t)si * s_slot + (size_t)(q_pos % ring) * s_row;
                    }
                    sum += src_p ? bf16_to_f32(src_p[c]) : 0.0f;
                }
                const float mean    = bf16_to_f32(f32_to_bf16(sum * (1.0f / (float)RATIO)));
                const float ss      = qtp_block_sum<4>(mean * mean, rds);
                const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
                const float normed  = mean * inv_rms * gain;
                ym[c] = normed;
                __syncthreads();

                uint16_t out_h;
                if (c < rd) {
                    const float ang = ((float)first / rdiv) * inv_freq;
                    float sn, cs;
                    sincosf(ang, &sn, &cs);
                    const float x0 = ym[pair];
                    const float x1 = ym[pair + half];
                    const float rv = c < half ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
                    out_h = f32_to_bf16(rv);
                } else {
                    out_h = f32_to_bf16(normed);
                }
                tree_bk[(size_t)(m * kTreeMaxFullBk + jb) * tbk_ld + c] = out_h;
                const int loc_b = (b_base + jb) - b_off;
                if (q_in && score_out && loc_b >= 0 && loc_b < score_cols) {
                    const float bkf = bf16_to_f32(out_h);
                    const float w0 = r4d_wave_sum(qf0 * bkf);
                    const float w1 = r4d_wave_sum(qf1 * bkf);
                    const float w2 = r4d_wave_sum(qf2 * bkf);
                    const float w3 = r4d_wave_sum(qf3 * bkf);
                    const int lane = c & (kWave - 1);
                    const int wave = c >> 5;
                    if (lane == 0) {
                        rds4[0][wave] = w0;
                        rds4[1][wave] = w1;
                        rds4[2][wave] = w2;
                        rds4[3][wave] = w3;
                    }
                    __syncthreads();
                    if (c == 0) {
                        const float d0 = rds4[0][0] + rds4[0][1] + rds4[0][2] + rds4[0][3];
                        const float d1 = rds4[1][0] + rds4[1][1] + rds4[1][2] + rds4[1][3];
                        const float d2 = rds4[2][0] + rds4[2][1] + rds4[2][2] + rds4[2][3];
                        const float d3 = rds4[3][0] + rds4[3][1] + rds4[3][2] + rds4[3][3];
                        score_out[(size_t)m * score_ld + loc_b] =
                            (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) *
                            rsqrtf(128.0f);
                    }
                }
                __syncthreads();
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
    const RadTensor* tag = a->n_t > 5 ? r4d_opt(a, 5) : nullptr;
    if (!bk || !bt || !nc || !mid || !rad) return R4D_NO(RAD_E_INVAL);
    if (tag && tag->data && (tag->dtype != RAD_I64 || !r4d_contig(tag) || r4d_numel(tag) < mid->shape[0]))
        return R4D_NO(RAD_E_SHAPE);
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
    uint64_t* tag_p = (tag && tag->data) ? (uint64_t*)r4d_addr(tag) : nullptr;
#define EMIT_B(CH_) \
    R4D_EMIT(stream, (qsa_l2_build_kernel<CH_>), dim3(grid), dim3(kThreads), 0, \
             (const uint16_t*)r4d_addr(bk), (const int32_t*)r4d_addr(bt), (const int32_t*)r4d_addr(nc), \
             (uint16_t*)r4d_addr(mid), (uint16_t*)r4d_addr(rad), tag_p, \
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
    const RadTensor* tbk  = a->n_t > 10 ? r4d_opt(a, 10) : nullptr;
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
    long long tbk_ld = n;
    const uint16_t* tbk_p = nullptr;
    if (tbk && tbk->data) {
        if (tbk->dtype != RAD_BF16 || r4d_numel(tbk) < (long long)M * kTreeMaxFullBk * n)
            return R4D_NO(RAD_E_SHAPE);
        tbk_ld = r4d_row_pitch(tbk);
        if (tbk_ld < 0) return R4D_NO(RAD_E_STRIDE);
        if (!tbk_ld) tbk_ld = n;
        tbk_p = (const uint16_t*)r4d_addr(tbk);
    }
    long long q_ld = r4d_row_pitch(q), bk_ld = r4d_row_pitch(bk), ub_ld = r4d_row_pitch(ub), o_ld = r4d_row_pitch(sel);
    if (q_ld < 0 || bk_ld < 0 || ub_ld < 0 || o_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (!q_ld) q_ld = heads * n;
    if (!bk_ld) bk_ld = n;
    if (!ub_ld) ub_ld = nb2;
    if (!o_ld) o_ld = topk + 1;
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define EMIT_R(CH_) \
    R4D_EMIT(stream, (qsa_l2_refine_kernel<4, CH_>), dim3((unsigned)M), dim3(kThreads), 0, \
             (const uint16_t*)r4d_addr(q), (const uint16_t*)r4d_addr(bk), \
             (const int32_t*)r4d_addr(bt), (const int32_t*)r4d_addr(atbt), \
             (const int32_t*)r4d_addr(nc), (const int32_t*)r4d_addr(pos), \
             (const float*)r4d_addr(ub), (int32_t*)r4d_addr(sel), \
             (int32_t*)r4d_addr(nsel), (int32_t*)r4d_addr(sequ), tbk_p, \
             M, nb, nb2, topk, ratio, group, n_sup, exact, \
             (int)q_ld, (int)bk_ld, \
             (int)ub_ld, (int)o_ld, (int)tbk_ld)
    const int rc = ch ? EMIT_R(r4dchain) : EMIT_R(R4dUnchained);
#undef EMIT_R
    return rc;
}

extern "C" int r4d_rad_qsa_tree_prep(const RadArgs* a, RadStream stream) {
    const RadTensor* k   = r4d_opt(a, 0);
    const RadTensor* pos = r4d_opt(a, 1);
    const RadTensor* tp  = r4d_opt(a, 2);
    const RadTensor* st  = r4d_opt(a, 3);
    const RadTensor* sx  = r4d_opt(a, 4);
    const RadTensor* wn  = r4d_opt(a, 5);
    const RadTensor* kv  = r4d_opt(a, 6);
    const RadTensor* abt = r4d_opt(a, 7);
    const RadTensor* sm  = r4d_opt(a, 8);
    const RadTensor* tbk = r4d_opt(a, 9);
    const RadTensor* tkv = r4d_opt(a, 10);
    const RadTensor* qt  = a->n_t > 11 ? r4d_opt(a, 11) : nullptr;
    const RadTensor* sc  = a->n_t > 12 ? r4d_opt(a, 12) : nullptr;
    const RadTensor* cut = a->n_t > 13 ? r4d_opt(a, 13) : nullptr;
    if (!k || !pos || !tp || !st || !sx || !wn || !kv || !abt || !sm || !tbk || !tkv)
        return R4D_NO(RAD_E_INVAL);
    const int n        = (int)r4d_geti_or(a, "n", 128);
    const int ratio    = (int)r4d_geti_or(a, "ratio", 4);
    const int ring     = (int)r4d_geti_or(a, "ring", 0);
    const int rd       = (int)r4d_geti_or(a, "rotary_dim", 64);
    const int head_dim = (int)r4d_geti_or(a, "head_dim", 128);
    const int kv_heads = (int)r4d_geti_or(a, "n_head_kv", (int)(kv->rank == 4 ? kv->shape[1] : 0));
    if (n != 128 || (ratio != 4 && ratio != 8) || ring < ratio || rd < 0 || rd > 128 || (rd & 1) != 0 ||
        head_dim <= 0 || (head_dim % 8) != 0 || kv_heads <= 0)
        return R4D_NO(RAD_E_SHAPE);
    const int M = (int)k->shape[0];
    if (M < 1 || M > 64 || k->shape[1] != n) return R4D_NO(RAD_E_SHAPE);
    if (k->dtype != RAD_BF16 || st->dtype != RAD_BF16 || kv->dtype != RAD_BF16 ||
        tbk->dtype != RAD_BF16 || tkv->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (wn->dtype != RAD_F32 && wn->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (pos->dtype != RAD_I32 || tp->dtype != RAD_I32 || sx->dtype != RAD_I32 ||
        abt->dtype != RAD_I32 || sm->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    if (st->rank != 4 || st->shape[1] != 1 || st->shape[2] < ring || st->shape[3] != n)
        return R4D_NO(RAD_E_SHAPE);
    if (kv->rank != 4 || kv->shape[1] != kv_heads || kv->shape[2] != ratio || kv->shape[3] != 2 * head_dim)
        return R4D_NO(RAD_E_SHAPE);
    if (tkv->rank != 4 || tkv->shape[0] < (long long)M * kTreeMaxKvPages ||
        tkv->shape[1] != kv_heads || tkv->shape[2] != ratio || tkv->shape[3] != 2 * head_dim)
        return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(tbk) < (long long)M * kTreeMaxFullBk * n) return R4D_NO(RAD_E_SHAPE);
    if (tkv->stride[0] != kv->stride[0] || tkv->stride[1] != kv->stride[1])
        return R4D_NO(RAD_E_STRIDE);
    const long long kp = r4d_row_pitch(k), tbk_ld = r4d_row_pitch(tbk);
    if (kp < n || tbk_ld < 0) return R4D_NO(RAD_E_STRIDE);
    const uint16_t* q_p = nullptr;
    float* sc_p = nullptr;
    long long q_ld = 4 * n, sc_ld = 0;
    int sc_cols = 0;
    if (qt && qt->data && sc && sc->data) {
        if (qt->dtype != RAD_BF16 || qt->rank != 2 || qt->shape[0] != M || qt->shape[1] != 4 * n)
            return R4D_NO(RAD_E_SHAPE);
        if (sc->dtype != RAD_F32 || sc->rank != 2 || sc->shape[0] != M || sc->shape[1] < 1)
            return R4D_NO(RAD_E_SHAPE);
        q_ld = r4d_row_pitch(qt);
        sc_ld = r4d_row_pitch(sc);
        if (q_ld < 0 || sc_ld < 0) return R4D_NO(RAD_E_STRIDE);
        if (!q_ld) q_ld = 4 * n;
        if (!sc_ld) sc_ld = sc->shape[1];
        sc_cols = (int)sc->shape[1];
        q_p = (const uint16_t*)r4d_p(qt);
        sc_p = (float*)r4d_wp(sc);
    }
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd   = (float)r4d_getf(a, "wadd", 1.0);
    const float theta  = (float)r4d_getf(a, "theta", 10000000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const float rdiv   = rscale != 0.0f ? rscale : 1.0f;
    const long long tp_world = r4d_geti_or(a, "tp_world", 1);
    const long long tp_rank  = r4d_geti_or(a, "tp_rank", 0);
    if ((tp_world != 1 && tp_world != 2) || tp_rank < 0 || tp_rank >= tp_world)
        return R4D_NO(RAD_E_INVAL);
    int nseq = 1;
    const int32_t* cu_p = nullptr;
    if (cut && cut->data) {
        if (cut->dtype != RAD_I32 || cut->rank != 1 || cut->shape[0] < 2)
            return R4D_NO(RAD_E_SHAPE);
        nseq = (int)cut->shape[0] - 1;
        if (nseq > 1) cu_p = (const int32_t*)r4d_p(cut);
    }
    if (r4d_numel(sx) < nseq || abt->shape[0] < nseq) return R4D_NO(RAD_E_SHAPE);
    const long long sidx_p = (sx->rank >= 2) ? r4d_row_pitch(sx) : 1;
    const long long abt_p  = r4d_row_pitch(abt);
    if (sidx_p < 0 || abt_p < 0) return R4D_NO(RAD_E_STRIDE);
    const int sidx_ld = (int)(sidx_p > 0 ? sidx_p : 1);
    const int abt_ld  = (int)(abt_p > 0 ? abt_p : abt->shape[1]);
    const int b_off    = (tp_world == 2 && tp_rank == 1) ? sc_cols : 0;
    const bool wf32    = (wn->dtype == RAD_F32);
    const bool ch      = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define EMIT_TP(WF_, RAT_, CH_) \
    R4D_EMIT(stream, (qsa_tree_prep_kernel<WF_, RAT_, CH_>), dim3((unsigned)M), dim3(128), 0, \
             (const uint16_t*)r4d_p(k), (const int32_t*)r4d_p(pos), (const int32_t*)r4d_p(tp), \
             (const uint16_t*)r4d_p(st), (const int32_t*)r4d_p(sx), r4d_p(wn), \
             (const uint16_t*)r4d_p(kv), (const int32_t*)r4d_p(abt), (const int32_t*)r4d_p(sm), \
             (uint16_t*)r4d_wp(tbk), (uint16_t*)r4d_wp(tkv), q_p, sc_p, \
             M, ring, (int)st->shape[0], rd, head_dim, kv_heads, eps, wadd, theta, rdiv, \
             (int)kp, (int)st->stride[0], (int)st->stride[2], (int)abt->shape[1], \
             (long)kv->stride[0], (long)kv->stride[1], (int)kv->shape[0], \
             (int)(tbk_ld ? tbk_ld : n), (int)q_ld, (int)sc_ld, sc_cols, b_off, \
             cu_p, nseq, sidx_ld, abt_ld)
#define EMIT_TP_R(WF_, RAT_) (ch ? EMIT_TP(WF_, RAT_, r4dchain) : EMIT_TP(WF_, RAT_, R4dUnchained))
#define EMIT_TP_W(WF_)       (ratio == 8 ? EMIT_TP_R(WF_, 8) : EMIT_TP_R(WF_, 4))
    const int rc = wf32 ? EMIT_TP_W(true) : EMIT_TP_W(false);
#undef EMIT_TP_W
#undef EMIT_TP_R
#undef EMIT_TP
    return rc;
}
