#include "r4d_moe_cpu_hybrid.h"
#include "r4d_iqr.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

static std::mutex g_ranges_mu;
static R4dHostRanges g_ranges{};

static std::mutex g_pairs_mu;
static thread_local R4dHybridDownPair* g_pending_pair = nullptr;
static thread_local bool g_fused_emitted = false;

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return (uint16_t)((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Pre-scaled OCP FP8 E4M3fn LUT: e4m3(b) * kW4G64Scale * kW4nlI8Unit. */
static const float* e4m3_subscale_lut() {
    static float lut[256];
    static bool init = false;
    if (!init) {
        constexpr float kSubScale = (1.0f / 8192.0f) * 0.18965f;
        for (uint32_t b = 0; b < 256u; ++b) {
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const uint32_t ex = (b >> 3) & 0x0Fu;
            const uint32_t man = b & 0x07u;
            float v = 0.0f;
            if (ex == 0u) {
                v = sign * ((float)man * (1.0f / 512.0f));
            } else if (!(ex == 15u && man == 7u)) {
                const int exp = (int)ex - 7;
                const float scale = (exp >= 0) ? (float)(1u << exp) : (1.0f / (float)(1u << (-exp)));
                v = sign * (1.0f + (float)man * 0.125f) * scale;
            }
            lut[b] = v * kSubScale;
        }
        init = true;
    }
    return lut;
}

static inline int32_t hsum_epi32(__m512i v) {
    return _mm512_reduce_add_epi32(v);
}

/* 4-way vectorized horizontal sum: returns {hsum(v0), hsum(v1), hsum(v2), hsum(v3)}.
 * Exact integer addition (bit-identical to 4 independent hsum_epi32 calls). */
static inline __m128i hsum4_epi32(__m512i v0, __m512i v1, __m512i v2, __m512i v3) {
    const __m256i a0 = _mm256_add_epi32(_mm512_castsi512_si256(v0), _mm512_extracti64x4_epi64(v0, 1));
    const __m256i a1 = _mm256_add_epi32(_mm512_castsi512_si256(v1), _mm512_extracti64x4_epi64(v1, 1));
    const __m256i a2 = _mm256_add_epi32(_mm512_castsi512_si256(v2), _mm512_extracti64x4_epi64(v2, 1));
    const __m256i a3 = _mm256_add_epi32(_mm512_castsi512_si256(v3), _mm512_extracti64x4_epi64(v3, 1));

    const __m128i b0 = _mm_add_epi32(_mm256_castsi256_si128(a0), _mm256_extracti128_si256(a0, 1));
    const __m128i b1 = _mm_add_epi32(_mm256_castsi256_si128(a1), _mm256_extracti128_si256(a1, 1));
    const __m128i b2 = _mm_add_epi32(_mm256_castsi256_si128(a2), _mm256_extracti128_si256(a2, 1));
    const __m128i b3 = _mm_add_epi32(_mm256_castsi256_si128(a3), _mm256_extracti128_si256(a3, 1));

    const __m128i t0 = _mm_unpacklo_epi32(b0, b1);
    const __m128i t1 = _mm_unpackhi_epi32(b0, b1);
    const __m128i t2 = _mm_unpacklo_epi32(b2, b3);
    const __m128i t3 = _mm_unpackhi_epi32(b2, b3);

    const __m128i c0 = _mm_unpacklo_epi64(t0, t2);
    const __m128i c1 = _mm_unpackhi_epi64(t0, t2);
    const __m128i c2 = _mm_unpacklo_epi64(t1, t3);
    const __m128i c3 = _mm_unpackhi_epi64(t1, t3);
    return _mm_add_epi32(_mm_add_epi32(c0, c1), _mm_add_epi32(c2, c3));
}

constexpr uint32_t kMaxIqrNkb = 20u; /* K <= 2560 */

static inline void iqr_precompute_one_tok(uint32_t nkb,
                                          const int8_t* __restrict__ xrow,
                                          __m512i (*xrep_out)[8],
                                          int32_t* bias_out) {
    const __m512i shuf_rep = _mm512_broadcast_i32x4(
        _mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12));
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const int8_t* xp = xrow + (size_t)kb * 128u;
        __m512i vsumx = _mm512_setzero_si512();
        for (uint32_t ci = 0; ci < 8u; ++ci) {
            const __m128i xb = _mm_loadu_si128((const __m128i*)(xp + ci * 16u));
            const __m512i x32 = _mm512_cvtepi8_epi32(xb);
            vsumx = _mm512_add_epi32(vsumx, x32);
            xrep_out[kb][ci] = _mm512_shuffle_epi8(x32, shuf_rep);
        }
        bias_out[kb] = 126 * hsum_epi32(vsumx);
    }
}

template <int NR>
static inline void iqr_precompute_x(uint32_t nkb,
                                    const int8_t* const (&xrow)[NR],
                                    __m512i (&xrep_buf)[NR][kMaxIqrNkb][8],
                                    int32_t (&bias_buf)[NR][kMaxIqrNkb]) {
    for (int m = 0; m < NR; ++m) {
        iqr_precompute_one_tok(nkb, xrow[m], xrep_buf[m], bias_buf[m]);
    }
}

static inline void down_precompute_one_row(uint32_t nsg,
                                           const int8_t* __restrict__ xp,
                                           __m512i* xperm_out,
                                           int32_t* bias_out) {
    const __m512i v01_u8 = _mm512_set1_epi8(1);
    const __m512i idx_inv = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (uint32_t sg = 0; sg < nsg; ++sg) {
        const __m512i xv = _mm512_loadu_si512((const __m512i*)(xp + (size_t)sg * 64u));
        const __m512i sv = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v01_u8, xv);
        bias_out[sg] = 128 * hsum_epi32(sv);
        xperm_out[sg] = _mm512_permutexvar_epi32(idx_inv, xv);
    }
}

template <int NR, bool USE_SAVED, bool SAVE_CUR>
static inline void iqr_u4_mad_tile_nr_fast(const uint8_t* __restrict__ W,
                                           const float* __restrict__ cf,
                                           uint32_t A, uint32_t Bc,
                                           uint32_t nkb, uint32_t rt, uint32_t rp,
                                           uint32_t ash,
                                           const float* const (&xsr)[NR],
                                           const __m512i (*const (&xrep_buf)[NR])[8],
                                           const int32_t* const (&bias_buf)[NR],
                                           const uint32_t (*prev_w0)[128],
                                           uint32_t (*save_w0)[128],
                                           float (&out)[NR][16]) {
    const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14,
                                               16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15,
                                               17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i vA       = _mm512_set1_epi32((int)A);
    const __m512i vBc      = _mm512_set1_epi32((int)Bc);
    const __m512i v3F      = _mm512_set1_epi32(0x3F3F3F3F);
    const __m512i vFFFF    = _mm512_set1_epi32(0xFFFF);

    for (int m = 0; m < NR; ++m)
        for (int r = 0; r < 16; ++r)
            out[m][r] = 0.0f;

    const uint8_t* unit_base = W + (size_t)rt * nkb * 1024u;
    const uint8_t* prev_base = USE_SAVED ? nullptr : (W + (size_t)rp * nkb * 1024u);

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const uint64_t* cur64 = (const uint64_t*)(unit_base + (size_t)kb * 1024u);
        const uint64_t* prev64 = USE_SAVED ? nullptr : (const uint64_t*)(prev_base + (size_t)kb * 1024u);
        if (kb + 1u < nkb) {
            const char* nxt = (const char*)(unit_base + (size_t)(kb + 1u) * 1024u);
            _mm_prefetch(nxt,       _MM_HINT_NTA);
            _mm_prefetch(nxt + 256, _MM_HINT_NTA);
            _mm_prefetch(nxt + 512, _MM_HINT_NTA);
            _mm_prefetch(nxt + 768, _MM_HINT_NTA);
            if constexpr (!USE_SAVED) {
                const char* pnxt = (const char*)(prev_base + (size_t)(kb + 1u) * 1024u);
                _mm_prefetch(pnxt,       _MM_HINT_NTA);
                _mm_prefetch(pnxt + 512, _MM_HINT_NTA);
            }
        }

        const float fb = cf[kb];
        float s[NR];
        for (int m = 0; m < NR; ++m) s[m] = fb * xsr[m][kb >> ash];

        if constexpr (NR == 1) {
            __m512i acc[16];
            for (int q = 0; q < 16; ++q) acc[q] = _mm512_setzero_si512();

            for (uint32_t ci = 0; ci < 8u; ++ci) {
                const uint32_t c = ci * 16u;
                const __m512i xrep = xrep_buf[0][kb][ci];

                const __m512i c_lo = _mm512_loadu_si512((const __m512i*)(cur64 + c));
                const __m512i c_hi = _mm512_loadu_si512((const __m512i*)(cur64 + c + 8));
                const __m512i w0 = _mm512_permutex2var_epi32(c_lo, idx_even, c_hi);
                const __m512i w1 = _mm512_permutex2var_epi32(c_lo, idx_odd,  c_hi);

                __m512i wp;
                if constexpr (USE_SAVED) {
                    wp = _mm512_load_si512((const __m512i*)(prev_w0[kb] + c));
                } else {
                    const __m512i p_lo = _mm512_loadu_si512((const __m512i*)(prev64 + c));
                    const __m512i p_hi = _mm512_loadu_si512((const __m512i*)(prev64 + c + 8));
                    wp = _mm512_permutex2var_epi32(p_lo, idx_even, p_hi);
                }
                if constexpr (SAVE_CUR) {
                    _mm512_store_si512((__m512i*)(save_w0[kb] + c), w0);
                }

                #define DO_Q(q_, st_expr_) do {                                                    \
                    const __m512i st_ = (st_expr_);                                                \
                    const __m512i h_ = _mm512_and_si512(                                           \
                        _mm512_add_epi32(_mm512_mullo_epi32(st_, vA), vBc), v3F);                  \
                    acc[q_] = _mm512_dpbusd_epi32(acc[q_], h_, xrep);                              \
                } while (0)

                DO_Q(0,  _mm512_and_si512(w0, vFFFF));
                DO_Q(1,  _mm512_and_si512(_mm512_srli_epi32(w0, 4), vFFFF));
                DO_Q(2,  _mm512_and_si512(_mm512_srli_epi32(w0, 8), vFFFF));
                DO_Q(3,  _mm512_and_si512(_mm512_srli_epi32(w0, 12), vFFFF));
                DO_Q(4,  _mm512_srli_epi32(w0, 16));
                DO_Q(5,  _mm512_and_si512(_mm512_shrdi_epi32(w0, w1, 20), vFFFF));
                DO_Q(6,  _mm512_and_si512(_mm512_shrdi_epi32(w0, w1, 24), vFFFF));
                DO_Q(7,  _mm512_and_si512(_mm512_shrdi_epi32(w0, w1, 28), vFFFF));
                DO_Q(8,  _mm512_and_si512(w1, vFFFF));
                DO_Q(9,  _mm512_and_si512(_mm512_srli_epi32(w1, 4), vFFFF));
                DO_Q(10, _mm512_and_si512(_mm512_srli_epi32(w1, 8), vFFFF));
                DO_Q(11, _mm512_and_si512(_mm512_srli_epi32(w1, 12), vFFFF));
                DO_Q(12, _mm512_srli_epi32(w1, 16));
                DO_Q(13, _mm512_and_si512(_mm512_shrdi_epi32(w1, wp, 20), vFFFF));
                DO_Q(14, _mm512_and_si512(_mm512_shrdi_epi32(w1, wp, 24), vFFFF));
                DO_Q(15, _mm512_and_si512(_mm512_shrdi_epi32(w1, wp, 28), vFFFF));
                #undef DO_Q
            }

            const __m128i vbias = _mm_set1_epi32(bias_buf[0][kb]);
            const __m128 vs = _mm_set1_ps(s[0]);
            for (int qg = 0; qg < 16; qg += 4) {
                const __m128i d4 = _mm_sub_epi32(
                    hsum4_epi32(acc[qg], acc[qg + 1], acc[qg + 2], acc[qg + 3]), vbias);
                const __m128 f4 = _mm_mul_ps(_mm_cvtepi32_ps(d4), vs);
                alignas(16) float tmp[4];
                _mm_store_ps(tmp, f4);
                out[0][15 - (qg + 0)] += tmp[0];
                out[0][15 - (qg + 1)] += tmp[1];
                out[0][15 - (qg + 2)] += tmp[2];
                out[0][15 - (qg + 3)] += tmp[3];
            }
        } else {
            __m512i acc_lo[NR][8], acc_hi[NR][8];
            for (int m = 0; m < NR; ++m) {
                for (int q = 0; q < 8; ++q) {
                    acc_lo[m][q] = _mm512_setzero_si512();
                    acc_hi[m][q] = _mm512_setzero_si512();
                }
            }
            alignas(64) uint32_t cur_w1[128];

            for (uint32_t ci = 0; ci < 8u; ++ci) {
                const uint32_t c = ci * 16u;
                const __m512i c_lo = _mm512_loadu_si512((const __m512i*)(cur64 + c));
                const __m512i c_hi = _mm512_loadu_si512((const __m512i*)(cur64 + c + 8));
                const __m512i w0 = _mm512_permutex2var_epi32(c_lo, idx_even, c_hi);
                const __m512i w1 = _mm512_permutex2var_epi32(c_lo, idx_odd,  c_hi);
                _mm512_store_si512((__m512i*)(cur_w1 + c), w1);
                if constexpr (SAVE_CUR) {
                    _mm512_store_si512((__m512i*)(save_w0[kb] + c), w0);
                }

                #define DO_QLO(q_, st_expr_) do {                                                  \
                    const __m512i st_ = (st_expr_);                                                \
                    const __m512i h_ = _mm512_and_si512(                                           \
                        _mm512_add_epi32(_mm512_mullo_epi32(st_, vA), vBc), v3F);                  \
                    for (int m_ = 0; m_ < NR; ++m_)                                                \
                        acc_lo[m_][q_] = _mm512_dpbusd_epi32(acc_lo[m_][q_], h_, xrep_buf[m_][kb][ci]); \
                } while (0)

                DO_QLO(0, _mm512_and_si512(w0, vFFFF));
                DO_QLO(1, _mm512_and_si512(_mm512_srli_epi32(w0, 4), vFFFF));
                DO_QLO(2, _mm512_and_si512(_mm512_srli_epi32(w0, 8), vFFFF));
                DO_QLO(3, _mm512_and_si512(_mm512_srli_epi32(w0, 12), vFFFF));
                DO_QLO(4, _mm512_srli_epi32(w0, 16));
                DO_QLO(5, _mm512_and_si512(_mm512_shrdi_epi32(w0, w1, 20), vFFFF));
                DO_QLO(6, _mm512_and_si512(_mm512_shrdi_epi32(w0, w1, 24), vFFFF));
                DO_QLO(7, _mm512_and_si512(_mm512_shrdi_epi32(w0, w1, 28), vFFFF));
                #undef DO_QLO
            }

            for (uint32_t ci = 0; ci < 8u; ++ci) {
                const uint32_t c = ci * 16u;
                const __m512i w1 = _mm512_load_si512((const __m512i*)(cur_w1 + c));

                __m512i wp;
                if constexpr (USE_SAVED) {
                    wp = _mm512_load_si512((const __m512i*)(prev_w0[kb] + c));
                } else {
                    const __m512i p_lo = _mm512_loadu_si512((const __m512i*)(prev64 + c));
                    const __m512i p_hi = _mm512_loadu_si512((const __m512i*)(prev64 + c + 8));
                    wp = _mm512_permutex2var_epi32(p_lo, idx_even, p_hi);
                }

                #define DO_QHI(q_, st_expr_) do {                                                  \
                    const __m512i st_ = (st_expr_);                                                \
                    const __m512i h_ = _mm512_and_si512(                                           \
                        _mm512_add_epi32(_mm512_mullo_epi32(st_, vA), vBc), v3F);                  \
                    for (int m_ = 0; m_ < NR; ++m_)                                                \
                        acc_hi[m_][q_] = _mm512_dpbusd_epi32(acc_hi[m_][q_], h_, xrep_buf[m_][kb][ci]); \
                } while (0)

                DO_QHI(0, _mm512_and_si512(w1, vFFFF));
                DO_QHI(1, _mm512_and_si512(_mm512_srli_epi32(w1, 4), vFFFF));
                DO_QHI(2, _mm512_and_si512(_mm512_srli_epi32(w1, 8), vFFFF));
                DO_QHI(3, _mm512_and_si512(_mm512_srli_epi32(w1, 12), vFFFF));
                DO_QHI(4, _mm512_srli_epi32(w1, 16));
                DO_QHI(5, _mm512_and_si512(_mm512_shrdi_epi32(w1, wp, 20), vFFFF));
                DO_QHI(6, _mm512_and_si512(_mm512_shrdi_epi32(w1, wp, 24), vFFFF));
                DO_QHI(7, _mm512_and_si512(_mm512_shrdi_epi32(w1, wp, 28), vFFFF));
                #undef DO_QHI
            }

            for (int m = 0; m < NR; ++m) {
                const __m128i vbias = _mm_set1_epi32(bias_buf[m][kb]);
                const __m128 vs = _mm_set1_ps(s[m]);
                for (int qg = 0; qg < 8; qg += 4) {
                    const __m128i dl = _mm_sub_epi32(
                        hsum4_epi32(acc_lo[m][qg], acc_lo[m][qg + 1], acc_lo[m][qg + 2], acc_lo[m][qg + 3]), vbias);
                    const __m128i dh = _mm_sub_epi32(
                        hsum4_epi32(acc_hi[m][qg], acc_hi[m][qg + 1], acc_hi[m][qg + 2], acc_hi[m][qg + 3]), vbias);
                    alignas(16) float tl[4], th[4];
                    _mm_store_ps(tl, _mm_mul_ps(_mm_cvtepi32_ps(dl), vs));
                    _mm_store_ps(th, _mm_mul_ps(_mm_cvtepi32_ps(dh), vs));
                    for (int k = 0; k < 4; ++k) {
                        out[m][15 - (qg + k)] += tl[k];
                        out[m][7  - (qg + k)] += th[k];
                    }
                }
            }
        }
    }
}

template <int NR>
static inline void eval_iqr_batch_tiles(const uint8_t* W, const float* cf, const float* row_sc,
                                        uint32_t A, uint32_t Bc, uint32_t nkb,
                                        uint32_t N_out, uint32_t fy, uint32_t ft, uint32_t fc,
                                        uint32_t run_tiles, uint32_t ash,
                                        uint32_t rs_base, uint32_t ty_begin, uint32_t ty_end,
                                        const int8_t* const (&xr)[NR],
                                        const float* const (&xs)[NR],
                                        const uint8_t (&ok_b)[NR],
                                        uint16_t* Y,
                                        const __m512i (*const *pre_xrep)[8] = nullptr,
                                        const int32_t* const *pre_bias = nullptr) {
    alignas(64) __m512i local_xrep[NR][kMaxIqrNkb][8];
    int32_t local_bias[NR][kMaxIqrNkb];
    const __m512i (*xrep_buf[NR])[8];
    const int32_t* bias_buf[NR];
    if (pre_xrep && pre_bias) {
        for (int m = 0; m < NR; ++m) {
            xrep_buf[m] = pre_xrep[m];
            bias_buf[m] = pre_bias[m];
        }
    } else {
        iqr_precompute_x<NR>(nkb, xr, local_xrep, local_bias);
        for (int m = 0; m < NR; ++m) {
            xrep_buf[m] = local_xrep[m];
            bias_buf[m] = local_bias[m];
        }
    }

    alignas(64) uint32_t saved_w0[2][kMaxIqrNkb][128];
    uint32_t saved_rt = UINT32_MAX;
    uint32_t cur_buf = 0u;

    for (uint32_t ty = ty_begin; ty < ty_end; ++ty) {
        const uint32_t part = ty / ft;
        const uint32_t tin  = ty - part * ft;
        const uint32_t ycol = part * fy + tin * 16u;
        if (tin * 16u >= fc) {
            for (int j = 0; j < NR; ++j) {
                std::memset(Y + (size_t)(rs_base + (uint32_t)j) * N_out + ycol, 0, 16u * sizeof(uint16_t));
            }
            saved_rt = UINT32_MAX;
            continue;
        }
        const uint32_t rt = part * (fc / 16u) + tin;
        const uint32_t rp = (rt % run_tiles == 0u) ? (rt + run_tiles - 1u) : (rt - 1u);
        const uint32_t row0 = rt * 16u;

        bool any_ok = false;
        for (int j = 0; j < NR; ++j) if (ok_b[j]) any_ok = true;
        if (!any_ok) {
            for (int j = 0; j < NR; ++j)
                std::memset(Y + (size_t)(rs_base + (uint32_t)j) * N_out + ycol, 0, 16u * sizeof(uint16_t));
            saved_rt = UINT32_MAX;
            continue;
        }

        const bool use_saved = (rp == saved_rt);
        const bool next_uses_cur =
            (ty + 1u < ty_end) &&
            (((ty + 1u) / ft) == part) &&
            ((((ty + 1u) - part * ft) * 16u) < fc) &&
            (((rt + 1u) % run_tiles) != 0u);

        const uint32_t (*src_w0)[128] = saved_w0[cur_buf];
        const uint32_t next_buf = (NR == 1) ? cur_buf : (cur_buf ^ 1u);
        uint32_t (*dst_w0)[128] = saved_w0[next_buf];

        float out[NR][16];
        if (use_saved) {
            if (next_uses_cur) {
                iqr_u4_mad_tile_nr_fast<NR, true, true>(
                    W, cf, A, Bc, nkb, rt, rp, ash, xs, xrep_buf, bias_buf, src_w0, dst_w0, out);
            } else {
                iqr_u4_mad_tile_nr_fast<NR, true, false>(
                    W, cf, A, Bc, nkb, rt, rp, ash, xs, xrep_buf, bias_buf, src_w0, nullptr, out);
            }
        } else {
            if (next_uses_cur) {
                iqr_u4_mad_tile_nr_fast<NR, false, true>(
                    W, cf, A, Bc, nkb, rt, rp, ash, xs, xrep_buf, bias_buf, nullptr, dst_w0, out);
            } else {
                iqr_u4_mad_tile_nr_fast<NR, false, false>(
                    W, cf, A, Bc, nkb, rt, rp, ash, xs, xrep_buf, bias_buf, nullptr, nullptr, out);
            }
        }

        if (next_uses_cur) {
            saved_rt = rt;
            cur_buf = next_buf;
        } else {
            saved_rt = UINT32_MAX;
        }

        for (int j = 0; j < NR; ++j) {
            uint16_t* dst = Y + (size_t)(rs_base + (uint32_t)j) * N_out + ycol;
            if (ok_b[j]) {
                for (uint32_t r = 0; r < 16u; ++r)
                    dst[r] = f32_to_bf16_rne(out[j][r] * row_sc[row0 + r]);
            } else {
                std::memset(dst, 0, 16u * sizeof(uint16_t));
            }
        }
    }
}

/* Templated 4-row unrolled w4nl64 down_proj evaluator (bit-exact to scalar reference). */
template <int NB>
static inline void down_w4nl64_eval_batch(const int8_t* __restrict__ aq_base,
                                          const float* __restrict__ as_base,
                                          const uint8_t* __restrict__ Wp,
                                          const uint16_t* __restrict__ Wsp,
                                          const float* __restrict__ sc_lut,
                                          uint32_t src_rs, uint32_t dst_rs, uint32_t m0,
                                          uint32_t row_begin, uint32_t r_live_end,
                                          uint32_t N_out, uint32_t nkb, uint32_t ash,
                                          uint32_t aq_ld, uint32_t as_ld,
                                          uint32_t w_ld, uint32_t ws_ld,
                                          uint16_t* __restrict__ Y,
                                          const __m512i (*pre_xperm)[10] = nullptr,
                                          const int32_t (*pre_bias)[10] = nullptr) {
    constexpr uint32_t kMaxSg = 40u;
    const __m128i lut128 = _mm_setr_epi8(
        (char)(128 + 6),  (char)(128 + 17), (char)(128 + 29), (char)(128 + 42),
        (char)(128 + 58), (char)(128 + 74), (char)(128 + 95), (char)(128 + 116),
        (char)(128 - 6),  (char)(128 - 17), (char)(128 - 29), (char)(128 - 42),
        (char)(128 - 58), (char)(128 - 74), (char)(128 - 95), (char)(128 - 116));
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);
    const __m256i v0F = _mm256_set1_epi8(0x0F);

    const float* xsr[NB];
    alignas(64) __m512i local_xperm[NB][kMaxSg];
    int32_t local_bias[NB][kMaxSg];
    const __m512i* xperm[NB];
    const int32_t* bias128[NB];
    const uint32_t nsg = nkb * 2u;
    if (pre_xperm && pre_bias && nsg <= 10u) {
        for (int j = 0; j < NB; ++j) {
            const uint32_t r = src_rs + m0 + (uint32_t)j;
            xsr[j] = as_base + (size_t)r * as_ld;
            xperm[j] = pre_xperm[r];
            bias128[j] = pre_bias[r];
        }
    } else {
        for (int j = 0; j < NB; ++j) {
            const uint32_t r = src_rs + m0 + (uint32_t)j;
            const int8_t* xp = aq_base + (size_t)r * aq_ld;
            xsr[j] = as_base + (size_t)r * as_ld;
            down_precompute_one_row(nsg, xp, local_xperm[j], local_bias[j]);
            xperm[j] = local_xperm[j];
            bias128[j] = local_bias[j];
        }
    }

    uint32_t n = row_begin;
    for (; n + 4u <= r_live_end; n += 4u) {
        const uint8_t* wr0 = Wp + (size_t)(n + 0u) * w_ld;
        const uint8_t* wr1 = Wp + (size_t)(n + 1u) * w_ld;
        const uint8_t* wr2 = Wp + (size_t)(n + 2u) * w_ld;
        const uint8_t* wr3 = Wp + (size_t)(n + 3u) * w_ld;
        const uint16_t* wsr0 = Wsp + (size_t)(n + 0u) * ws_ld;
        const uint16_t* wsr1 = Wsp + (size_t)(n + 1u) * ws_ld;
        const uint16_t* wsr2 = Wsp + (size_t)(n + 2u) * ws_ld;
        const uint16_t* wsr3 = Wsp + (size_t)(n + 3u) * ws_ld;

        if (n + 6u < r_live_end) {
            _mm_prefetch((const char*)(Wp + (size_t)(n + 4u) * w_ld), _MM_HINT_NTA);
            _mm_prefetch((const char*)(Wp + (size_t)(n + 5u) * w_ld), _MM_HINT_NTA);
            _mm_prefetch((const char*)(Wp + (size_t)(n + 6u) * w_ld), _MM_HINT_NTA);
            _mm_prefetch((const char*)(Wp + (size_t)(n + 7u) * w_ld), _MM_HINT_NTA);
        }

        __m128 vacc[NB];
        for (int j = 0; j < NB; ++j) vacc[j] = _mm_setzero_ps();

        for (uint32_t kb = 0; kb < nkb; ++kb) {
            const uint16_t pws0 = wsr0[kb], pws1 = wsr1[kb], pws2 = wsr2[kb], pws3 = wsr3[kb];
            const __m128 vws0 = _mm_setr_ps(
                sc_lut[pws0 & 0xFFu], sc_lut[pws1 & 0xFFu],
                sc_lut[pws2 & 0xFFu], sc_lut[pws3 & 0xFFu]);
            const __m128 vws1 = _mm_setr_ps(
                sc_lut[(pws0 >> 8) & 0xFFu], sc_lut[(pws1 >> 8) & 0xFFu],
                sc_lut[(pws2 >> 8) & 0xFFu], sc_lut[(pws3 >> 8) & 0xFFu]);

            const size_t off0 = (size_t)kb * 64u;
            const size_t off1 = off0 + 32u;

            #define UNPACK_W(wr_, off_, out_) do {                                                 \
                const __m256i p_ = _mm256_loadu_si256((const __m256i*)((wr_) + (off_)));           \
                const __m256i lo_ = _mm256_and_si256(p_, v0F);                                     \
                const __m256i hi_ = _mm256_and_si256(_mm256_srli_epi16(p_, 4), v0F);               \
                const __m512i lh_ = _mm512_inserti64x4(_mm512_castsi256_si512(lo_), hi_, 1);       \
                (out_) = _mm512_shuffle_epi8(lut_u8, lh_);                                         \
            } while (0)

            __m512i w0_0, w0_1, w0_2, w0_3;
            UNPACK_W(wr0, off0, w0_0);
            UNPACK_W(wr1, off0, w0_1);
            UNPACK_W(wr2, off0, w0_2);
            UNPACK_W(wr3, off0, w0_3);

            __m512i w1_0, w1_1, w1_2, w1_3;
            UNPACK_W(wr0, off1, w1_0);
            UNPACK_W(wr1, off1, w1_1);
            UNPACK_W(wr2, off1, w1_2);
            UNPACK_W(wr3, off1, w1_3);
            #undef UNPACK_W

            const uint32_t sg0 = kb * 2u;
            const uint32_t as_idx = kb >> ash;
            const __m512i zero = _mm512_setzero_si512();
            for (int j = 0; j < NB; ++j) {
                const __m512i x0 = xperm[j][sg0];
                const __m512i x1 = xperm[j][sg0 + 1u];
                const __m128i d0 = _mm_sub_epi32(
                    hsum4_epi32(_mm512_dpbusd_epi32(zero, w0_0, x0),
                                _mm512_dpbusd_epi32(zero, w0_1, x0),
                                _mm512_dpbusd_epi32(zero, w0_2, x0),
                                _mm512_dpbusd_epi32(zero, w0_3, x0)),
                    _mm_set1_epi32(bias128[j][sg0]));
                const __m128i d1 = _mm_sub_epi32(
                    hsum4_epi32(_mm512_dpbusd_epi32(zero, w1_0, x1),
                                _mm512_dpbusd_epi32(zero, w1_1, x1),
                                _mm512_dpbusd_epi32(zero, w1_2, x1),
                                _mm512_dpbusd_epi32(zero, w1_3, x1)),
                    _mm_set1_epi32(bias128[j][sg0 + 1u]));
                const __m128 term = _mm_add_ps(
                    _mm_mul_ps(_mm_cvtepi32_ps(d0), vws0),
                    _mm_mul_ps(_mm_cvtepi32_ps(d1), vws1));
                vacc[j] = _mm_add_ps(vacc[j], _mm_mul_ps(term, _mm_set1_ps(xsr[j][as_idx])));
            }
        }
        for (int j = 0; j < NB; ++j) {
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, vacc[j]);
            uint64_t packed =
                (uint64_t)f32_to_bf16_rne(tmp[0]) |
                ((uint64_t)f32_to_bf16_rne(tmp[1]) << 16) |
                ((uint64_t)f32_to_bf16_rne(tmp[2]) << 32) |
                ((uint64_t)f32_to_bf16_rne(tmp[3]) << 48);
            uint16_t* dst = Y + (size_t)(dst_rs + m0 + (uint32_t)j) * N_out + n;
            std::memcpy(dst, &packed, sizeof(packed));
        }
    }

    for (; n < r_live_end; ++n) {
        const uint8_t* wr = Wp + (size_t)n * w_ld;
        const uint16_t* wsr = Wsp + (size_t)n * ws_ld;
        float acc[NB];
        for (int j = 0; j < NB; ++j) acc[j] = 0.0f;
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            const uint16_t pws = wsr[kb];
            const float ws0 = sc_lut[pws & 0xFFu];
            const float ws1 = sc_lut[(pws >> 8) & 0xFFu];

            const __m256i p0 = _mm256_loadu_si256((const __m256i*)(wr + (size_t)kb * 64u));
            const __m256i lo0 = _mm256_and_si256(p0, v0F);
            const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), v0F);
            const __m512i w0 = _mm512_shuffle_epi8(
                lut_u8, _mm512_inserti64x4(_mm512_castsi256_si512(lo0), hi0, 1));

            const __m256i p1 = _mm256_loadu_si256((const __m256i*)(wr + (size_t)kb * 64u + 32u));
            const __m256i lo1 = _mm256_and_si256(p1, v0F);
            const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), v0F);
            const __m512i w1 = _mm512_shuffle_epi8(
                lut_u8, _mm512_inserti64x4(_mm512_castsi256_si512(lo1), hi1, 1));

            const uint32_t sg0 = kb * 2u;
            const uint32_t as_idx = kb >> ash;
            for (int j = 0; j < NB; ++j) {
                const int32_t d0 = hsum_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, xperm[j][sg0]))
                                 - bias128[j][sg0];
                const int32_t d1 = hsum_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, xperm[j][sg0 + 1u]))
                                 - bias128[j][sg0 + 1u];
                acc[j] += ((float)d0 * ws0 + (float)d1 * ws1) * xsr[j][as_idx];
            }
        }
        for (int j = 0; j < NB; ++j) {
            Y[(size_t)(dst_rs + m0 + (uint32_t)j) * N_out + n] = f32_to_bf16_rne(acc[j]);
        }
    }
}

/* Stage B3: cacheable CPU-private scratch for collaborative njobs < 8 fused mode. */
struct alignas(64) FusedScratch {
    uint16_t gu[R4D_HYBRID_MAX_T * 1280u];             /* 400 KiB */
    int8_t   mid_aq[R4D_HYBRID_MAX_T * 640u];          /* 100 KiB */
    float    mid_as[R4D_HYBRID_MAX_T * 8u];            /* 5 KiB */
    alignas(64) __m512i tok_xrep[16][kMaxIqrNkb][8];   /* 160 KiB */
    alignas(64) int32_t tok_bias[16][kMaxIqrNkb];      /* 1.2 KiB */
    alignas(64) __m512i mid_xperm[R4D_HYBRID_MAX_T][10]; /* 100 KiB */
    alignas(64) int32_t mid_bias128[R4D_HYBRID_MAX_T][10]; /* 6.4 KiB */
};

static void eval_iqr_tiles_pre(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                               uint32_t ty_begin, uint32_t ty_end,
                               uint16_t* dst_y, uint32_t dst_row_base, uint32_t dst_n_out,
                               const __m512i (*tok_xrep)[kMaxIqrNkb][8],
                               const int32_t (*tok_bias)[kMaxIqrNkb]);
static void eval_down_rows_pre(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                               uint32_t row_begin, uint32_t row_end,
                               const int8_t* src_aq, const float* src_as,
                               uint32_t src_row_base, uint32_t src_aq_ld,
                               uint32_t src_as_ld, uint32_t dn_N_out,
                               uint32_t dn_ash_override,
                               const __m512i (*pre_xperm)[10],
                               const int32_t (*pre_bias)[10]);

struct WorkerPool {
    std::mutex mu;
    bool started = false;
    int n_threads = 16;
    uint32_t spin_iters = 200000;
    R4dHybridMailbox* mb = nullptr;
    FusedScratch* scratch = nullptr;
    std::atomic<bool> stop{false};
    alignas(64) std::atomic<uint32_t> wb_work_cursor{0};
    alignas(64) std::atomic<uint32_t> wb_workers_done{0};
    alignas(64) std::atomic<uint32_t> wb_phase1_done{0};
    alignas(64) std::atomic<uint32_t> wb_phase1_gen{0};
    std::vector<std::thread> threads;

    ~WorkerPool() {
        stop.store(true, std::memory_order_release);
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
        delete scratch;
    }

    static inline void cpu_barrier(std::atomic<uint32_t>* cnt, std::atomic<uint32_t>* gen,
                                   uint32_t nt) {
        const uint32_t g = gen->load(std::memory_order_acquire);
        if (cnt->fetch_add(1u, std::memory_order_acq_rel) + 1u == nt) {
            cnt->store(0u, std::memory_order_relaxed);
            gen->store(g + 1u, std::memory_order_release);
        } else {
            while (gen->load(std::memory_order_acquire) == g) {
                _mm_pause();
            }
        }
    }

    void worker_loop(int tid) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(tid % 32, &cs);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

        auto* doorbell = reinterpret_cast<std::atomic<uint32_t>*>(&mb->doorbell);
        auto* done     = reinterpret_cast<std::atomic<uint32_t>*>(&mb->done);
        auto* cursor   = &wb_work_cursor;
        auto* wdone    = &wb_workers_done;
        auto* p1_done  = &wb_phase1_done;
        auto* p1_gen   = &wb_phase1_gen;
        const uint32_t nt = (uint32_t)n_threads;

        uint32_t last_seq = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t seq = doorbell->load(std::memory_order_acquire);
            if (seq == last_seq) {
                uint32_t spins = 0;
                while (seq == last_seq && !stop.load(std::memory_order_relaxed)) {
                    if (spins < spin_iters) {
                        _mm_pause();
                        ++spins;
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                    seq = doorbell->load(std::memory_order_acquire);
                }
                if (stop.load(std::memory_order_relaxed)) break;
            }
            last_seq = seq;

            const uint32_t op = mb->op_kind;
            const uint32_t njobs = mb->n_jobs;
            if (op == R4D_HYBRID_OP_IQR_U4_MAD && njobs > 0) {
                const uint32_t n_tiles = mb->N / 16u;
                if (njobs <= 4u) {
                    const uint32_t total_tiles = njobs * n_tiles;
                    uint32_t cur = ((uint32_t)tid * total_tiles) / nt;
                    const uint32_t end = (((uint32_t)tid + 1u) * total_tiles) / nt;
                    while (cur < end) {
                        const uint32_t j = cur / n_tiles;
                        const uint32_t ty0 = cur - j * n_tiles;
                        const uint32_t job_end = (j + 1u) * n_tiles;
                        const uint32_t take_end = std::min(end, job_end);
                        const uint32_t ty1 = ty0 + (take_end - cur);
                        r4d_hybrid_eval_iqr_u4_mad_tiles(mb, mb->jobs[j], ty0, ty1);
                        cur = take_end;
                    }
                } else {
                    const uint32_t chunk = 16u;
                    const uint32_t chunks_per_job = (n_tiles + chunk - 1u) / chunk;
                    const uint32_t total_units = njobs * chunks_per_job;
                    for (;;) {
                        const uint32_t u = cursor->fetch_add(1u, std::memory_order_relaxed);
                        if (u >= total_units) break;
                        const uint32_t j = u / chunks_per_job;
                        const uint32_t cidx = u - j * chunks_per_job;
                        const uint32_t ty0 = cidx * chunk;
                        const uint32_t ty1 = std::min(ty0 + chunk, n_tiles);
                        r4d_hybrid_eval_iqr_u4_mad_tiles(mb, mb->jobs[j], ty0, ty1);
                    }
                }
            } else if (op == R4D_HYBRID_OP_DOWN_W4NL64 && njobs > 0) {
                const uint32_t N_out = mb->N;
                if (njobs <= 4u && (N_out & 3u) == 0u) {
                    const uint32_t n4 = N_out >> 2;
                    const uint32_t total_r4 = njobs * n4;
                    uint32_t cur = ((uint32_t)tid * total_r4) / nt;
                    const uint32_t end = (((uint32_t)tid + 1u) * total_r4) / nt;
                    while (cur < end) {
                        const uint32_t j = cur / n4;
                        const uint32_t r0 = (cur - j * n4) << 2;
                        const uint32_t job_end = (j + 1u) * n4;
                        const uint32_t take_end = std::min(end, job_end);
                        const uint32_t r1 = r0 + ((take_end - cur) << 2);
                        r4d_hybrid_eval_down_w4nl64_rows(mb, mb->jobs[j], r0, r1);
                        cur = take_end;
                    }
                } else {
                    const uint32_t chunk = 128u;
                    const uint32_t chunks_per_job = (N_out + chunk - 1u) / chunk;
                    const uint32_t total_units = njobs * chunks_per_job;
                    for (;;) {
                        const uint32_t u = cursor->fetch_add(1u, std::memory_order_relaxed);
                        if (u >= total_units) break;
                        const uint32_t j = u / chunks_per_job;
                        const uint32_t cidx = u - j * chunks_per_job;
                        const uint32_t r0 = cidx * chunk;
                        const uint32_t r1 = std::min(r0 + chunk, N_out);
                        r4d_hybrid_eval_down_w4nl64_rows(mb, mb->jobs[j], r0, r1);
                    }
                }
            } else if (op == R4D_HYBRID_OP_FUSED_IQR_DOWN && njobs > 0) {
                const uint32_t gu_N = mb->N;       /* 1280 */
                const uint32_t dn_K = mb->dn_K;    /* 640 */
                const uint32_t dn_N = mb->dn_N;    /* 2560 */
                const uint32_t dn_ash = mb->dn_ash;
                const uint32_t n_tiles = gu_N / 16u;
                const uint32_t mid_as_ld = dn_K / 128u;
                const bool use_tok_pre = false;

                /* Collaborative 3-phase fused pipeline in cacheable CPU-private scratch:
                 *   1) gate_up across all nt threads -> scratch->gu (static for <=4, chunk=40 steal for >4)
                 *   2) SwiGLU + BF16 + FWHT128 + i8g + mid_xperm -> scratch->mid_aq/mid_as/mid_xperm
                 *   3) down across all nt threads -> mb->y_buf (static for <=4, chunk=256 steal for >4) */
                if (njobs <= 4u) {
                    const uint32_t total_tiles = njobs * n_tiles;
                    uint32_t cur = ((uint32_t)tid * total_tiles) / nt;
                    const uint32_t end = (((uint32_t)tid + 1u) * total_tiles) / nt;
                    while (cur < end) {
                        const uint32_t j = cur / n_tiles;
                        const uint32_t ty0 = cur - j * n_tiles;
                        const uint32_t job_end = (j + 1u) * n_tiles;
                        const uint32_t take_end = std::min(end, job_end);
                        const uint32_t ty1 = ty0 + (take_end - cur);
                        eval_iqr_tiles_pre(
                            mb, mb->jobs[j], ty0, ty1,
                            scratch->gu, mb->jobs[j].rs, gu_N,
                            use_tok_pre ? scratch->tok_xrep : nullptr,
                            use_tok_pre ? scratch->tok_bias : nullptr);
                        cur = take_end;
                    }
                } else {
                    const uint32_t chunk = 16u;
                    const uint32_t chunks_per_job = (n_tiles + chunk - 1u) / chunk;
                    const uint32_t total_units = njobs * chunks_per_job;
                    for (;;) {
                        const uint32_t u = cursor->fetch_add(1u, std::memory_order_relaxed);
                        if (u >= total_units) break;
                        const uint32_t j = u / chunks_per_job;
                        const uint32_t cidx = u - j * chunks_per_job;
                        const uint32_t ty0 = cidx * chunk;
                        const uint32_t ty1 = std::min(ty0 + chunk, n_tiles);
                        eval_iqr_tiles_pre(
                            mb, mb->jobs[j], ty0, ty1,
                            scratch->gu, mb->jobs[j].rs, gu_N,
                            use_tok_pre ? scratch->tok_xrep : nullptr,
                            use_tok_pre ? scratch->tok_bias : nullptr);
                    }
                }

                cpu_barrier(p1_done, p1_gen, nt);
                if (tid == 0) cursor->store(0u, std::memory_order_relaxed);

                /* Phase 2: quantize all rows + precompute mid_xperm/mid_bias128 once per row. */
                const uint32_t dn_nsg = dn_K / 64u;
                const bool use_mid_pre = (dn_nsg <= 10u);
                uint32_t row_idx = 0u;
                for (uint32_t j = 0u; j < njobs; ++j) {
                    const uint32_t rs = mb->jobs[j].rs;
                    const uint32_t re = mb->jobs[j].re;
                    for (uint32_t r = rs; r < re; ++r, ++row_idx) {
                        if ((row_idx % nt) == (uint32_t)tid) {
                            int8_t* maq = scratch->mid_aq + (size_t)r * dn_K;
                            r4d_hybrid_swiglu_fwht128_i8g(
                                scratch->gu + (size_t)r * gu_N,
                                maq,
                                scratch->mid_as + (size_t)r * mid_as_ld,
                                dn_K);
                            if (use_mid_pre) {
                                down_precompute_one_row(
                                    dn_nsg, maq,
                                    scratch->mid_xperm[r], scratch->mid_bias128[r]);
                            }
                        }
                    }
                }

                cpu_barrier(p1_done, p1_gen, nt);

                /* Phase 3: down projection across all nt threads directly into mb->y_buf. */
                if (njobs <= 4u) {
                    const uint32_t n4 = dn_N >> 2;
                    const uint32_t total_r4 = njobs * n4;
                    uint32_t cur_d = ((uint32_t)tid * total_r4) / nt;
                    const uint32_t end_d = (((uint32_t)tid + 1u) * total_r4) / nt;
                    while (cur_d < end_d) {
                        const uint32_t j = cur_d / n4;
                        const uint32_t r0 = (cur_d - j * n4) << 2;
                        const uint32_t job_end = (j + 1u) * n4;
                        const uint32_t take_end = std::min(end_d, job_end);
                        const uint32_t r1 = r0 + ((take_end - cur_d) << 2);
                        const R4dHybridJob& jb = mb->jobs[j];
                        R4dHybridJob djb = jb;
                        djb.w_ptr = jb.dn_w_ptr;
                        djb.s_ptr = jb.dn_s_ptr;
                        djb.n     = jb.dn_n;
                        djb.k     = jb.dn_k;
                        djb.fc    = jb.dn_n;
                        djb.w_ld  = jb.dn_w_ld;
                        djb.ws_ld = jb.dn_ws_ld;
                        eval_down_rows_pre(
                            mb, djb, r0, r1,
                            scratch->mid_aq, scratch->mid_as, jb.rs,
                            dn_K, mid_as_ld, dn_N, dn_ash,
                            use_mid_pre ? scratch->mid_xperm : nullptr,
                            use_mid_pre ? scratch->mid_bias128 : nullptr);
                        cur_d = take_end;
                    }
                } else {
                    const uint32_t chunk = 128u;
                    const uint32_t chunks_per_job = (dn_N + chunk - 1u) / chunk;
                    const uint32_t total_units = njobs * chunks_per_job;
                    for (;;) {
                        const uint32_t u = cursor->fetch_add(1u, std::memory_order_relaxed);
                        if (u >= total_units) break;
                        const uint32_t j = u / chunks_per_job;
                        const uint32_t cidx = u - j * chunks_per_job;
                        const uint32_t r0 = cidx * chunk;
                        const uint32_t r1 = std::min(r0 + chunk, dn_N);
                        const R4dHybridJob& jb = mb->jobs[j];
                        R4dHybridJob djb = jb;
                        djb.w_ptr = jb.dn_w_ptr;
                        djb.s_ptr = jb.dn_s_ptr;
                        djb.n     = jb.dn_n;
                        djb.k     = jb.dn_k;
                        djb.fc    = jb.dn_n;
                        djb.w_ld  = jb.dn_w_ld;
                        djb.ws_ld = jb.dn_ws_ld;
                        eval_down_rows_pre(
                            mb, djb, r0, r1,
                            scratch->mid_aq, scratch->mid_as, jb.rs,
                            dn_K, mid_as_ld, dn_N, dn_ash,
                            use_mid_pre ? scratch->mid_xperm : nullptr,
                            use_mid_pre ? scratch->mid_bias128 : nullptr);
                    }
                }
            }

            /* Last worker resets work counters and releases `done = seq` to GPU. */
            const uint32_t finished = wdone->fetch_add(1u, std::memory_order_acq_rel) + 1u;
            if (finished == nt) {
                cursor->store(0u, std::memory_order_relaxed);
                wdone->store(0u, std::memory_order_relaxed);
                done->store(seq, std::memory_order_release);
            }
        }
    }

    void ensure(R4dHybridMailbox* mailbox) {
        std::lock_guard<std::mutex> lk(mu);
        if (started) return;
        mb = mailbox;
        scratch = new FusedScratch();
        if (const char* e = std::getenv("RADIANCE_CPU_HYBRID_THREADS")) {
            int v = std::atoi(e);
            if (v >= 1 && v <= 32) n_threads = v;
        }
        if (const char* e = std::getenv("RADIANCE_CPU_HYBRID_SPIN")) {
            int v = std::atoi(e);
            if (v >= 0) spin_iters = (uint32_t)v;
        }
        (void)e4m3_subscale_lut();
        threads.reserve((size_t)n_threads);
        for (int i = 0; i < n_threads; ++i) {
            threads.emplace_back([this, i] { worker_loop(i); });
        }
        started = true;
    }
};

static WorkerPool g_pool;

}  // namespace

extern "C" void r4d_set_host_pool_ranges(const uint64_t* lo, const uint64_t* hi, int n) {
    std::lock_guard<std::mutex> lk(g_ranges_mu);
    if (!lo || !hi || n <= 0) {
        g_ranges.n = 0;
        return;
    }
    const int cnt = std::min(n, (int)R4D_HYBRID_MAX_RANGES);
    for (int i = 0; i < cnt; ++i) {
        g_ranges.lo[i] = lo[i];
        g_ranges.hi[i] = hi[i];
    }
    g_ranges.n = cnt;
}

R4dHostRanges r4d_get_host_pool_ranges() {
    std::lock_guard<std::mutex> lk(g_ranges_mu);
    return g_ranges;
}

void r4d_hybrid_sync_ranges(R4dHybridMailbox* mb) {
    if (!mb) return;
    const R4dHostRanges hr = r4d_get_host_pool_ranges();
    for (int i = 0; i < hr.n; ++i) {
        mb->host_lo[i] = hr.lo[i];
        mb->host_hi[i] = hr.hi[i];
    }
    mb->n_ranges = (uint32_t)hr.n;
}

void r4d_hybrid_ensure_workers(R4dHybridMailbox* mb) {
    g_pool.ensure(mb);
}

int r4d_hybrid_num_threads() {
    return g_pool.n_threads;
}

R4dHybridDownPair* r4d_hybrid_get_or_create_pair(R4dHybridMailbox* mb, uint64_t gu_key, uint32_t gu_N) {
    if (!mb || !gu_key) return nullptr;
    std::lock_guard<std::mutex> lk(g_pairs_mu);
    const uint32_t n = mb->n_pairs;
    for (uint32_t i = 0; i < n; ++i) {
        if (mb->pairs[i].gu_key == gu_key) return &mb->pairs[i];
    }
    if (n >= R4D_HYBRID_MAX_PAIRS) return nullptr;
    R4dHybridDownPair* p = &mb->pairs[n];
    std::memset(p, 0, sizeof(*p));
    p->gu_key = gu_key;
    p->gu_N = gu_N;
    mb->n_pairs = n + 1u;
    return p;
}

void r4d_hybrid_set_pending_pair(R4dHybridDownPair* pair) {
    g_pending_pair = pair;
}

R4dHybridDownPair* r4d_hybrid_take_pending_pair() {
    R4dHybridDownPair* p = g_pending_pair;
    g_pending_pair = nullptr;
    return p;
}

void r4d_hybrid_set_fused_emitted(bool v) {
    g_fused_emitted = v;
}

bool r4d_hybrid_take_fused_emitted() {
    const bool v = g_fused_emitted;
    g_fused_emitted = false;
    return v;
}

/* Exact match to gated_quant_fp8_body<0, true, true, 1> + r4d_fwht_wave<128> + q8_pack4<true>. */
void r4d_hybrid_swiglu_fwht128_i8g(const uint16_t* gu, int8_t* q, float* s, uint32_t n) {
    const uint32_t nkb = n / 128u;
    alignas(64) float v[128];
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const uint32_t base = kb * 128u;
        for (uint32_t i = 0; i < 128u; ++i) {
            const float g = bf16_to_f32(gu[base + i]);
            const float u = bf16_to_f32(gu[n + base + i]);
            const float a = g / (1.0f + std::exp(-g));
            v[i] = bf16_to_f32(f32_to_bf16_rne(a * u));
        }
        /* Unnormalized 128-point FWHT in exact ascending stride order (h = 1, 2, 4, 8, 16, 32, 64). */
        for (uint32_t h = 1u; h < 128u; h <<= 1) {
            if (h >= 16u) {
                for (uint32_t i = 0u; i < 128u; i += (h << 1)) {
                    for (uint32_t j = 0u; j < h; j += 16u) {
                        const __m512 va = _mm512_load_ps(v + i + j);
                        const __m512 vb = _mm512_load_ps(v + i + j + h);
                        _mm512_store_ps(v + i + j,     _mm512_add_ps(va, vb));
                        _mm512_store_ps(v + i + j + h, _mm512_sub_ps(va, vb));
                    }
                }
            } else {
                for (uint32_t i = 0u; i < 128u; i += (h << 1)) {
                    for (uint32_t j = 0u; j < h; ++j) {
                        const float a = v[i + j];
                        const float b = v[i + j + h];
                        v[i + j]     = a + b;
                        v[i + j + h] = a - b;
                    }
                }
            }
        }
        __m512 vmax = _mm512_setzero_ps();
        const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
        for (uint32_t i = 0u; i < 128u; i += 16u) {
            const __m512 vv = _mm512_load_ps(v + i);
            const __m512 va = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(vv), absmask));
            vmax = _mm512_max_ps(vmax, va);
        }
        const float m = _mm512_reduce_max_ps(vmax);
        const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 1.0f;
        s[kb] = sc;
        const float inv = 1.0f / sc;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512 vlo  = _mm512_set1_ps(-127.0f);
        const __m512 vhi  = _mm512_set1_ps(127.0f);
        for (uint32_t i = 0u; i < 128u; i += 16u) {
            const __m512 vv = _mm512_mul_ps(_mm512_load_ps(v + i), vinv);
            const __m512 vc = _mm512_min_ps(_mm512_max_ps(vv, vlo), vhi);
            const __m512i vi = _mm512_cvt_roundps_epi32(vc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128((__m128i*)(q + base + i), _mm512_cvtepi32_epi8(vi));
        }
    }
}

namespace {
static void eval_iqr_tiles_pre(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                               uint32_t ty_begin, uint32_t ty_end,
                               uint16_t* dst_y, uint32_t dst_row_base,
                               uint32_t dst_n_out,
                               const __m512i (*tok_xrep)[kMaxIqrNkb][8],
                               const int32_t (*tok_bias)[kMaxIqrNkb]) {
    const uint32_t rs = job.rs, re = job.re;
    if (re <= rs || ty_begin >= ty_end) return;
    const uint32_t nrows = re - rs;

    const uint8_t* W = reinterpret_cast<const uint8_t*>(job.w_ptr);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(job.s_ptr);
    const uint32_t nkb = job.k / 128u;
    if (nkb == 0u || nkb > kMaxIqrNkb) return;
    const uint32_t N_out = dst_y ? dst_n_out : mb->N;
    const uint32_t fy = mb->fy;
    const uint32_t ft = fy / 16u;
    const uint32_t fc = job.fc;
    const uint32_t run_tiles = mb->run_tiles;
    const uint32_t ash = mb->ash;
    const uint32_t a_sorted = mb->a_sorted;
    const uint32_t top_k = mb->top_k;
    const uint32_t aq_ld = mb->K;
    const uint32_t as_ld = mb->as_cols;

    constexpr r4d_iqr::Form ff{ r4d_iqr::kTrellisMad, 4, 0, 16, 0, r4d_iqr::kRowF32, 0 };
    const uint32_t* ab = reinterpret_cast<const uint32_t*>(
        W + r4d_iqr::aux_off(ff, (int64_t)job.n, (int64_t)job.k));
    const uint32_t A = ab[0], Bc = ab[1];
    const float* row_sc = reinterpret_cast<const float*>(S);
    const float* cf = reinterpret_cast<const float*>(
        S + r4d_iqr::cf_off(ff, (int64_t)job.n, (int64_t)job.k));

    const int8_t* xrows[R4D_HYBRID_MAX_T];
    const float* xsrs[R4D_HYBRID_MAX_T];
    const __m512i (*xreps[R4D_HYBRID_MAX_T])[8];
    const int32_t* xbiases[R4D_HYBRID_MAX_T];
    uint8_t ok[R4D_HYBRID_MAX_T];
    const bool use_pre = (tok_xrep != nullptr && tok_bias != nullptr && !a_sorted);
    for (uint32_t m = 0; m < nrows; ++m) {
        const uint32_t sr = rs + m;
        const int32_t fr = mb->sorted[sr];
        const bool v = a_sorted || fr >= 0;
        ok[m] = v ? 1u : 0u;
        const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : (uint32_t)fr / top_k);
        xrows[m] = mb->aq + (size_t)tk * aq_ld;
        xsrs[m]  = mb->as + (size_t)tk * as_ld;
        if (use_pre) {
            xreps[m]   = tok_xrep[tk];
            xbiases[m] = tok_bias[tk];
        }
    }

    uint16_t* Y = dst_y ? dst_y : const_cast<uint16_t*>(mb->y_buf);
    const uint32_t out_rs = dst_y ? dst_row_base : rs;

    uint32_t m = 0;
    while (m < nrows) {
        const uint32_t rem = nrows - m;
        if (rem == 1u) {
            const int8_t* xr[1] = { xrows[m] };
            const float*  xs[1] = { xsrs[m] };
            const uint8_t ok_b[1] = { ok[m] };
            eval_iqr_batch_tiles<1>(W, cf, row_sc, A, Bc, nkb, N_out, fy, ft, fc, run_tiles, ash,
                                    out_rs + m, ty_begin, ty_end, xr, xs, ok_b, Y,
                                    use_pre ? &xreps[m] : nullptr,
                                    use_pre ? &xbiases[m] : nullptr);
            m += 1u;
        } else if (rem == 2u) {
            const int8_t* xr[2] = { xrows[m], xrows[m + 1] };
            const float*  xs[2] = { xsrs[m],  xsrs[m + 1] };
            const uint8_t ok_b[2] = { ok[m], ok[m + 1] };
            eval_iqr_batch_tiles<2>(W, cf, row_sc, A, Bc, nkb, N_out, fy, ft, fc, run_tiles, ash,
                                    out_rs + m, ty_begin, ty_end, xr, xs, ok_b, Y,
                                    use_pre ? &xreps[m] : nullptr,
                                    use_pre ? &xbiases[m] : nullptr);
            m += 2u;
        } else {
            const int8_t* xr[3] = { xrows[m], xrows[m + 1], xrows[m + 2] };
            const float*  xs[3] = { xsrs[m],  xsrs[m + 1],  xsrs[m + 2] };
            const uint8_t ok_b[3] = { ok[m], ok[m + 1], ok[m + 2] };
            eval_iqr_batch_tiles<3>(W, cf, row_sc, A, Bc, nkb, N_out, fy, ft, fc, run_tiles, ash,
                                    out_rs + m, ty_begin, ty_end, xr, xs, ok_b, Y,
                                    use_pre ? &xreps[m] : nullptr,
                                    use_pre ? &xbiases[m] : nullptr);
            m += 3u;
        }
    }
}

static void eval_down_rows_pre(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                               uint32_t row_begin, uint32_t row_end,
                               const int8_t* src_aq, const float* src_as,
                               uint32_t src_row_base, uint32_t src_aq_ld,
                               uint32_t src_as_ld, uint32_t dn_N_out,
                               uint32_t dn_ash_override,
                               const __m512i (*pre_xperm)[10],
                               const int32_t (*pre_bias)[10]) {
    const uint32_t rs = job.rs, re = job.re;
    if (re <= rs || row_begin >= row_end) return;
    const uint32_t nrows = re - rs;
    const uint32_t N_out = src_aq ? dn_N_out : mb->N;
    const uint32_t N_cls = job.n;
    const uint32_t K = job.k;
    const uint32_t nkb = K / 128u;
    const uint32_t ash = (dn_ash_override != UINT32_MAX) ? dn_ash_override : mb->ash;
    const uint32_t aq_ld = src_aq ? src_aq_ld : mb->K;
    const uint32_t as_ld = src_aq ? src_as_ld : mb->as_cols;
    const int8_t* aq_base = src_aq ? src_aq : mb->aq;
    const float* as_base  = src_as ? src_as : mb->as;
    const uint32_t s_rs = src_aq ? src_row_base : rs;

    const uint8_t* Wp = reinterpret_cast<const uint8_t*>(job.w_ptr);
    const uint16_t* Wsp = reinterpret_cast<const uint16_t*>(job.s_ptr);
    const uint32_t w_ld = job.w_ld;
    const uint32_t ws_ld = job.ws_ld;
    const float* sc_lut = e4m3_subscale_lut();
    uint16_t* Y = const_cast<uint16_t*>(mb->y_buf);

    const uint32_t r_live_end = std::min(row_end, N_cls);
    if (r_live_end < row_end) {
        for (uint32_t m = 0; m < nrows; ++m) {
            std::memset(Y + (size_t)(rs + m) * N_out + r_live_end, 0,
                        (size_t)(row_end - r_live_end) * sizeof(uint16_t));
        }
    }
    if (row_begin >= r_live_end) return;

    for (uint32_t m0 = 0; m0 < nrows; m0 += 4u) {
        const uint32_t nb = std::min(4u, nrows - m0);
        if (nb == 1u) {
            down_w4nl64_eval_batch<1>(aq_base, as_base, Wp, Wsp, sc_lut, s_rs, rs, m0,
                                      row_begin, r_live_end, N_out, nkb, ash, aq_ld, as_ld,
                                      w_ld, ws_ld, Y, pre_xperm, pre_bias);
        } else if (nb == 2u) {
            down_w4nl64_eval_batch<2>(aq_base, as_base, Wp, Wsp, sc_lut, s_rs, rs, m0,
                                      row_begin, r_live_end, N_out, nkb, ash, aq_ld, as_ld,
                                      w_ld, ws_ld, Y, pre_xperm, pre_bias);
        } else if (nb == 3u) {
            down_w4nl64_eval_batch<3>(aq_base, as_base, Wp, Wsp, sc_lut, s_rs, rs, m0,
                                      row_begin, r_live_end, N_out, nkb, ash, aq_ld, as_ld,
                                      w_ld, ws_ld, Y, pre_xperm, pre_bias);
        } else {
            down_w4nl64_eval_batch<4>(aq_base, as_base, Wp, Wsp, sc_lut, s_rs, rs, m0,
                                      row_begin, r_live_end, N_out, nkb, ash, aq_ld, as_ld,
                                      w_ld, ws_ld, Y, pre_xperm, pre_bias);
        }
    }
}
}  // namespace

void r4d_hybrid_eval_iqr_u4_mad_tiles(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t ty_begin, uint32_t ty_end,
                                      uint16_t* dst_y, uint32_t dst_row_base,
                                      uint32_t dst_n_out) {
    eval_iqr_tiles_pre(mb, job, ty_begin, ty_end, dst_y, dst_row_base, dst_n_out, nullptr, nullptr);
}

void r4d_hybrid_eval_down_w4nl64_rows(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t row_begin, uint32_t row_end,
                                      const int8_t* src_aq, const float* src_as,
                                      uint32_t src_row_base, uint32_t src_aq_ld,
                                      uint32_t src_as_ld, uint32_t dn_N_out,
                                      uint32_t dn_ash_override) {
    eval_down_rows_pre(mb, job, row_begin, row_end, src_aq, src_as, src_row_base, src_aq_ld,
                       src_as_ld, dn_N_out, dn_ash_override, nullptr, nullptr);
}

/* Whole-expert private fused pipeline (gate_up -> SwiGLU+FWHT128+i8g -> down) in L1/L2 stack! */
void r4d_hybrid_eval_fused_iqr_down_job(const R4dHybridMailbox* mb, const R4dHybridJob& job) {
    const uint32_t rs = job.rs, re = job.re;
    if (re <= rs) return;
    const uint32_t nrows = re - rs;
    const uint32_t gu_N = mb->N;      /* <= 1280 */
    const uint32_t dn_K = mb->dn_K;   /* <= 640 */
    const uint32_t dn_N = mb->dn_N;   /* <= 2560 */
    const uint32_t n_tiles = gu_N / 16u;
    const uint32_t mid_as_ld = dn_K / 128u;

    /* Process in chunks of up to 16 rows so stack stays <= 52 KiB (L1/L2 hot). */
    alignas(64) uint16_t gu_loc[16u * 1280u];
    alignas(64) int8_t   mid_aq[16u * 640u];
    alignas(64) float    mid_as[16u * 8u];

    for (uint32_t off = 0; off < nrows; off += 16u) {
        const uint32_t cnt = std::min(16u, nrows - off);
        R4dHybridJob sub = job;
        sub.rs = rs + off;
        sub.re = rs + off + cnt;

        r4d_hybrid_eval_iqr_u4_mad_tiles(mb, sub, 0u, n_tiles, gu_loc, 0u, gu_N);
        for (uint32_t m = 0; m < cnt; ++m) {
            r4d_hybrid_swiglu_fwht128_i8g(
                gu_loc + (size_t)m * gu_N,
                mid_aq + (size_t)m * dn_K,
                mid_as + (size_t)m * mid_as_ld,
                dn_K);
        }
        R4dHybridJob djb = sub;
        djb.w_ptr = job.dn_w_ptr;
        djb.s_ptr = job.dn_s_ptr;
        djb.n     = job.dn_n;
        djb.k     = job.dn_k;
        djb.fc    = job.dn_n;
        djb.w_ld  = job.dn_w_ld;
        djb.ws_ld = job.dn_ws_ld;
        r4d_hybrid_eval_down_w4nl64_rows(
            mb, djb, 0u, dn_N,
            mid_aq, mid_as, 0u, dn_K, mid_as_ld, dn_N, mb->dn_ash);
    }
}
