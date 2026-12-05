#include "r4d_moe_cpu_hybrid.h"
#include "r4d_iqr.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

static std::mutex g_ranges_mu;
static R4dHostRanges g_ranges{};

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return (uint16_t)((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Horizontal sum of 16 int32 lanes in a __m512i. */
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

/* Evaluate one tile `rt` of `iqr_u4_tcq16_mad` for `NR` valid rows (NR in 1..3), writing 16 floats
 * per row into `out[m][0..15]` (indexed by tile row r = 15 - q, NOT yet multiplied by row_scale).
 */
template <int NR>
static inline void iqr_u4_mad_tile_nr(const uint8_t* __restrict__ W,
                                      const float* __restrict__ cf,
                                      uint32_t A, uint32_t Bc,
                                      uint32_t nkb, uint32_t rt, uint32_t rp,
                                      uint32_t ash,
                                      const int8_t* const (&xrow)[NR],
                                      const float* const (&xsr)[NR],
                                      float (&out)[NR][16]) {
    const __m512i idx_even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14,
                                               16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd  = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15,
                                               17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i vA       = _mm512_set1_epi32((int)A);
    const __m512i vBc      = _mm512_set1_epi32((int)Bc);
    const __m512i v3F      = _mm512_set1_epi32(0x3F3F3F3F);
    const __m512i vFFFF    = _mm512_set1_epi32(0xFFFF);
    const __m512i v0101    = _mm512_set1_epi32(0x01010101);

    for (int m = 0; m < NR; ++m)
        for (int r = 0; r < 16; ++r)
            out[m][r] = 0.0f;

    const uint8_t* unit_base = W + (size_t)rt * nkb * 1024u;
    const uint8_t* prev_base = W + (size_t)rp * nkb * 1024u;

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const uint64_t* cur64  = (const uint64_t*)(unit_base + (size_t)kb * 1024u);
        const uint64_t* prev64 = (const uint64_t*)(prev_base + (size_t)kb * 1024u);
        if (kb + 1u < nkb) {
            _mm_prefetch((const char*)(unit_base + (size_t)(kb + 1u) * 1024u), _MM_HINT_T0);
            _mm_prefetch((const char*)(unit_base + (size_t)(kb + 1u) * 1024u + 512), _MM_HINT_T0);
        }

        const float fb = cf[kb];
        float s[NR];
        for (int m = 0; m < NR; ++m) s[m] = fb * xsr[m][kb >> ash];

        if constexpr (NR == 1) {
            __m512i acc[16];
            for (int q = 0; q < 16; ++q) acc[q] = _mm512_setzero_si512();
            __m512i vsumx = _mm512_setzero_si512();

            const int8_t* xp = xrow[0] + (size_t)kb * 128u;
            for (uint32_t c = 0; c < 128u; c += 16u) {
                const __m128i xb = _mm_loadu_si128((const __m128i*)(xp + c));
                vsumx = _mm512_add_epi32(vsumx, _mm512_cvtepi8_epi32(xb));
                const __m512i xrep = _mm512_mullo_epi32(_mm512_cvtepu8_epi32(xb), v0101);

                const __m512i c_lo = _mm512_loadu_si512((const __m512i*)(cur64 + c));
                const __m512i c_hi = _mm512_loadu_si512((const __m512i*)(cur64 + c + 8));
                const __m512i w0 = _mm512_permutex2var_epi32(c_lo, idx_even, c_hi);
                const __m512i w1 = _mm512_permutex2var_epi32(c_lo, idx_odd,  c_hi);

                const __m512i p_lo = _mm512_loadu_si512((const __m512i*)(prev64 + c));
                const __m512i p_hi = _mm512_loadu_si512((const __m512i*)(prev64 + c + 8));
                const __m512i wp = _mm512_permutex2var_epi32(p_lo, idx_even, p_hi);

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

            const int32_t bias = 126 * hsum_epi32(vsumx);
            for (int q = 0; q < 16; ++q) {
                const int32_t dot = hsum_epi32(acc[q]) - bias;
                out[0][15 - q] += (float)dot * s[0];
            }
        } else {
            /* NR = 2 or 3: split q into [0..7] and [8..15] so all 8*NR accumulators fit in ZMM
             * registers with zero spills while decoding each state once across all NR rows. */
            __m512i acc_lo[NR][8], acc_hi[NR][8];
            __m512i vsumx[NR];
            for (int m = 0; m < NR; ++m) {
                vsumx[m] = _mm512_setzero_si512();
                for (int q = 0; q < 8; ++q) {
                    acc_lo[m][q] = _mm512_setzero_si512();
                    acc_hi[m][q] = _mm512_setzero_si512();
                }
            }

            /* Pass 1: q = 0..7 (needs cur64 only) */
            for (uint32_t c = 0; c < 128u; c += 16u) {
                __m512i xrep[NR];
                for (int m = 0; m < NR; ++m) {
                    const __m128i xb = _mm_loadu_si128((const __m128i*)(xrow[m] + (size_t)kb * 128u + c));
                    vsumx[m] = _mm512_add_epi32(vsumx[m], _mm512_cvtepi8_epi32(xb));
                    xrep[m] = _mm512_mullo_epi32(_mm512_cvtepu8_epi32(xb), v0101);
                }
                const __m512i c_lo = _mm512_loadu_si512((const __m512i*)(cur64 + c));
                const __m512i c_hi = _mm512_loadu_si512((const __m512i*)(cur64 + c + 8));
                const __m512i w0 = _mm512_permutex2var_epi32(c_lo, idx_even, c_hi);
                const __m512i w1 = _mm512_permutex2var_epi32(c_lo, idx_odd,  c_hi);

                #define DO_QLO(q_, st_expr_) do {                                                  \
                    const __m512i st_ = (st_expr_);                                                \
                    const __m512i h_ = _mm512_and_si512(                                           \
                        _mm512_add_epi32(_mm512_mullo_epi32(st_, vA), vBc), v3F);                  \
                    for (int m_ = 0; m_ < NR; ++m_)                                                \
                        acc_lo[m_][q_] = _mm512_dpbusd_epi32(acc_lo[m_][q_], h_, xrep[m_]);        \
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

            /* Pass 2: q = 8..15 (cur64 is L1-hot, reads prev64) */
            for (uint32_t c = 0; c < 128u; c += 16u) {
                __m512i xrep[NR];
                for (int m = 0; m < NR; ++m) {
                    const __m128i xb = _mm_loadu_si128((const __m128i*)(xrow[m] + (size_t)kb * 128u + c));
                    xrep[m] = _mm512_mullo_epi32(_mm512_cvtepu8_epi32(xb), v0101);
                }
                const __m512i c_lo = _mm512_loadu_si512((const __m512i*)(cur64 + c));
                const __m512i c_hi = _mm512_loadu_si512((const __m512i*)(cur64 + c + 8));
                const __m512i w1 = _mm512_permutex2var_epi32(c_lo, idx_odd, c_hi);

                const __m512i p_lo = _mm512_loadu_si512((const __m512i*)(prev64 + c));
                const __m512i p_hi = _mm512_loadu_si512((const __m512i*)(prev64 + c + 8));
                const __m512i wp = _mm512_permutex2var_epi32(p_lo, idx_even, p_hi);

                #define DO_QHI(q_, st_expr_) do {                                                  \
                    const __m512i st_ = (st_expr_);                                                \
                    const __m512i h_ = _mm512_and_si512(                                           \
                        _mm512_add_epi32(_mm512_mullo_epi32(st_, vA), vBc), v3F);                  \
                    for (int m_ = 0; m_ < NR; ++m_)                                                \
                        acc_hi[m_][q_] = _mm512_dpbusd_epi32(acc_hi[m_][q_], h_, xrep[m_]);        \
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
                const int32_t bias = 126 * hsum_epi32(vsumx[m]);
                for (int q = 0; q < 8; ++q) {
                    out[m][15 - q] += (float)(hsum_epi32(acc_lo[m][q]) - bias) * s[m];
                    out[m][7 - q]  += (float)(hsum_epi32(acc_hi[m][q]) - bias) * s[m];
                }
            }
        }
    }
}

struct WorkerPool {
    std::mutex mu;
    bool started = false;
    int n_threads = 16;
    uint32_t spin_iters = 200000;
    R4dHybridMailbox* mb = nullptr;
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;

    ~WorkerPool() {
        stop.store(true, std::memory_order_release);
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    void worker_loop(int tid) {
        /* Pin to physical core `tid` (on 9950X3D, CPUs 0..15 are the 16 physical cores). */
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(tid % 16, &cs);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

        auto* doorbell = reinterpret_cast<std::atomic<uint32_t>*>(&mb->doorbell);
        auto* done     = reinterpret_cast<std::atomic<uint32_t>*>(&mb->done);
        auto* cursor   = reinterpret_cast<std::atomic<uint32_t>*>(&mb->work_cursor);
        auto* wdone    = reinterpret_cast<std::atomic<uint32_t>*>(&mb->workers_done);

        uint32_t last_seq = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t seq = doorbell->load(std::memory_order_acquire);
            if (seq == last_seq) {
                /* Adaptive spin: hot-spin across active token generation (~5 ms),
                 * then sleep briefly when server is idle so CPU stays at ~0%. */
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
                const uint32_t chunk = (njobs <= 2u) ? 4u : 8u;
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
            } else if (op == R4D_HYBRID_OP_DOWN_W4NL64 && njobs > 0) {
                const uint32_t N_out = mb->N;
                const uint32_t chunk = (njobs <= 2u) ? 32u : 64u;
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

            /* Last worker resets work counters and releases `done = seq` to GPU. */
            const uint32_t finished = wdone->fetch_add(1u, std::memory_order_acq_rel) + 1u;
            if (finished == (uint32_t)n_threads) {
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

void r4d_hybrid_eval_iqr_u4_mad_tiles(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t ty_begin, uint32_t ty_end) {
    const uint32_t rs = job.rs, re = job.re;
    if (re <= rs || ty_begin >= ty_end) return;
    const uint32_t nrows = re - rs;

    const uint8_t* W = reinterpret_cast<const uint8_t*>(job.w_ptr);
    const uint8_t* S = reinterpret_cast<const uint8_t*>(job.s_ptr);
    const uint32_t nkb = job.k / 128u;
    const uint32_t N_out = mb->N;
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

    /* Resolve activation pointers & validity for each sorted row in [rs, re). */
    const int8_t* xrows[R4D_HYBRID_MAX_T];
    const float* xsrs[R4D_HYBRID_MAX_T];
    uint8_t ok[R4D_HYBRID_MAX_T];
    for (uint32_t m = 0; m < nrows; ++m) {
        const uint32_t sr = rs + m;
        const int32_t fr = mb->sorted[sr];
        const bool v = a_sorted || fr >= 0;
        ok[m] = v ? 1u : 0u;
        const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : (uint32_t)fr / top_k);
        xrows[m] = mb->aq + (size_t)tk * aq_ld;
        xsrs[m]  = mb->as + (size_t)tk * as_ld;
    }

    uint16_t* Y = const_cast<uint16_t*>(mb->y_buf);

    for (uint32_t ty = ty_begin; ty < ty_end; ++ty) {
        const uint32_t part = ty / ft;
        const uint32_t tin  = ty - part * ft;
        const uint32_t ycol = part * fy + tin * 16u;
        if (tin * 16u >= fc) {
            for (uint32_t m = 0; m < nrows; ++m) {
                std::memset(Y + (size_t)(rs + m) * N_out + ycol, 0, 16u * sizeof(uint16_t));
            }
            continue;
        }
        const uint32_t rt = part * (fc / 16u) + tin;
        const uint32_t rp = (rt % run_tiles == 0u) ? (rt + run_tiles - 1u) : (rt - 1u);
        const uint32_t row0 = rt * 16u;

        /* Process rows in batches of 3, 2, or 1. */
        uint32_t m = 0;
        while (m < nrows) {
            const uint32_t rem = nrows - m;
            if (rem == 1u) {
                const int8_t* xr[1] = { xrows[m] };
                const float*  xs[1] = { xsrs[m] };
                float out[1][16];
                if (ok[m]) {
                    iqr_u4_mad_tile_nr<1>(W, cf, A, Bc, nkb, rt, rp, ash, xr, xs, out);
                    uint16_t* dst = Y + (size_t)(rs + m) * N_out + ycol;
                    for (uint32_t r = 0; r < 16u; ++r)
                        dst[r] = f32_to_bf16_rne(out[0][r] * row_sc[row0 + r]);
                } else {
                    std::memset(Y + (size_t)(rs + m) * N_out + ycol, 0, 16u * sizeof(uint16_t));
                }
                m += 1u;
            } else if (rem == 2u) {
                const int8_t* xr[2] = { xrows[m], xrows[m + 1] };
                const float*  xs[2] = { xsrs[m],  xsrs[m + 1] };
                float out[2][16];
                iqr_u4_mad_tile_nr<2>(W, cf, A, Bc, nkb, rt, rp, ash, xr, xs, out);
                for (uint32_t j = 0; j < 2u; ++j) {
                    uint16_t* dst = Y + (size_t)(rs + m + j) * N_out + ycol;
                    if (ok[m + j]) {
                        for (uint32_t r = 0; r < 16u; ++r)
                            dst[r] = f32_to_bf16_rne(out[j][r] * row_sc[row0 + r]);
                    } else {
                        std::memset(dst, 0, 16u * sizeof(uint16_t));
                    }
                }
                m += 2u;
            } else {
                const int8_t* xr[3] = { xrows[m], xrows[m + 1], xrows[m + 2] };
                const float*  xs[3] = { xsrs[m],  xsrs[m + 1],  xsrs[m + 2] };
                float out[3][16];
                iqr_u4_mad_tile_nr<3>(W, cf, A, Bc, nkb, rt, rp, ash, xr, xs, out);
                for (uint32_t j = 0; j < 3u; ++j) {
                    uint16_t* dst = Y + (size_t)(rs + m + j) * N_out + ycol;
                    if (ok[m + j]) {
                        for (uint32_t r = 0; r < 16u; ++r)
                            dst[r] = f32_to_bf16_rne(out[j][r] * row_sc[row0 + r]);
                    } else {
                        std::memset(dst, 0, 16u * sizeof(uint16_t));
                    }
                }
                m += 3u;
            }
        }
    }
}

void r4d_hybrid_eval_down_w4nl64_rows(const R4dHybridMailbox* mb, const R4dHybridJob& job,
                                      uint32_t row_begin, uint32_t row_end) {
    const uint32_t rs = job.rs, re = job.re;
    if (re <= rs || row_begin >= row_end) return;
    const uint32_t nrows = re - rs;
    const uint32_t N_out = mb->N;
    const uint32_t N_cls = job.n;
    const uint32_t K = job.k;
    const uint32_t nkb = K / 128u;
    const uint32_t nsg = K / 64u;
    const uint32_t ash = mb->ash;
    const uint32_t aq_ld = mb->K;
    const uint32_t as_ld = mb->as_cols;

    const uint8_t* Wp = reinterpret_cast<const uint8_t*>(job.w_ptr);
    const uint16_t* Wsp = reinterpret_cast<const uint16_t*>(job.s_ptr);
    const uint32_t w_ld = job.w_ld;
    const uint32_t ws_ld = job.ws_ld;
    const float* sc_lut = e4m3_subscale_lut();
    uint16_t* Y = const_cast<uint16_t*>(mb->y_buf);

    /* Shifted unsigned w4nl int8 LUT: kW4nlI8[0..7] + 128, -kW4nlI8[0..7] + 128.
     * kW4nlI8 = {6, 17, 29, 42, 58, 74, 95, 116}. */
    const __m128i lut128 = _mm_setr_epi8(
        (char)(128 + 6),  (char)(128 + 17), (char)(128 + 29), (char)(128 + 42),
        (char)(128 + 58), (char)(128 + 74), (char)(128 + 95), (char)(128 + 116),
        (char)(128 - 6),  (char)(128 - 17), (char)(128 - 29), (char)(128 - 42),
        (char)(128 - 58), (char)(128 - 74), (char)(128 - 95), (char)(128 - 116));
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);
    const __m256i v0F = _mm256_set1_epi8(0x0F);
    const __m512i idx_ilv = _mm512_setr_epi32(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    const __m512i v01_u8 = _mm512_set1_epi8(1);

    /* Zero any padding columns past N_cls. */
    const uint32_t r_live_end = std::min(row_end, N_cls);
    if (r_live_end < row_end) {
        for (uint32_t m = 0; m < nrows; ++m) {
            std::memset(Y + (size_t)(rs + m) * N_out + r_live_end, 0,
                        (size_t)(row_end - r_live_end) * sizeof(uint16_t));
        }
    }
    if (row_begin >= r_live_end) return;

    /* Precompute 128 * sum(x) for each (m, 64-K subgroup) once per chunk (max K=2560 => 40 subgroups). */
    constexpr uint32_t kMaxSg = 40u;
    int32_t bias128[R4D_HYBRID_MAX_T][kMaxSg];
    for (uint32_t m = 0; m < nrows; ++m) {
        const int8_t* xp = mb->aq + (size_t)(rs + m) * aq_ld;
        for (uint32_t sg = 0; sg < nsg; ++sg) {
            const __m512i xv = _mm512_loadu_si512((const __m512i*)(xp + (size_t)sg * 64u));
            const __m512i sv = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v01_u8, xv);
            bias128[m][sg] = 128 * hsum_epi32(sv);
        }
    }

    /* Specialize common nrows = 1, 2, 3, 4; fallback batches of 4 for larger runs. */
    auto eval_batch = [&](uint32_t m0, uint32_t nb) {
        const int8_t* xrow[4];
        const float* xsr[4];
        for (uint32_t j = 0; j < nb; ++j) {
            xrow[j] = mb->aq + (size_t)(rs + m0 + j) * aq_ld;
            xsr[j]  = mb->as + (size_t)(rs + m0 + j) * as_ld;
        }
        for (uint32_t n = row_begin; n < r_live_end; ++n) {
            const uint8_t* wr = Wp + (size_t)n * w_ld;
            const uint16_t* wsr = Wsp + (size_t)n * ws_ld;
            if (n + 2u < r_live_end) {
                _mm_prefetch((const char*)(Wp + (size_t)(n + 2u) * w_ld), _MM_HINT_T0);
                _mm_prefetch((const char*)(Wp + (size_t)(n + 2u) * w_ld + 192), _MM_HINT_T0);
            }
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t kb = 0; kb < nkb; ++kb) {
                const uint16_t pws = wsr[kb];
                const float ws0 = sc_lut[pws & 0xFFu];
                const float ws1 = sc_lut[(pws >> 8) & 0xFFu];

                /* Sub-group 0 (64 K elements = 32 packed weight bytes) */
                const __m256i p0 = _mm256_loadu_si256((const __m256i*)(wr + (size_t)kb * 64u));
                const __m256i lo0 = _mm256_and_si256(p0, v0F);
                const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), v0F);
                const __m512i lh0 = _mm512_inserti64x4(_mm512_castsi256_si512(lo0), hi0, 1);
                const __m512i w0  = _mm512_shuffle_epi8(lut_u8, _mm512_permutexvar_epi32(idx_ilv, lh0));

                /* Sub-group 1 (64 K elements = 32 packed weight bytes) */
                const __m256i p1 = _mm256_loadu_si256((const __m256i*)(wr + (size_t)kb * 64u + 32u));
                const __m256i lo1 = _mm256_and_si256(p1, v0F);
                const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(p1, 4), v0F);
                const __m512i lh1 = _mm512_inserti64x4(_mm512_castsi256_si512(lo1), hi1, 1);
                const __m512i w1  = _mm512_shuffle_epi8(lut_u8, _mm512_permutexvar_epi32(idx_ilv, lh1));

                const uint32_t sg0 = kb * 2u;
                const uint32_t as_idx = kb >> ash;
                for (uint32_t j = 0; j < nb; ++j) {
                    const __m512i x0 = _mm512_loadu_si512((const __m512i*)(xrow[j] + (size_t)kb * 128u));
                    const __m512i x1 = _mm512_loadu_si512((const __m512i*)(xrow[j] + (size_t)kb * 128u + 64u));
                    const int32_t d0 = hsum_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, x0))
                                     - bias128[m0 + j][sg0];
                    const int32_t d1 = hsum_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, x1))
                                     - bias128[m0 + j][sg0 + 1u];
                    acc[j] += ((float)d0 * ws0 + (float)d1 * ws1) * xsr[j][as_idx];
                }
            }
            for (uint32_t j = 0; j < nb; ++j) {
                Y[(size_t)(rs + m0 + j) * N_out + n] = f32_to_bf16_rne(acc[j]);
            }
        }
    };

    for (uint32_t m0 = 0; m0 < nrows; m0 += 4u) {
        const uint32_t nb = std::min(4u, nrows - m0);
        eval_batch(m0, nb);
    }
}
