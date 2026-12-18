// r4d_ds41_walk.hip -- DeepSeek-V4.1's DSpark Markov walk over the whole vocabulary, one walk step on
// one rank's vocabulary shard (op dspark_walk_step; specs and row r4d_ds41_walk.inc, operands
// r4d_ds41_walk_shapes.inc).
//
// The DSpark head proposes a block of `steps` tokens; position l's token is
//
//   tok[l] = argmax_v  logits[l][v] + sum_r pred[prev][r] * succ[v][r]       prev = anchor (l = 0), tok[l-1]
//
// over the WHOLE vocabulary (the reference, exllamav3 and vLLM), ties to the lower id. The walk without
// `dspark-walk` (dflash_select over row_topk's candidates) re-ranks only the head's top 32. Under tensor parallelism the
// head's logits are vocabulary-sharded, so each step is a per-rank partial argmax and a cross-rank max:
//
//   dspark_walk_step(step l):  prev = the max of step l-1's gathered keys (the anchor at l = 0); the rank's
//                              block 0 writes it to tokens[s][l-1]; every column j of this rank's shard is
//                              scored and the shard's best key max-ed into keys[s] (pre-zeroed);
//   all_gather(keys)        :  the plugin issues it between steps (world > 1), so step l+1 reads every rank's;
//   dspark_walk_step(steps) :  only the last token's merge (tokens[s][steps-1]).
//
// THE ARITHMETIC, fixed so a host reference reproduces it bit for bit (tests/r4d_emu/test_ds41walk.cpp):
//   acc = 0; for r = 0 .. R-1: acc = fma(pred[prev][r], succ[v][r], acc)   (one thread a token, r ascending)
//   score = logits[l][v] + acc                                            (f32, round to nearest)
// pred / succ are bf16, widened exactly; an id outside [0, n_vocab) as predecessor contributes zeros. A NaN
// score is never chosen; -0 counts as +0; no valid score at all gives token 0.
//
// THE KEY: (ordered bits of the score) << 32 | (~id), an unsigned 64-bit integer whose order is the score's
// with ties to the lower id, so the rank-local reduction is one atomicMax per (block, sequence) and the
// cross-rank one a max over the gathered keys: both are order-independent, so every rank derives the same
// token from the same gathered bytes. Key 0 is "none" (a valid key's high word is at least 0x007fffff).
// A key travels in a 16-byte SLOT (R4D_DS41_WALK_SLOT f32: the key, then 8 bytes nobody reads), because the
// card's all-gather moves whole 16-byte words a row (r4d_ar_gather_admit.h); keys is [M, 4] f32 and the
// gathered prev [M, world * 4] f32, rank w's key of sequence s at prev's u64 [s][2 w].
//
// One thread a vocabulary column, 128 a block, every sequence of the call in passes of eight (their
// predecessor rows staged in LDS as f32); form 0: a thread reads its succ row once a pass in 16-byte pieces; form 1
// (`form` 1): the block's rows come through LDS as whole 128-byte lines, the same chain a thread.
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <type_traits>
#include "r4d_gdn_args.h"
#include "r4d_chain.h"
#include "r4d_dflash_conv_body.h"   // r4d_bf2f, r4d_u16, r4d_u32x4, R4dV8
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

constexpr int kWalkThreads = 128;
constexpr int kWalkWaves = kWalkThreads / 32;
constexpr int kWalkSeqs = 8;          // sequences a pass
constexpr int kWalkMaxRank = 512;

__device__ __forceinline__ unsigned walk_ord(unsigned b) {
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
/* The key of `score` at global id `gid`; 0 for a NaN score. */
__device__ __forceinline__ unsigned long long walk_key(float score, int gid) {
    unsigned b = __float_as_uint(score);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0ull;   // NaN: never chosen
    if ((b << 1) == 0u) b = 0u;                          // -0 -> +0
    return ((unsigned long long)walk_ord(b) << 32) | (unsigned long long)(~(unsigned)gid);
}
__device__ __forceinline__ int walk_token(unsigned long long k) {
    return k ? (int)(~(unsigned)(k & 0xffffffffull)) : 0;
}
__device__ __forceinline__ unsigned long long walk_umax(unsigned long long a, unsigned long long b) {
    return a > b ? a : b;
}
__device__ __forceinline__ void walk_top2_merge(unsigned long long& k1, unsigned long long& k2,
                                                unsigned long long c) {
    if (c > k1) { k2 = k1; k1 = c; }
    else if (c > k2 && c != k1) { k2 = c; }
}
/* The wave's top-2 keys (wave32), every lane. */
__device__ __forceinline__ unsigned long long walk_pack_ms(float m, float s) {
    return ((unsigned long long)__float_as_uint(s) << 32) | (unsigned long long)__float_as_uint(m);
}
__device__ __forceinline__ void walk_atomic_merge_ms(unsigned long long* addr, float bm, float bs) {
    if (!(bs > 0.0f)) return;
    unsigned long long old = *addr;
    for (;;) {
        unsigned long long desired;
        if (old == 0ull) {
            desired = walk_pack_ms(bm, bs);
        } else {
            const float om = __uint_as_float((unsigned)(old & 0xffffffffull));
            const float os = __uint_as_float((unsigned)(old >> 32));
            const float nm = fmaxf(om, bm);
            const float ns = os * __expf(om - nm) + bs * __expf(bm - nm);
            desired = walk_pack_ms(nm, ns);
        }
        const unsigned long long prev = atomicCAS(addr, old, desired);
        if (prev == old) break;
        old = prev;
    }
}
__device__ __forceinline__ void walk_wave_top2(unsigned long long& k1, unsigned long long& k2) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned hi1 = __shfl_xor((unsigned)(k1 >> 32), o, 32);
        const unsigned lo1 = __shfl_xor((unsigned)(k1 & 0xffffffffull), o, 32);
        const unsigned hi2 = __shfl_xor((unsigned)(k2 >> 32), o, 32);
        const unsigned lo2 = __shfl_xor((unsigned)(k2 & 0xffffffffull), o, 32);
        walk_top2_merge(k1, k2, ((unsigned long long)hi1 << 32) | lo1);
        walk_top2_merge(k1, k2, ((unsigned long long)hi2 << 32) | lo2);
    }
}

/* STAGED (form 1): the block's 128 succ rows go through LDS in 64-element chunks, each chunk read from
 * global memory as whole 128-byte lines (16 bytes a lane, eight lanes a row) one chunk ahead in registers, then
 * every thread runs ITS id's fma chain over the chunk from LDS: the same chain, r ascending, as form 0 (which reads
 * its own row in 16-byte pieces, 512 bytes apart across a wave's lanes), so the same bits. The LDS rows are 33 dwords
 * apart, so a wave's 32 rows sit in 32 different banks on the reads and a piece's four dwords on the writes. */
constexpr int kStageElems = 64;                       // bf16 a row a chunk
constexpr int kStagePitch = kStageElems / 2 + 1;      // dwords a row in LDS (33: bank-free)
constexpr int kStagePieces = kWalkThreads * kStageElems / 8 / kWalkThreads;   // 16-byte pieces a thread a chunk (8)
constexpr int kStageMaxRank = 256;                    // form 1's predecessor rows in LDS (8 KB): more LDS, fewer waves
__device__ float g_walk_cum[16];

__device__ __forceinline__ float walk_key_score(unsigned long long k) {
    const unsigned o = (unsigned)(k >> 32);
    const unsigned b = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    return __uint_as_float(b);
}

template <bool STAGED, bool HAS_MM, bool SINGLE_SEQ, class CH = R4dUnchained>
__global__ __launch_bounds__(kWalkThreads) void dspark_walk_step_kernel(
    const float* __restrict__ logits, long lpitch, const int* __restrict__ anchor, long astride,
    const unsigned long long* __restrict__ prev, long ppitch, int world,
    const r4d_u16* __restrict__ pred, const r4d_u16* __restrict__ succ,
    unsigned long long* __restrict__ keys, long kpitch, int* __restrict__ tokens, long tpitch,
    int S, int step, int steps, int R, int V, int N, int voff, int succ_voff,
    const void* __restrict__ mm_r, unsigned mm_r_dt, const void* __restrict__ mm_t, unsigned mm_t_dt,
    int softmax_stats, float cut_tau, float cut_temp, int cut_min_k) {
    constexpr int kSq = SINGLE_SEQ ? 1 : kWalkSeqs;
    __shared__ float su[kSq * (STAGED ? kStageMaxRank : kWalkMaxRank)];
    __shared__ int sprev[kSq];
    __shared__ int s_skip;
    __shared__ unsigned long long sbest[kSq * kWalkWaves];
    __shared__ unsigned long long sbest2[kSq * kWalkWaves];
    __shared__ float swmax[kSq * kWalkWaves];
    __shared__ float swsum[kSq * kWalkWaves];
    __shared__ unsigned sw[STAGED ? kWalkThreads * kStagePitch : 1];
    float mr0 = 0, mr1 = 0, mr2 = 0, mr3 = 0, mt0 = 0, mt1 = 0, mt2 = 0, mt3 = 0;
    if constexpr (HAS_MM) {
        auto ld4 = [](const void* p, unsigned dt, int idx) -> float {
            return dt == RAD_F32 ? ((const float*)p)[idx] : r4d_bf2f(((const r4d_u16*)p)[idx]);
        };
        mr0 = ld4(mm_r, mm_r_dt, 0); mr1 = ld4(mm_r, mm_r_dt, 1);
        mr2 = ld4(mm_r, mm_r_dt, 2); mr3 = ld4(mm_r, mm_r_dt, 3);
        mt0 = ld4(mm_t, mm_t_dt, 0); mt1 = ld4(mm_t, mm_t_dt, 1);
        mt2 = ld4(mm_t, mm_t_dt, 2); mt3 = ld4(mm_t, mm_t_dt, 3);
    }
    if (CH::on) r4d_chain_wait();
    const int tid = threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int j = blockIdx.x * kWalkThreads + tid;
    const bool live = step < steps && j < N;

    for (int g0 = 0; g0 < S; g0 += kSq) {
        const int ng = SINGLE_SEQ ? 1 : (S - g0 < kSq ? S - g0 : kSq);
        if (tid == 0) s_skip = 0;
        if (tid < ng) {
            const int s = g0 + tid;
            int p;
            if (step == 0) {
                p = anchor[(long)s * astride];
                if constexpr (SINGLE_SEQ) {
                    if (blockIdx.x == 0 && cut_tau > 0.0f) g_walk_cum[0] = 1.0f;
                }
            } else {
                unsigned long long k = 0ull;
                for (int w = 0; w < world; ++w) k = walk_umax(k, prev[(long)s * ppitch + 2 * w]);
                p = walk_token(k);
                if (blockIdx.x == 0) tokens[(long)s * tpitch + step - 1] = p;
                if constexpr (SINGLE_SEQ) {
                    if (cut_tau > 0.0f && step < steps && step < 16) {
                        if (k == 0ull) {
                            if (blockIdx.x == 0) g_walk_cum[step] = 0.0f;
                            s_skip = 1;
                        } else {
                            float prob = 1.0f;
                            if (softmax_stats) {
                                float gmax = -1e30f;
                                bool any_ms = false;
                                for (int w = 0; w < world; ++w) {
                                    const unsigned long long ms = prev[(long)s * ppitch + 2 * w + 1];
                                    if (ms) {
                                        const float mf = __uint_as_float((unsigned)(ms & 0xffffffffull));
                                        const float sf = __uint_as_float((unsigned)(ms >> 32));
                                        if (sf > 0.0f) {
                                            if (!any_ms || mf > gmax) gmax = mf;
                                            any_ms = true;
                                        }
                                    }
                                }
                                if (any_ms) {
                                    float gsum = 0.0f;
                                    for (int w = 0; w < world; ++w) {
                                        const unsigned long long ms = prev[(long)s * ppitch + 2 * w + 1];
                                        if (!ms) continue;
                                        const float mf = __uint_as_float((unsigned)(ms & 0xffffffffull));
                                        const float sf = __uint_as_float((unsigned)(ms >> 32));
                                        if (sf > 0.0f) gsum += sf * __expf(mf - gmax);
                                    }
                                    if (gsum > 0.0f) {
                                        prob = __expf(walk_key_score(k) - gmax) / gsum;
                                        prob = fminf(fmaxf(prob, 0.0f), 1.0f);
                                        if (cut_temp != 1.0f && prob > 0.0f)
                                            prob = __expf(__logf(prob) / cut_temp);
                                    }
                                }
                            } else {
                                unsigned long long g1 = 0ull, g2 = 0ull;
                                for (int c = 0; c < 2 * world; ++c) {
                                    const unsigned long long v = prev[(long)s * ppitch + c];
                                    if (v > g1) { g2 = g1; g1 = v; }
                                    else if (v > g2 && v != g1) { g2 = v; }
                                }
                                if (g1 && g2) {
                                    const float z = (walk_key_score(g1) - walk_key_score(g2)) / cut_temp;
                                    prob = z >= 0.0f ? 1.0f / (1.0f + __expf(-z)) : __expf(z) / (1.0f + __expf(z));
                                }
                            }
                            const float cum = (step == 1 ? 1.0f : g_walk_cum[step - 1]) * prob;
                            if (blockIdx.x == 0) g_walk_cum[step] = cum;
                            if (step >= cut_min_k && cum < cut_tau) s_skip = 1;
                        }
                    }
                }
            }
            sprev[tid] = p;
        }
        if (step == steps) continue;   // the last merge only (one block): nothing to score
        __syncthreads();
        if constexpr (SINGLE_SEQ) {
            if (s_skip) {
                if (CH::on) r4d_chain_done();
                return;
            }
        }
        for (int i = tid; i < ng * R; i += kWalkThreads) {
            const int sl = i / R, r = i - sl * R;
            const int p = sprev[sl];
            su[sl * R + r] = (p >= 0 && p < V) ? r4d_bf2f(pred[(long)p * R + r]) : 0.0f;
        }
        __syncthreads();

        float acc[kSq];
#pragma unroll
        for (int sl = 0; sl < kSq; ++sl) acc[sl] = 0.0f;
        if constexpr (STAGED) {
            const int base = blockIdx.x * kWalkThreads;
            const int nrows = N - base < kWalkThreads ? N - base : kWalkThreads;
            const int nch = (R + kStageElems - 1) / kStageElems;
            r4d_u32x4 pre[kStagePieces];
            /* chunk c's pieces of this thread: piece q = p * 128 + tid -> row q / 8, 16-byte column q % 8, so a wave
             * reads four rows' 128-byte chunk lines whole; R a multiple of 32 makes a chunk 4 or 8 pieces a row. */
            auto load = [&](int c) {
                const int n4 = (R - c * kStageElems) / 8 < 8 ? (R - c * kStageElems) / 8 : 8;
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    r4d_u32x4 z = { 0u, 0u, 0u, 0u };
                    if (row < nrows && c4 < n4)
                        z = *(const r4d_u32x4*)(succ + (long)(succ_voff + base + row) * R + c * kStageElems + c4 * 8);
                    pre[p] = z;
                }
            };
            load(0);
            for (int c = 0; c < nch; ++c) {
                __syncthreads();   // the previous chunk's reads are done
#pragma unroll
                for (int p = 0; p < kStagePieces; ++p) {
                    const int q = p * kWalkThreads + tid, row = q >> 3, c4 = q & 7;
                    unsigned* d = sw + row * kStagePitch + c4 * 4;
                    d[0] = pre[p].x; d[1] = pre[p].y; d[2] = pre[p].z; d[3] = pre[p].w;
                }
                if (c + 1 < nch) load(c + 1);
                __syncthreads();
                if (live) {
                    const int nd = (R - c * kStageElems) / 2 < kStageElems / 2 ? (R - c * kStageElems) / 2 : kStageElems / 2;
                    const unsigned* wr = sw + tid * kStagePitch;
                    for (int dd = 0; dd < nd; ++dd) {
                        const unsigned w2 = wr[dd];
                        const float w0 = r4d_bf2f((r4d_u16)(w2 & 0xffffu)), w1 = r4d_bf2f((r4d_u16)(w2 >> 16));
                        const int r = c * kStageElems + 2 * dd;
#pragma unroll
                        for (int sl = 0; sl < kSq; ++sl) {
                            if (SINGLE_SEQ || sl < ng) {
                                acc[sl] = __fmaf_rn(su[sl * R + r], w0, acc[sl]);
                                acc[sl] = __fmaf_rn(su[sl * R + r + 1], w1, acc[sl]);
                            }
                        }
                    }
                }
            }
        } else if (live) {
            const r4d_u16* __restrict__ w = succ + (long)(succ_voff + j) * R;
            /* R is a multiple of 32: four 16-byte pieces of the row in flight. */
#pragma unroll 4
            for (int r0 = 0; r0 < R; r0 += 8) {
                R4dV8 v;
                v.v = *(const r4d_u32x4*)(w + r0);
                float wf[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) wf[q] = r4d_bf2f(v.h[q]);
#pragma unroll
                for (int sl = 0; sl < kSq; ++sl) {
                    if (SINGLE_SEQ || sl < ng) {
                        const float* u = su + sl * R + r0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) acc[sl] = __fmaf_rn(u[q], wf[q], acc[sl]);
                    }
                }
            }
        }
#pragma unroll
        for (int sl = 0; sl < kSq; ++sl) {
            if (SINGLE_SEQ || sl < ng) {
                unsigned long long k = 0ull;
                float v_sm = -1e30f;
                bool v_ok = false;
                if (live) {
                    float v = logits[(long)((g0 + sl) * steps + step) * lpitch + j] + acc[sl];
                    if constexpr (HAS_MM) {
                        const float d0 = fmaxf(0.0f, mr0 - v);
                        const float d1 = fmaxf(0.0f, v - mr1);
                        const float d2 = fmaxf(0.0f, mr2 - v);
                        const float d3 = fmaxf(0.0f, v - mr3);
                        v = v + mt0 * d0 + mt1 * d1 + mt2 * d2 * d2 + mt3 * d3 * d3;
                    }
                    k = walk_key(v, voff + j);
                    if (k) { v_sm = v; v_ok = true; }
                }
                unsigned long long k2 = 0ull;
                walk_wave_top2(k, k2);
                if (softmax_stats) {
                    float wm = v_sm;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor(wm, o, 32));
                    float ws = v_ok ? __expf(v_sm - wm) : 0.0f;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor(ws, o, 32);
                    if (lane == 0) {
                        swmax[sl * kWalkWaves + wave] = wm;
                        swsum[sl * kWalkWaves + wave] = ws;
                    }
                }
                if (lane == 0) {
                    sbest[sl * kWalkWaves + wave] = k;
                    sbest2[sl * kWalkWaves + wave] = k2;
                }
            }
        }
        __syncthreads();
        if (tid < ng) {
            unsigned long long k1 = 0ull, k2 = 0ull;
            for (int w = 0; w < kWalkWaves; ++w) {
                walk_top2_merge(k1, k2, sbest[tid * kWalkWaves + w]);
                walk_top2_merge(k1, k2, sbest2[tid * kWalkWaves + w]);
            }
            if (k1) {
                const unsigned long long old1 = atomicMax(&keys[(long)(g0 + tid) * kpitch], k1);
                if (!softmax_stats) {
                    const unsigned long long cand2 = (old1 > k1) ? k1 : walk_umax(old1, k2);
                    if (cand2) atomicMax(&keys[(long)(g0 + tid) * kpitch + 1], cand2);
                }
            }
            if (softmax_stats) {
                float bm = -1e30f;
                for (int w = 0; w < kWalkWaves; ++w)
                    if (swsum[tid * kWalkWaves + w] > 0.0f) bm = fmaxf(bm, swmax[tid * kWalkWaves + w]);
                float bs = 0.0f;
                for (int w = 0; w < kWalkWaves; ++w) {
                    const float ws = swsum[tid * kWalkWaves + w];
                    if (ws > 0.0f) bs += ws * __expf(swmax[tid * kWalkWaves + w] - bm);
                }
                walk_atomic_merge_ms(&keys[(long)(g0 + tid) * kpitch + 1], bm, bs);
            }
        }
        __syncthreads();   // sprev / su / sbest are the next pass's
    }
    if (CH::on) r4d_chain_done();
}

}  // namespace

/* ------------------------------------------------------------------ plugin entry */
enum { WK_LOGITS = 0, WK_ANCHOR, WK_PREV, WK_PRED, WK_SUCC, WK_KEYS, WK_TOKENS, WK_MM_R, WK_MM_T };

/* An f32 [rows, 2 * width] plane read as [rows, width] u64 (a key slot is two of them): its row pitch in u64,
 * or -1. */
static long long wk_u64_plane(const RadTensor* t, long long rows, long long width) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank != 2) return -1;
    if (t->shape[0] < rows || t->shape[1] < 2 * width) return -1;
    const long long p = r4d_row_pitch(t);
    if (p < 2 * width || (p & 1) || ((uintptr_t)t->data & 7)) return -1;
    return p / 2;
}

extern "C" int r4d_rad_dspark_walk_step(const RadArgs* a, RadStream stream) {
    const RadTensor* logits = r4d_opt(a, WK_LOGITS);
    const RadTensor* anchor = r4d_opt(a, WK_ANCHOR);
    const RadTensor* prev = r4d_opt(a, WK_PREV);
    const RadTensor* pred = r4d_opt(a, WK_PRED);
    const RadTensor* succ = r4d_opt(a, WK_SUCC);
    const RadTensor* keys = r4d_opt(a, WK_KEYS);
    const RadTensor* tokens = r4d_opt(a, WK_TOKENS);
    const RadTensor* mm_r = r4d_opt(a, WK_MM_R);
    const RadTensor* mm_t = r4d_opt(a, WK_MM_T);
    if (!logits || !anchor || !pred || !succ || !tokens || ((mm_r == nullptr) != (mm_t == nullptr)))
        return R4D_NO(RAD_E_INVAL);
    if (mm_r) {
        auto mm_ok = [](const RadTensor* t) {
            return (t->dtype == RAD_F32 || t->dtype == RAD_BF16) && r4d_contig(t) && r4d_numel(t) >= 4;
        };
        if (!mm_ok(mm_r) || !mm_ok(mm_t)) return R4D_NO(RAD_E_SHAPE);
    }

    const long long step = r4d_geti_or(a, "step", -1), steps = r4d_geti_or(a, "steps", 0);
    const long long R = r4d_geti_or(a, "rank", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long N = r4d_geti_or(a, "N", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    const long long world = r4d_geti_or(a, "world", 1), astride = r4d_geti_or(a, "anchor_stride", 1);
    /* form 0: a thread reads its own succ row (16-byte pieces); 1: the block's rows staged through LDS as whole lines.
     * The same fma chain a id, the same bits. */
    const long long form = r4d_geti_or(a, "form", 0);
    const long long succ_sharded = r4d_geti_or(a, "succ_sharded", 0);
    if (form < 0 || form > 1 || succ_sharded < 0 || succ_sharded > 1) return R4D_NO(RAD_E_INVAL);
    if (steps < 1 || steps > INT_MAX || step < 0 || step > steps || R < 32 || R > kWalkMaxRank || R % 32 ||
        V < 1 || V > INT_MAX - 1 || N < 0 || voff < 0 || voff + N > V || world < 1 || world > 64 || astride < 1)
        return R4D_NO(RAD_E_INVAL);

    if (tokens->dtype != RAD_I32 || tokens->rank != 2 || tokens->shape[1] < steps) return R4D_NO(RAD_E_SHAPE);
    const long long S = tokens->shape[0], tpitch = r4d_row_pitch(tokens);
    if (S < 1 || S > INT_MAX / steps || tpitch < steps) return R4D_NO(RAD_E_SHAPE);
    if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) || r4d_numel(anchor) < (S - 1) * astride + 1)
        return R4D_NO(RAD_E_SHAPE);
    const long long succ_rows = succ_sharded ? N : V;
    if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r4d_contig(pred) || !r4d_contig(succ) ||
        r4d_numel(pred) < V * R || r4d_numel(succ) < succ_rows * R || ((uintptr_t)succ->data & 15))
        return R4D_NO(RAD_E_SHAPE);
    const int succ_voff = succ_sharded ? 0 : (int)voff;
    long long ppitch = 0, kpitch = 0, lpitch = 0;
    if (step > 0 && (ppitch = wk_u64_plane(prev, S, 2 * world)) < 0) return R4D_NO(RAD_E_SHAPE);
    if (step < steps) {
        if ((kpitch = wk_u64_plane(keys, S, 2)) < 0) return R4D_NO(RAD_E_SHAPE);
        if (logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps ||
            logits->shape[1] < N || (lpitch = r4d_row_pitch(logits)) < N || lpitch < 1)
            return R4D_NO(RAD_E_SHAPE);
    }
    /* A rank whose shard is empty still merges and writes the tokens: one block. */
    static const int auto_temp = [] {
        const char* e = std::getenv("RADIANCE_DSPARK_AUTO_TEMP");
        if (e && *e) return std::atoi(e) != 0 ? 1 : 0;
        const char* c = std::getenv("RADIANCE_DSPARK_CUTOFF");
        const char* cr = std::getenv("RADIANCE_DSPARK_COST_RATIO");
        const char* ct = std::getenv("RADIANCE_DSPARK_COST_TABLE");
        return (!c || !*c) && (!cr || !*cr) && (!ct || !*ct) ? 1 : 0;
    }();
    static const int softmax_stats = [] {
        const char* e = std::getenv("RADIANCE_DSPARK_SOFTMAX");
        return (e && *e) ? (std::atoi(e) != 0 ? 1 : 0) : 0;
    }();
    static const float cut_tau = [] {
        const char* early = std::getenv("RADIANCE_DSPARK_WALK_EARLY");
        if (early && early[0] == '0' && early[1] == '\0') return 0.0f;
        const char* cr = std::getenv("RADIANCE_DSPARK_COST_RATIO");
        if (cr && *cr && std::atof(cr) > 0.0) return 0.0f;
        const char* ct = std::getenv("RADIANCE_DSPARK_COST_TABLE");
        if (ct && *ct) return 0.0f;
        if (auto_temp) return 0.66f; /* floor across T=0.0 (0.66), T=0.6 (0.67), T=1.0 (0.74) */
        const char* e = std::getenv("RADIANCE_DSPARK_CUTOFF");
        if (!e || !*e) return 0.0f;
        const double v = std::atof(e);
        return (v > 0.0 && v < 1.0) ? (float)v : 0.0f;
    }();
    static const float cut_temp = [] {
        const char* e = std::getenv("RADIANCE_DSPARK_CUTOFF_TEMP");
        if (e && *e) {
            const double v = std::atof(e);
            if (v > 0.01 && v < 100.0) return (float)v;
        }
        return 1.0f;
    }();
    static const int cut_min_k = [] {
        const char* e = std::getenv("RADIANCE_DSPARK_CUTOFF_MIN");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    const unsigned blocks = step < steps && N > 0 ? (unsigned)((N + kWalkThreads - 1) / kWalkThreads) : 1u;
    const float* lg = (const float*)logits->data;
    const unsigned long long* pv = step > 0 ? (const unsigned long long*)prev->data : nullptr;
    unsigned long long* ks = step < steps ? (unsigned long long*)keys->data : nullptr;
    /* form 1 holds the predecessor rows of a rank up to 256 (DeepSeek-V4.1's); past it form 0 runs, the same bits */
    const bool staged = form == 1 && R <= kStageMaxRank;
    const bool has_mm = mm_r != nullptr && step < steps;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(S);
    const bool s1 = (S == 1);
    auto launch = [&](auto st_tag, auto mm_tag, auto ch_tag) -> int {
        constexpr bool ST = decltype(st_tag)::value;
        constexpr bool MM = decltype(mm_tag)::value;
        using CH = decltype(ch_tag);
        if (s1)
            return R4D_EMIT(stream, (dspark_walk_step_kernel<ST, MM, true, CH>), dim3(blocks), dim3(kWalkThreads), 0,
                            lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                            (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                            (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                            (int)voff, succ_voff, mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,
                            mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u, softmax_stats,
                            cut_tau, cut_temp, cut_min_k);
        return R4D_EMIT(stream, (dspark_walk_step_kernel<ST, MM, false, CH>), dim3(blocks), dim3(kWalkThreads), 0,
                        lg, (long)lpitch, (const int*)anchor->data, (long)astride, pv, (long)ppitch, (int)world,
                        (const r4d_u16*)pred->data, (const r4d_u16*)succ->data, ks, (long)kpitch,
                        (int*)tokens->data, (long)tpitch, (int)S, (int)step, (int)steps, (int)R, (int)V, (int)N,
                        (int)voff, succ_voff, mm_r ? mm_r->data : nullptr, mm_r ? mm_r->dtype : 0u,
                        mm_t ? mm_t->data : nullptr, mm_t ? mm_t->dtype : 0u, softmax_stats,
                        0.0f, 1.0f, 1);
    };
    auto dispatch = [&](auto ch_tag) -> int {
        if (staged) return has_mm ? launch(std::true_type{}, std::true_type{}, ch_tag)
                                  : launch(std::true_type{}, std::false_type{}, ch_tag);
        return has_mm ? launch(std::false_type{}, std::true_type{}, ch_tag)
                      : launch(std::false_type{}, std::false_type{}, ch_tag);
    };
    return chain ? dispatch(r4dchain{}) : dispatch(R4dUnchained{});
}
