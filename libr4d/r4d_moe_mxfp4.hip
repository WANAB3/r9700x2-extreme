/* Canonical MXFP4 experts: packed E2M1 codes and E8M0 bytes remain in their
 * source layout, including mapped host expert tables. A wave decodes packed
 * words into exact E4M3 staging bytes for FP8 WMMA. Activation then weight
 * scales fold in F32 per 32 values, matching the reference grouping. */
#include <hip/hip_runtime.h>
#include "r4d_args.h"
#include "r4d_common.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_fp8_wmma.h"
#include "r4d_mxfp4.h"
#include <climits>
#include <algorithm>
#include <cstring>

namespace {
struct MxMeta {
    long wstep[2], sstep[2];
    int wrow[2], srow[2], n[2], k[2];
    long ar, asr, yr;
    int T, Arows, N, K, experts, topk, sorted_a, parts;
    int stage_out, out16, ag32;
};
__device__ const uint8_t* entry(const void* base, long step, int e) {
    return step ? (const uint8_t*)base + (long)e * step : ((const uint8_t* const*)base)[e];
}
/* E2M1 values are exactly representable in E4M3. Stage those codes directly,
 * use FP8 WMMA, and fold each 32-wide E8M0 scale into the F32 accumulator.
 * No persistent expansion or checkpoint relayout is needed. */
/* Eight codes of a packed word to their E4M3 bytes in k order, by table (r4d_mxfp4.h, v_perm on
 * the magnitude): the bytes of the bytewise arithmetic decode in about a third of the
 * instructions. */
__device__ __forceinline__ uint2 mx_codes8(uint32_t packed) {
    uint32_t lo, hi;
    /* Row 0 of kMxfp4Mag as immediates: exact e2m1 bytes, E8M0 scale folded in F32. */
    r4d_mxfp4_unpack8_t(packed, 0x3c383000u, 0x4c484440u, &lo, &hi);
    return uint2{ lo, hi };
}
/* The row-group form: a one-wave block per (16 columns, 16 sorted rows), the rows split at each
 * expert boundary. */
__global__ void moe_mxfp4_fp8_kernel(const uint8_t* a, const float* as, const void* w0,
                                     const void* s0, const void* w1, const void* s1,
                                     const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    __shared__ __align__(16) uint8_t aa[16 * 136], bb[16 * 136];
    const int tid = threadIdx.x, lane = tid & 31, col0 = blockIdx.x * 16;
    const int first = blockIdx.y * 16, group_end = min((int)(blockIdx.y + 1) * 16, m.T);
    for (int start = first; start < group_end;) {
        if (sorted[start] < 0 || offset[m.experts] <= start) {
            if (tid < 16 && col0 + tid < m.N) y[(long)start * m.yr + col0 + tid] = 0;
            ++start;
            continue;
        }
        int lo = 0, hi = m.experts;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) / 2;
            if (offset[mid] <= start)
                lo = mid;
            else
                hi = mid;
        }
        const int cls = lo & 1, end = min(group_end, offset[lo + 1]);
        if (end <= start) return;
        const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
        const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
        auto total = r4d_fp8::acc_zero();
        for (int kb = 0; kb < m.k[cls]; kb += 128) {
            for (int j = tid; j < 16 * 16; j += 32) {
                const int r = j / 16, d = (j % 16) * 8;
                const int ar = start + r < end && sorted[start + r] >= 0
                                   ? (m.sorted_a ? start + r : sorted[start + r] / m.topk)
                                   : -1;
                uint2 av{};
                if (ar >= 0 && ar < m.Arows) __builtin_memcpy(&av, a + (long)ar * m.ar + kb + d, 8);
                *reinterpret_cast<uint2*>(aa + r * 136 + d) = av;
            }
            for (int j = tid; j < 16 * 16; j += 32) {
                const int r = j / 16, d = (j % 16) * 8;
                const int n = col0 + r, part = n / (m.N / m.parts), within = n % (m.N / m.parts);
                const int wn = part * (m.n[cls] / m.parts) + within;
                uint32_t packed = 0;
                if (n < m.N && within < m.n[cls] / m.parts)
                    __builtin_memcpy(&packed, w + (long)wn * m.wrow[cls] + (kb + d) / 2, 4);
                *reinterpret_cast<uint2*>(bb + r * 136 + d) = mx_codes8(packed);
            }
            __syncthreads();
            const int n = col0 + (lane & 15), part = n / (m.N / m.parts),
                      within = n % (m.N / m.parts);
            const int wn = part * (m.n[cls] / m.parts) + within;
            const bool valid = n < m.N && within < m.n[cls] / m.parts;
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const int exp = valid ? ws[(long)wn * m.srow[cls] + kb / 32 + group] : 127;
                auto raw = r4d_fp8::acc_zero();
#pragma unroll
                for (int k = group * 32; k < (group + 1) * 32; k += 16)
                    raw = r4d_fp8::mma(r4d_fp8::frag<128>(aa, 0, k, lane),
                                       r4d_fp8::frag<128>(bb, 0, k, lane), raw);
                // E8M0 maps directly to the F32 exponent field; code zero is 2^-127,
                // a representable subnormal, and code 255 is NaN.
                const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                    : exp      ? ((uint32_t)exp << 23)
                                                               : 0x00400000u);
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = start + (lane >> 4) * 8 + row;
                    if (r < end) {
                        const int ar = sorted[r] < 0 ? -1 : m.sorted_a ? r : sorted[r] / m.topk;
                        if (ar >= 0 && ar < m.Arows)
                            total[row] += raw[row] * as[(long)ar * m.asr + (m.ag32 ? (kb / 32 + group) : (kb / 128))] * scale;
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int r = start + (lane >> 4) * 8 + row, n = col0 + (lane & 15);
            if (r < end && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
        }
        start = end;
    }
}

/* An expert's weight and exponent rows reached through entry() are generic pointers, so their loads
 * compile to flat loads, which every LDS wait (s_wait_dscnt) also waits for: a barrier then stalls
 * on the prefetch. The tables hold device or device-mapped host addresses, so a global load reads
 * the same bytes. Byte-aligned, as a stacked plane's row pitch may be odd. */
typedef r4d_u32x4 mx_g16 __attribute__((aligned(1)));
typedef uint32_t mx_g4 __attribute__((aligned(1)));
__device__ __forceinline__ r4d_u32x4 mx_ldg16(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g16*)p;
}
__device__ __forceinline__ uint32_t mx_ldg4(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) mx_g4*)p;
}
/* The GLM prefill form: jobs of 32 rows of one expert by 64 columns, eight waves, with its loads a
 * stage ahead. Expert e begins at job floor(offset[e]/32)+e: the extra job per expert bounds the
 * padding without a prefix-sum pass, and every live job owns one row tile of one expert, so hot
 * experts still spread across independent blocks. A job's row table resolves into LDS once; the
 * next 128 of K (activation bytes, weight codes, an exponent dword a column, the activation
 * scales) is loaded into registers while the current stage computes from LDS, where a form that
 * loads after the barrier waits on three dependent latencies a stage: the routing entry, the
 * activation row it names, and the exponent bytes. A job begins at its first row even when that
 * slot is dropped; rows are independent, so the bytes are the same.
 * The exponents are decoded once, at staging; the fold carries no row predicate, the epilogue
 * writes a dropped row's zero instead.
 * One stage ahead only: a deeper prefetch measured slower on the expert-major forms. The barriers
 * order LDS only (lds_barrier), so the prefetch stays in flight across them and L0 keeps the
 * activation rows the next column block reads. */
template <bool AG32 = false>
__global__ __launch_bounds__(256)
    R4D_WAVES(16) void moe_mxfp4_prefill_kernel(const uint8_t* a, const float* as, const void* w0,
                                                const void* s0, const void* w1, const void* s1,
                                                const int* sorted, const int* offset, uint16_t* y,
                                                MxMeta m) {
    constexpr int BN = 64, BM = 32, Threads = 256, P = 136;
    constexpr int SA_N = AG32 ? 4 * BM : BM;
    static_assert(BM * 128 / 16 == Threads && BN * 64 / 16 == Threads && BN + SA_N <= Threads,
                  "one 16-byte chunk a thread and operand");
    __shared__ __align__(16) uint8_t aa[BM * P], bb[BN * P];
    __shared__ __align__(16) float ss[4 * BN];
    __shared__ float sa[SA_N];
    __shared__ int src[BM];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, col0 = blockIdx.x * BN;
    const int wave_col = wave & 3, wave_row = wave >> 2;
    const int job = blockIdx.y, tail = offset[m.experts] / BM + m.experts;
    if (job >= tail) {
        const int r0 = offset[m.experts] + (job - tail) * BM;
        for (int r = r0; r < min(r0 + BM, m.T); ++r)
            if (tid < BN && col0 + tid < m.N) y[(long)r * m.yr + col0 + tid] = 0;
        return;
    }
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (offset[mid] / BM + mid <= job)
            lo = mid;
        else
            hi = mid;
    }
    const int first = offset[lo] + (job - (offset[lo] / BM + lo)) * BM,
              end = min(first + BM, offset[lo + 1]);
    if (first >= end) return;
    const int cls = lo & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1;
        const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
        src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
    }
    // The block's columns are fixed, so each thread's weight row and exponent row are too.
    const int wcol = tid >> 2, wd = (tid & 3) * 16, wn_c = col0 + wcol, wn_w = wn_c % pw;
    const bool wvalid = wn_c < m.N && wn_w < cw;
    const uint8_t* wp = w + (long)((wn_c / pw) * cw + wn_w) * m.wrow[cls] + wd;
    const int en_c = col0 + tid, en_w = en_c % pw;
    const bool evalid = tid < BN && en_c < m.N && en_w < cw;
    const uint8_t* ep = ws + (long)((en_c / pw) * cw + en_w) * m.srow[cls];
    lds_barrier();
    const int arow = tid >> 3, ad = (tid & 7) * 16, a_src = src[arow];
    const uint8_t* ap = a + (long)max(a_src, 0) * m.ar + ad;
    const int sa_idx = tid - BN;
    const int sa_row = AG32 ? (sa_idx >> 2) : sa_idx;
    const int sa_g = AG32 ? (sa_idx & 3) : 0;
    const int sa_src = sa_idx >= 0 && sa_idx < SA_N ? src[sa_row] : -1;
    const float* asp = as + (long)max(sa_src, 0) * m.asr;
    const int rowbase = wave_row * 16 + (lane >> 4) * 8, mycol = wave_col * 16 + (lane & 15);
    const bool live = first + wave_row * 16 < end;
    bool rv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
    r4d_u32x4 ra, rw;
    uint32_t rs = 0x7f7f7f7fu;
    float rsa = 0;
    auto load = [&](int k0) {
        ra = r4d_u32x4{ 0, 0, 0, 0 };
        if (a_src >= 0) __builtin_memcpy(&ra, ap + k0, 16);
        rw = r4d_u32x4{ 0, 0, 0, 0 };
        if (wvalid) rw = mx_ldg16(wp + k0 / 2);
        if (evalid) rs = mx_ldg4(ep + k0 / 32);
        if (sa_src >= 0) rsa = asp[AG32 ? (k0 / 32 + sa_g) : (k0 / 128)];
    };
    auto store = [&]() {
        *reinterpret_cast<r4d_u32x4*>(aa + arow * P + ad) = ra;
#pragma unroll
        for (int t = 0; t < 4; ++t)
            *reinterpret_cast<uint2*>(bb + wcol * P + 2 * wd + 8 * t) = mx_codes8(rw[t]);
        if (tid < BN) {
            // E8M0 maps directly to the F32 exponent field; code zero is 2^-127, a representable
            // subnormal, and code 255 is NaN.
            float sc[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t exp = (rs >> (8 * g)) & 0xffu;
                sc[g] = __uint_as_float(exp == 255 ? 0x7fc00000u : exp ? (exp << 23) : 0x00400000u);
            }
            *reinterpret_cast<float4*>(ss + 4 * tid) = make_float4(sc[0], sc[1], sc[2], sc[3]);
        }
        if (sa_idx >= 0 && sa_idx < SA_N) sa[sa_idx] = rsa;
    };
    auto total = r4d_fp8::acc_zero();
    load(0);
    for (int k0 = 0; k0 < kc; k0 += 128) {
        store();
        lds_barrier();
        if (k0 + 128 < kc) load(k0 + 128);
        if (live) {
            const float4 sc4 = *reinterpret_cast<const float4*>(ss + 4 * mycol);
            const float scales[4] = { sc4.x, sc4.y, sc4.z, sc4.w };
            float activation[8];
            if constexpr (!AG32) {
#pragma unroll
                for (int row = 0; row < 8; ++row) activation[row] = sa[rowbase + row];
            }
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                auto raw = r4d_fp8::acc_zero();
#pragma unroll
                for (int k = group * 32; k < (group + 1) * 32; k += 16)
                    raw = r4d_fp8::mma(r4d_fp8::frag<128>(aa, wave_row * 16, k, lane),
                                       r4d_fp8::frag<128>(bb, wave_col * 16, k, lane), raw);
// A dropped row folds zeros (or NaN under a code-255 scale) and is written as 0.
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const float act_s = AG32 ? sa[(rowbase + row) * 4 + group] : activation[row];
                    total[row] += raw[row] * act_s * scales[group];
                }
                // Two groups' WMMA chains at a time: with all four in flight the kernel takes 104
                // VGPRs, 12 waves a SIMD at gfx1201's 24-register granule instead of 16.
                if (group == 1) sched_barrier();
            }
        }
        lds_barrier();
    }
#pragma unroll
    for (int row = 0; row < 8; ++row) {
        const int r = first + rowbase + row, n = col0 + mycol;
        if (r < end && n < m.N) y[(long)r * m.yr + n] = rv[row] ? f32_to_bf16(total[row]) : 0;
    }
}

/* The wide prefill form (P64): jobs of BM rows of one expert, blocks of BN columns, eight waves
 * as BM/16 row waves times 8/(BM/16) column waves, so a wave holds BN/(16*column waves) tiles of
 * 16x16 and reuses each A fragment across them. M32N64 reads every expert slice once per 32 rows
 * and a fragment pair per WMMA pair; at 57 rows an expert (2048 tokens) BM 64 halves the slice
 * reads, and a row wave past the run's end skips its compute, so the taller job costs no WMMA.
 *
 * Resident (K <= 256, down): the job's whole A tile sits in LDS for the block's CT column tiles,
 * walked as one stage sequence whose next stage (weight codes, exponents) is loaded while the
 * current one computes, across tile boundaries; A is read once per CT tiles instead of once per
 * column block. Otherwise (gate_up) A streams with the weights, a stage ahead.
 *
 * Each element keeps the row-group form's sequence: per 128 of K in order, per 32-wide group a
 * fresh WMMA pair from zero, folded as (raw * activation scale) * E8M0 scale and added, two
 * roundings and an add (the unit is built -ffp-contract=off). The tiles of a wave are separate
 * accumulators, so no element sees another order. `stage_out` writes the output through LDS in
 * 16-byte rows instead of a lane's 2-byte column stores. */
template <int BM, int BN, int StageK, int CT, bool Resident, bool AG32 = false>
struct MxP64 {
    static constexpr int Threads = 256, WR = BM / 16, WC = 8 / WR, TC = BN / (16 * WC),
                         KB = StageK / 128, SStep = AG32 ? 32 : 128;
    static constexpr int KR = 256, AK = Resident ? KR : StageK, PA = AK + 8, PB = StageK + 8,
                         PO = 2 * BN + 16;
    static constexpr int TPA = Threads / BM, ACh = StageK / 16 / TPA, RCh = KR / 16 / TPA;
    static constexpr int TPW = Threads / BN, WCh = StageK / 32 / TPW,
                         SAK = (Resident ? KR / 128 : KB) * (AG32 ? 4 : 1),
                         SACh = (BM * SAK + Threads - 1) / Threads;
    static constexpr int BB = BN * PB > BM * PO ? BN * PB : BM * PO;
    static constexpr int Lds = BM * PA + 16 * KB * BN + 4 * SAK * BM + BB + 4 * BM;
    // The waves a SIMD the LDS admits (128 KiB a WGP, a block's eight waves over four SIMDs):
    // stating it keeps the compiler from trading the stage registers for waves it cannot get.
    static constexpr int Waves = 2 * (131072 / Lds > 8 ? 8 : 131072 / Lds);
};
template <int BM, int BN, int StageK, int CT, bool Resident, bool AG32 = false>
__global__ __launch_bounds__(256)
    R4D_WAVES((MxP64<BM, BN, StageK, CT, Resident, AG32>::Waves)) void moe_mxfp4_p64_kernel(
        const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
        const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    using G = MxP64<BM, BN, StageK, CT, Resident, AG32>;
    constexpr int Threads = G::Threads, WC = G::WC, TC = G::TC, KB = G::KB, AK = G::AK, PA = G::PA,
                  PB = G::PB, SStep = G::SStep;
    constexpr int PO = G::PO, TPA = G::TPA, TPW = G::TPW, SAK = G::SAK, SACh = G::SACh;
    static_assert(BM % 16 == 0 && 8 % G::WR == 0 && TC >= 1 && TC * 16 * WC == BN &&
                      (Resident || CT == 1) && G::ACh >= 1 && G::WCh >= 1 && BN * KB <= Threads &&
                      (AG32 || BM * SAK <= Threads) && G::Lds <= 65536,
                  "stage chunks must divide evenly over the block, in 64 KiB of LDS");
    __shared__ __align__(16) uint8_t aa[BM * PA], bb[G::BB];
    __shared__ __align__(16) float ss[4 * KB * BN], sa[SAK * BM];
    __shared__ int src[BM];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wave_row = wave / WC,
              wave_col = wave % WC;
    const int colb = blockIdx.x * (BN * CT), job = blockIdx.y,
              tail = offset[m.experts] / BM + m.experts;
    if (job >= tail) {
        const int r0 = offset[m.experts] + (job - tail) * BM, rows = min(r0 + BM, m.T) - r0;
        for (int i = tid; i < rows * BN * CT; i += Threads) {
            const int n = colb + i % (BN * CT);
            if (n < m.N) y[(long)(r0 + i / (BN * CT)) * m.yr + n] = 0;
        }
        return;
    }
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (offset[mid] / BM + mid <= job)
            lo = mid;
        else
            hi = mid;
    }
    const int first = offset[lo] + (job - (offset[lo] / BM + lo)) * BM,
              end = min(first + BM, offset[lo + 1]);
    if (first >= end) return;
    const int cls = lo & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], lo / 2);
    if (tid < BM) {
        const int r = first + tid, flat = r < end ? sorted[r] : -1;
        const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
        src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
    }
    lds_barrier();
    // A thread's A chunks share one row and its weight chunks one column, so each keeps a single
    // row pointer; neighbouring threads cover neighbouring 16 bytes, as one coalesced row.
    const int arow = tid / TPA, a0 = tid % TPA, a_src = src[arow];
    const uint8_t* ap = a + (long)max(a_src, 0) * m.ar + a0 * 16;
    const int wcol = tid / TPW, w0c = tid % TPW, ecol = tid / KB, ekb = tid % KB;
    const int rowbase = wave_row * 16 + (lane >> 4) * 8, colw = wave_col * 16 * TC;
    const bool live = first + wave_row * 16 < end;
    const uint8_t *wp = w, *ep = ws;
    bool wvalid = false, evalid = false;
    auto columns = [&](int col0) {
        const int wn = col0 + wcol, wi = wn % pw, en = col0 + ecol, ei = en % pw;
        wvalid = wn < m.N && wi < cw;
        wp = w + (long)((wn / pw) * cw + wi) * m.wrow[cls] + w0c * 16;
        evalid = tid < BN * KB && en < m.N && ei < cw;
        ep = ws + (long)((en / pw) * cw + ei) * m.srow[cls];
    };
    if constexpr (Resident) {
#pragma unroll
        for (int i = 0; i < G::RCh; ++i) {
            const int d = (a0 + i * TPA) * 16;
            r4d_u32x4 v{ 0, 0, 0, 0 };
            if (a_src >= 0 && d < kc) __builtin_memcpy(&v, ap + i * TPA * 16, 16);
            *reinterpret_cast<r4d_u32x4*>(aa + arow * PA + d) = v;
        }
#pragma unroll
        for (int i = 0; i < SACh; ++i) {
            const int j = tid + i * Threads;
            if (j < BM * SAK) {
                const int sr = src[j % BM], sg = j / BM;
                sa[j] = (sr >= 0 && sg * SStep < kc) ? as[(long)sr * m.asr + sg] : 0.0f;
            }
        }
    }
    const int ksn = (kc + StageK - 1) / StageK,
              tiles = Resident ? min(CT, (m.N - colb + BN - 1) / BN) : 1, S = tiles * ksn;
    r4d_u32x4 ra[Resident ? 1 : G::ACh], rw[G::WCh];
    uint32_t re = 0x7f7f7f7fu;
    float rsa[SACh]{};
    int cur = -1;
    auto load = [&](int s) {
        const int tile = s / ksn, k0 = (s - tile * ksn) * StageK;
        if (tile != cur) {
            cur = tile;
            columns(colb + tile * BN);
        }
        if constexpr (!Resident) {
#pragma unroll
            for (int i = 0; i < G::ACh; ++i) {
                ra[i] = r4d_u32x4{ 0, 0, 0, 0 };
                if (a_src >= 0 && k0 + (a0 + i * TPA) * 16 < kc)
                    __builtin_memcpy(&ra[i], ap + k0 + i * TPA * 16, 16);
            }
#pragma unroll
            for (int i = 0; i < SACh; ++i) {
                const int j = tid + i * Threads;
                if (j < BM * SAK) {
                    const int sr = src[j % BM], sg = j / BM;
                    rsa[i] = (sr >= 0 && k0 + sg * SStep < kc) ? as[(long)sr * m.asr + k0 / SStep + sg] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < G::WCh; ++i) {
            rw[i] = r4d_u32x4{ 0, 0, 0, 0 };
            if (wvalid && k0 + (w0c + i * TPW) * 32 < kc)
                rw[i] = mx_ldg16(wp + k0 / 2 + i * TPW * 16);
        }
        re = 0x7f7f7f7fu;
        if (evalid && k0 + ekb * 128 < kc) re = mx_ldg4(ep + (k0 + ekb * 128) / 32);
    };
    auto store = [&]() {
        if constexpr (!Resident) {
#pragma unroll
            for (int i = 0; i < G::ACh; ++i)
                *reinterpret_cast<r4d_u32x4*>(aa + arow * PA + (a0 + i * TPA) * 16) = ra[i];
#pragma unroll
            for (int i = 0; i < SACh; ++i) {
                const int j = tid + i * Threads;
                if (j < BM * SAK) sa[j] = rsa[i];
            }
        }
#pragma unroll
        for (int i = 0; i < G::WCh; ++i) {
#pragma unroll
            for (int t = 0; t < 4; ++t)
                *reinterpret_cast<uint2*>(bb + wcol * PB + (w0c + i * TPW) * 32 + 8 * t) =
                    mx_codes8(rw[i][t]);
        }
        if (tid < BN * KB) {
// E8M0 maps directly to the F32 exponent field; code zero is 2^-127, a representable
// subnormal, and code 255 is NaN.
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t exp = (re >> (8 * g)) & 0xffu;
                ss[(ekb * 4 + g) * BN + ecol] =
                    __uint_as_float(exp == 255 ? 0x7fc00000u
                                    : exp      ? (exp << 23)
                                               : 0x00400000u);
            }
        }
    };
    r4d_fp8::f8v total[TC];
#pragma unroll
    for (int t = 0; t < TC; ++t) total[t] = r4d_fp8::acc_zero();
    auto compute = [&](int s) {
        const int k0 = (s % ksn) * StageK;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            if (k0 + kb * 128 >= kc) break;
            const float* sar = sa + (Resident ? k0 / 128 + kb : kb) * BM + rowbase;
            float activation[8];
            if constexpr (!AG32) {
#pragma unroll
                for (int row = 0; row < 8; ++row) activation[row] = sar[row];
            }
            const int ka = (Resident ? k0 : 0) + kb * 128;
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                const float* sarg = sa + ((Resident ? k0 / 128 + kb : kb) * 4 + group) * BM + rowbase;
                if constexpr (AG32) {
#pragma unroll
                    for (int row = 0; row < 8; ++row) activation[row] = sarg[row];
                }
                const auto fa0 = r4d_fp8::frag<AK>(aa, wave_row * 16, ka + group * 32, lane);
                const auto fa1 = r4d_fp8::frag<AK>(aa, wave_row * 16, ka + group * 32 + 16, lane);
#pragma unroll
                for (int t = 0; t < TC; ++t) {
                    auto raw = r4d_fp8::mma(
                        fa0, r4d_fp8::frag<StageK>(bb, colw + t * 16, kb * 128 + group * 32, lane),
                        r4d_fp8::acc_zero());
                    raw = r4d_fp8::mma(
                        fa1,
                        r4d_fp8::frag<StageK>(bb, colw + t * 16, kb * 128 + group * 32 + 16, lane),
                        raw);
                    const float scale = ss[(kb * 4 + group) * BN + colw + t * 16 + (lane & 15)];
// A dropped row folds zeros (or NaN under a code-255 scale) and is written as 0.
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        total[t][row] += raw[row] * activation[row] * scale;
                }
                // One group's TC chains at a time: they already give the WMMA pipe independent
                // work, and a second group in flight would double the raw registers.
                sched_barrier();
            }
        }
    };
    auto epilogue = [&](int col0) {
        if (m.stage_out) {
            if (live) {
#pragma unroll
                for (int t = 0; t < TC; ++t) {
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        *reinterpret_cast<uint16_t*>(bb + (rowbase + row) * PO +
                                                     2 * (colw + t * 16 + (lane & 15))) =
                            src[rowbase + row] >= 0 ? f32_to_bf16(total[t][row]) : 0;
                }
            }
            lds_barrier();
            for (int j = tid; j < BM * BN / 8; j += Threads) {
                const int r = j / (BN / 8), c = (j % (BN / 8)) * 8, n = col0 + c;
                if (first + r >= end || n >= m.N) continue;
                const r4d_u32x4 v = *reinterpret_cast<const r4d_u32x4*>(bb + r * PO + 2 * c);
                uint16_t* dst = y + (long)(first + r) * m.yr + n;
                if (m.out16 && n + 8 <= m.N)
                    *reinterpret_cast<r4d_u32x4*>(dst) = v;
                else
                    for (int q = 0; q < 8 && n + q < m.N; ++q)
                        dst[q] = (uint16_t)(v[q / 2] >> (16 * (q & 1)));
            }
            lds_barrier();
        } else if (live) {
#pragma unroll
            for (int t = 0; t < TC; ++t) {
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = first + rowbase + row, n = col0 + colw + t * 16 + (lane & 15);
                    if (r < end && n < m.N)
                        y[(long)r * m.yr + n] =
                            src[rowbase + row] >= 0 ? f32_to_bf16(total[t][row]) : 0;
                }
            }
        }
    };
    load(0);
    for (int s = 0; s < S; ++s) {
        store();
        lds_barrier();
        if (s + 1 < S) load(s + 1);
        if (live) compute(s);
        lds_barrier();
        if (s % ksn == ksn - 1) {
            epilogue(colb + (s / ksn) * BN);
#pragma unroll
            for (int t = 0; t < TC; ++t) total[t] = r4d_fp8::acc_zero();
        }
    }
}

/* The decode form, expert-major: a block per (column block, expert) takes every row of its expert
 * in 16-row tiles, so an expert slice is read from memory once however its rows fall in the
 * sorted order (row groups re-read it once per group its run spans). Parallelism is column
 * blocks times touched experts. Split-K would sum partials in another order than the row-group
 * form and lose its bits, so each element keeps that form's sequence: per 128 of K in order, per
 * 32-wide group a fresh WMMA pair, folded as raw * activation scale * E8M0 scale.
 *
 * A stage of StageK of K is loaded into registers while the previous one computes from LDS; at
 * gate_up's K of 4096 the 256 stage measured fastest. Block row `experts` zeroes the dropped rows
 * past offset[experts]. */
/* The expert-major form for a short K, same per-element sequence as the one above: a block walks
 * ColTiles column tiles of 64, each over K in stages of StageK, as one stage sequence with the
 * next stage loaded into registers while the current one computes. At down's K of 256 a single
 * stage leaves a block nothing to overlap; 128 stages over four tiles give it eight, and halve
 * LDS and registers a block, so twice the blocks are resident. Measured fastest for down at
 * every routed-row count up to 16384, prefill forms included. A deeper prefetch, two-wave
 * blocks and non-temporal weight loads measured slower. */
typedef unsigned mx_u4 __attribute__((ext_vector_type(4)));
template <int StageK>
struct MxStage {
    static constexpr int Threads = 128, BN = 64, KB = StageK / 128;
    static constexpr int AChunks = StageK / Threads, WChunks = BN * StageK / 32 / Threads;
    static constexpr int SChunks = (BN * KB + Threads - 1) / Threads;
    mx_u4 a[AChunks], w[WChunks];
    uint32_t s[SChunks];
    float sa;
};
template <int StageK, int ColTiles, bool AG32 = false>
__global__ __launch_bounds__(128) void moe_mxfp4_expert_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    using St = MxStage<StageK>;
    constexpr int BN = St::BN, Threads = St::Threads, KB = St::KB, P = StageK + 8;
    constexpr int KS = KB * (AG32 ? 4 : 1), SStep = AG32 ? 32 : 128;
    static_assert(StageK % Threads == 0 && (BN * StageK / 32) % Threads == 0 && 16 * KS <= Threads,
                  "stage chunks must divide evenly over the block");
    __shared__ __align__(16) uint8_t aa[16 * P], bb[BN * P];
    __shared__ uint32_t ss[BN * KB];
    __shared__ float sa[16 * KS];
    __shared__ int src[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, e = blockIdx.y;
    const int colb = blockIdx.x * (BN * ColTiles);
    if (e == m.experts) {
        const int r0 = offset[m.experts];
        for (long i = tid; i < (long)(m.T - r0) * BN * ColTiles; i += Threads) {
            const int n = colb + (int)(i % (BN * ColTiles));
            if (n < m.N) y[(long)(r0 + i / (BN * ColTiles)) * m.yr + n] = 0;
        }
        return;
    }
    const int lo = offset[e], hi = offset[e + 1];
    if (lo >= hi) return;
    const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);
    const int ksn = (kc + StageK - 1) / StageK, tiles = min(ColTiles, (m.N - colb + BN - 1) / BN),
              S = tiles * ksn;
    const int rowbase = (lane >> 4) * 8, mycol = wave * 16 + (lane & 15);
    auto wrow = [&](int n, bool& valid) {
        const int within = n % pw;
        valid = n < m.N && within < cw;
        return (n / pw) * cw + within;
    };
    for (int r0 = lo; r0 < hi; r0 += 16) {
        __syncthreads();
        if (tid < 16) {
            const int r = r0 + tid, flat = r < hi ? sorted[r] : -1;
            const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
            src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
        }
        __syncthreads();
        bool rv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
        auto load = [&](int s, St& R) {
            const int col0 = ColTiles == 1 ? colb : colb + (s / ksn) * BN;
            const int k0 = ColTiles == 1 ? s * StageK : (s % ksn) * StageK;
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16, ar = src[r];
                R.a[i] = mx_u4{ 0, 0, 0, 0 };
                if (ar >= 0 && k0 + d < kc)
                    __builtin_memcpy(&R.a[i], a + (long)ar * m.ar + k0 + d, 16);
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                R.w[i] = mx_u4{ 0, 0, 0, 0 };
                if (valid && k0 + 2 * d < kc)
                    __builtin_memcpy(&R.w[i], w + (long)wn * m.wrow[cls] + k0 / 2 + d, 16);
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads, c = j / KB, kb = k0 + (j % KB) * 128;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                R.s[i] = 0x7f7f7f7fu;
                if (j < BN * KB && valid && kb < kc)
                    __builtin_memcpy(&R.s[i], ws + (long)wn * m.srow[cls] + kb / 32, 4);
            }
            if (tid < 16 * KS) {
                const int ar = src[tid / KS], k_off = k0 + (tid % KS) * SStep;
                R.sa = ar >= 0 && k_off < kc ? as[(long)ar * m.asr + k_off / SStep] : 0;
            }
        };
        auto store = [&](const St& R) {
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16;
                *reinterpret_cast<mx_u4*>(aa + r * P + d) = R.a[i];
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
#pragma unroll
                for (int t = 0; t < 4; ++t)
                    *reinterpret_cast<uint2*>(bb + c * P + 2 * d + 8 * t) = mx_codes8(R.w[i][t]);
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads;
                if (j < BN * KB) ss[j] = R.s[i];
            }
            if (tid < 16 * KS) sa[tid] = R.sa;
        };
        auto total = r4d_fp8::acc_zero();
        auto compute = [&](int s) {
            const int k0 = ColTiles == 1 ? s * StageK : (s % ksn) * StageK;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                if (k0 + kb * 128 >= kc) break;
                const uint32_t exps = ss[mycol * KB + kb];
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    auto raw = r4d_fp8::acc_zero();
#pragma unroll
                    for (int k = kb * 128 + group * 32; k < kb * 128 + (group + 1) * 32; k += 16)
                        raw = r4d_fp8::mma(r4d_fp8::frag<StageK>(aa, 0, k, lane),
                                           r4d_fp8::frag<StageK>(bb, wave * 16, k, lane), raw);
                    const uint32_t exp = (exps >> (8 * group)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
                    const int sidx = AG32 ? (kb * 4 + group) : kb;
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        if (rv[row]) total[row] += raw[row] * sa[(rowbase + row) * KS + sidx] * scale;
                }
            }
            if (ColTiles == 1 ? (s == ksn - 1) : (s % ksn == ksn - 1)) {
                const int n = (ColTiles == 1 ? colb : colb + (s / ksn) * BN) + mycol;
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = r0 + rowbase + row;
                    if (r < hi && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
                }
                total = r4d_fp8::acc_zero();
            }
        };
        St R;
        load(0, R);
        for (int s = 0; s < S; ++s) {
            store(R);
            __syncthreads();
            if (s + 1 < S) load(s + 1, R);
            compute(s);
            __syncthreads();
        }
    }
}

/* The small-M form at GLM's TP8 slices: expert-major with the same per-element sequence as the two
 * forms above, so their bytes. A verify pass of one stream routes 8 to 48 rows over as many
 * experts, and there those forms spend their time around the loads: an expert's block was a long
 * chain of short stages, and the blocks the LDS admitted came in rounds whose last one ran nearly
 * empty. This form shortens and thins the chain:
 *  - Block row y takes the y-th touched expert (a wave counts the non-empty runs by ballot), so the
 *    grid has min(experts, rows) + 1 rows rather than one an expert, most of them idle.
 *  - Weight codes stay packed in LDS and are decoded at the fragment read, which halves the
 *    weight tile; gate_up stages 512 of K, so a stage reads 256 bytes of each weight row where the
 *    256 stage read 128, and down reads its 128-byte rows whole over four column tiles.
 *  - Loads are unconditional from clamped addresses and masked at the store, so a store waits for
 *    its own stage and not the prefetch; weight rows load through global pointers, the barriers
 *    order LDS only, and a 128 of K reads its activation scales and eight fragment pairs before its
 *    WMMA chains. */
template <int StageK, bool AG32 = false, int BN_ = 64>
struct MxSmall {
    static constexpr int BN = BN_, Threads = BN * 2, KB = StageK / 128, PA = StageK + 8,
                         PB = StageK / 2 + 8;
    static constexpr int KS = KB * (AG32 ? 4 : 1), SStep = AG32 ? 32 : 128;
    static constexpr int AChunks = StageK / Threads, WChunks = BN * StageK / 32 / Threads,
                         SChunks = (BN * KB + Threads - 1) / Threads,
                         SAChunks = (16 * KS + Threads - 1) / Threads;
    mx_u4 a[AChunks], w[WChunks];
    uint32_t s[SChunks];
    float sa[SAChunks];
    uint32_t ok, sa_ok;
};
template <int StageK, int ColTiles, bool AG32 = false, int BN_ = 64>
__device__ __forceinline__ void moe_mxfp4_small_body(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m,
    int bx, int by, int gy) {
    using St = MxSmall<StageK, AG32, BN_>;
    constexpr int BN = St::BN, Threads = St::Threads, KB = St::KB, KS = St::KS,
                  SStep = St::SStep, PA = St::PA, PB = St::PB, OffPasses = (513 + Threads - 1) / Threads;
    static_assert(St::AChunks <= 8 && St::WChunks <= 16 && St::SChunks <= 4 &&
                      (AG32 || 16 * KB <= Threads) && St::SAChunks <= 32 && BN * PB >= 4 * 513,
                  "stage chunks must fit the load mask and the offsets the weight tile");
    __shared__ __align__(16) uint8_t aa[16 * PA], bb[BN * PB];
    __shared__ uint32_t ss[BN * KB];
    __shared__ float sa[16 * KS];
    __shared__ int src[16];
    __shared__ int pick;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int colb = bx * (BN * ColTiles);
    if (by == gy - 1) {
        const int r0 = offset[m.experts];
        for (long i = tid; i < (long)(m.T - r0) * BN * ColTiles; i += Threads) {
            const int n = colb + (int)(i % (BN * ColTiles));
            if (n < m.N) y[(long)(r0 + i / (BN * ColTiles)) * m.yr + n] = 0;
        }
        return;
    }
    {
        // The offsets in the weight tile, whose bytes are free until the first stage.
        int* offs = reinterpret_cast<int*>(bb);
#pragma unroll
        for (int q = 0; q < OffPasses; ++q) {
            const int x = tid + q * Threads;
            if (x <= m.experts) offs[x] = offset[x];
        }
        lds_barrier();
        if (wave == 0) {
            int want = by, found = -1;
            for (int base = 0; base < m.experts; base += 32) {
                const int x = base + lane;
                const bool live = x < m.experts && offs[x + 1] > offs[x];
                const uint32_t mask = __builtin_amdgcn_ballot_w32(live);
                const int n = __builtin_popcount(mask);
                if (want < n) {
                    const uint32_t below = mask & ((1u << lane) - 1u);
                    found = base + __builtin_ctz(__builtin_amdgcn_ballot_w32(
                                       live && __builtin_popcount(below) == want));
                    break;
                }
                want -= n;
            }
            if (lane == 0) pick = found;
        }
        lds_barrier();
    }
    const int e = pick;
    if (e < 0) return;
    const int lo = offset[e], hi = offset[e + 1];
    const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
    const auto* w = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
    const auto* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);
    const int ksn = (kc + StageK - 1) / StageK, tiles = min(ColTiles, (m.N - colb + BN - 1) / BN),
              S = tiles * ksn;
    const int rowbase = (lane >> 4) * 8, mycol = wave * 16 + (lane & 15);
    auto wrow = [&](int n, bool& valid) {
        const int within = n % pw;
        valid = n < m.N && within < cw;
        return (n / pw) * cw + within;
    };
    for (int r0 = lo; r0 < hi; r0 += 16) {
        lds_barrier();
        if (tid < 16) {
            const int r = r0 + tid, flat = r < hi ? sorted[r] : -1;
            const int ar = flat < 0 ? -1 : m.sorted_a ? r : flat / m.topk;
            src[tid] = ar >= 0 && ar < m.Arows ? ar : -1;
        }
        lds_barrier();
        bool rv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) rv[j] = src[rowbase + j] >= 0;
        auto load = [&](int s, St& L) {
            const int col0 = colb + (s / ksn) * BN, k0 = (s % ksn) * StageK;
            uint32_t ok = 0;
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16, ar = src[r];
                const bool v = ar >= 0 && k0 + d < kc;
                __builtin_memcpy(&L.a[i], a + (v ? (long)ar * m.ar + k0 + d : 0), 16);
                ok |= (uint32_t)v << i;
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                const bool v = valid && k0 + 2 * d < kc;
                const r4d_u32x4 q = mx_ldg16(w + (v ? (long)wn * m.wrow[cls] + k0 / 2 + d : 0));
                L.w[i] = mx_u4{ q[0], q[1], q[2], q[3] };
                ok |= (uint32_t)v << (8 + i);
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads, c = j / KB, kb = k0 + (j % KB) * 128;
                bool valid;
                const int wn = wrow(col0 + c, valid);
                const bool v = j < BN * KB && valid && kb < kc;
                L.s[i] = mx_ldg4(ws + (v ? (long)wn * m.srow[cls] + kb / 32 : 0));
                ok |= (uint32_t)v << (24 + i);
            }
            uint32_t sa_ok = 0;
#pragma unroll
            for (int i = 0; i < St::SAChunks; ++i) {
                const int j = tid + i * Threads, r = (j / KS) & 15, g = j % KS;
                const int ar = src[r], k_off = k0 + g * SStep;
                const bool v = j < 16 * KS && ar >= 0 && k_off < kc;
                L.sa[i] = as[v ? (long)ar * m.asr + k_off / SStep : 0];
                sa_ok |= (uint32_t)v << i;
            }
            L.ok = ok;
            L.sa_ok = sa_ok;
        };
        auto store = [&](const St& L) {
#pragma unroll
            for (int i = 0; i < St::AChunks; ++i) {
                const int j = tid + i * Threads, r = j / (StageK / 16),
                          d = (j % (StageK / 16)) * 16;
                *reinterpret_cast<mx_u4*>(aa + r * PA + d) =
                    (L.ok >> i) & 1u ? L.a[i] : mx_u4{ 0, 0, 0, 0 };
            }
#pragma unroll
            for (int i = 0; i < St::WChunks; ++i) {
                const int j = tid + i * Threads, c = j / (StageK / 32),
                          d = (j % (StageK / 32)) * 16;
                const mx_u4 q = (L.ok >> (8 + i)) & 1u ? L.w[i] : mx_u4{ 0, 0, 0, 0 };
                *reinterpret_cast<uint2*>(bb + c * PB + d) = uint2{ q[0], q[1] };
                *reinterpret_cast<uint2*>(bb + c * PB + d + 8) = uint2{ q[2], q[3] };
            }
#pragma unroll
            for (int i = 0; i < St::SChunks; ++i) {
                const int j = tid + i * Threads;
                if (j < BN * KB) ss[j] = (L.ok >> (24 + i)) & 1u ? L.s[i] : 0x7f7f7f7fu;
            }
#pragma unroll
            for (int i = 0; i < St::SAChunks; ++i) {
                const int j = tid + i * Threads;
                if (j < 16 * KS)
                    sa[(j % KS) * 16 + j / KS] = (L.sa_ok >> i) & 1u ? L.sa[i] : 0.f;
            }
        };
        auto total = r4d_fp8::acc_zero();
        auto compute = [&](int s) {
            const int k0 = (s % ksn) * StageK;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                if (k0 + kb * 128 >= kc) break;
                const uint32_t exps = ss[mycol * KB + kb];
                float act[8];
                if constexpr (!AG32) {
#pragma unroll
                    for (int row = 0; row < 8; ++row) act[row] = sa[kb * 16 + rowbase + row];
                }
                r4d_fp8::i2v fa[8], fb[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int k = kb * 128 + 16 * t;
                    fa[t] = r4d_fp8::frag<StageK>(aa, 0, k, lane);
                    const uint2 v = mx_codes8(
                        *reinterpret_cast<const uint32_t*>(bb + mycol * PB + (k + rowbase) / 2));
                    fb[t] = r4d_fp8::i2v{ (int)v.x, (int)v.y };
                }
                r4d_fp8::f8v raw[4];
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    raw[g] = r4d_fp8::mma(fa[2 * g], fb[2 * g], r4d_fp8::acc_zero());
#pragma unroll
                for (int g = 0; g < 4; ++g) raw[g] = r4d_fp8::mma(fa[2 * g + 1], fb[2 * g + 1], raw[g]);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t exp = (exps >> (8 * g)) & 0xffu;
                    const float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                                        : exp      ? (exp << 23)
                                                                   : 0x00400000u);
                    const float* act_g = sa + (kb * 4 + g) * 16 + rowbase;
#pragma unroll
                    for (int row = 0; row < 8; ++row)
                        if (rv[row]) total[row] += raw[g][row] * (AG32 ? act_g[row] : act[row]) * scale;
                }
            }
            if (s % ksn == ksn - 1) {
                const int n = colb + (s / ksn) * BN + mycol;
#pragma unroll
                for (int row = 0; row < 8; ++row) {
                    const int r = r0 + rowbase + row;
                    if (r < hi && n < m.N) y[(long)r * m.yr + n] = f32_to_bf16(total[row]);
                }
                total = r4d_fp8::acc_zero();
            }
        };
        St L;
        load(0, L);
        for (int s = 0; s < S; ++s) {
            store(L);
            lds_barrier();
            if (s + 1 < S) load(s + 1, L);
            compute(s);
            lds_barrier();
        }
    }
}

template <int StageK, int ColTiles, bool AG32 = false>
__global__ __launch_bounds__(128) void moe_mxfp4_small_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m) {
    moe_mxfp4_small_body<StageK, ColTiles, AG32>(a, as, w0, s0, w1, s1, sorted, offset, y, m,
                                                 (int)blockIdx.x, (int)blockIdx.y, (int)gridDim.y);
}

template <int StageK, int ColTiles, bool AG32, class CH, int BN_ = 64>
__global__ __launch_bounds__(BN_ * 2) void moe_mxfp4_small_chain_kernel(
    const uint8_t* a, const float* as, const void* w0, const void* s0, const void* w1,
    const void* s1, const int* sorted, const int* offset, uint16_t* y, MxMeta m, int nx, int gy) {
    if (CH::on) r4d_chain_wait();
    const int bid = (int)blockIdx.x;
    const int by = bid / nx;
    const int bx = bid - by * nx;
    if (by < gy) {
        moe_mxfp4_small_body<StageK, ColTiles, AG32, BN_>(a, as, w0, s0, w1, s1, sorted, offset, y, m,
                                                          bx, by, gy);
    }
    if (CH::on) r4d_chain_done();
}

__device__ __forceinline__ float mx_dot32_f32(r4d_u32x4 q, const float* __restrict__ af) {
    float gdot = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint2 fp8x8 = mx_codes8(q[w]);
        const v2f p01 = r4d_fp8::e4m3_pk<false>(fp8x8.x);
        const v2f p23 = r4d_fp8::e4m3_pk<true>(fp8x8.x);
        const v2f p45 = r4d_fp8::e4m3_pk<false>(fp8x8.y);
        const v2f p67 = r4d_fp8::e4m3_pk<true>(fp8x8.y);
        const float4 a0 = *(const float4*)(af + w * 8 + 0);
        const float4 a1 = *(const float4*)(af + w * 8 + 4);
        gdot += p01.x * a0.x + p01.y * a0.y + p23.x * a0.z + p23.y * a0.w
              + p45.x * a1.x + p45.y * a1.y + p67.x * a1.z + p67.y * a1.w;
    }
    return gdot;
}

__device__ __forceinline__ float mx_e8m0_f32(uint32_t exp) {
    return __uint_as_float(exp == 255u ? 0x7fc00000u : exp ? (exp << 23) : 0x00400000u);
}

// 256B-per-row low-VGPR zero-weight-LDS RDNA4 v_dot4_f32_fp8_fp8 MXFP4 x MXFP8(ag32) decode/verify GEMV:
// BN=16 output columns per 128-thread WG (8 rows x 16 sub-lanes = 256B contiguous weight loads/row, ONLY 2 DRAM pages/wave!),
// 1-stage low-VGPR double-buffered prefetch (<56 VGPRs = 16 waves/SIMD max occupancy), wave-0 L2 offset scan.
template <int KBLOCKS, class CH>
__global__ __launch_bounds__(128) void moe_mxfp4_dot4_ag32_chain_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ as,
    const void* w0, const void* s0, const void* w1, const void* s1,
    const int* __restrict__ sorted, const int* __restrict__ offset,
    uint16_t* __restrict__ y, MxMeta m, int nx, int gy) {
    if (CH::on) r4d_chain_wait();
    const int bid = (int)blockIdx.x;
    const int by  = bid / nx;
    const int bx  = bid - by * nx;
    if (by < gy) {
        __shared__ __align__(16) uint2 s_aq[2][64][5];
        __shared__ float s_as[2][68];
        __shared__ int s_pick;

        const int tid  = (int)threadIdx.x;
        const int lane = tid & 31;
        const int wave = tid >> 5;
        const int colb = bx * 16;

        if (by == gy - 1) {
            const int r0 = offset[m.experts];
            for (long i = tid; i < (long)(m.T - r0) * 16; i += 128) {
                const int n = colb + (int)(i & 15);
                if (n < m.N) y[(long)(r0 + (i >> 4)) * m.yr + n] = 0;
            }
        } else {
            if (wave == 0) {
                int want = by, found = -1;
                for (int base = 0; base < m.experts; base += 32) {
                    const int x = base + lane;
                    const bool live = x < m.experts && offset[x + 1] > offset[x];
                    const uint32_t mask = __builtin_amdgcn_ballot_w32(live);
                    const int n = __builtin_popcount(mask);
                    if (want < n) {
                        const uint32_t below = mask & ((1u << lane) - 1u);
                        found = base + __builtin_ctz(__builtin_amdgcn_ballot_w32(
                                           live && __builtin_popcount(below) == want));
                        break;
                    }
                    want -= n;
                }
                if (lane == 0) s_pick = found;
            }
            lds_barrier();

            const int e = s_pick;
            if (e >= 0) {
                const int lo = offset[e], hi = offset[e + 1];
                const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
                const int ng = (KBLOCKS == 2) ? 24 : ((KBLOCKS == 4) ? 64 : (kc >> 5));
                const int kblocks = (KBLOCKS > 0) ? KBLOCKS : ((ng + 15) >> 4);
                const uint8_t* w  = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
                const uint8_t* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);

                const int row_id = tid >> 4; // 0..7
                const int sub    = tid & 15; // 0..15 -> 256B contiguous per row, 2 rows/wave!
                const int c0 = colb + row_id;
                const int c1 = colb + 8 + row_id;
                const int wi0 = c0 % pw, wi1 = c1 % pw;
                const bool v0 = (c0 < m.N && wi0 < cw);
                const bool v1 = (c1 < m.N && wi1 < cw);
                const int wn0 = (c0 / pw) * cw + wi0;
                const int wn1 = (c1 / pw) * cw + wi1;
                const uint8_t* wp0 = w  + (long)(v0 ? wn0 : 0) * m.wrow[cls];
                const uint8_t* wp1 = w  + (long)(v1 ? wn1 : 0) * m.wrow[cls];
                const uint8_t* ep0 = ws + (long)(v0 ? wn0 : 0) * m.srow[cls];
                const uint8_t* ep1 = ws + (long)(v1 ? wn1 : 0) * m.srow[cls];

                auto dot32 = [](const r4d_u32x4& q, const uint2 af[4]) -> float {
                    const uint2 wf0 = mx_codes8(q[0]);
                    const uint2 wf1 = mx_codes8(q[1]);
                    const uint2 wf2 = mx_codes8(q[2]);
                    const uint2 wf3 = mx_codes8(q[3]);
                    float d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf0.x, af[0].x, 0.0f);
                    d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf0.y, af[0].y, d);
                    d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf1.x, af[1].x, d);
                    d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf1.y, af[1].y, d);
                    d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf2.x, af[2].x, d);
                    d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf2.y, af[2].y, d);
                    d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf3.x, af[3].x, d);
                    d = __builtin_amdgcn_dot4_f32_fp8_fp8(wf3.y, af[3].y, d);
                    return d;
                };

                for (int r0 = lo; r0 < hi; r0 += 2) {
                    const bool has1 = (r0 + 1 < hi);
                    const int flat0 = sorted[r0];
                    const int flat1 = has1 ? sorted[r0 + 1] : -1;
                    const int ar0 = (flat0 < 0) ? -1 : (m.sorted_a ? r0 : flat0 / m.topk);
                    const int ar1 = (flat1 < 0) ? -1 : (m.sorted_a ? (r0 + 1) : flat1 / m.topk);
                    const bool ok0 = (ar0 >= 0 && ar0 < m.Arows);
                    const bool ok1 = (has1 && ar1 >= 0 && ar1 < m.Arows);

                    lds_barrier();
                    if (ok0) {
                        const uint8_t* ap0 = a  + (long)ar0 * m.ar;
                        const float*  asp0 = as + (long)ar0 * m.asr;
                        for (int idx = tid; idx < ng * 4; idx += 128) {
                            const int g = idx >> 2, w_sub = idx & 3;
                            s_aq[0][g][w_sub] = *(const uint2*)(ap0 + g * 32 + w_sub * 8);
                        }
                        if (tid < ng) s_as[0][tid] = asp0[tid];
                    }
                    if (ok1) {
                        const uint8_t* ap1 = a  + (long)ar1 * m.ar;
                        const float*  asp1 = as + (long)ar1 * m.asr;
                        for (int idx = tid; idx < ng * 4; idx += 128) {
                            const int g = idx >> 2, w_sub = idx & 3;
                            s_aq[1][g][w_sub] = *(const uint2*)(ap1 + g * 32 + w_sub * 8);
                        }
                        if (tid < ng) s_as[1][tid] = asp1[tid];
                    }
                    lds_barrier();

                    float acc0_c0 = 0.0f, acc0_c1 = 0.0f;
                    float acc1_c0 = 0.0f, acc1_c1 = 0.0f;
                    if (ok0 || ok1) {
                        if constexpr (KBLOCKS == 2) {
                            r4d_u32x4 q0_0, q1_0, q0_1, q1_1;
                            uint8_t e0_0 = 0, e1_0 = 0, e0_1 = 0, e1_1 = 0;
                            if (v0) { q0_0 = mx_ldg16(wp0 + sub * 16); e0_0 = ep0[sub]; }
                            if (v1) { q1_0 = mx_ldg16(wp1 + sub * 16); e1_0 = ep1[sub]; }
                            if (sub < 8) {
                                if (v0) { q0_1 = mx_ldg16(wp0 + (16 + sub) * 16); e0_1 = ep0[16 + sub]; }
                                if (v1) { q1_1 = mx_ldg16(wp1 + (16 + sub) * 16); e1_1 = ep1[16 + sub]; }
                            }
                            {
                                uint2 af0[4], af1[4];
                                float as0 = 0.0f, as1 = 0.0f;
                                if (ok0) { for (int wu = 0; wu < 4; ++wu) af0[wu] = s_aq[0][sub][wu]; as0 = s_as[0][sub]; }
                                if (ok1) { for (int wu = 0; wu < 4; ++wu) af1[wu] = s_aq[1][sub][wu]; as1 = s_as[1][sub]; }
                                if (v0) {
                                    const float wsc = mx_e8m0_f32(e0_0);
                                    if (ok0) acc0_c0 += (dot32(q0_0, af0) * as0) * wsc;
                                    if (ok1) acc1_c0 += (dot32(q0_0, af1) * as1) * wsc;
                                }
                                if (v1) {
                                    const float wsc = mx_e8m0_f32(e1_0);
                                    if (ok0) acc0_c1 += (dot32(q1_0, af0) * as0) * wsc;
                                    if (ok1) acc1_c1 += (dot32(q1_0, af1) * as1) * wsc;
                                }
                            }
                            if (sub < 8) {
                                const int g = 16 + sub;
                                uint2 af0[4], af1[4];
                                float as0 = 0.0f, as1 = 0.0f;
                                if (ok0) { for (int wu = 0; wu < 4; ++wu) af0[wu] = s_aq[0][g][wu]; as0 = s_as[0][g]; }
                                if (ok1) { for (int wu = 0; wu < 4; ++wu) af1[wu] = s_aq[1][g][wu]; as1 = s_as[1][g]; }
                                if (v0) {
                                    const float wsc = mx_e8m0_f32(e0_1);
                                    if (ok0) acc0_c0 += (dot32(q0_1, af0) * as0) * wsc;
                                    if (ok1) acc1_c0 += (dot32(q0_1, af1) * as1) * wsc;
                                }
                                if (v1) {
                                    const float wsc = mx_e8m0_f32(e1_1);
                                    if (ok0) acc0_c1 += (dot32(q1_1, af0) * as0) * wsc;
                                    if (ok1) acc1_c1 += (dot32(q1_1, af1) * as1) * wsc;
                                }
                            }
                        } else if constexpr (KBLOCKS == 4) {
                            r4d_u32x4 q0_cur, q1_cur;
                            uint8_t e0_cur = 0, e1_cur = 0;
                            if (v0) { q0_cur = mx_ldg16(wp0 + sub * 16); e0_cur = ep0[sub]; }
                            if (v1) { q1_cur = mx_ldg16(wp1 + sub * 16); e1_cur = ep1[sub]; }
#pragma unroll
                            for (int gk = 0; gk < 4; ++gk) {
                                r4d_u32x4 q0_nxt, q1_nxt;
                                uint8_t e0_nxt = 0, e1_nxt = 0;
                                if (gk + 1 < 4) {
                                    const int gn = (gk + 1) * 16 + sub;
                                    if (v0) { q0_nxt = mx_ldg16(wp0 + gn * 16); e0_nxt = ep0[gn]; }
                                    if (v1) { q1_nxt = mx_ldg16(wp1 + gn * 16); e1_nxt = ep1[gn]; }
                                }
                                const int g = gk * 16 + sub;
                                uint2 af0[4], af1[4];
                                float as0 = 0.0f, as1 = 0.0f;
                                if (ok0) { for (int wu = 0; wu < 4; ++wu) af0[wu] = s_aq[0][g][wu]; as0 = s_as[0][g]; }
                                if (ok1) { for (int wu = 0; wu < 4; ++wu) af1[wu] = s_aq[1][g][wu]; as1 = s_as[1][g]; }
                                if (v0) {
                                    const float wsc = mx_e8m0_f32(e0_cur);
                                    if (ok0) acc0_c0 += (dot32(q0_cur, af0) * as0) * wsc;
                                    if (ok1) acc1_c0 += (dot32(q0_cur, af1) * as1) * wsc;
                                }
                                if (v1) {
                                    const float wsc = mx_e8m0_f32(e1_cur);
                                    if (ok0) acc0_c1 += (dot32(q1_cur, af0) * as0) * wsc;
                                    if (ok1) acc1_c1 += (dot32(q1_cur, af1) * as1) * wsc;
                                }
                                q0_cur = q0_nxt; q1_cur = q1_nxt;
                                e0_cur = e0_nxt; e1_cur = e1_nxt;
                            }
                        } else {
                            for (int gk = 0; gk < kblocks; ++gk) {
                                const int g = gk * 16 + sub;
                                if (g >= ng) break;
                                uint2 af0[4], af1[4];
                                float as0 = 0.0f, as1 = 0.0f;
                                if (ok0) { for (int wu = 0; wu < 4; ++wu) af0[wu] = s_aq[0][g][wu]; as0 = s_as[0][g]; }
                                if (ok1) { for (int wu = 0; wu < 4; ++wu) af1[wu] = s_aq[1][g][wu]; as1 = s_as[1][g]; }
                                if (v0) {
                                    const r4d_u32x4 q = mx_ldg16(wp0 + g * 16);
                                    const float wsc = mx_e8m0_f32(ep0[g]);
                                    if (ok0) acc0_c0 += (dot32(q, af0) * as0) * wsc;
                                    if (ok1) acc1_c0 += (dot32(q, af1) * as1) * wsc;
                                }
                                if (v1) {
                                    const r4d_u32x4 q = mx_ldg16(wp1 + g * 16);
                                    const float wsc = mx_e8m0_f32(ep1[g]);
                                    if (ok0) acc0_c1 += (dot32(q, af0) * as0) * wsc;
                                    if (ok1) acc1_c1 += (dot32(q, af1) * as1) * wsc;
                                }
                            }
                        }
                    }

                    acc0_c0 += r4d_xor_lane<1>(acc0_c0);
                    acc0_c0 += r4d_xor_lane<2>(acc0_c0);
                    acc0_c0 += r4d_xor_lane<4>(acc0_c0);
                    acc0_c0 += r4d_xor_lane<8>(acc0_c0);
                    acc0_c1 += r4d_xor_lane<1>(acc0_c1);
                    acc0_c1 += r4d_xor_lane<2>(acc0_c1);
                    acc0_c1 += r4d_xor_lane<4>(acc0_c1);
                    acc0_c1 += r4d_xor_lane<8>(acc0_c1);
                    if (sub == 0) {
                        if (c0 < m.N) y[(long)r0 * m.yr + c0] = (ok0 && v0) ? f32_to_bf16(acc0_c0) : 0;
                        if (c1 < m.N) y[(long)r0 * m.yr + c1] = (ok0 && v1) ? f32_to_bf16(acc0_c1) : 0;
                    }
                    if (has1) {
                        acc1_c0 += r4d_xor_lane<1>(acc1_c0);
                        acc1_c0 += r4d_xor_lane<2>(acc1_c0);
                        acc1_c0 += r4d_xor_lane<4>(acc1_c0);
                        acc1_c0 += r4d_xor_lane<8>(acc1_c0);
                        acc1_c1 += r4d_xor_lane<1>(acc1_c1);
                        acc1_c1 += r4d_xor_lane<2>(acc1_c1);
                        acc1_c1 += r4d_xor_lane<4>(acc1_c1);
                        acc1_c1 += r4d_xor_lane<8>(acc1_c1);
                        if (sub == 0) {
                            if (c0 < m.N) y[(long)(r0 + 1) * m.yr + c0] = (ok1 && v0) ? f32_to_bf16(acc1_c0) : 0;
                            if (c1 < m.N) y[(long)(r0 + 1) * m.yr + c1] = (ok1 && v1) ? f32_to_bf16(acc1_c1) : 0;
                        }
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

// High-occupancy zero-weight-LDS coalesced 128B-cacheline MXFP4 x MXFP8(ag32) decode/verify GEMV:
// BN=32 output columns per 128-thread WG (16 rows x 8 sub-lanes = 128B contiguous weight loads/row,
// 2 rows/sub-warp in flight simultaneously), processing 1..2 tokens per pass for any K <= 2048 (K%256==0).
template <class CH>
__global__ __launch_bounds__(128) void moe_mxfp4_gemv_ag32_chain_kernel(
    const uint8_t* __restrict__ a, const float* __restrict__ as,
    const void* w0, const void* s0, const void* w1, const void* s1,
    const int* __restrict__ sorted, const int* __restrict__ offset,
    uint16_t* __restrict__ y, MxMeta m, int nx, int gy) {
    if (CH::on) r4d_chain_wait();
    const int bid = (int)blockIdx.x;
    const int by  = bid / nx;
    const int bx  = bid - by * nx;
    if (by < gy) {
        __shared__ __align__(16) float s_af[2][2048];
        __shared__ int s_pick;

        const int tid  = (int)threadIdx.x;
        const int lane = tid & 31;
        const int wave = tid >> 5;
        const int colb = bx * 32;

        if (by == gy - 1) {
            const int r0 = offset[m.experts];
            for (long i = tid; i < (long)(m.T - r0) * 32; i += 128) {
                const int n = colb + (int)(i & 31);
                if (n < m.N) y[(long)(r0 + (i >> 5)) * m.yr + n] = 0;
            }
        } else {
            int* offs = reinterpret_cast<int*>(s_af[0]);
#pragma unroll
            for (int q = 0; q < 5; ++q) {
                const int x = tid + q * 128;
                if (x <= m.experts) offs[x] = offset[x];
            }
            lds_barrier();
            if (wave == 0) {
                int want = by, found = -1;
                for (int base = 0; base < m.experts; base += 32) {
                    const int x = base + lane;
                    const bool live = x < m.experts && offs[x + 1] > offs[x];
                    const uint32_t mask = __builtin_amdgcn_ballot_w32(live);
                    const int n = __builtin_popcount(mask);
                    if (want < n) {
                        const uint32_t below = mask & ((1u << lane) - 1u);
                        found = base + __builtin_ctz(__builtin_amdgcn_ballot_w32(
                                           live && __builtin_popcount(below) == want));
                        break;
                    }
                    want -= n;
                }
                if (lane == 0) s_pick = found;
            }
            lds_barrier();

            const int e = s_pick;
            if (e >= 0) {
                const int lo = offset[e], hi = offset[e + 1];
                const int cls = e & 1, kc = m.k[cls], pw = m.N / m.parts, cw = m.n[cls] / m.parts;
                const uint8_t* w  = entry(cls ? w1 : w0, m.wstep[cls], e / 2);
                const uint8_t* ws = entry(cls ? s1 : s0, m.sstep[cls], e / 2);

                const int row_id = tid >> 3; // 0..15
                const int sub    = tid & 7;  // 0..7 -> 8 x 16B = 128B coalesced weight cache line!
                const int c0 = colb + row_id;
                const int c1 = colb + 16 + row_id;
                const int w0_in = c0 % pw, w1_in = c1 % pw;
                const bool v0 = (c0 < m.N && w0_in < cw);
                const bool v1 = (c1 < m.N && w1_in < cw);
                const int wn0 = (c0 / pw) * cw + w0_in;
                const int wn1 = (c1 / pw) * cw + w1_in;
                const uint8_t* wp0 = w  + (long)(v0 ? wn0 : 0) * m.wrow[cls];
                const uint8_t* wp1 = w  + (long)(v1 ? wn1 : 0) * m.wrow[cls];
                const uint8_t* ep0 = ws + (long)(v0 ? wn0 : 0) * m.srow[cls];
                const uint8_t* ep1 = ws + (long)(v1 ? wn1 : 0) * m.srow[cls];
                const int kblocks = kc >> 8;

                for (int r0 = lo; r0 < hi; r0 += 2) {
                    const bool has1 = (r0 + 1 < hi);
                    const int flat0 = sorted[r0];
                    const int flat1 = has1 ? sorted[r0 + 1] : -1;
                    const int ar0 = (flat0 < 0) ? -1 : (m.sorted_a ? r0 : flat0 / m.topk);
                    const int ar1 = (flat1 < 0) ? -1 : (m.sorted_a ? (r0 + 1) : flat1 / m.topk);
                    const bool ok0 = (ar0 >= 0 && ar0 < m.Arows);
                    const bool ok1 = (has1 && ar1 >= 0 && ar1 < m.Arows);

                    lds_barrier();
                    if (ok0) {
                        const uint8_t* ap0 = a  + (long)ar0 * m.ar;
                        const float*  asp0 = as + (long)ar0 * m.asr;
                        for (int k4 = tid * 4; k4 < kc; k4 += 512) {
                            const uint32_t q4 = *(const uint32_t*)(ap0 + k4);
                            const float sc = asp0[k4 >> 5];
                            const v2f lo2 = r4d_fp8::e4m3_pk<false>(q4);
                            const v2f hi2 = r4d_fp8::e4m3_pk<true>(q4);
                            *(float4*)(&s_af[0][k4]) = make_float4(lo2.x * sc, lo2.y * sc, hi2.x * sc, hi2.y * sc);
                        }
                    }
                    if (ok1) {
                        const uint8_t* ap1 = a  + (long)ar1 * m.ar;
                        const float*  asp1 = as + (long)ar1 * m.asr;
                        for (int k4 = tid * 4; k4 < kc; k4 += 512) {
                            const uint32_t q4 = *(const uint32_t*)(ap1 + k4);
                            const float sc = asp1[k4 >> 5];
                            const v2f lo2 = r4d_fp8::e4m3_pk<false>(q4);
                            const v2f hi2 = r4d_fp8::e4m3_pk<true>(q4);
                            *(float4*)(&s_af[1][k4]) = make_float4(lo2.x * sc, lo2.y * sc, hi2.x * sc, hi2.y * sc);
                        }
                    }
                    lds_barrier();

                    float acc0_c0 = 0.0f, acc0_c1 = 0.0f;
                    float acc1_c0 = 0.0f, acc1_c1 = 0.0f;
                    if (ok0 || ok1) {
                        for (int gk = 0; gk < kblocks; ++gk) {
                            const int g = gk * 8 + sub;
                            const r4d_u32x4 q0 = v0 ? mx_ldg16(wp0 + g * 16) : r4d_u32x4{ 0, 0, 0, 0 };
                            const r4d_u32x4 q1 = v1 ? mx_ldg16(wp1 + g * 16) : r4d_u32x4{ 0, 0, 0, 0 };
                            const float wsc0 = v0 ? mx_e8m0_f32(ep0[g]) : 0.0f;
                            const float wsc1 = v1 ? mx_e8m0_f32(ep1[g]) : 0.0f;
                            if (ok0) {
                                const float* af0 = &s_af[0][g * 32];
                                if (v0) acc0_c0 += mx_dot32_f32(q0, af0) * wsc0;
                                if (v1) acc0_c1 += mx_dot32_f32(q1, af0) * wsc1;
                            }
                            if (ok1) {
                                const float* af1 = &s_af[1][g * 32];
                                if (v0) acc1_c0 += mx_dot32_f32(q0, af1) * wsc0;
                                if (v1) acc1_c1 += mx_dot32_f32(q1, af1) * wsc1;
                            }
                        }
                    }

                    acc0_c0 += r4d_xor_lane<1>(acc0_c0);
                    acc0_c0 += r4d_xor_lane<2>(acc0_c0);
                    acc0_c0 += r4d_xor_lane<4>(acc0_c0);
                    acc0_c1 += r4d_xor_lane<1>(acc0_c1);
                    acc0_c1 += r4d_xor_lane<2>(acc0_c1);
                    acc0_c1 += r4d_xor_lane<4>(acc0_c1);

                    if (sub == 0) {
                        if (c0 < m.N) y[(long)r0 * m.yr + c0] = (ok0 && v0) ? f32_to_bf16(acc0_c0) : 0;
                        if (c1 < m.N) y[(long)r0 * m.yr + c1] = (ok0 && v1) ? f32_to_bf16(acc0_c1) : 0;
                    }
                    if (has1) {
                        acc1_c0 += r4d_xor_lane<1>(acc1_c0);
                        acc1_c0 += r4d_xor_lane<2>(acc1_c0);
                        acc1_c0 += r4d_xor_lane<4>(acc1_c0);
                        acc1_c1 += r4d_xor_lane<1>(acc1_c1);
                        acc1_c1 += r4d_xor_lane<2>(acc1_c1);
                        acc1_c1 += r4d_xor_lane<4>(acc1_c1);
                        if (sub == 0) {
                            if (c0 < m.N) y[(long)(r0 + 1) * m.yr + c0] = (ok1 && v0) ? f32_to_bf16(acc1_c0) : 0;
                            if (c1 < m.N) y[(long)(r0 + 1) * m.yr + c1] = (ok1 && v1) ? f32_to_bf16(acc1_c1) : 0;
                        }
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
}

int table(const RadTensor* t, uint32_t dtype, int bits, long experts, long n, long k, long* step,
          int* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > INT_MAX)
        return RAD_E_SHAPE;
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return RAD_E_STRIDE;
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}
int body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const auto *aq = rad_arg_in(a, 0), *as = rad_arg_in(a, 1), *sorted = rad_arg_in(a, 4),
               *off = rad_arg_in(a, 5);
    const auto* y = rad_arg_in(a, 8);
    if (!aq || !as || !sorted || !off || !y) return RAD_E_INVAL;
    MxMeta m{};
    const long n0 = r4d_geti_or(a, "N", 0), k0 = r4d_geti_or(a, "K", 0);
    const long nn[2] = { n0, r4d_geti_or(a, "N_odd", n0) },
               kk[2] = { k0, r4d_geti_or(a, "K_odd", k0) };
    const long ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 0),
               parts = r4d_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > ne || parts < 1 || parts > INT_MAX ||
        r4d_geti_or(a, "group", 0) != 128)
        return RAD_E_SHAPE;
    const long ag = r4d_geti_or(a, "a_group", 128);
    if (ag != 128 && ag != 32) return RAD_E_SHAPE;
    m.ag32 = ag == 32 ? 1 : 0;
    const RadTensor* w[2] = { rad_arg_in(a, 2), rad_arg_in(a, 6) };
    const RadTensor* s[2] = { rad_arg_in(a, 3), rad_arg_in(a, 7) };
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts)
            return RAD_E_SHAPE;
        m.n[q] = (int)nn[q];
        m.k[q] = (int)kk[q];
        int rc =
            table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &m.wstep[q], &m.wrow[q]);
        if (rc < 0) return rc;
        const uint32_t dt = s[q] ? s[q]->dtype : 0;
        if (dt != RAD_U8 && dt != RAD_E8M0) return RAD_E_DTYPE;
        rc = table(s[q], dt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &m.sstep[q], &m.srow[q]);
        if (rc < 0) return rc;
    }
    m.N = (int)std::max(nn[0], nn[1]);
    m.K = (int)std::max(kk[0], kk[1]);
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != m.K || aq->stride[1] != 1 ||
        aq->stride[0] < m.K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != m.K / ag || as->stride[1] != 1 || as->stride[0] < m.K / ag ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] != m.N ||
        y->stride[1] != 1 || y->stride[0] < m.N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return RAD_E_SHAPE;
    const char* ord = r4d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return RAD_E_INVAL;
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)y->shape[0];
    m.Arows = (int)aq->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return RAD_E_SHAPE;
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.ar = aq->stride[0];
    m.asr = as->stride[0];
    m.yr = y->stride[0];
    // Validated GLM projections at TP4 and TP8: retain the small/decode path and other models.
    const bool glm_prefill = !m.ag32 && ne == 288 && top == 8 && nn[0] == nn[1] && kk[0] == kk[1] &&
                             ((parts == 2 && (nn[0] == 1024 || nn[0] == 512) && kk[0] == 4096) ||
                              (parts == 1 && nn[0] == 4096 && (kk[0] == 512 || kk[0] == 256)));
    const bool tp8 = glm_prefill && (nn[0] == 512 || kk[0] == 256);
    /* The P64 form from a routed-row bound per projection, ahead of the expert-major band (its
     * down bound overlaps it): gate_up from 769 rows, where the prefill forms begin, down from
     * 20 rows an expert at GLM's 288. At GLM's TP8 slices only, the measured ones; a grid P64
     * cannot address takes the forms below. The tile follows the rows an expert, measured at the
     * TP8 slices (perfmx, cold): down BM32 BN64 K128 over four column tiles up to 3072 tokens
     * (2048: 647 against 831 us), above BM64 BN128 K128 x4 with the LDS output (4096: 1101
     * against 1607); gate_up BM32 BN64 K256 up to 1536 tokens (768: 563 against 660), BM64 BN64
     * K256 up to 3072 (2048: 941 against 995), above BM64 BN128 K128 with the LDS output (4096:
     * 1715 against 1915). */
    const bool resident = m.K <= 256, wide = m.T >= 24576;
    const long bm = wide || (!resident && m.T >= 12288) ? 64 : 32;
    if (tp8 && m.T >= (m.sorted_a ? 5760 : 769) && (m.T + bm - 1) / bm + m.experts <= 65535) {
        m.stage_out = wide;
        m.out16 = (reinterpret_cast<uintptr_t>(y->data) & 15) == 0 && m.yr % 8 == 0;
        const long jobs = (m.T + bm - 1) / bm + m.experts;
#define MX_P64(BM, BN, SK, CT, R)                                                                  \
    R4D_EMIT(stream, (moe_mxfp4_p64_kernel<BM, BN, SK, CT, R>),                                    \
             dim3(((long)m.N + BN * CT - 1) / (BN * CT), jobs), dim3(256), 0,                      \
             (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, \
             s[1]->data, (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m)
        if (resident) return wide ? MX_P64(64, 128, 128, 4, true) : MX_P64(32, 64, 128, 4, true);
        if (wide) return MX_P64(64, 128, 128, 1, false);
        return bm == 64 ? MX_P64(64, 64, 256, 1, false) : MX_P64(32, 64, 256, 1, false);
#undef MX_P64
    }
    /* The small-M form at GLM's TP8 slices, ahead of the expert-major band: gate_up up to 384
     * routed rows, down up to 32, where it stops gaining (at 5 to 8 tokens it reads 3 to 5 %
     * slower than the staged form). At those slices on gfx1201 (perfmx, cold) it is 6 to 16 %
     * faster than the expert-major form for gate_up from 1 to 48 tokens, and 4 to 23 % for down
     * from 1 to 4. */
    if (tp8 && m.T <= (m.K <= 256 ? 32 : 384)) {
        const long rows = std::min<long>(m.experts, m.T) + 1;
#define MX_SMALL(SK, CT)                                                                           \
    R4D_EMIT(stream, (moe_mxfp4_small_kernel<SK, CT>),                                             \
             dim3(((long)m.N + 64 * CT - 1) / (64 * CT), rows), dim3(128), 0,                      \
             (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,             \
             w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,              \
             (uint16_t*)y->data, m)
        return m.K <= 256 ? MX_SMALL(256, 4) : MX_SMALL(512, 1);
#undef MX_SMALL
    }
    /* ERNIE-5.5 per-32 MXFP8 fast paths (ag32=1, uniform expert geometry): ballot-compacted
     * small_kernel for decode/verify (K divisible by 512) and pipelined 32x64 prefill_kernel for
     * M>=52 tokens. */
    const bool ag32_fast = m.ag32 && nn[0] == nn[1] && kk[0] == kk[1];
    static const bool use_p64_ag32 = []() {
        const char* e = std::getenv("RADIANCE_MX_NO_P64");
        return !(e && *e && std::strcmp(e, "0") != 0);
    }();
    if (ag32_fast && use_p64_ag32 && m.T >= 4096 && m.K >= 256 && (m.K & 127) == 0 &&
        ((m.T + 63) / 64 + m.experts) <= 65535) {
        const bool p64_wide = (m.T >= m.experts * 40);
        const int bm_a = p64_wide ? 64 : 32;
        const long jobs = (m.T + bm_a - 1) / bm_a + m.experts;
        m.stage_out = p64_wide ? 1 : 0;
        m.out16 = (reinterpret_cast<uintptr_t>(y->data) & 15) == 0 && m.yr % 8 == 0;
        if (p64_wide) {
            return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<64, 128, 128, 1, false, true>),
                            dim3(((long)m.N + 127) / 128, jobs), dim3(256), 0,
                            (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                            s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                            (const int*)off->data, (uint16_t*)y->data, m);
        }
        if ((m.K & 255) == 0) {
            return R4D_EMIT(stream, (moe_mxfp4_p64_kernel<32, 64, 256, 1, false, true>),
                            dim3(((long)m.N + 63) / 64, jobs), dim3(256), 0,
                            (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                            s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                            (const int*)off->data, (uint16_t*)y->data, m);
        }
    }
    const bool mx_ch = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(m.T / m.topk);
    static const bool use_dot4 = []() {
        const char* e = std::getenv("RADIANCE_MX_NO_DOT4");
        return !(e && *e && std::strcmp(e, "0") != 0);
    }();
    static const int dot4_max_t = []() {
        const char* e = std::getenv("RADIANCE_MX_DOT4_MAX_T");
        return (e && *e) ? std::atoi(e) : 30;
    }();
    if (ag32_fast && use_dot4 && m.T <= dot4_max_t && kk[0] <= 2048 && (kk[0] & 255) == 0 &&
        (m.experts >= 128 || m.T <= m.experts * 2)) {
        const int nx16 = (int)(((long)m.N + 15) / 16);
        const int gy   = (int)(std::min<long>(m.experts, m.T) + 1);
#define EMIT_DOT4(KB)                                                                              \
    (mx_ch ? r4d_emit(stream, moe_mxfp4_dot4_ag32_chain_kernel<KB, r4dchain>,                      \
                      dim3((unsigned)(nx16 * gy)), dim3(128), 0u,                                  \
                      (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,    \
                      w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,     \
                      (uint16_t*)y->data, m, nx16, gy)                                             \
           : r4d_emit(stream, moe_mxfp4_dot4_ag32_chain_kernel<KB, R4dUnchained>,                  \
                      dim3((unsigned)(nx16 * gy)), dim3(128), 0u,                                  \
                      (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,    \
                      w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,     \
                      (uint16_t*)y->data, m, nx16, gy))
        if (kk[0] == 768)  return EMIT_DOT4(2);
        if (kk[0] == 2048) return EMIT_DOT4(4);
        return EMIT_DOT4(0);
#undef EMIT_DOT4
    }
    static const bool use_gemv = []() {
        const char* e = std::getenv("RADIANCE_MX_USE_GEMV");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    if (ag32_fast && use_gemv && m.T <= 200 && kk[0] <= 2048 && (kk[0] & 255) == 0 &&
        (m.experts >= 128 || m.T <= m.experts * 2)) {
        const int nx32 = (int)(((long)m.N + 31) / 32);
        const int gy   = (int)(std::min<long>(m.experts, m.T) + 1);
        return mx_ch
            ? r4d_emit(stream, moe_mxfp4_gemv_ag32_chain_kernel<r4dchain>,
                       dim3((unsigned)(nx32 * gy)), dim3(128), 0u,
                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                       w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                       (uint16_t*)y->data, m, nx32, gy)
            : r4d_emit(stream, moe_mxfp4_gemv_ag32_chain_kernel<R4dUnchained>,
                       dim3((unsigned)(nx32 * gy)), dim3(128), 0u,
                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                       w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                       (uint16_t*)y->data, m, nx32, gy);
    }
    if (ag32_fast && m.T <= 511) {
        static const int env_sk = []() {
            const char* e = std::getenv("RADIANCE_MX_STAGEK");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const int env_bn = []() {
            const char* e = std::getenv("RADIANCE_MX_BN");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        const int nx64 = (int)(((long)m.N + 63) / 64);
        const int nx32 = (int)(((long)m.N + 31) / 32);
        const int gy   = (int)(std::min<long>(m.experts, m.T) + 1);
        // Use BN=32 (64-thread 2-wave WGs, 9.5 KiB LDS at StageK=256) whenever nx64*gy < 512
        // (eliminates the 132-WG tail-wave stall on N=768 down-proj at M=1..4!)
        const bool use_bn32 = (env_bn == 32) || (env_bn == 0 && (kk[0] % 256 == 0) && (nx64 * gy < 512));
        if (use_bn32) {
            return mx_ch
                ? r4d_emit(stream, moe_mxfp4_small_chain_kernel<256, 1, true, r4dchain, 32>,
                           dim3((unsigned)(nx32 * gy)), dim3(64), 0u,
                           (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                           w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                           (uint16_t*)y->data, m, nx32, gy)
                : r4d_emit(stream, moe_mxfp4_small_chain_kernel<256, 1, true, R4dUnchained, 32>,
                           dim3((unsigned)(nx32 * gy)), dim3(64), 0u,
                           (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                           w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                           (uint16_t*)y->data, m, nx32, gy);
        }
        int sk = 0;
        if (env_sk == 128 || env_sk == 256 || env_sk == 512) {
            if (kk[0] % env_sk == 0) sk = env_sk;
        }
        if (sk == 0) {
            // StageK=256 (13.9 KiB LDS -> 2+ WGs/CU, full 128B weight row cache lines) avoids both
            // StageK=128's 32-barrier latency overhead and StageK=512's 1-WG/CU occupancy collapse!
            if (kk[0] % 256 == 0) sk = 256;
            else sk = 128;
        }
        if (sk == 512) {
            return mx_ch
                ? r4d_emit(stream, moe_mxfp4_small_chain_kernel<512, 1, true, r4dchain>,
                           dim3((unsigned)(nx64 * gy)), dim3(128), 0u,
                           (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                           w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                           (uint16_t*)y->data, m, nx64, gy)
                : r4d_emit(stream, moe_mxfp4_small_chain_kernel<512, 1, true, R4dUnchained>,
                           dim3((unsigned)(nx64 * gy)), dim3(128), 0u,
                           (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                           w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                           (uint16_t*)y->data, m, nx64, gy);
        }
        if (sk == 256) {
            return mx_ch
                ? r4d_emit(stream, moe_mxfp4_small_chain_kernel<256, 1, true, r4dchain>,
                           dim3((unsigned)(nx64 * gy)), dim3(128), 0u,
                           (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                           w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                           (uint16_t*)y->data, m, nx64, gy)
                : r4d_emit(stream, moe_mxfp4_small_chain_kernel<256, 1, true, R4dUnchained>,
                           dim3((unsigned)(nx64 * gy)), dim3(128), 0u,
                           (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                           w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                           (uint16_t*)y->data, m, nx64, gy);
        }
        return mx_ch
            ? r4d_emit(stream, moe_mxfp4_small_chain_kernel<128, 1, true, r4dchain>,
                       dim3((unsigned)(nx64 * gy)), dim3(128), 0u,
                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                       w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                       (uint16_t*)y->data, m, nx64, gy)
            : r4d_emit(stream, moe_mxfp4_small_chain_kernel<128, 1, true, R4dUnchained>,
                       dim3((unsigned)(nx64 * gy)), dim3(128), 0u,
                       (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,
                       w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,
                       (uint16_t*)y->data, m, nx64, gy);
    }
    /* The expert-major form up to a routed-row bound per projection (token rows: gate_up, sorted
     * rows: down), measured at GLM's TP8 slices: gate_up up to 768 rows, where the prefill form
     * overtakes it, down up to 6143 rows (at 8192 the pipelined prefill form reads the slice
     * 2.2 times less often and wins by a quarter). Other shapes keep the decode band. A K of 256
     * takes 128 stages over four column tiles, a longer K the 256 stage over one. */
    if (m.T <= (tp8 ? (m.sorted_a ? 6143 : 768) : 511)) {
#define MX_EXPERTS(KERNEL, C)                                                                      \
    R4D_EMIT(stream, KERNEL, dim3(((long)m.N + 64 * C - 1) / (64 * C), m.experts + 1), dim3(128),  \
             0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data, s[0]->data,          \
             w[1]->data, s[1]->data, (const int*)sorted->data, (const int*)off->data,              \
             (uint16_t*)y->data, m)
        if (m.K <= 256)
            return m.ag32 ? MX_EXPERTS((moe_mxfp4_expert_kernel<128, 4, true>), 4)
                          : MX_EXPERTS((moe_mxfp4_expert_kernel<128, 4, false>), 4);
        return m.ag32 ? MX_EXPERTS((moe_mxfp4_expert_kernel<256, 1, true>), 1)
                      : MX_EXPERTS((moe_mxfp4_expert_kernel<256, 1, false>), 1);
#undef MX_EXPERTS
    }
    /* From 512 routed rows (past the expert-major band) the pipelined 32x64 prefill form at GLM's
     * slices or ERNIE's ag32=1 shapes; elsewhere the 16-row group form. */
    const bool pipe = (glm_prefill || ag32_fast) && m.T >= 512;
    const int jobs = pipe ? (m.T + 31) / 32 + m.experts : (m.T + 15) / 16;
    if (pipe && jobs <= 65535) {
        if (ag32_fast)
            return R4D_EMIT(stream, (moe_mxfp4_prefill_kernel<true>),
                            dim3(((long)m.N + 63) / 64, jobs), dim3(256), 0,
                            (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                            s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                            (const int*)off->data, (uint16_t*)y->data, m);
        return R4D_EMIT(stream, (moe_mxfp4_prefill_kernel<false>),
                        dim3(((long)m.N + 63) / 64, jobs), dim3(256), 0, (const uint8_t*)aq->data,
                        (const float*)as->data, w[0]->data, s[0]->data, w[1]->data, s[1]->data,
                        (const int*)sorted->data, (const int*)off->data, (uint16_t*)y->data, m);
    }
    const int fallback_jobs = (m.T + 15) / 16;
    if (fallback_jobs > 65535) return RAD_E_SHAPE;
    return R4D_EMIT(stream, moe_mxfp4_fp8_kernel, dim3(((long)m.N + 15) / 16, fallback_jobs),
                    dim3(32), 0, (const uint8_t*)aq->data, (const float*)as->data, w[0]->data,
                    s[0]->data, w[1]->data, s[1]->data, (const int*)sorted->data,
                    (const int*)off->data, (uint16_t*)y->data, m);
}
}
extern "C" int r4d_rad_moe_mxfp4(const RadArgs* a, RadStream stream) { return body(a, stream); }
