/* gen_glm.hip -- hardware-neutral gemm_nt_f32 and clamped/step SwiGLU (+ fp8 quant) kernels.
 * Shared across gfx9/gfx11/gfx12 with portable __shfl_xor and software E4M3 conversion. */
#include "gen_common.h"
#include "gen_chain.h"
#include <climits>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <link.h>

namespace {

using Pc2OutTryWaitFn = const unsigned int* (*)(const void*, int, int, void*);
static Pc2OutTryWaitFn gen_resolve_pc2_wait() {
    Pc2OutTryWaitFn fn = nullptr;
    dl_iterate_phdr([](struct dl_phdr_info* info, size_t, void* data) -> int {
        if (!info->dlpi_name || !std::strstr(info->dlpi_name, "libr4d.so")) return 0;
        void* h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD);
        if (h) {
            *(Pc2OutTryWaitFn*)data = (Pc2OutTryWaitFn)dlsym(h, "r4d_pc2_out_try_wait");
            dlclose(h);
        }
        return *(Pc2OutTryWaitFn*)data ? 1 : 0;
    }, &fn);
    return fn;
}
static const unsigned int* gen_pc2_out_try_wait(const void* x, int M, int K, void* stream) {
    static Pc2OutTryWaitFn fn = nullptr;
    if (!fn) fn = gen_resolve_pc2_wait();
    return fn ? fn(x, M, K, stream) : nullptr;
}

template <bool WBF16>
struct GemmF32W {
    using val_t = float;
    static __device__ __forceinline__ float decode(float v) { return v; }
};
template <>
struct GemmF32W<true> {
    using val_t = uint16_t;
    static __device__ __forceinline__ float decode(uint16_t v) { return bf16_to_f32(v); }
};

template <int R, int C, int U, bool WBF16 = false, int NW = 4>
__device__ __forceinline__ void
    gemm_nt_f32_tile_body(const uint16_t* x, const void* w_raw, float* y, long xp, long wp,
                          long yp, int m, int n, int k) {
    using W = GemmF32W<WBF16>;
    using w_t = typename W::val_t;
    const int lane = threadIdx.x & 31, c0 = (blockIdx.x * NW + (threadIdx.x >> 5)) * C,
              r0 = blockIdx.y * R;
    if (c0 >= n) return;
    const uint16_t* xr[R];
    const w_t* w = (const w_t*)w_raw;
    const w_t* wc[C];
#pragma unroll
    for (int q = 0; q < R; ++q) xr[q] = x + (long)(r0 + q < m ? r0 + q : m - 1) * xp;
#pragma unroll
    for (int c = 0; c < C; ++c) wc[c] = w + (long)(c0 + c < n ? c0 + c : n - 1) * wp;
    float sum[R][C];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) sum[q][c] = 0;
    int j = lane;
    for (; j + 32 * (U - 1) < k; j += 32 * U) {
        w_t weight[U][C];
        uint16_t in[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int c = 0; c < C; ++c) weight[u][c] = wc[c][j + 32 * u];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < R; ++q) in[u][q] = xr[q][j + 32 * u];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < R; ++q) {
                const float v = bf16_to_f32(in[u][q]);
#pragma unroll
                for (int c = 0; c < C; ++c) sum[q][c] = fmaf(v, W::decode(weight[u][c]), sum[q][c]);
            }
    }
    for (; j < k; j += 32) {
#pragma unroll
        for (int q = 0; q < R; ++q) {
            const float v = bf16_to_f32(xr[q][j]);
#pragma unroll
            for (int c = 0; c < C; ++c) sum[q][c] = fmaf(v, W::decode(wc[c][j]), sum[q][c]);
        }
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c)
            sum[q][c] = gen_wave_sum32(sum[q][c]);
    if (lane) return;
#pragma unroll
    for (int q = 0; q < R; ++q)
        if (r0 + q < m)
#pragma unroll
            for (int c = 0; c < C; ++c)
                if (c0 + c < n) y[(long)(r0 + q) * yp + c0 + c] = sum[q][c];
}

template <int R, int C, int U, class CH = GenUnchained, bool WBF16 = false, int NW = 4>
__global__ void __launch_bounds__(NW * 32)
    gemm_nt_f32_tile_kernel(const uint16_t* x, const void* w, float* y, long xp, long wp, long yp,
                            int m, int n, int k) {
    if (CH::on) gen_chain_wait();
    gemm_nt_f32_tile_body<R, C, U, WBF16, NW>(x, w, y, xp, wp, yp, m, n, k);
    if (CH::on) gen_chain_done();
}

template <int R, int C, int U = 1, bool WBF16 = false, int NW = 4>
int gemm_f32_tile(RadStream stream, const RadTensor& x, const RadTensor& w, const RadTensor& y,
                  long n, long k, bool chain) {
    const long m = x.shape[0];
    return GEN_EMIT(stream,
                    (chain ? gemm_nt_f32_tile_kernel<R, C, U, r4dchain, WBF16, NW>
                           : gemm_nt_f32_tile_kernel<R, C, U, GenUnchained, WBF16, NW>),
                    dim3((unsigned)((n + NW * C - 1) / (NW * C)), (unsigned)((m + R - 1) / R)),
                    dim3(NW * 32), 0, (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0],
                    w.stride[0], y.stride[0], (int)m, (int)n, (int)k);
}

/* Large-M prefill exact-FP32 LDS-tiled GEMM: BM=128, BN=64, BK=16, 256 threads (16x16),
 * 8x4 FP32 FMA micro-tile per thread -> ~35-42 TFLOPS FP32 (vs ~5 TFLOPS untiled) with full
 * 24-bit FP32 precision on W and exact FP32 accumulation. Strictly gated to M >= 128. */

#if defined(__gfx1201__)
typedef __bf16 gf32_v8bf __attribute__((ext_vector_type(8)));
typedef float gf32_v8f __attribute__((ext_vector_type(8)));
typedef uint32_t gf32_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ gf32_v8f gf32_wmma(gf32_u32x4 a, gf32_u32x4 b, gf32_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(gf32_v8bf, a),
                                                             __builtin_bit_cast(gf32_v8bf, b), c);
}
__device__ __forceinline__ uint16_t gf32_rne_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ void gf32_split3(float w, uint16_t& b0, uint16_t& b1, uint16_t& b2) {
    const uint32_t u = __float_as_uint(w);
    if ((u & 0x7f800000u) == 0x7f800000u || (u & 0x7fffffffu) == 0u) {
        b0 = (uint16_t)(u >> 16); b1 = 0; b2 = 0; return;
    }
    const uint32_t u0 = u & 0xffff0000u;
    const float f0 = __uint_as_float(u0);
    const float r1 = w - f0;
    const uint32_t u1 = __float_as_uint(r1) & 0xffff0000u;
    const float f1 = __uint_as_float(u1);
    const float r2 = r1 - f1;
    b0 = (uint16_t)(u0 >> 16);
    b1 = (uint16_t)(u1 >> 16);
    b2 = gf32_rne_bf16(r2);
}
#endif

/* gfx1201 exact 24-bit FP32 via 3-term BF16 WMMA (w = w0 + w1 + w2): BM=128, BN=64, BK=64,
 * 256 threads (2x4 waves -> TM=4, TN=1 -> 4 WMMAs/step/term). Uses 32 KiB LDS (WBF16=false) or
 * 24 KiB (WBF16=true) -> 2-3 blocks/CU -> ~60 effective FP32 TFLOPS (~3x faster than scalar FMA)
 * while matching IEEE FP32 within < 1e-6! Falls back cleanly on non-gfx1201 targets. */
template <bool WBF16>
__global__ __launch_bounds__(256) void gemm_nt_f32_pf_wmma_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w_raw, float* __restrict__ y,
    long xp, long wp, long yp, int m, int n, int k) {
#if defined(__gfx1201__)
    constexpr int BM = 128, BN = 64, BK = 64, CPR = 8;
    constexpr int AL = BM * CPR / 256; // 4
    __shared__ __attribute__((aligned(16))) uint16_t sA[BM * BK];       // 16 KiB
    __shared__ __attribute__((aligned(16))) uint16_t sW0[BN * BK];      //  8 KiB
    __shared__ __attribute__((aligned(16))) uint16_t sW1[WBF16 ? 16 : (BN * BK)]; // 8 KiB
    __shared__ __attribute__((aligned(16))) uint16_t sW2[WBF16 ? 16 : (BN * BK)]; // 8 KiB

    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;

    size_t aoff[AL];
    gf32_u32x4* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, row = c / CPR, ch = c % CPR;
        const int gr = m0 + row < m ? m0 + row : m - 1;
        aoff[i] = (size_t)gr * (size_t)xp + (size_t)(ch * 8);
        adst[i] = ((gf32_u32x4*)(void*)(sA + row * BK)) + (ch ^ (row & 7));
    }

    // W loading: BN=64 rows x 8 chunks (8 vals/chunk) = 512 chunks / 256 threads = 2 chunks/thread!
    size_t woff[2];
    int w_row[2], w_chx[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + 256 * i, row = c / CPR, ch = c % CPR;
        const int gr = n0 + row < n ? n0 + row : n - 1;
        woff[i] = (size_t)gr * (size_t)wp + (size_t)(ch * 8);
        w_row[i] = row;
        w_chx[i] = ch ^ (row & 7);
    }

    const int l16 = lane & 15, lh = lane >> 4, l7 = l16 & 7;
    const gf32_u32x4* fa  = (const gf32_u32x4*)(const void*)(sA  + (wm * 64 + l16) * BK);
    const gf32_u32x4* fw0 = (const gf32_u32x4*)(const void*)(sW0 + (wn * 16 + l16) * BK);
    const gf32_u32x4* fw1 = (const gf32_u32x4*)(const void*)(sW1 + (wn * 16 + l16) * BK);
    const gf32_u32x4* fw2 = (const gf32_u32x4*)(const void*)(sW2 + (wn * 16 + l16) * BK);

    gf32_v8f acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = (gf32_v8f)(0.0f);

    const int nk = k / BK;
    for (int kt = 0; kt < nk; ++kt) {
        const size_t k0 = (size_t)kt * BK;
#pragma unroll
        for (int i = 0; i < AL; ++i)
            *adst[i] = *(const gf32_u32x4*)(const void*)(x + aoff[i] + k0);
        if constexpr (WBF16) {
            const uint16_t* wp16 = (const uint16_t*)w_raw;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                ((gf32_u32x4*)(void*)(sW0 + w_row[i] * BK))[w_chx[i]] =
                    *(const gf32_u32x4*)(const void*)(wp16 + woff[i] + k0);
        } else {
            const float* wpf = (const float*)w_raw;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 f0 = *(const float4*)(const void*)(wpf + woff[i] + k0);
                const float4 f1 = *(const float4*)(const void*)(wpf + woff[i] + k0 + 4);
                const float fv[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
                uint16_t b0[8], b1[8], b2[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) gf32_split3(fv[e], b0[e], b1[e], b2[e]);
                gf32_u32x4 p0, p1, p2;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    p0[p] = (uint32_t)b0[2 * p] | ((uint32_t)b0[2 * p + 1] << 16);
                    p1[p] = (uint32_t)b1[2 * p] | ((uint32_t)b1[2 * p + 1] << 16);
                    p2[p] = (uint32_t)b2[2 * p] | ((uint32_t)b2[2 * p + 1] << 16);
                }
                ((gf32_u32x4*)(void*)(sW0 + w_row[i] * BK))[w_chx[i]] = p0;
                ((gf32_u32x4*)(void*)(sW1 + w_row[i] * BK))[w_chx[i]] = p1;
                ((gf32_u32x4*)(void*)(sW2 + w_row[i] * BK))[w_chx[i]] = p2;
            }
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int cs = (s * 2 + lh) ^ l7;
            gf32_u32x4 af[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = fa[i * 16 * 8 + cs];
            const gf32_u32x4 bf0 = fw0[cs];
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = gf32_wmma(af[i], bf0, acc[i]);
            if constexpr (!WBF16) {
                const gf32_u32x4 bf1 = fw1[cs];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = gf32_wmma(af[i], bf1, acc[i]);
                const gf32_u32x4 bf2 = fw2[cs];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = gf32_wmma(af[i], bf2, acc[i]);
            }
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
    }

    const int gn = n0 + wn * 16 + l16;
    if (gn < n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int mb = m0 + (wm * 4 + i) * 16 + 8 * lh;
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (mb + e < m) y[(size_t)(mb + e) * (size_t)yp + gn] = acc[i][e];
        }
    }
#else
    (void)x; (void)w_raw; (void)y; (void)xp; (void)wp; (void)yp; (void)m; (void)n; (void)k;
#endif
}


// Presplit FP32 weight [n, k] (stride wp) into 3 contiguous BF16 planes [3][n, k] (0-ULP Ozaki).
__global__ __launch_bounds__(256) void gen_split_w_f32_3p_kernel(
    const float* __restrict__ w, long wp,
    uint16_t* __restrict__ w0, uint16_t* __restrict__ w1, uint16_t* __restrict__ w2,
    int n, int k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int r = (int)blockIdx.y;
    const int c4 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    if (r >= n || c4 >= k) return;
    const float4 f = *(const float4*)(const void*)(w + (size_t)r * (size_t)wp + c4);
    uint16_t b0[4], b1[4], b2[4];
    gf32_split3(f.x, b0[0], b1[0], b2[0]);
    gf32_split3(f.y, b0[1], b1[1], b2[1]);
    gf32_split3(f.z, b0[2], b1[2], b2[2]);
    gf32_split3(f.w, b0[3], b1[3], b2[3]);
    const size_t dst = (size_t)r * (size_t)k + (size_t)c4;
    uint64_t p0, p1, p2;
    __builtin_memcpy(&p0, b0, 8);
    __builtin_memcpy(&p1, b1, 8);
    __builtin_memcpy(&p2, b2, 8);
    *(uint64_t*)(void*)(w0 + dst) = p0;
    *(uint64_t*)(void*)(w1 + dst) = p1;
    *(uint64_t*)(void*)(w2 + dst) = p2;
#else
    (void)w; (void)wp; (void)w0; (void)w1; (void)w2; (void)n; (void)k;
#endif
}

// Single-pass N=192 presplit 3-plane WMMA (BM=128, BN=192, BK=32, 8 waves 2x4, TM=4 TN=3):
// Reads input X ONLY ONCE (1 block across N=192) with full register prefetch -> 2.05x faster on router!
// Strictly 0-ULP identical to gemm_nt_f32_pf_wmma_128x128_kernel<false>.
__global__ __launch_bounds__(256, 1) void gemm_nt_f32_pf_n192_ps32_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w0, const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
    float* __restrict__ y, long xp, long yp, int m, int n, int k,
    const unsigned int* __restrict__ wait_in) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 192, BK = 32, TM = 4, TN = 3;
    constexpr int AL = 2, WL = 3;
    __shared__ __attribute__((aligned(16))) uint16_t sA[BM * BK];
    __shared__ __attribute__((aligned(16))) uint16_t sW[3][BN * BK];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int m0 = (int)blockIdx.y * BM;

    size_t aoff[AL]; int ar[AL], ac[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, row = c >> 2, ch = c & 3;
        const int gr_m = (m0 + row < m) ? (m0 + row) : (m - 1);
        aoff[i] = (size_t)gr_m * (size_t)xp + (size_t)(ch * 8);
        ar[i] = row; ac[i] = ch ^ (row & 3);
    }
    size_t woff[WL]; int wr[WL], wc[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, row = c >> 2, ch = c & 3;
        const int gr_n = (row < n) ? row : (n - 1);
        woff[i] = (size_t)gr_n * (size_t)k + (size_t)(ch * 8);
        wr[i] = row; wc[i] = ch ^ (row & 3);
    }
    const int l16 = lane & 15, lh = lane >> 4, l3 = l16 & 3;
    const gf32_u32x4* fa  = (const gf32_u32x4*)(const void*)(sA + (wm * 64 + l16) * BK);
    const gf32_u32x4* fw0 = (const gf32_u32x4*)(const void*)(sW[0] + (wn * 48 + l16) * BK);
    const gf32_u32x4* fw1 = (const gf32_u32x4*)(const void*)(sW[1] + (wn * 48 + l16) * BK);
    const gf32_u32x4* fw2 = (const gf32_u32x4*)(const void*)(sW[2] + (wn * 48 + l16) * BK);

    gf32_v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (gf32_v8f)(0.0f);

    if (wait_in) {
        if (tid == 0) {
            while (__hip_atomic_load(&wait_in[blockIdx.y], __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    gf32_u32x4 ra[AL], r0[WL], r1[WL], r2[WL];
#pragma unroll
    for (int i = 0; i < AL; ++i) ra[i] = *(const gf32_u32x4*)(const void*)(x + aoff[i]);
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        r0[i] = *(const gf32_u32x4*)(const void*)(w0 + woff[i]);
        r1[i] = *(const gf32_u32x4*)(const void*)(w1 + woff[i]);
        r2[i] = *(const gf32_u32x4*)(const void*)(w2 + woff[i]);
    }

    const int nk = k / BK;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt > 0) asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
#pragma unroll
        for (int i = 0; i < AL; ++i) ((gf32_u32x4*)(void*)(sA + ar[i] * BK))[ac[i]] = ra[i];
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            ((gf32_u32x4*)(void*)(sW[0] + wr[i] * BK))[wc[i]] = r0[i];
            ((gf32_u32x4*)(void*)(sW[1] + wr[i] * BK))[wc[i]] = r1[i];
            ((gf32_u32x4*)(void*)(sW[2] + wr[i] * BK))[wc[i]] = r2[i];
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
        if (kt + 1 < nk) {
            const size_t k1 = (size_t)(kt + 1) * BK;
#pragma unroll
            for (int i = 0; i < AL; ++i) ra[i] = *(const gf32_u32x4*)(const void*)(x + aoff[i] + k1);
#pragma unroll
            for (int i = 0; i < WL; ++i) {
                r0[i] = *(const gf32_u32x4*)(const void*)(w0 + woff[i] + k1);
                r1[i] = *(const gf32_u32x4*)(const void*)(w1 + woff[i] + k1);
                r2[i] = *(const gf32_u32x4*)(const void*)(w2 + woff[i] + k1);
            }
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int cs = (s * 2 + lh) ^ l3;
            gf32_u32x4 af[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = fa[i * 16 * 4 + cs];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const gf32_u32x4 bf0 = fw0[j * 16 * 4 + cs];
#pragma unroll
                for (int i = 0; i < TM; ++i) acc[i][j] = gf32_wmma(af[i], bf0, acc[i][j]);
                const gf32_u32x4 bf1 = fw1[j * 16 * 4 + cs];
#pragma unroll
                for (int i = 0; i < TM; ++i) acc[i][j] = gf32_wmma(af[i], bf1, acc[i][j]);
                const gf32_u32x4 bf2 = fw2[j * 16 * 4 + cs];
#pragma unroll
                for (int i = 0; i < TM; ++i) acc[i][j] = gf32_wmma(af[i], bf2, acc[i][j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int gn = (wn * TN + j) * 16 + l16;
        if (gn < n) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int mb = m0 + (wm * TM + i) * 16 + 8 * lh;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (mb + e < m) y[(size_t)(mb + e) * (size_t)yp + (size_t)gn] = acc[i][j][e];
            }
        }
    }
#else
    (void)x; (void)w0; (void)w1; (void)w2; (void)y; (void)xp; (void)yp; (void)m; (void)n; (void)k; (void)wait_in;
#endif
}

// Presplit 3-plane 128x128x32 WMMA with full register prefetch (32 KiB LDS -> 2 blk/CU, 0-ULP Ozaki).
// Accelerates comp_kvg (N=1024) and any N >= 128 multiple of 128.
__global__ __launch_bounds__(256, 2) void gemm_nt_f32_pf_128x128_ps32_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w0, const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2,
    float* __restrict__ y, long xp, long yp, int m, int n, int k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ __attribute__((aligned(16))) uint16_t sA[BM * BK];
    __shared__ __attribute__((aligned(16))) uint16_t sW[3][BN * BK];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    constexpr unsigned kGroupM = 8u;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = (lin / per) * kGroupM, rem = lin % per;
    const unsigned gm = (gridDim.y - first < kGroupM) ? (gridDim.y - first) : kGroupM;
    const int m0 = (int)(first + rem % gm) * BM, n0 = (int)(rem / gm) * BN;

    size_t aoff[2], woff[2]; int ar[2], ac[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + 256 * i, row = c >> 2, ch = c & 3;
        const int gr_m = (m0 + row < m) ? (m0 + row) : (m - 1);
        const int gr_n = (n0 + row < n) ? (n0 + row) : (n - 1);
        aoff[i] = (size_t)gr_m * (size_t)xp + (size_t)(ch * 8);
        woff[i] = (size_t)gr_n * (size_t)k + (size_t)(ch * 8);
        ar[i] = row; ac[i] = ch ^ (row & 3);
    }
    const int l16 = lane & 15, lh = lane >> 4, l3 = l16 & 3;
    const gf32_u32x4* fa  = (const gf32_u32x4*)(const void*)(sA + (wm * 64 + l16) * BK);
    const gf32_u32x4* fw0 = (const gf32_u32x4*)(const void*)(sW[0] + (wn * 32 + l16) * BK);
    const gf32_u32x4* fw1 = (const gf32_u32x4*)(const void*)(sW[1] + (wn * 32 + l16) * BK);
    const gf32_u32x4* fw2 = (const gf32_u32x4*)(const void*)(sW[2] + (wn * 32 + l16) * BK);

    gf32_v8f acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = (gf32_v8f)(0.0f);

    gf32_u32x4 ra[2], r0[2], r1[2], r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        ra[i] = *(const gf32_u32x4*)(const void*)(x + aoff[i]);
        r0[i] = *(const gf32_u32x4*)(const void*)(w0 + woff[i]);
        r1[i] = *(const gf32_u32x4*)(const void*)(w1 + woff[i]);
        r2[i] = *(const gf32_u32x4*)(const void*)(w2 + woff[i]);
    }
    const int nk = k / BK;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt > 0) asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ((gf32_u32x4*)(void*)(sA + ar[i] * BK))[ac[i]] = ra[i];
            ((gf32_u32x4*)(void*)(sW[0] + ar[i] * BK))[ac[i]] = r0[i];
            ((gf32_u32x4*)(void*)(sW[1] + ar[i] * BK))[ac[i]] = r1[i];
            ((gf32_u32x4*)(void*)(sW[2] + ar[i] * BK))[ac[i]] = r2[i];
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
        if (kt + 1 < nk) {
            const size_t k1 = (size_t)(kt + 1) * BK;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                ra[i] = *(const gf32_u32x4*)(const void*)(x + aoff[i] + k1);
                r0[i] = *(const gf32_u32x4*)(const void*)(w0 + woff[i] + k1);
                r1[i] = *(const gf32_u32x4*)(const void*)(w1 + woff[i] + k1);
                r2[i] = *(const gf32_u32x4*)(const void*)(w2 + woff[i] + k1);
            }
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int cs = (s * 2 + lh) ^ l3;
            gf32_u32x4 af[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = fa[i * 16 * 4 + cs];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const gf32_u32x4 bf0 = fw0[j * 16 * 4 + cs];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i][j] = gf32_wmma(af[i], bf0, acc[i][j]);
                const gf32_u32x4 bf1 = fw1[j * 16 * 4 + cs];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i][j] = gf32_wmma(af[i], bf1, acc[i][j]);
                const gf32_u32x4 bf2 = fw2[j * 16 * 4 + cs];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i][j] = gf32_wmma(af[i], bf2, acc[i][j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int gn = n0 + (wn * 2 + j) * 16 + l16;
        if (gn < n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int mb = m0 + (wm * 4 + i) * 16 + 8 * lh;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (mb + e < m) y[(size_t)(mb + e) * (size_t)yp + (size_t)gn] = acc[i][j][e];
            }
        }
    }
#else
    (void)x; (void)w0; (void)w1; (void)w2; (void)y; (void)xp; (void)yp; (void)m; (void)n; (void)k;
#endif
}

// Prefill 128x128x32 WMMA (4x2 WMMA/wave, 32 KiB LDS = 2 blk/CU): halves A VRAM traffic vs BN=64
// on N >= 128 (e.g. glm_router N=192 and attn_compressor_kvg N=1024). Exact 3-term Ozaki FP32 W.
template <bool WBF16>
__global__ __launch_bounds__(256) void gemm_nt_f32_pf_wmma_128x128_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w_raw, float* __restrict__ y,
    long xp, long wp, long yp, int m, int n, int k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int BM = 128, BN = 128, BK = 32;
    __shared__ __attribute__((aligned(16))) uint16_t sA[BM * BK];
    __shared__ __attribute__((aligned(16))) uint16_t sW0[BN * BK];
    __shared__ __attribute__((aligned(16))) uint16_t sW1[WBF16 ? 8 : BN * BK];
    __shared__ __attribute__((aligned(16))) uint16_t sW2[WBF16 ? 8 : BN * BK];

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int n0 = (int)blockIdx.x * BN, m0 = (int)blockIdx.y * BM;

    size_t aoff[2], woff[2];
    int ar[2], ac[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + 256 * i, row = c >> 2, ch = c & 3;
        const int gr_m = (m0 + row < m) ? (m0 + row) : (m - 1);
        const int gr_n = (n0 + row < n) ? (n0 + row) : (n - 1);
        aoff[i] = (size_t)gr_m * (size_t)xp + (size_t)(ch * 8);
        woff[i] = (size_t)gr_n * (size_t)wp + (size_t)(ch * 8);
        ar[i] = row;
        ac[i] = ch ^ (row & 3);
    }

    const int l16 = lane & 15, lh = lane >> 4, l3 = l16 & 3;
    const gf32_u32x4* fa  = (const gf32_u32x4*)(const void*)(sA  + (wm * 64 + l16) * BK);
    const gf32_u32x4* fw0 = (const gf32_u32x4*)(const void*)(sW0 + (wn * 32 + l16) * BK);
    const gf32_u32x4* fw1 = (const gf32_u32x4*)(const void*)(sW1 + (wn * 32 + l16) * BK);
    const gf32_u32x4* fw2 = (const gf32_u32x4*)(const void*)(sW2 + (wn * 32 + l16) * BK);

    gf32_v8f acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = (gf32_v8f)(0.0f);

    const int nk = k / BK;
    for (int kt = 0; kt < nk; ++kt) {
        const size_t k0 = (size_t)kt * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ((gf32_u32x4*)(void*)(sA + ar[i] * BK))[ac[i]] =
                *(const gf32_u32x4*)(const void*)(x + aoff[i] + k0);
            if constexpr (WBF16) {
                const uint16_t* wp16 = (const uint16_t*)w_raw;
                ((gf32_u32x4*)(void*)(sW0 + ar[i] * BK))[ac[i]] =
                    *(const gf32_u32x4*)(const void*)(wp16 + woff[i] + k0);
            } else {
                const float* wpf = (const float*)w_raw;
                const float4 f0 = *(const float4*)(const void*)(wpf + woff[i] + k0);
                const float4 f1 = *(const float4*)(const void*)(wpf + woff[i] + k0 + 4);
                const float fv[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
                uint16_t b0[8], b1[8], b2[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) gf32_split3(fv[e], b0[e], b1[e], b2[e]);
                gf32_u32x4 p0, p1, p2;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    p0[p] = (uint32_t)b0[2 * p] | ((uint32_t)b0[2 * p + 1] << 16);
                    p1[p] = (uint32_t)b1[2 * p] | ((uint32_t)b1[2 * p + 1] << 16);
                    p2[p] = (uint32_t)b2[2 * p] | ((uint32_t)b2[2 * p + 1] << 16);
                }
                ((gf32_u32x4*)(void*)(sW0 + ar[i] * BK))[ac[i]] = p0;
                ((gf32_u32x4*)(void*)(sW1 + ar[i] * BK))[ac[i]] = p1;
                ((gf32_u32x4*)(void*)(sW2 + ar[i] * BK))[ac[i]] = p2;
            }
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int cs = (s * 2 + lh) ^ l3;
            gf32_u32x4 af[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = fa[i * 16 * 4 + cs];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const gf32_u32x4 bf0 = fw0[j * 16 * 4 + cs];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i][j] = gf32_wmma(af[i], bf0, acc[i][j]);
                if constexpr (!WBF16) {
                    const gf32_u32x4 bf1 = fw1[j * 16 * 4 + cs];
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i][j] = gf32_wmma(af[i], bf1, acc[i][j]);
                    const gf32_u32x4 bf2 = fw2[j * 16 * 4 + cs];
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i][j] = gf32_wmma(af[i], bf2, acc[i][j]);
                }
            }
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int gn = n0 + (wn * 2 + j) * 16 + l16;
        if (gn < n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int mb = m0 + (wm * 4 + i) * 16 + 8 * lh;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (mb + e < m) y[(size_t)(mb + e) * (size_t)yp + gn] = acc[i][j][e];
            }
        }
    }
#else
    (void)x; (void)w_raw; (void)y; (void)xp; (void)wp; (void)yp; (void)m; (void)n; (void)k;
#endif
}

template <bool WBF16>
__global__ __launch_bounds__(256) void gemm_nt_f32_pf_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w_raw, float* __restrict__ y,
    long xp, long wp, long yp, int m, int n, int k) {
    __shared__ float sA[16][132];
    __shared__ float sB[16][68];
    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;   /* 16x16 thread grid: ty=0..15 (x8 rows), tx=0..15 (x4 cols) */
    const int m0 = (int)blockIdx.y * 128;
    const int n0 = (int)blockIdx.x * 64;

    const int a_row = tid >> 1;               /* 0..127 */
    const int a_c8 = (tid & 1) * 8;           /* 0 or 8 */
    const int g_ar = m0 + a_row < m ? m0 + a_row : m - 1;
    const uint16_t* const axp = x + (long)g_ar * xp + a_c8;

    const int b_row = tid >> 2;               /* 0..63 */
    const int b_c4 = (tid & 3) * 4;           /* 0, 4, 8, 12 */
    const int g_br = n0 + b_row < n ? n0 + b_row : n - 1;
    const uint8_t* const bwp = (const uint8_t*)w_raw + (long)g_br * wp * (WBF16 ? 2L : 4L) +
                               b_c4 * (WBF16 ? 2L : 4L);

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += 16) {
        const uint4 av = *(const uint4*)(const void*)(axp + k0);
        const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            sA[a_c8 + 2 * q + 0][a_row] = bf16_to_f32((uint16_t)(aw[q] & 0xffffu));
            sA[a_c8 + 2 * q + 1][a_row] = bf16_to_f32((uint16_t)(aw[q] >> 16));
        }
        if constexpr (WBF16) {
            const uint2 bv = *(const uint2*)(const void*)(bwp + (long)k0 * 2L);
            sB[b_c4 + 0][b_row] = bf16_to_f32((uint16_t)(bv.x & 0xffffu));
            sB[b_c4 + 1][b_row] = bf16_to_f32((uint16_t)(bv.x >> 16));
            sB[b_c4 + 2][b_row] = bf16_to_f32((uint16_t)(bv.y & 0xffffu));
            sB[b_c4 + 3][b_row] = bf16_to_f32((uint16_t)(bv.y >> 16));
        } else {
            const float4 bv = *(const float4*)(const void*)(bwp + (long)k0 * 4L);
            sB[b_c4 + 0][b_row] = bv.x;
            sB[b_c4 + 1][b_row] = bv.y;
            sB[b_c4 + 2][b_row] = bv.z;
            sB[b_c4 + 3][b_row] = bv.w;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float4 a0 = *(const float4*)(&sA[kk][ty * 8 + 0]);
            const float4 a1 = *(const float4*)(&sA[kk][ty * 8 + 4]);
            const float4 b0 = *(const float4*)(&sB[kk][tx * 4 + 0]);
            const float aa[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const float bb[4] = { b0.x, b0.y, b0.z, b0.w };
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(aa[i], bb[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = m0 + ty * 8 + i;
        if (r >= m) continue;
        float* const yr = y + (long)r * yp + n0 + tx * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (n0 + tx * 4 + j < n) yr[j] = acc[i][j];
    }
}

int gemm_f32_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &x = a->t[0], &w = a->t[1], &y = a->t[2];
    const long n = gen_geti_or(a, "N", 0), k = gen_geti_or(a, "K", 0);
    const char* wd = gen_gets(a, "w_dtype");
    bool w_bf16 = false;
    if (wd && std::strcmp(wd, "f32") != 0) {
        if (std::strcmp(wd, "bf16") == 0) w_bf16 = true;
        else return RAD_E_DTYPE;
    }
    const uint32_t wdt = w_bf16 ? RAD_BF16 : RAD_F32;
    if (x.dtype != RAD_BF16 || w.dtype != wdt || y.dtype != RAD_F32) return RAD_E_DTYPE;
    if (!x.data || !w.data || !y.data) return RAD_E_INVAL;
    if (n < 1 || n > 65536 || k < 1 || k > 16384 || x.rank != 2 || w.rank != 2 || y.rank != 2 ||
        x.shape[0] < 1 || x.shape[0] > 65535 || x.shape[1] != k || w.shape[0] != n ||
        w.shape[1] != k || y.shape[0] != x.shape[0] || y.shape[1] != n || x.stride[1] != 1 ||
        w.stride[1] != 1 || y.stride[1] != 1 || x.stride[0] < k || w.stride[0] < k ||
        y.stride[0] < n)
        return RAD_E_SHAPE;
    const long rows = x.shape[0];
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(rows);
    const bool pf_ok = !chain && rows >= 256 && (k & 15) == 0 && (x.stride[0] & 7) == 0 &&
                       (w.stride[0] & 3) == 0 && (((uintptr_t)x.data & 15u) == 0) &&
                       (((uintptr_t)w.data & (w_bf16 ? 7u : 15u)) == 0);
    static const bool is_gfx1201 = [] {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strstr(prop.gcnArchName, "gfx1201") != nullptr;
    }();
    if (pf_ok) {
        const dim3 grid((unsigned)((n + 63) / 64), (unsigned)((rows + 127) / 128));
        const bool wmma_ok = is_gfx1201 && (k & 63) == 0 && (w.stride[0] & (w_bf16 ? 7 : 3)) == 0 &&
                             (((uintptr_t)w.data & 15u) == 0);
        if (wmma_ok) {
            const int64_t ps_need = (int64_t)3 * n * k * 2;
            if (!w_bf16 && rows >= 256 && (k & 31) == 0 && a->scratch && a->scratch_bytes >= ps_need &&
                (n == 192 || ((n & 127) == 0 && ps_need <= (48LL << 20)))) {
                uint16_t* const w0 = (uint16_t*)a->scratch;
                uint16_t* const w1 = w0 + (size_t)n * (size_t)k;
                uint16_t* const w2 = w1 + (size_t)n * (size_t)k;
                const dim3 sgrid((unsigned)(((k >> 2) + 255) / 256), (unsigned)n);
                int rc = GEN_EMIT(stream, gen_split_w_f32_3p_kernel, sgrid, dim3(256), 0,
                                  (const float*)w.data, w.stride[0], w0, w1, w2, (int)n, (int)k);
                if (rc != RAD_OK) return rc;
                if (n == 192) {
                    const dim3 grid192(1u, (unsigned)((rows + 127) / 128));
                    const unsigned int* wait_in = (rows >= 128)
                        ? gen_pc2_out_try_wait(x.data, (int)rows, (int)k, (void*)stream)
                        : nullptr;
                    return GEN_EMIT(stream, gemm_nt_f32_pf_n192_ps32_kernel, grid192, dim3(256), 0,
                                    (const uint16_t*)x.data, w0, w1, w2, (float*)y.data,
                                    x.stride[0], y.stride[0], (int)rows, (int)n, (int)k, wait_in);
                }
                const dim3 grid128((unsigned)(n / 128), (unsigned)((rows + 127) / 128));
                return GEN_EMIT(stream, gemm_nt_f32_pf_128x128_ps32_kernel, grid128, dim3(256), 0,
                                (const uint16_t*)x.data, w0, w1, w2, (float*)y.data,
                                x.stride[0], y.stride[0], (int)rows, (int)n, (int)k);
            }
            if (n >= 128 && (k & 31) == 0) {
                const dim3 grid128((unsigned)((n + 127) / 128), (unsigned)((rows + 127) / 128));
                if (w_bf16)
                    return GEN_EMIT(stream, (gemm_nt_f32_pf_wmma_128x128_kernel<true>), grid128,
                                    dim3(256), 0, (const uint16_t*)x.data, w.data, (float*)y.data,
                                    x.stride[0], w.stride[0], y.stride[0], (int)rows, (int)n, (int)k);
                return GEN_EMIT(stream, (gemm_nt_f32_pf_wmma_128x128_kernel<false>), grid128,
                                dim3(256), 0, (const uint16_t*)x.data, w.data, (float*)y.data,
                                x.stride[0], w.stride[0], y.stride[0], (int)rows, (int)n, (int)k);
            }
            if (w_bf16)
                return GEN_EMIT(stream, (gemm_nt_f32_pf_wmma_kernel<true>), grid, dim3(256), 0,
                                (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0],
                                w.stride[0], y.stride[0], (int)rows, (int)n, (int)k);
            return GEN_EMIT(stream, (gemm_nt_f32_pf_wmma_kernel<false>), grid, dim3(256), 0,
                            (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0],
                            w.stride[0], y.stride[0], (int)rows, (int)n, (int)k);
        }
        if (w_bf16)
            return GEN_EMIT(stream, (gemm_nt_f32_pf_kernel<true>), grid, dim3(256), 0,
                            (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0],
                            w.stride[0], y.stride[0], (int)rows, (int)n, (int)k);
        return GEN_EMIT(stream, (gemm_nt_f32_pf_kernel<false>), grid, dim3(256), 0,
                        (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0], w.stride[0],
                        y.stride[0], (int)rows, (int)n, (int)k);
    }
    if (w_bf16) {
        if (n <= 8) return gemm_f32_tile<4, 1, 1, true>(stream, x, w, y, n, k, chain);
        if (rows <= 16 || (rows < 64 && n < 128))
            return gemm_f32_tile<2, 2, 16, true>(stream, x, w, y, n, k, chain);
        if (rows < 64) return gemm_f32_tile<8, 1, 8, true>(stream, x, w, y, n, k, chain);
        return gemm_f32_tile<8, 4, 4, true>(stream, x, w, y, n, k, chain);
    }
    if (n <= 8) return gemm_f32_tile<4, 1>(stream, x, w, y, n, k, chain);
    if (rows <= 16 || (rows < 64 && n < 128))
        return gemm_f32_tile<2, 2, 16>(stream, x, w, y, n, k, chain);
    if (rows < 64) return gemm_f32_tile<8, 1, 8>(stream, x, w, y, n, k, chain);
    return gemm_f32_tile<8, 4, 4>(stream, x, w, y, n, k, chain);
}

constexpr long kSwiRowsGrid = 65535;
__device__ __forceinline__ void swiglu_clamped_rows(const uint16_t* gu, uint16_t* y, long gp, long yp,
                                                    int n, float limit, long rows,
                                                    const int32_t* live_ptr) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    long lim = rows;
    if (live_ptr) {
        long lv = (long)(*live_ptr);
        if (lv < 0) lv = 0;
        if (lv < lim) lim = lv;
    }
    for (long r = blockIdx.x; r < lim; r += gridDim.x) {
        const float g = fminf(bf16_to_f32(gu[r * gp + i]), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
    }
}

template <class CH = GenUnchained>
__global__ void swiglu_clamped_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                      float limit, long rows, const int32_t* live_ptr) {
    if constexpr (CH::on) gen_chain_wait_vec();
    swiglu_clamped_rows(gu, y, gp, yp, n, limit, rows, live_ptr);
    if constexpr (CH::on) gen_chain_done();
}

template <int NT, class CH = GenUnchained>
__global__ __launch_bounds__(NT) void swiglu_clamped_v4_kernel(const uint16_t* __restrict__ gu,
                                                               uint16_t* __restrict__ y, long gp,
                                                               long yp, int n4, float limit,
                                                               long rows,
                                                               const int32_t* __restrict__ live_ptr) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const int i4 = blockIdx.y * NT + threadIdx.x;
    if (i4 < n4) {
        long lim = rows;
        if (live_ptr) {
            long lv = (long)(*live_ptr);
            if (lv < 0) lv = 0;
            if (lv < lim) lim = lv;
        }
        const long gp4 = gp >> 2, yp4 = yp >> 2;
        const uint64_t* __restrict__ gu4 = (const uint64_t*)gu;
        uint64_t* __restrict__ y4 = (uint64_t*)y;
        for (long r = blockIdx.x; r < lim; r += gridDim.x) {
            const uint64_t gv = gu4[r * gp4 + i4];
            const uint64_t uv = gu4[r * gp4 + n4 + i4];
            uint64_t out = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = fminf(bf16_to_f32((uint16_t)(gv >> (j * 16))), limit);
                const float u = fminf(fmaxf(bf16_to_f32((uint16_t)(uv >> (j * 16))), -limit), limit);
                const uint16_t b = f32_to_bf16((g / (1.0f + expf(-g))) * u);
                out |= (uint64_t)b << (j * 16);
            }
            y4[r * yp4 + i4] = out;
        }
    }
    if constexpr (CH::on) gen_chain_done();
}

__global__ __launch_bounds__(256) void swiglu_clamped_v8_nt_kernel(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, long gp, long yp, int n8,
    float limit, long rows, const int32_t* __restrict__ live_ptr) {
    typedef int32_t sw_i32x4 __attribute__((ext_vector_type(4)));
    long lim = rows;
    if (live_ptr) {
        long lv = (long)(*live_ptr);
        if (lv < 0) lv = 0;
        if (lv < lim) lim = lv;
    }
    const long tot = lim * (long)n8;
    const long gp8 = gp >> 3, yp8 = yp >> 3;
    const uint4* __restrict__ gu8 = (const uint4*)gu;
    uint4* __restrict__ y8 = (uint4*)y;
    for (long idx = (long)blockIdx.x * 256 + threadIdx.x; idx < tot; idx += (long)gridDim.x * 256) {
        const long r = idx / n8;
        const int i8 = (int)(idx - r * n8);
        const sw_i32x4 ga = __builtin_nontemporal_load((const sw_i32x4*)(gu8 + r * gp8 + i8));
        const sw_i32x4 ua = __builtin_nontemporal_load((const sw_i32x4*)(gu8 + r * gp8 + n8 + i8));
        const uint32_t g32[4] = { (uint32_t)ga[0], (uint32_t)ga[1], (uint32_t)ga[2], (uint32_t)ga[3] };
        const uint32_t u32[4] = { (uint32_t)ua[0], (uint32_t)ua[1], (uint32_t)ua[2], (uint32_t)ua[3] };
        uint32_t o32[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float g0 = fminf(bf16_to_f32((uint16_t)g32[q]), limit);
            const float u0 = fminf(fmaxf(bf16_to_f32((uint16_t)u32[q]), -limit), limit);
            const float g1 = fminf(bf16_to_f32((uint16_t)(g32[q] >> 16)), limit);
            const float u1 = fminf(fmaxf(bf16_to_f32((uint16_t)(u32[q] >> 16)), -limit), limit);
            const uint32_t r0 = (uint32_t)f32_to_bf16((g0 / (1.0f + expf(-g0))) * u0);
            const uint32_t r1 = (uint32_t)f32_to_bf16((g1 / (1.0f + expf(-g1))) * u1);
            o32[q] = r0 | (r1 << 16);
        }
        const sw_i32x4 ov = { (int32_t)o32[0], (int32_t)o32[1], (int32_t)o32[2], (int32_t)o32[3] };
        __builtin_nontemporal_store(ov, (sw_i32x4*)(y8 + r * yp8 + i8));
    }
}

/* swiglu_step: clamp after the SiLU, not before it (Gemma 4 / Step-3.5). */
__global__ void swiglu_step_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                   float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const float x = bf16_to_f32(gu[r * gp + i]);
        const float g = fminf(x / (1.0f + expf(-x)), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16(g * u);
    }
}

int clamped_body(const RadArgs* a, RadStream stream, bool step = false) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto &gu = a->t[0], &y = a->t[1];
    const long n = gen_geti_or(a, "n", 0);
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(limit) || limit <= 0 || !gu.data || !y.data ||
        gu.rank != 2 || y.rank != 2 || y.shape[0] < 1 || y.shape[0] > INT_MAX ||
        gu.shape[0] != y.shape[0] || gu.shape[1] != 2 * n || y.shape[1] != n || gu.stride[1] != 1 ||
        y.stride[1] != 1 || gu.stride[0] < 2 * n || y.stride[0] < n || (n + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const int32_t* live_ptr = nullptr;
    if (a->n_t >= 3 && a->t[2].data && a->t[2].dtype == RAD_I32 && a->t[2].rank >= 1 &&
        a->t[2].shape[0] >= 1) {
        live_ptr = (const int32_t*)a->t[2].data + (a->t[2].shape[0] - 1);
    }
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid),
                    (unsigned)((n + 255) / 256));
    if (step)
        return GEN_EMIT(stream, swiglu_step_kernel, grid, dim3(256), 0, (const uint16_t*)gu.data,
                        (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n, limit, rows);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(rows);
    const bool v4_align = ((n & 3) == 0) && ((gu.stride[0] & 3) == 0) && ((y.stride[0] & 3) == 0) &&
                          (((uintptr_t)gu.data & 7u) == 0) && (((uintptr_t)y.data & 7u) == 0);
    const bool v8_align = !chain && rows >= 256 && ((n & 7) == 0) && ((gu.stride[0] & 7) == 0) &&
                          ((y.stride[0] & 7) == 0) && (((uintptr_t)gu.data & 15u) == 0) &&
                          (((uintptr_t)y.data & 15u) == 0);
    if (v8_align) {
        const int n8 = (int)(n >> 3);
        const long blks = (rows * (long)n8 + 255) / 256;
        const unsigned g1d = (unsigned)(blks < 65535 ? blks : 65535);
        return GEN_EMIT(stream, swiglu_clamped_v8_nt_kernel, dim3(g1d), dim3(256), 0,
                        (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0],
                        n8, limit, rows, live_ptr);
    }
    if (v4_align) {
        const int n4 = (int)(n >> 2);
        const unsigned gr = (unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid);
        if (rows >= 64) {
            const dim3 g4(gr, (unsigned)((n4 + 255) / 256));
            if (chain)
                return GEN_EMIT(stream, (swiglu_clamped_v4_kernel<256, r4dchain>), g4, dim3(256), 0,
                                (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0],
                                n4, limit, rows, live_ptr);
            return GEN_EMIT(stream, (swiglu_clamped_v4_kernel<256, GenUnchained>), g4, dim3(256), 0,
                            (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], n4,
                            limit, rows, live_ptr);
        }
        const dim3 g4(gr, (unsigned)((n4 + 63) / 64));
        if (chain)
            return GEN_EMIT(stream, (swiglu_clamped_v4_kernel<64, r4dchain>), g4, dim3(64), 0,
                            (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0],
                            n4, limit, rows, live_ptr);
        return GEN_EMIT(stream, (swiglu_clamped_v4_kernel<64, GenUnchained>), g4, dim3(64), 0,
                        (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], n4,
                        limit, rows, live_ptr);
    }
    if (chain)
        return GEN_EMIT(stream, swiglu_clamped_kernel<r4dchain>, grid, dim3(256), 0,
                        (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n,
                        limit, rows, live_ptr);
    return GEN_EMIT(stream, swiglu_clamped_kernel<GenUnchained>, grid, dim3(256), 0,
                    (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n,
                    limit, rows, live_ptr);
}

__global__ void __launch_bounds__(256)
    swiglu_clamped_quant_kernel(const uint16_t* gu, uint16_t* y, uint8_t* q, float* s, long gp,
                                long yp, long qp, long sp, int n, int nkb, float limit) {
    const long r = blockIdx.x;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int kb = wave; kb < nkb; kb += (int)(blockDim.x >> 5)) {
        const int c0 = kb * 128 + lane * 4;
        float v[4], m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            v[j] = 0.0f;
            if (c < n) {
                const float g = fminf(bf16_to_f32(gu[r * gp + c]), limit);
                const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + c]), -limit), limit);
                const uint16_t h = f32_to_bf16((g / (1.0f + expf(-g))) * u);
                if (y) y[r * yp + c] = h;
                v[j] = bf16_to_f32(h);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        m = gen_wave_max32(m);
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        if (!lane) s[r * sp + kb] = sc;
        const float inv = 1.0f / sc;
        const uint32_t pk = gen_q8_pack4<false>(v[0], v[1], v[2], v[3], inv);
        if (c0 < n) *(uint32_t*)(q + r * qp + c0) = pk;
    }
}

int clamped_quant_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &gu = a->t[0], &q = a->t[1], &sc = a->t[2];
    const RadTensor* y = a->n_t > 3 ? gen_opt(a, 3) : nullptr;
    const long n = gen_geti_or(a, "n", 0), nkb = (n + 127) / 128;
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || q.dtype != RAD_F8E4M3 || sc.dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (gen_geti_or(a, "group", 128) != 128 || n < 4 || n % 4 || n > INT_MAX / 2 ||
        !std::isfinite(limit) || limit <= 0 || !gu.data || !q.data || !sc.data || gu.rank != 2 ||
        q.rank != 2 || sc.rank != 2 || gu.shape[0] < 1 || gu.shape[0] > 65535 ||
        gu.shape[1] != 2 * n || q.shape[0] != gu.shape[0] || q.shape[1] != n ||
        sc.shape[0] != gu.shape[0] || sc.shape[1] != nkb || gu.stride[1] != 1 || q.stride[1] != 1 ||
        sc.stride[1] != 1 || gu.stride[0] < 2 * n || q.stride[0] < n || sc.stride[0] < nkb ||
        (y && (y->rank != 2 || y->shape[0] != gu.shape[0] || y->shape[1] != n ||
               y->stride[1] != 1 || y->stride[0] < n)))
        return RAD_E_SHAPE;
    const unsigned thr = (unsigned)(nkb < 8 ? nkb : 8) * 32u;
    return GEN_EMIT(stream, swiglu_clamped_quant_kernel, dim3((unsigned)gu.shape[0]), dim3(thr), 0,
                    (const uint16_t*)gu.data, y ? (uint16_t*)y->data : (uint16_t*)nullptr,
                    (uint8_t*)q.data, (float*)sc.data, gu.stride[0], y ? (long)y->stride[0] : 0L,
                    q.stride[0], sc.stride[0], (int)n, (int)nkb, limit);
}

__global__ void swiglu_oss_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                  float alpha, float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const float g = fminf(bf16_to_f32(gu[r * gp + i]), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16((g / (1.0f + expf(-alpha * g))) * (u + 1.0f));
    }
}

__device__ __forceinline__ float bias_f32(float v)    { return v; }
__device__ __forceinline__ float bias_f32(uint16_t v) { return bf16_to_f32(v); }

template <typename BiasT>
__global__ void moe_bias_add_kernel(uint16_t* y, const BiasT* bias, const int32_t* off,
                                    long yp, long bp, int N, int ne, long rows) {
    const int j = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (j >= N) return;
    const int off0 = off[0], offN = off[ne];
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        if (r < off0 || r >= offN) continue;
        int lo = 0, hi = ne;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (off[mid] <= r) lo = mid;
            else hi = mid;
        }
        y[r * yp + j] = f32_to_bf16(bf16_to_f32(y[r * yp + j]) + bias_f32(bias[(long)lo * bp + j]));
    }
}

int swiglu_oss_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto &gu = a->t[0], &y = a->t[1];
    const long n = gen_geti_or(a, "n", 0);
    const float alpha = (float)gen_getf(a, "alpha", 0);
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(alpha) || alpha <= 0 || !std::isfinite(limit) ||
        limit <= 0 || !gu.data || !y.data || gu.rank != 2 || y.rank != 2 || y.shape[0] < 1 ||
        y.shape[0] > INT_MAX || gu.shape[0] != y.shape[0] || gu.shape[1] != 2 * n ||
        y.shape[1] != n || gu.stride[1] != 1 || y.stride[1] != 1 || gu.stride[0] < 2 * n ||
        y.stride[0] < n || (n + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid), (unsigned)((n + 255) / 256));
    return GEN_EMIT(stream, swiglu_oss_kernel, grid, dim3(256), 0, (const uint16_t*)gu.data,
                    (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n, alpha, limit, rows);
}

int moe_bias_add_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &y = a->t[0], &bias = a->t[1], &off = a->t[2];
    const long N = gen_geti_or(a, "N", 0), ne = gen_geti_or(a, "n_expert", 0);
    if (y.dtype != RAD_BF16 || (bias.dtype != RAD_F32 && bias.dtype != RAD_BF16) ||
        off.dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (N < 1 || N > INT_MAX || ne < 1 || ne > 65536 || !y.data || !bias.data || !off.data ||
        y.rank != 2 || bias.rank != 2 || y.shape[0] < 1 || y.shape[0] > INT_MAX ||
        y.shape[1] != N || bias.shape[0] != ne || bias.shape[1] != N || y.stride[1] != 1 ||
        bias.stride[1] != 1 || y.stride[0] < N || bias.stride[0] < N || off.rank != 1 ||
        off.shape[0] < ne + 1 || (N + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid), (unsigned)((N + 255) / 256));
    if (bias.dtype == RAD_F32)
        return GEN_EMIT(stream, moe_bias_add_kernel<float>, grid, dim3(256), 0, (uint16_t*)y.data,
                        (const float*)bias.data, (const int32_t*)off.data, y.stride[0],
                        bias.stride[0], (int)N, (int)ne, rows);
    return GEN_EMIT(stream, moe_bias_add_kernel<uint16_t>, grid, dim3(256), 0, (uint16_t*)y.data,
                    (const uint16_t*)bias.data, (const int32_t*)off.data, y.stride[0],
                    bias.stride[0], (int)N, (int)ne, rows);
}

}  // namespace

extern "C" int gen_rad_gemm_nt_f32(const RadArgs* a, RadStream stream) {
    return gemm_f32_body(a, stream);
}
extern "C" int64_t gen_rad_gemm_nt_f32_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long M = (long)gen_geti_or(a, "M", 0);
    const long N = (long)gen_geti_or(a, "N", 0);
    const long K = (long)gen_geti_or(a, "K", 0);
    if (M < 256 || (K & 63) != 0) return 0;
    const int64_t ps_need = (int64_t)3 * N * K * 2;
    if (N == 192 || ((N & 127) == 0 && ps_need <= (48LL << 20)))
        return ps_need;
    return 0;
}
extern "C" int gen_rad_swiglu_clamped(const RadArgs* a, RadStream stream) {
    return clamped_body(a, stream);
}
extern "C" int gen_rad_swiglu_step(const RadArgs* a, RadStream stream) {
    return clamped_body(a, stream, true);
}
extern "C" int gen_rad_swiglu_oss(const RadArgs* a, RadStream stream) {
    return swiglu_oss_body(a, stream);
}
extern "C" int gen_rad_moe_bias_add(const RadArgs* a, RadStream stream) {
    return moe_bias_add_body(a, stream);
}
extern "C" int gen_rad_swiglu_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    return clamped_quant_body(a, stream);
}
