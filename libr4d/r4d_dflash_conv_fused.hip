/* r4d_dflash_conv_fused.hip -- fused DFlash2 grouped depthwise conv junctions on RDNA4 (gfx12xx).
 *
 * Two bit-exact fusions for DFlash2 query passes:
 *   1. dflash_conv_had_quant_i8g:
 *      Fuses prepare dflash_conv (bf16-rounded conv output in registers) into had_quant_act_i8g
 *      (128-wide FWHT + symmetric int8 per-group quantisation for group 128 or 256). Eliminates
 *      the intermediate h2 HBM round-trip and saves 2 launches per DFlash2 layer.
 *   2. dflash_conv_add_rmsnorm:
 *      Fuses finish dflash_conv (bf16-rounded conv output in registers) into in-place residual
 *      addition x = bf16(x + h2) and RMSNorm y = bf16(x * rsqrt(mean(x^2) + eps) * (w + wadd) *
 *      mult), matching add_rmsnorm's kR4dSumLanes (256) reduction partition and bf16 rounding.
 *      Eliminates the intermediate h2 HBM round-trip and saves 2 launches per DFlash2 layer.
 *
 * Both kernels export level-2 kernel chaining (r4dchain / R4dUnchained) with no early-return
 * bypass of r4d_chain_done() and preserve plain unchained execution when chain == 0.
 */

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_ar_seq.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_fwht.h"
#include "r4d_q8.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kWave   = 32;
constexpr uint32_t kQThr   = 256;
constexpr uint32_t kQWaves = kQThr / kWave;
constexpr uint32_t kHadGrp = 128;

/* Block-wide sum broadcast to all threads, matching rmsnorm / add_rmsnorm reduction order. */
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1u), wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

/* Load 4 contiguous bf16 elements from an 8-byte aligned pointer into four floats. */
__device__ __forceinline__ void load4_bf16(const uint16_t* p, float (&dst)[4]) {
    const uint2 v = *(const uint2*)p;
    dst[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    dst[1] = __uint_as_float(v.x & 0xFFFF0000u);
    dst[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    dst[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

/* ============================================================ dflash_conv_had_quant_i8g */

/* One workgroup per token row t. Each wave handles 128-column (SUB=1) or 256-column (SUB=2) scale
 * groups; each lane owns 4 contiguous columns c0..c0+3. Because group_size is a power of two >= 4,
 * all 4 columns share one conv group g = c0 >> gshift and one delta load per tap. */
/* Pack 4 bf16 values into one 64-bit uint2 for coalesced stores. */
__device__ __forceinline__ uint2 pack4_bf16(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return make_uint2((uint32_t)a | ((uint32_t)b << 16), (uint32_t)c | ((uint32_t)d << 16));
}

template <int TAPS, uint32_t SUB>
__device__ __forceinline__ void dflash_conv_had_quant_i8g_body(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld,
    uint32_t split_y) {
    const uint32_t t   = blockIdx.x / split_y;
    const uint32_t sby = blockIdx.x % split_y;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x & (kWave - 1u);
    const uint32_t wave = threadIdx.x >> 5;
    const uint16_t* __restrict__ xrow = x + (size_t)t * x_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint8_t* __restrict__ qrow        = q + (size_t)t * q_ld;
    float* __restrict__ srow          = s + (size_t)t * s_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    for (uint32_t kb = sby * kQWaves + wave; kb < nkb; kb += split_y * kQWaves) {
        float v[SUB][4];
        float m = 0.0f;
#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            const uint32_t g  = c0 >> gshift;

            float x0[4], b0[4];
            load4_bf16(xrow + c0, x0);
            load4_bf16(base + c0, b0);
            const float d0 = bf16_to_f32(drow[g]);

            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * x0[j];

#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    float xs[4], bt[4];
                    load4_bf16(xrow - (size_t)tap * x_ld + c0, xs);
                    load4_bf16(base + (size_t)tap * H + c0, bt);
                    const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
                }
            }

            /* Round each conv output element to bf16 before FWHT128 so output matches standalone
             * dflash_conv followed by had_quant_act_i8g bit for bit. */
#pragma unroll
            for (int j = 0; j < 4; ++j) v[sub][j] = bf16_to_f32(f32_to_bf16(acc[j]));

            r4d_fwht_wave<(int)kHadGrp>(v[sub], (int)lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sub][j]));
        }

        m = r4d_wave_max(m);
        const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
        if (lane == 0) srow[kb] = sc;
        const float inv = 1.0f / sc;

#pragma unroll
        for (uint32_t sub = 0; sub < SUB; ++sub) {
            const uint32_t c0 = (kb * SUB + sub) * kHadGrp + lane * 4u;
            *(uint32_t*)(qrow + c0) =
                q8_pack4<true>(v[sub][0], v[sub][1], v[sub][2], v[sub][3], inv);
        }
    }
}

#define R4D_DFCQ_PARAMS                                                                         \
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ delta,                         \
    const uint16_t* __restrict__ base, uint8_t* __restrict__ q, float* __restrict__ s,          \
    uint32_t T, uint32_t H, uint32_t nkb, uint32_t dpitch, uint32_t NG,                         \
    uint32_t gshift, uint32_t blockmask, uint32_t x_ld, uint32_t q_ld, uint32_t s_ld,           \
    uint32_t split_y

template <int TAPS, uint32_t SUB, class CH>
__global__ __launch_bounds__(kQThr) void dflash_conv_had_quant_i8g_kernel(R4D_DFCQ_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    dflash_conv_had_quant_i8g_body<TAPS, SUB>(x, delta, base, q, s, T, H, nkb, dpitch, NG,
                                              gshift, blockmask, x_ld, q_ld, s_ld, split_y);
    if constexpr (CH::on) r4d_chain_done();
}
#undef R4D_DFCQ_PARAMS

/* ============================================================ dflash_conv_add_rmsnorm */

/* One workgroup per token row t. Evaluates dflash_conv into registers (rounded to bf16), updates
 * residual x[t] = bf16(x[t] + h2) in place, then normalises the written bf16 x[t] into y[t] using
 * add_rmsnorm's kR4dSumLanes (256) reduction partition. Requires src, x and y to be mutually
 * non-aliasing because tap > 0 reads src[t - tap] across concurrent blocks. */
template <int TAPS, bool WF32, uint32_t THR>
__device__ __forceinline__ void dflash_conv_add_rmsnorm_body(
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,
    const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,
    uint32_t blockmask, float eps, float wadd, float mult,
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld,
    uint8_t* __restrict__ q_out, float* __restrict__ sc_out,
    uint32_t q_ld, uint32_t sc_ld, uint32_t q_sub) {
    __shared__ float lds[THR / kWave];
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint16_t* __restrict__ srow = src + (size_t)t * s_ld;
    const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
    uint16_t* __restrict__ xr         = x + (size_t)t * x_ld;
    uint16_t* __restrict__ yr         = y + (size_t)t * y_ld;
    const uint32_t pos_in_blk         = t & blockmask;

    /* Fast coalesced uint2 + LDS + in-register FWHT-128 path for 128-aligned H <= 8192 (Muse DFlash-2 H=6656):
     * replaces 26 strided 2-byte global loads/stores and two HBM re-reads with 64-bit wave-coalesced loads/stores,
     * preserves exact kR4dSumLanes (256) reduction order over 1-cycle LDS, and fuses FWHT-128 in registers. */
    __shared__ __attribute__((aligned(8))) uint16_t s_xr[(THR == kR4dSumLanes) ? 8192u : 1u];
    if constexpr (THR == kR4dSumLanes) {
        const uintptr_t align_mask = (uintptr_t)srow | (uintptr_t)base | (uintptr_t)xr | (uintptr_t)yr |
                                     (WF32 ? 0u : (uintptr_t)w);
        if (H <= 8192u && (H & 127u) == 0u && gshift >= 2u && ((s_ld | x_ld | y_ld) & 3u) == 0u &&
            (align_mask & 7u) == 0u && (!WF32 || ((uintptr_t)w & 15u) == 0u)) {
            const uint32_t lane = threadIdx.x & (kWave - 1u);
            const uint32_t wave = threadIdx.x >> 5;
            constexpr uint32_t NW = THR / kWave;
            const uint32_t nkb128 = H / kHadGrp;

            for (uint32_t kb = wave; kb < nkb128; kb += NW) {
                const uint32_t c0 = kb * kHadGrp + lane * 4u;
                const uint32_t g  = c0 >> gshift;
                float s0[4], b0[4], x0[4];
                load4_bf16(srow + c0, s0);
                load4_bf16(base + c0, b0);
                load4_bf16(xr + c0, x0);
                const float d0 = bf16_to_f32(drow[g]);
                float acc[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] = (b0[j] + d0) * s0[j];
#pragma unroll
                for (int tap = 1; tap < TAPS; ++tap) {
                    if (pos_in_blk >= (uint32_t)tap) {
                        float xs[4], bt[4];
                        load4_bf16(srow - (size_t)tap * s_ld + c0, xs);
                        load4_bf16(base + (size_t)tap * H + c0, bt);
                        const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[j] += (bt[j] + dt) * xs[j];
                    }
                }
                uint16_t xn[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint16_t h2 = f32_to_bf16(acc[j]);
                    xn[j] = f32_to_bf16(x0[j] + bf16_to_f32(h2));
                }
                const uint2 packed_x = pack4_bf16(xn[0], xn[1], xn[2], xn[3]);
                *(uint2*)(xr + c0)   = packed_x;
                *(uint2*)(s_xr + c0) = packed_x;
            }
            __syncthreads();

            float ss_fast = 0.0f;
            for (uint32_t i = threadIdx.x; i < H; i += THR) {
                const float v = bf16_to_f32(s_xr[i]);
                ss_fast += v * v;
            }
            ss_fast = block_sum<NW>(ss_fast, lds);
            const float inv_rms_fast = rsqrtf(ss_fast / (float)H + eps);

            if (q_out && sc_out && q_sub == 1u) {
                uint8_t* __restrict__ qrow = q_out + (size_t)t * q_ld;
                float* __restrict__ scrow  = sc_out + (size_t)t * sc_ld;
                for (uint32_t kb = wave; kb < nkb128; kb += NW) {
                    const uint32_t c0 = kb * kHadGrp + lane * 4u;
                    float xv[4], gv[4], v[4];
                    load4_bf16(s_xr + c0, xv);
                    if constexpr (WF32) {
                        const float4 wf = *(const float4*)((const float*)w + c0);
                        gv[0] = wf.x; gv[1] = wf.y; gv[2] = wf.z; gv[3] = wf.w;
                    } else {
                        load4_bf16((const uint16_t*)w + c0, gv);
                    }
                    uint16_t y16[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        y16[j] = f32_to_bf16(xv[j] * inv_rms_fast * (gv[j] + wadd) * mult);
                        v[j]   = bf16_to_f32(y16[j]);
                    }
                    *(uint2*)(yr + c0) = pack4_bf16(y16[0], y16[1], y16[2], y16[3]);
                    r4d_fwht_wave<(int)kHadGrp>(v, (int)lane);
                    float m = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
                    m = r4d_wave_max(m);
                    const float scv = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
                    if (lane == 0) scrow[kb] = scv;
                    const float inv = 1.0f / scv;
                    *(uint32_t*)(qrow + c0) = q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
                }
                return;
            } else {
                for (uint32_t kb = wave; kb < nkb128; kb += NW) {
                    const uint32_t c0 = kb * kHadGrp + lane * 4u;
                    float xv[4], gv[4];
                    load4_bf16(s_xr + c0, xv);
                    if constexpr (WF32) {
                        const float4 wf = *(const float4*)((const float*)w + c0);
                        gv[0] = wf.x; gv[1] = wf.y; gv[2] = wf.z; gv[3] = wf.w;
                    } else {
                        load4_bf16((const uint16_t*)w + c0, gv);
                    }
                    uint16_t y16[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        y16[j] = f32_to_bf16(xv[j] * inv_rms_fast * (gv[j] + wadd) * mult);
                    *(uint2*)(yr + c0) = pack4_bf16(y16[0], y16[1], y16[2], y16[3]);
                }
                if (q_out && sc_out && q_sub == 2u) {
                    __syncthreads();
                    uint8_t* __restrict__ qrow = q_out + (size_t)t * q_ld;
                    float* __restrict__ scrow  = sc_out + (size_t)t * sc_ld;
                    const uint32_t nkb256 = H / 256u;
                    for (uint32_t kb = wave; kb < nkb256; kb += NW) {
                        float v2[2][4];
                        float m = 0.0f;
#pragma unroll
                        for (uint32_t sub = 0; sub < 2u; ++sub) {
                            load4_bf16(yr + (kb * 2u + sub) * kHadGrp + lane * 4u, v2[sub]);
                            r4d_fwht_wave<(int)kHadGrp>(v2[sub], (int)lane);
#pragma unroll
                            for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v2[sub][j]));
                        }
                        m = r4d_wave_max(m);
                        const float scv = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
                        if (lane == 0) scrow[kb] = scv;
                        const float inv = 1.0f / scv;
#pragma unroll
                        for (uint32_t sub = 0; sub < 2u; ++sub)
                            *(uint32_t*)(qrow + (kb * 2u + sub) * kHadGrp + lane * 4u) =
                                q8_pack4<true>(v2[sub][0], v2[sub][1], v2[sub][2], v2[sub][3], inv);
                    }
                }
                return;
            }
        }
    }

    auto conv_bf16 = [&](uint32_t i) -> uint16_t {
        const uint32_t g = i >> gshift;
        float acc = (bf16_to_f32(base[i]) + bf16_to_f32(drow[g])) * bf16_to_f32(srow[i]);
#pragma unroll
        for (int tap = 1; tap < TAPS; ++tap) {
            if (pos_in_blk >= (uint32_t)tap) {
                const float bt = bf16_to_f32(base[(size_t)tap * H + i]);
                const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
                const float xs = bf16_to_f32(srow[(size_t)i - (size_t)tap * s_ld]);
                acc += (bt + dt) * xs;
            }
        }
        return f32_to_bf16(acc);
    };

    float ss = 0.0f;
    if constexpr (THR == kR4dSumLanes) {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            const uint16_t xn = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
            xr[i] = xn;
            const float v = bf16_to_f32(xn);
            ss += v * v;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const uint16_t h2 = conv_bf16(i);
            xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(h2));
        }
        __syncthreads();
        ss = r4d_lanes_sumsq(xr, H, [](uint16_t h) { return bf16_to_f32(h); });
    }

    ss = block_sum<THR / kWave>(ss, lds);
    const float inv_rms = rsqrtf(ss / (float)H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += THR) {
        const float g = WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv_rms * (g + wadd) * mult);
    }
    if (q_out && sc_out) {
        __syncthreads();
        const uint32_t lane = threadIdx.x & (kWave - 1u);
        const uint32_t wave = threadIdx.x >> 5;
        constexpr uint32_t NW = THR / kWave;
        uint8_t* __restrict__ qrow = q_out + (size_t)t * q_ld;
        float* __restrict__ srow   = sc_out + (size_t)t * sc_ld;
        if (q_sub == 2u) {
            const uint32_t nkb = H / 256u;
            for (uint32_t kb = wave; kb < nkb; kb += NW) {
                float v[2][4];
                float m = 0.0f;
#pragma unroll
                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    load4_bf16(yr + (kb * 2u + sub) * kHadGrp + lane * 4u, v[sub]);
                    r4d_fwht_wave<(int)kHadGrp>(v[sub], (int)lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[sub][j]));
                }
                m = r4d_wave_max(m);
                const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
                if (lane == 0) srow[kb] = sc;
                const float inv = 1.0f / sc;
#pragma unroll
                for (uint32_t sub = 0; sub < 2u; ++sub)
                    *(uint32_t*)(qrow + (kb * 2u + sub) * kHadGrp + lane * 4u) =
                        q8_pack4<true>(v[sub][0], v[sub][1], v[sub][2], v[sub][3], inv);
            }
        } else {
            const uint32_t nkb = H / kHadGrp;
            for (uint32_t kb = wave; kb < nkb; kb += NW) {
                float v[4];
                load4_bf16(yr + kb * kHadGrp + lane * 4u, v);
                r4d_fwht_wave<(int)kHadGrp>(v, (int)lane);
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
                m = r4d_wave_max(m);
                const float sc = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
                if (lane == 0) srow[kb] = sc;
                const float inv = 1.0f / sc;
                *(uint32_t*)(qrow + kb * kHadGrp + lane * 4u) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
            }
        }
    }
}

#define R4D_DFCAN_PARAMS                                                                        \
    const uint16_t* __restrict__ src, const uint16_t* __restrict__ delta,                       \
    const uint16_t* __restrict__ base, uint16_t* __restrict__ x,                                \
    const void* __restrict__ w, uint16_t* __restrict__ y,                                       \
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,                      \
    uint32_t blockmask, float eps, float wadd, float mult,                                      \
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld,                                                \
    uint8_t* __restrict__ q_out, float* __restrict__ sc_out,                                    \
    uint32_t q_ld, uint32_t sc_ld, uint32_t q_sub

template <int TAPS, bool WF32, uint32_t THR, class CH>
__global__ __launch_bounds__(THR) void dflash_conv_add_rmsnorm_kernel(R4D_DFCAN_PARAMS) {
    if constexpr (CH::on) r4d_chain_wait();
    dflash_conv_add_rmsnorm_body<TAPS, WF32, THR>(src, delta, base, x, w, y, T, H, dpitch, NG,
                                                  gshift, blockmask, eps, wadd, mult,
                                                  s_ld, x_ld, y_ld,
                                                  q_out, sc_out, q_ld, sc_ld, q_sub);
    if constexpr (CH::on) r4d_chain_done();
}
#undef R4D_DFCAN_PARAMS

}  /* namespace */

/* ============================================================ ABI entry points */

enum { DFCQ_X = 0, DFCQ_DELTA, DFCQ_BASE, DFCQ_Q, DFCQ_SCALE };

extern "C" int r4d_rad_dflash_conv_had_quant_i8g(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* x  = r4d_opt(a, DFCQ_X);
    const RadTensor* d  = r4d_opt(a, DFCQ_DELTA);
    const RadTensor* bs = r4d_opt(a, DFCQ_BASE);
    const RadTensor* q  = r4d_opt(a, DFCQ_Q);
    const RadTensor* sc = r4d_opt(a, DFCQ_SCALE);
    if (!x || !d || !bs || !q || !sc) return R4D_NO(RAD_E_INVAL);

    if (x->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        q->dtype != RAD_I8 || sc->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);

    if (x->rank != 2 || d->rank < 2 || q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs)) return R4D_NO(RAD_E_STRIDE);

    /* Tap > 0 reads x[t - tap] across concurrent blocks, so x, q and scale must be disjoint. */
    if (x->data == q->data || x->data == sc->data || q->data == sc->data)
        return R4D_NO(RAD_E_INVAL);

    const long long T = x->shape[0];
    const long long H = x->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || q->shape[0] != T || q->shape[1] != H) return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    const long long qgrp = r4d_geti_or(a, "group", 128);
    if ((taps != 2 && taps != 4) || cgrp < 4 || cgrp > 128 || (cgrp & (cgrp - 1)) != 0 ||
        NG <= 0 || bsz <= 0 || (bsz & (bsz - 1)) != 0)
        return R4D_NO(RAD_E_INVAL);
    if (qgrp != 128 && qgrp != 256) return R4D_NO(RAD_E_SHAPE);
    if ((H % qgrp) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return R4D_NO(RAD_E_SHAPE);

    const long long nkb = H / qgrp;
    if (sc->shape[0] != T || sc->shape[1] != nkb) return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long xp = r4d_row_pitch(x), dp = r4d_row_pitch(d);
    const long long qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < H || dp < taps * NG || qp < H || sp < nkb) return R4D_NO(RAD_E_STRIDE);
    if ((xp & 3) != 0 || (qp & 3) != 0) return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(x->data, 8) || !r4d_aligned(bs->data, 8) || !r4d_aligned(q->data, 4))
        return R4D_NO(RAD_E_ALIGN);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const uint32_t split_y   = (T <= 16 && nkb >= 32) ? 4u : ((T <= 32 && nkb >= 16) ? 2u : 1u);
    const uint32_t rows      = r4d_cliff_rows((uint32_t)T * split_y, 1u, kQWaves);
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0 && T <= 64;

#define R4D_DFCQ_EMIT(TAPS_, SUB_, CH_)                                                         \
    R4D_EMIT(stream, (dflash_conv_had_quant_i8g_kernel<TAPS_, SUB_, CH_>),                      \
             dim3(rows), dim3(kQThr), 0,                                                        \
             (const uint16_t*)r4d_p(x), (const uint16_t*)r4d_p(d),                              \
             (const uint16_t*)r4d_p(bs), (uint8_t*)r4d_wp(q), (float*)r4d_wp(sc),               \
             (uint32_t)T, (uint32_t)H, (uint32_t)nkb, (uint32_t)dp, (uint32_t)NG,               \
             gshift, blockmask, (uint32_t)xp, (uint32_t)qp, (uint32_t)sp, split_y)
#define R4D_DFCQ_DISPATCH(TAPS_, SUB_)                                                          \
    (chain ? R4D_DFCQ_EMIT(TAPS_, SUB_, r4dchain) : R4D_DFCQ_EMIT(TAPS_, SUB_, R4dUnchained))

    if (taps == 2)
        return qgrp == 256 ? R4D_DFCQ_DISPATCH(2, 2u) : R4D_DFCQ_DISPATCH(2, 1u);
    return qgrp == 256 ? R4D_DFCQ_DISPATCH(4, 2u) : R4D_DFCQ_DISPATCH(4, 1u);
#undef R4D_DFCQ_DISPATCH
#undef R4D_DFCQ_EMIT
}

enum { DFCAN_SRC = 0, DFCAN_DELTA, DFCAN_BASE, DFCAN_X, DFCAN_W, DFCAN_Y, DFCAN_Q, DFCAN_SCALE };

extern "C" int r4d_rad_dflash_conv_add_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* src = r4d_opt(a, DFCAN_SRC);
    const RadTensor* d   = r4d_opt(a, DFCAN_DELTA);
    const RadTensor* bs  = r4d_opt(a, DFCAN_BASE);
    const RadTensor* x   = r4d_opt(a, DFCAN_X);
    const RadTensor* w   = r4d_opt(a, DFCAN_W);
    const RadTensor* y   = r4d_opt(a, DFCAN_Y);
    if (!src || !d || !bs || !x || !w || !y) return R4D_NO(RAD_E_INVAL);

    if (src->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        x->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);

    if (src->rank != 2 || d->rank < 2 || x->rank != 2 || y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs) || !r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    /* src, x and y must be disjoint because tap > 0 reads src[t - tap] across concurrent blocks. */
    if (src->data == y->data || src->data == x->data || x->data == y->data)
        return R4D_NO(RAD_E_INVAL);

    const long long T = src->shape[0];
    const long long H = src->shape[1];
    if (T <= 0 || T > 65535 || H <= 0 || H > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || x->shape[0] != T || x->shape[1] != H ||
        y->shape[0] != T || y->shape[1] != H || r4d_numel(w) < H)
        return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    if ((taps != 2 && taps != 4) || cgrp <= 0 || cgrp > 256 || (cgrp & (cgrp - 1)) != 0 ||
        NG <= 0 || bsz <= 0 || (bsz & (bsz - 1)) != 0)
        return R4D_NO(RAD_E_INVAL);
    if ((H % 32) != 0 || (H % cgrp) != 0 || NG != H / cgrp) return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long sp = r4d_row_pitch(src), dp = r4d_row_pitch(d);
    const long long xp = r4d_row_pitch(x),   yp = r4d_row_pitch(y);
    if (sp < H || dp < taps * NG || xp < H || yp < H) return R4D_NO(RAD_E_STRIDE);
    if (w->dtype == RAD_F32 && !r4d_aligned(w->data, 4)) return R4D_NO(RAD_E_ALIGN);

    const RadTensor* q  = r4d_opt(a, DFCAN_Q);
    const RadTensor* sc = r4d_opt(a, DFCAN_SCALE);
    const bool has_q = (q && q->data) || (sc && sc->data);
    long long qp = 0, scp = 0;
    uint32_t q_sub = 1u;
    if (has_q) {
        if (!q || !q->data || !sc || !sc->data) return R4D_NO(RAD_E_INVAL);
        if (q->dtype != RAD_I8 || sc->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        if (q->rank != 2 || sc->rank != 2) return R4D_NO(RAD_E_SHAPE);
        const long long qgrp = r4d_geti_or(a, "q_group", 128);
        if (qgrp != 128 && qgrp != 256) return R4D_NO(RAD_E_SHAPE);
        if ((H % qgrp) != 0) return R4D_NO(RAD_E_SHAPE);
        const long long nkb = H / qgrp;
        if (q->shape[0] != T || q->shape[1] != H || sc->shape[0] != T || sc->shape[1] != nkb)
            return R4D_NO(RAD_E_SHAPE);
        if (q->data == src->data || q->data == x->data || q->data == y->data ||
            sc->data == src->data || sc->data == x->data || sc->data == y->data ||
            q->data == sc->data)
            return R4D_NO(RAD_E_INVAL);
        qp  = r4d_row_pitch(q);
        scp = r4d_row_pitch(sc);
        if (qp < H || scp < nkb || (qp & 3) != 0 || (yp & 3) != 0) return R4D_NO(RAD_E_STRIDE);
        if (!r4d_aligned(y->data, 8) || !r4d_aligned(q->data, 4)) return R4D_NO(RAD_E_ALIGN);
        q_sub = (qgrp == 256) ? 2u : 1u;
    } else if (r4d_geti_or(a, "q_group", 0) != 0) {
        return R4D_NO(RAD_E_INVAL);
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return R4D_NO(RAD_E_INVAL);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const bool can_vec_fast  = H <= 8192 && (H & 127) == 0 && cgrp >= 4 &&
                               ((sp | xp | yp) & 3) == 0 && r4d_aligned(src->data, 8) &&
                               r4d_aligned(bs->data, 8) && r4d_aligned(x->data, 8) &&
                               r4d_aligned(y->data, 8) &&
                               (w->dtype == RAD_F32 ? r4d_aligned(w->data, 16) : r4d_aligned(w->data, 8));
    const int thr            = can_vec_fast ? 256 : r4d_act_threads((int)T, (int)H);
    const bool wf32          = w->dtype == RAD_F32;
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0 && T <= 64;

#define R4D_DFCAN_EMIT(TAPS_, WF_, THR_, CH_)                                                   \
    R4D_EMIT(stream, (dflash_conv_add_rmsnorm_kernel<TAPS_, WF_, THR_, CH_>),                   \
             dim3(r4d_cliff_rows((uint32_t)T, 1u, (uint32_t)(THR_) / kWave)), dim3(THR_), 0,    \
             (const uint16_t*)r4d_p(src), (const uint16_t*)r4d_p(d),                            \
             (const uint16_t*)r4d_p(bs), (uint16_t*)r4d_wp(x), r4d_p(w), (uint16_t*)r4d_wp(y),  \
             (uint32_t)T, (uint32_t)H, (uint32_t)dp, (uint32_t)NG, gshift, blockmask,           \
             eps, wadd, mult, (uint32_t)sp, (uint32_t)xp, (uint32_t)yp,                         \
             has_q ? (uint8_t*)r4d_wp(q) : nullptr, has_q ? (float*)r4d_wp(sc) : nullptr,       \
             (uint32_t)qp, (uint32_t)scp, q_sub)
#define R4D_DFCAN_CH(TAPS_, WF_, THR_)                                                          \
    (chain ? R4D_DFCAN_EMIT(TAPS_, WF_, THR_, r4dchain)                                         \
           : R4D_DFCAN_EMIT(TAPS_, WF_, THR_, R4dUnchained))
#define R4D_DFCAN_THR(TAPS_, WF_)                                                               \
    (thr == 1024 ? R4D_DFCAN_CH(TAPS_, WF_, 1024u)                                              \
     : thr == 512 ? R4D_DFCAN_CH(TAPS_, WF_, 512u)                                              \
                  : R4D_DFCAN_CH(TAPS_, WF_, 256u))
#define R4D_DFCAN_WF(TAPS_)                                                                     \
    (wf32 ? R4D_DFCAN_THR(TAPS_, true) : R4D_DFCAN_THR(TAPS_, false))

    return taps == 2 ? R4D_DFCAN_WF(2) : R4D_DFCAN_WF(4);
#undef R4D_DFCAN_WF
#undef R4D_DFCAN_THR
#undef R4D_DFCAN_CH
#undef R4D_DFCAN_EMIT
}


namespace {

constexpr unsigned long long kDf2ArSpinMax = 4000000000ULL;

template <int TAPS, bool WF32, class CH>
__global__ __launch_bounds__(256) void ar_dflash_conv_add_rmsnorm_kernel(
    const uint16_t* __restrict__ src, int4* __restrict__ peer_base, const int4* __restrict__ my_base,
    unsigned int* __restrict__ peer_flags, const unsigned int* __restrict__ my_flags,
    unsigned int* __restrict__ seq_ctrs, uint32_t slot_stride16, uint32_t nbw, int drain, int acq,
    const uint16_t* __restrict__ delta, const uint16_t* __restrict__ base, uint16_t* __restrict__ x,
    const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t T, uint32_t H, uint32_t dpitch, uint32_t NG, uint32_t gshift,
    uint32_t blockmask, float eps, float wadd, float mult,
    uint32_t s_ld, uint32_t x_ld, uint32_t y_ld,
    uint8_t* __restrict__ q_out, float* __restrict__ sc_out,
    uint32_t q_ld, uint32_t sc_ld, uint32_t q_sub) {
    r4d_ar_link_wake(peer_flags, nbw);
    if constexpr (CH::on) r4d_chain_wait();

    constexpr uint32_t THR = 256u;
    constexpr uint32_t NW  = THR / kWave;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ float lds[NW];
    __shared__ __attribute__((aligned(8))) uint16_t s_xr[8192u];

    const uint32_t t = blockIdx.x;
    r4d_ar_seq_take(seq_ctrs, nbw, s_seq, s_slot);

    if (t < T) {
        if (drain == 4) {
            if (threadIdx.x == 0)
                __hip_atomic_store(&peer_flags[t], s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            const unsigned long long t0 = wall_clock64();
            while (wall_clock64() - t0 < 2000ull) __builtin_amdgcn_s_sleep(8);
        }
        const uint32_t wpr = H >> 3;
        const int4* __restrict__ in4 = (const int4*)(src + (size_t)t * s_ld);
        int4* __restrict__ ps = peer_base + (size_t)s_slot * slot_stride16 + (size_t)t * wpr;
        unsigned int hck = 0u;
        for (uint32_t k = threadIdx.x; k < wpr; k += THR) {
            const int4 v = in4[k];
            ps[k] = v;
            hck += r4d_archk_u4(v, 4u * k);
        }
        r4d_archk_put(hck, peer_flags, nbw, s_slot, t, s_seq, drain == 4);

        if (drain == 1) __threadfence_system();
        else if (drain == 3 || drain == 4) asm volatile("s_wait_storecnt 0x0" ::: "memory");
        __syncthreads();

        const uint32_t pos_in_blk = t & blockmask;
        if (threadIdx.x == 0) {
            if (drain == 2) __threadfence_system();
            if (drain != 4)
                __hip_atomic_store(&peer_flags[t], s_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            unsigned long long z = 0;
            while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[t], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), s_seq)) {
                if (++z > kDf2ArSpinMax) __builtin_trap();
            }
#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    const uint32_t rt = t - (uint32_t)tap;
                    while (r4d_ar_seq_behind(__hip_atomic_load(&my_flags[rt], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), s_seq)) {
                        if (++z > kDf2ArSpinMax) __builtin_trap();
                    }
                }
            }
        }
        __syncthreads();
        if (acq) __threadfence_system();

        const int4* __restrict__ mslot = my_base + (size_t)s_slot * slot_stride16;
        r4d_archk_wait(const_cast<unsigned int*>(my_flags), nbw, s_slot, t, s_seq, [&](unsigned int& h) {
            const int4* __restrict__ mr = mslot + (size_t)t * wpr;
            for (uint32_t k = threadIdx.x; k < wpr; k += THR) h += r4d_archk_u4(mr[k], 4u * k);
        });
#pragma unroll
        for (int tap = 1; tap < TAPS; ++tap) {
            if (pos_in_blk >= (uint32_t)tap) {
                const uint32_t rt = t - (uint32_t)tap;
                r4d_archk_wait(const_cast<unsigned int*>(my_flags), nbw, s_slot, rt, s_seq, [&](unsigned int& h) {
                    const int4* __restrict__ mr = mslot + (size_t)rt * wpr;
                    for (uint32_t k = threadIdx.x; k < wpr; k += THR) h += r4d_archk_u4(mr[k], 4u * k);
                });
            }
        }

        const uint16_t* __restrict__ srow = src + (size_t)t * s_ld;
        const uint16_t* __restrict__ prow = (const uint16_t*)(my_base + (size_t)s_slot * slot_stride16) + (size_t)t * H;
        const uint16_t* __restrict__ drow = delta + (size_t)t * dpitch;
        uint16_t* __restrict__ xr         = x + (size_t)t * x_ld;
        uint16_t* __restrict__ yr         = y + (size_t)t * y_ld;
        const uint32_t lane               = threadIdx.x & (kWave - 1u);
        const uint32_t wave               = threadIdx.x >> 5;
        const uint32_t nkb128             = H / kHadGrp;

        for (uint32_t kb = wave; kb < nkb128; kb += NW) {
            const uint32_t c0 = kb * kHadGrp + lane * 4u;
            const uint32_t g  = c0 >> gshift;
            float sl0[4], sp0[4], b0[4], x0[4];
            load4_bf16(srow + c0, sl0);
            load4_bf16(prow + c0, sp0);
            load4_bf16(base + c0, b0);
            load4_bf16(xr + c0, x0);
            const float d0 = bf16_to_f32(drow[g]);
            float acc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s_red = bf16_to_f32(f32_to_bf16(sl0[j] + sp0[j]));
                acc[j] = (b0[j] + d0) * s_red;
            }
#pragma unroll
            for (int tap = 1; tap < TAPS; ++tap) {
                if (pos_in_blk >= (uint32_t)tap) {
                    float xsl[4], xsp[4], bt[4];
                    load4_bf16(srow - (size_t)tap * s_ld + c0, xsl);
                    load4_bf16(prow - (size_t)tap * H + c0, xsp);
                    load4_bf16(base + (size_t)tap * H + c0, bt);
                    const float dt = bf16_to_f32(drow[(size_t)tap * NG + g]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float xs_red = bf16_to_f32(f32_to_bf16(xsl[j] + xsp[j]));
                        acc[j] += (bt[j] + dt) * xs_red;
                    }
                }
            }
            uint16_t xn[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t h2 = f32_to_bf16(acc[j]);
                xn[j] = f32_to_bf16(x0[j] + bf16_to_f32(h2));
            }
            const uint2 packed_x = pack4_bf16(xn[0], xn[1], xn[2], xn[3]);
            *(uint2*)(xr + c0)   = packed_x;
            *(uint2*)(s_xr + c0) = packed_x;
        }
        __syncthreads();

        float ss = 0.0f;
        for (uint32_t i = threadIdx.x; i < H; i += THR) {
            const float v = bf16_to_f32(s_xr[i]);
            ss += v * v;
        }
        ss = block_sum<NW>(ss, lds);
        const float inv_rms = rsqrtf(ss / (float)H + eps);

        for (uint32_t kb = wave; kb < nkb128; kb += NW) {
            const uint32_t c0 = kb * kHadGrp + lane * 4u;
            float xv[4], gv[4];
            load4_bf16(s_xr + c0, xv);
            if constexpr (WF32) {
                const float4 wf = *(const float4*)((const float*)w + c0);
                gv[0] = wf.x; gv[1] = wf.y; gv[2] = wf.z; gv[3] = wf.w;
            } else {
                load4_bf16((const uint16_t*)w + c0, gv);
            }
            uint16_t y16[4];
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y16[j] = f32_to_bf16(xv[j] * inv_rms * (gv[j] + wadd) * mult);
                v[j]   = bf16_to_f32(y16[j]);
            }
            *(uint2*)(yr + c0) = pack4_bf16(y16[0], y16[1], y16[2], y16[3]);
            if (q_out && sc_out && q_sub == 1u) {
                r4d_fwht_wave<(int)kHadGrp>(v, (int)lane);
                float m = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
                m = r4d_wave_max(m);
                const float scv = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
                if (lane == 0) (sc_out + (size_t)t * sc_ld)[kb] = scv;
                const float inv = 1.0f / scv;
                *(uint32_t*)(q_out + (size_t)t * q_ld + c0) =
                    q8_pack4<true>(v[0], v[1], v[2], v[3], inv);
            }
        }
        if (q_out && sc_out && q_sub == 2u) {
            __syncthreads();
            uint8_t* __restrict__ qrow = q_out + (size_t)t * q_ld;
            float* __restrict__ scrow  = sc_out + (size_t)t * sc_ld;
            const uint32_t nkb256 = H / 256u;
            for (uint32_t kb = wave; kb < nkb256; kb += NW) {
                float v2[2][4];
                float m = 0.0f;
#pragma unroll
                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    load4_bf16(yr + (kb * 2u + sub) * kHadGrp + lane * 4u, v2[sub]);
                    r4d_fwht_wave<(int)kHadGrp>(v2[sub], (int)lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v2[sub][j]));
                }
                m = r4d_wave_max(m);
                const float scv = m > 0.0f ? m * (1.0f / q8_top<true>()) : 1.0f;
                if (lane == 0) scrow[kb] = scv;
                const float inv = 1.0f / scv;
#pragma unroll
                for (uint32_t sub = 0; sub < 2u; ++sub)
                    *(uint32_t*)(qrow + (kb * 2u + sub) * kHadGrp + lane * 4u) =
                        q8_pack4<true>(v2[sub][0], v2[sub][1], v2[sub][2], v2[sub][3], inv);
            }
        }
    }

    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_ar_dflash_conv_add_rmsnorm_launch(
    const RadArgs* a, RadStream stream, long peer_scratch, long my_scratch,
    long peer_flags, long my_flags, long seq_ctrs, long slot_stride16,
    long max_numel, int max_blocks, int drain, int acq) {
    if (!a || max_blocks <= 0) return R4D_NO(RAD_E_INVAL);
    const char* dtype = r4d_gets(a, "dtype");
    if (dtype && std::strcmp(dtype, "bf16") != 0) return R4D_NO(RAD_E_DTYPE);

    const RadTensor* src = r4d_opt(a, DFCAN_SRC);
    const RadTensor* d   = r4d_opt(a, DFCAN_DELTA);
    const RadTensor* bs  = r4d_opt(a, DFCAN_BASE);
    const RadTensor* x   = r4d_opt(a, DFCAN_X);
    const RadTensor* w   = r4d_opt(a, DFCAN_W);
    const RadTensor* y   = r4d_opt(a, DFCAN_Y);
    if (!src || !d || !bs || !x || !w || !y) return R4D_NO(RAD_E_INVAL);

    if (src->dtype != RAD_BF16 || d->dtype != RAD_BF16 || bs->dtype != RAD_BF16 ||
        x->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (src->rank != 2 || d->rank < 2 || x->rank != 2 || y->rank != 2) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(bs) || !r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    if (src->data == y->data || src->data == x->data || x->data == y->data)
        return R4D_NO(RAD_E_INVAL);

    const long long T = src->shape[0];
    const long long H = src->shape[1];
    const uint32_t grid_b = max_blocks < 64 ? (uint32_t)max_blocks : 64u;
    if (T <= 0 || T > 64 || (uint32_t)T > grid_b || H <= 0 || H > 8192 || (H % 128) != 0)
        return R4D_NO(RAD_E_SHAPE);
    if (T * H > max_numel) return R4D_NO(RAD_E_SHAPE);
    if (d->shape[0] < T || x->shape[0] != T || x->shape[1] != H ||
        y->shape[0] != T || y->shape[1] != H || r4d_numel(w) < H)
        return R4D_NO(RAD_E_SHAPE);

    const long long taps = r4d_geti_or(a, "taps", 0);
    const long long cgrp = r4d_geti_or(a, "group_size", 0);
    const long long NG   = r4d_geti_or(a, "NG", 0);
    const long long bsz  = r4d_geti_or(a, "block_size", 0);
    if ((taps != 2 && taps != 4) || cgrp < 4 || cgrp > 256 || (cgrp & (cgrp - 1)) != 0 ||
        NG != H / cgrp || bsz < 4 || (bsz & (bsz - 1)) != 0 || bsz < taps || (T % bsz) != 0)
        return R4D_NO(RAD_E_SHAPE);

    long long dwidth = 1;
    for (uint32_t i = 1; i < d->rank; ++i) dwidth *= d->shape[i];
    if (dwidth < taps * NG || r4d_numel(bs) < taps * H) return R4D_NO(RAD_E_SHAPE);

    const long long sp = r4d_row_pitch(src), dp = r4d_row_pitch(d);
    const long long xp = r4d_row_pitch(x),   yp = r4d_row_pitch(y);
    if (sp < H || (sp & 7) != 0 || dp < taps * NG || xp < H || (xp & 3) != 0 || yp < H || (yp & 3) != 0)
        return R4D_NO(RAD_E_STRIDE);
    if (!r4d_aligned(src->data, 16) || !r4d_aligned(bs->data, 8) ||
        !r4d_aligned(x->data, 8) || !r4d_aligned(y->data, 8) ||
        (w->dtype == RAD_F32 ? !r4d_aligned(w->data, 16) : !r4d_aligned(w->data, 8)))
        return R4D_NO(RAD_E_ALIGN);

    const RadTensor* q  = r4d_opt(a, DFCAN_Q);
    const RadTensor* sc = r4d_opt(a, DFCAN_SCALE);
    const bool has_q = (q && q->data) || (sc && sc->data);
    long long qp = 0, scp = 0;
    uint32_t q_sub = 1u;
    if (has_q) {
        if (!q || !q->data || !sc || !sc->data) return R4D_NO(RAD_E_INVAL);
        if (q->dtype != RAD_I8 || sc->dtype != RAD_F32 || q->rank != 2 || sc->rank != 2)
            return R4D_NO(RAD_E_DTYPE);
        const long long qgrp = r4d_geti_or(a, "q_group", 128);
        if ((qgrp != 128 && qgrp != 256) || (H % qgrp) != 0) return R4D_NO(RAD_E_SHAPE);
        const long long nkb = H / qgrp;
        if (q->shape[0] != T || q->shape[1] != H || sc->shape[0] != T || sc->shape[1] != nkb)
            return R4D_NO(RAD_E_SHAPE);
        qp  = r4d_row_pitch(q);
        scp = r4d_row_pitch(sc);
        if (qp < H || scp < nkb || (qp & 3) != 0 || !r4d_aligned(q->data, 4))
            return R4D_NO(RAD_E_STRIDE);
        q_sub = (qgrp == 256) ? 2u : 1u;
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return R4D_NO(RAD_E_INVAL);

    const uint32_t gshift    = (uint32_t)__builtin_ctz((unsigned)cgrp);
    const uint32_t blockmask = (uint32_t)(bsz - 1);
    const bool wf32          = w->dtype == RAD_F32;
    const bool chain         = r4d_geti_or(a, "chain", 0) != 0;

#define R4D_AR_DFCAN_EMIT(TAPS_, WF_, CH_)                                                      \
    R4D_EMIT(stream, (ar_dflash_conv_add_rmsnorm_kernel<TAPS_, WF_, CH_>),                      \
             dim3(grid_b), dim3(256u), 0,                                                       \
             (const uint16_t*)r4d_p(src), (int4*)(uintptr_t)peer_scratch,                       \
             (const int4*)(uintptr_t)my_scratch, (unsigned int*)(uintptr_t)peer_flags,          \
             (const unsigned int*)(uintptr_t)my_flags, (unsigned int*)(uintptr_t)seq_ctrs,      \
             (uint32_t)slot_stride16, (uint32_t)max_blocks, drain, acq,                         \
             (const uint16_t*)r4d_p(d), (const uint16_t*)r4d_p(bs), (uint16_t*)r4d_wp(x),       \
             r4d_p(w), (uint16_t*)r4d_wp(y), (uint32_t)T, (uint32_t)H, (uint32_t)dp,            \
             (uint32_t)NG, gshift, blockmask, eps, wadd, mult, (uint32_t)sp, (uint32_t)xp,      \
             (uint32_t)yp, has_q ? (uint8_t*)r4d_wp(q) : nullptr,                               \
             has_q ? (float*)r4d_wp(sc) : nullptr, (uint32_t)qp, (uint32_t)scp, q_sub)
#define R4D_AR_DFCAN_CH(TAPS_, WF_)                                                             \
    (chain ? R4D_AR_DFCAN_EMIT(TAPS_, WF_, r4dchain)                                            \
           : R4D_AR_DFCAN_EMIT(TAPS_, WF_, R4dUnchained))
#define R4D_AR_DFCAN_WF(TAPS_) (wf32 ? R4D_AR_DFCAN_CH(TAPS_, true) : R4D_AR_DFCAN_CH(TAPS_, false))
    return taps == 2 ? R4D_AR_DFCAN_WF(2) : R4D_AR_DFCAN_WF(4);
#undef R4D_AR_DFCAN_WF
#undef R4D_AR_DFCAN_CH
#undef R4D_AR_DFCAN_EMIT
}
