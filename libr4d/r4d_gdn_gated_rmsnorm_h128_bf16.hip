// r4d_gdn_gated_rmsnorm_h128_bf16.hip -- the gated RMS norm a gated-delta-net layer applies to its own
// output before the output projection:
//
//     out[r][d] = x[r][d] . rsqrt(mean_d(x[r][:]^2) + eps) . w[d] . act(z[r][d])
//
// one row per (token, head), 128 wide. Replaces FLA's `rmsnorm_fn` (mamba/ops/layernorm_gated).
//
// A separate kernel because the chunked scan's workgroup owns only 64 of a row's 128 v channels
// (BV=64; 128 would leave 24 workgroups on 64 CUs). The decode recurrent update owns whole rows and
// fuses this into its epilogue (r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip).
//
// One wave per row, four channels per lane: a barrier-free five-shuffle reduction, and one 8-byte
// access per lane for each load and the store.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"
#include "r4d_common.h"   // r4d_wave_sum, r4d_wave_max
#include "r4d_fwht.h"     // r4d_fwht_wave<128>

#define GN_D    128             // channels per row
#define GN_DPL    4             // channels per lane
#define GN_NW     8             // rows in flight per workgroup

__device__ __forceinline__ float gn_act(float z, int kind) {
  const float s = 1.0f / (1.0f + __expf(-z));
  return kind ? s : z * s;      // 1 = sigmoid, 0 = silu / swish
}

template <int ACT, bool WRITE_O = true, bool QUANT_I8 = false, bool ROT = false>
__global__ __launch_bounds__(GN_NW * 32)
void r4d_gdn_gated_rmsnorm_kernel(const unsigned short* __restrict__ x,
                                  const unsigned short* __restrict__ z,
                                  const float* __restrict__ w,
                                  unsigned short* __restrict__ o,
                                  uint8_t* __restrict__ q,
                                  float* __restrict__ qs,
                                  long rows, long xrow, long zrow, long orow,
                                  long zheads, long ztok,
                                  long qrow, long qheads, long qtok, long stok,
                                  float eps)
{
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const long r = (long)blockIdx.x * GN_NW + warp;
  if (r >= rows) return;
  const int d0 = lane * GN_DPL;
  // The gate may be a column view of a fused [q|k|v|z] projection: within a token the `zheads`
  // gate rows are `zrow` apart and the next token is `ztok` away. zheads <= 0 is the flat case.
  const long zoff = zheads > 0 ? (r / zheads) * ztok + (r % zheads) * zrow : r * zrow;

  const ushort4 xv = *(const ushort4*)(x + r * xrow + d0);
  float v[GN_DPL] = {bf2f(xv.x), bf2f(xv.y), bf2f(xv.z), bf2f(xv.w)};

  float ss = 0.0f;
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c) ss += v[c] * v[c];
  ss = r4d_wave_sum(ss);
  const float scale = __frsqrt_rn(ss * (1.0f / GN_D) + eps);

  const ushort4 zv = *(const ushort4*)(z + zoff + d0);
  const float zz[GN_DPL] = {bf2f(zv.x), bf2f(zv.y), bf2f(zv.z), bf2f(zv.w)};
  const float4 ww = *(const float4*)(w + d0);
  const float wv[GN_DPL] = {ww.x, ww.y, ww.z, ww.w};

  unsigned short out[GN_DPL];
#pragma unroll
  for (int c = 0; c < GN_DPL; ++c)
    out[c] = f2bf(v[c] * scale * wv[c] * gn_act(zz[c], ACT));
  if constexpr (WRITE_O)
    *(ushort4*)(o + r * orow + d0) = make_ushort4(out[0], out[1], out[2], out[3]);

  if constexpr (QUANT_I8) {
    /* Bit-identical to had_quant_act_i8g / quant_act_i8g reading back the bf16-rounded norm output. */
    float qv[GN_DPL] = {bf2f(out[0]), bf2f(out[1]), bf2f(out[2]), bf2f(out[3])};
    if constexpr (ROT) r4d_fwht_wave<GN_D>(qv, lane);
    float m = fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3])));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
    const long qoff = qheads > 0 ? (r / qheads) * qtok + (r % qheads) * GN_D : r * qrow;
    const long soff = qheads > 0 ? (r / qheads) * stok + (r % qheads) : r;
    if (lane == 0) qs[soff] = sc;
    const float inv = 1.0f / sc;
    uint32_t b = 0;
#pragma unroll
    for (int c = 0; c < GN_DPL; ++c) {
      const int qc = (int)rintf(fminf(fmaxf(qv[c] * inv, -127.0f), 127.0f));
      b |= ((uint32_t)qc & 0xFFu) << (8 * c);
    }
    *(uint32_t*)(q + qoff + d0) = b;
  }
}

static int gdn_gated_rmsnorm_launch(const void* x, const void* z, const void* w,
                                    void* o, void* q, void* qs,
                                    long rows, long xrow, long zrow, long orow,
                                    long zheads, long ztok,
                                    long qrow, long qheads, long qtok, long stok,
                                    int width, float eps, int act, int rot, void* stream)
{
  if (width != GN_D) return -1;
  dim3 grid((unsigned)((rows + GN_NW - 1) / GN_NW)), blk(GN_NW * 32);
#define GN_GO(A_, WO_, Q_, R_)   hipLaunchKernelGGL((r4d_gdn_gated_rmsnorm_kernel<A_, WO_, Q_, R_>), grid, blk, 0,                      (hipStream_t)stream,                      (const unsigned short*)x, (const unsigned short*)z, (const float*)w,                      (unsigned short*)o, (uint8_t*)q, (float*)qs,                      rows, xrow, zrow, orow, zheads, ztok, qrow, qheads, qtok, stok, eps)
  const bool wo = (o != nullptr), qi = (q != nullptr), rt = (rot != 0);
  if (act) {
    if (!qi)          GN_GO(1, true,  false, false);
    else if (wo && rt)  GN_GO(1, true,  true,  true);
    else if (wo)        GN_GO(1, true,  true,  false);
    else if (rt)        GN_GO(1, false, true,  true);
    else                GN_GO(1, false, true,  false);
  } else {
    if (!qi)          GN_GO(0, true,  false, false);
    else if (wo && rt)  GN_GO(0, true,  true,  true);
    else if (wo)        GN_GO(0, true,  true,  false);
    else if (rt)        GN_GO(0, false, true,  true);
    else                GN_GO(0, false, true,  false);
  }
#undef GN_GO
  return (int)hipGetLastError();
}

extern "C" int r4d_gdn_gated_rmsnorm_h128_bf16(const void* x, const void* z, const void* w,
                                               void* o, long rows, long xrow, long zrow,
                                               long orow, long zheads, long ztok, int width,
                                               float eps, int act, void* stream)
{
  return gdn_gated_rmsnorm_launch(x, z, w, o, nullptr, nullptr, rows, xrow, zrow, orow,
                                  zheads, ztok, 0, 0, 0, 0, width, eps, act, 0, stream);
}

// ============================================================== the plugin ABI entry points
// Shared operand helpers: r4d_gdn_args.h.
/* ------------------------------------------------------------------ gated rms norm */

enum { GN_X = 0, GN_Z, GN_W, GN_O, GN_Q, GN_S };

extern "C" int r4d_rad_gdn_gated_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x  = r4d_opt(a, GN_X);
    const RadTensor* z  = r4d_opt(a, GN_Z);
    const RadTensor* w  = r4d_opt(a, GN_W);
    const RadTensor* o  = r4d_opt(a, GN_O);
    const RadTensor* q  = r4d_opt(a, GN_Q);
    const RadTensor* qs = r4d_opt(a, GN_S);
    /* bf16 x, z, optional out; fp32 weight; optional int8 q + f32 scale. */
    R4D_DT(x, RAD_BF16); R4D_DT(z, RAD_BF16); R4D_DT(w, RAD_F32);
    if (o)  R4D_DT(o,  RAD_BF16);
    if (q)  R4D_DT(q,  RAD_I8);
    if (qs) R4D_DT(qs, RAD_F32);
    if (!x || !z || !w) return R4D_NO(RAD_E_INVAL);
    if ((q != nullptr) != (qs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (!o && !q) return R4D_NO(RAD_E_INVAL);
    if (x->rank < 2 || z->rank < 2 || (o && o->rank < 2)) return R4D_NO(RAD_E_SHAPE);

    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    const long long width = r4d_geti_or(a, "channels", x->shape[x->rank - 1]);
    if (width <= 0 || r4d_numel(x) % width) return R4D_NO(RAD_E_SHAPE);
    const long long rows = r4d_numel(x) / width;
    if (r4d_numel(z) < rows * width) return R4D_NO(RAD_E_SHAPE);
    if (o && r4d_numel(o) < rows * width) return R4D_NO(RAD_E_SHAPE);

    const long long xrow = gn_row_pitch(x, width);
    const long long orow = o ? gn_row_pitch(o, width) : 0;
    if (xrow < 0 || (o && orow < 0)) return R4D_NO(RAD_E_STRIDE);

    long long zrow = gn_row_pitch(z, width), zheads = 0, ztok = 0;
    if (zrow < 0 && z->rank == 2 && z->stride[1] == 1 && z->shape[1] % width == 0) {
        zheads = z->shape[1] / width;
        ztok   = z->stride[0];
        zrow   = width;
        if (zheads <= 0 || rows % zheads) return R4D_NO(RAD_E_SHAPE);
        if (x->rank >= 3 && x->shape[x->rank - 2] != zheads) return R4D_NO(RAD_E_SHAPE);
    }
    if (zrow < 0) return R4D_NO(RAD_E_STRIDE);

    long long qrow = 0, qheads = 0, qtok = 0, stok = 0;
    if (q) {
        if (r4d_numel(q) < rows * width || r4d_numel(qs) < rows) return R4D_NO(RAD_E_SHAPE);
        qrow = gn_row_pitch(q, width);
        if (qrow >= 0 && r4d_contig(qs)) {
            /* Contiguous fast path: flat indexing r * qrow and r. */
            qheads = 0;
        } else if (q->rank == 2 && q->stride[1] == 1 && q->shape[1] % width == 0 &&
                   qs->rank == 2 && qs->stride[1] == 1) {
            qheads = q->shape[1] / width;
            qtok   = q->stride[0];
            stok   = qs->stride[0];
            qrow   = width;
            if (qheads <= 0 || rows % qheads || qs->shape[1] != qheads) return R4D_NO(RAD_E_SHAPE);
            if (x->rank >= 3 && x->shape[x->rank - 2] != qheads) return R4D_NO(RAD_E_SHAPE);
        } else {
            return R4D_NO(RAD_E_STRIDE);
        }
    }

    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const int   act = r4d_act_code(a, "act", nullptr, -1);
    const int   rot = r4d_geti_or(a, "rot", q ? 1 : 0) != 0 ? 1 : 0;
    if (act != 0 && act != 1) return R4D_NO(RAD_E_INVAL);

    return R4D_RAW(gdn_gated_rmsnorm_launch(x->data, z->data, w->data,
                                            o ? o->data : nullptr,
                                            q ? q->data : nullptr,
                                            qs ? qs->data : nullptr,
                                            (long)rows, (long)xrow, (long)zrow, (long)orow,
                                            (long)zheads, (long)ztok,
                                            (long)qrow, (long)qheads, (long)qtok, (long)stok,
                                            (int)width, eps, act, rot, s));
}

