#pragma once
// r4d_ar_hc.h: per-word arithmetic of the all-reduces fused with the gated residual write: the MoE
// gather before the message and the hc write after the reduction. Shared by the exact kernels
// (r4d_ar_oneshot_2rank_exact.hip) and the rotated 6-bit ones (r4d_ar_oneshot_2rank_wht6.hip), so
// both fused forms produce the same bytes as the unfused chain moe_gather, all-reduce, hc_write.
//
// A word is eight consecutive bf16 elements of one row. A row is `n` elements and n is a multiple
// of eight, so a word never straddles a row.
#include <hip/hip_runtime.h>
#include "r4d_gdn_wmma.h"   // f2bf / bf2f: the gated residual's own bf16 arithmetic

// LDS slot table bounds: rows per block, and slots per row.
#define R4D_ARG_ROWS  8
#define R4D_ARG_SLOTS 64

__device__ __forceinline__ unsigned short arg_bf16_rne(float f) {
  const unsigned u = __builtin_bit_cast(unsigned, f);
  return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct R4dArGather {
  const unsigned short* ye;   // [T, ye_ld] the routed experts' outputs, sorted-row order
  const unsigned short* ew;   // [M, ew_ld] each token's slot weights
  const int* sorted;          // [T] the (token * top_k + slot) each sorted row holds
  const unsigned short* sh;   // [M, sh_ld] the shared arm, or null
  const unsigned short* sg;   // [M, sg_ld] its gate, or null
  long ye_ld, ew_ld, sh_ld, sg_ld;
  int top_k, T, sig;
};

// One word of the gather: y[row][i0 .. i0+8) = sum over the row's slots, ascending, of
// w[row][j] * y_expert[slot][i0 ..], rounded to bf16, with the shared arm folded in as moe_gather
// does it. Its narrows are round-to-nearest-even, unlike hc_write's.
//
// With INV, slots come from the inverse table inv[token * top_k + slot] (the sorted row holding
// it, or -1) and weights and gate from global memory. Without it they come from the block's LDS
// table, where `r` is the row's index.
template <bool INV, int KU = 4>
__device__ __forceinline__ int4 r4d_ar_gather_word(const R4dArGather& G,
                                                   const int* __restrict__ inv, const int* s_i,
                                                   const float* s_w, const float* s_g, int row,
                                                   int r, int i0) {
  const int K = G.top_k;
  float acc[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
  /* Prefetch shared arm + raw gate concurrently with expert slot loads so neither stalls inv/ye. */
  int4 sh_v = make_int4(0, 0, 0, 0);
  unsigned short sg_raw = 0;
  float gate = 0.0f;
  if (G.sh) {
    sh_v = *reinterpret_cast<const int4*>(G.sh + (long)row * G.sh_ld + i0);
    if constexpr (INV) {
      sg_raw = G.sg[(long)row * G.sg_ld];
    } else {
      gate = s_g[r];
    }
  }
  if constexpr (INV) {
    if (K == 10) {
      /* Two 5-wide batches instead of 4+4+2, hoisting ew loads alongside inv/ye loads. */
      for (int j0 = 0; j0 < 10; j0 += 5) {
        int4 v[5];
        int ii[5];
        unsigned short ew_raw[5];
#pragma unroll
        for (int u = 0; u < 5; ++u) {
          ii[u] = inv[(long)row * 10 + j0 + u];
          ew_raw[u] = G.ew[(long)row * G.ew_ld + j0 + u];
        }
#pragma unroll
        for (int u = 0; u < 5; ++u)
          v[u] = *reinterpret_cast<const int4*>(G.ye + (long)(ii[u] < 0 ? 0 : ii[u]) * G.ye_ld + i0);
#pragma unroll
        for (int u = 0; u < 5; ++u) {
          if (ii[u] < 0) continue;
          const float wj = bf2f(ew_raw[u]);
          const unsigned short* ve = reinterpret_cast<const unsigned short*>(&v[u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] += wj * bf2f(ve[e]);
        }
      }
    } else {
      for (int j0 = 0; j0 < K; j0 += KU) {
        int4 v[KU];
        int ii[KU];
        float wj[KU];
#pragma unroll
        for (int u = 0; u < KU; ++u) {
          const bool ok = j0 + u < K;
          ii[u] = ok ? inv[(long)row * K + j0 + u] : -1;
          wj[u] = ok ? bf2f(G.ew[(long)row * G.ew_ld + j0 + u]) : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < KU; ++u)
          v[u] = *reinterpret_cast<const int4*>(G.ye + (long)(ii[u] < 0 ? 0 : ii[u]) * G.ye_ld + i0);
#pragma unroll
        for (int u = 0; u < KU; ++u) {
          if (ii[u] < 0) continue;
          const unsigned short* ve = reinterpret_cast<const unsigned short*>(&v[u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] += wj[u] * bf2f(ve[e]);
        }
      }
    }
  } else {
    if (K == 10 && KU >= 10) {
      int ii[10];
      float wj[10];
      int4 v[10];
      const int base = r * 10;
#pragma unroll
      for (int u = 0; u < 10; ++u) {
        ii[u] = s_i[base + u];
        wj[u] = s_w[base + u];
      }
#pragma unroll
      for (int u = 0; u < 10; ++u)
        v[u] = *reinterpret_cast<const int4*>(G.ye + (long)(ii[u] < 0 ? 0 : ii[u]) * G.ye_ld + i0);
#pragma unroll
      for (int u = 0; u < 10; ++u) {
        if (ii[u] < 0) continue;
        const unsigned short* ve = reinterpret_cast<const unsigned short*>(&v[u]);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += wj[u] * bf2f(ve[e]);
      }
    } else if (K == 10) {
      const int base = r * 10;
      for (int j0 = 0; j0 < 10; j0 += 5) {
        int ii[5];
        float wj[5];
        int4 v[5];
#pragma unroll
        for (int u = 0; u < 5; ++u) {
          ii[u] = s_i[base + j0 + u];
          wj[u] = s_w[base + j0 + u];
        }
#pragma unroll
        for (int u = 0; u < 5; ++u)
          v[u] = *reinterpret_cast<const int4*>(G.ye + (long)(ii[u] < 0 ? 0 : ii[u]) * G.ye_ld + i0);
#pragma unroll
        for (int u = 0; u < 5; ++u) {
          if (ii[u] < 0) continue;
          const unsigned short* ve = reinterpret_cast<const unsigned short*>(&v[u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] += wj[u] * bf2f(ve[e]);
        }
      }
    } else {
      for (int j0 = 0; j0 < K; j0 += KU) {
        int4 v[KU];
        int ii[KU];
        float wj[KU];
#pragma unroll
        for (int u = 0; u < KU; ++u) {
          const bool ok = j0 + u < K;
          ii[u] = ok ? s_i[r * K + j0 + u] : -1;
          wj[u] = ok ? s_w[r * K + j0 + u] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < KU; ++u)
          v[u] = *reinterpret_cast<const int4*>(G.ye + (long)(ii[u] < 0 ? 0 : ii[u]) * G.ye_ld + i0);
#pragma unroll
        for (int u = 0; u < KU; ++u) {
          if (ii[u] < 0) continue;
          const unsigned short* ve = reinterpret_cast<const unsigned short*>(&v[u]);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] += wj[u] * bf2f(ve[e]);
        }
      }
    }
  }
  int4 out;
  unsigned short* oe = reinterpret_cast<unsigned short*>(&out);
  if (!G.sh) {
#pragma unroll
    for (int e = 0; e < 8; ++e) oe[e] = arg_bf16_rne(acc[e]);
  } else {
    if constexpr (INV) {
      const float v0 = bf2f(sg_raw);
      gate = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    }
    const unsigned short* shp = reinterpret_cast<const unsigned short*>(&sh_v);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const unsigned short g = arg_bf16_rne(acc[e]);
      const unsigned short pr = arg_bf16_rne(bf2f(shp[e]) * gate);
      oe[e] = arg_bf16_rne(bf2f(pr) + bf2f(g));
    }
  }
  return out;
}

// One word of the write: h[row][c*n + i0 ..] += inj[row][c] * y[row][i0 ..] for every stream c, in
// hc_write's arithmetic (r4d_hc_bf16.hip). `yv` is the reduced word as stored bf16, which is what
// hc_write reads back from memory.
__device__ __forceinline__ void r4d_ar_hc_write_word(const unsigned short* __restrict__ inj,
                                                     unsigned short* __restrict__ h, int row,
                                                     int i0, int n, int hc, long irow, long hrow,
                                                     const unsigned short* yv) {
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = bf2f(yv[j]);
  if (hc == 4) {
    const unsigned short* const ip = inj + (long)row * irow;
    const float g0 = bf2f(ip[0]), g1 = bf2f(ip[1]), g2 = bf2f(ip[2]), g3 = bf2f(ip[3]);
    unsigned short* const hb = h + (long)row * hrow + i0;
    int4* const hp0 = reinterpret_cast<int4*>(hb);
    int4* const hp1 = reinterpret_cast<int4*>(hb + (long)n);
    int4* const hp2 = reinterpret_cast<int4*>(hb + (long)n * 2);
    int4* const hp3 = reinterpret_cast<int4*>(hb + (long)n * 3);
    int4 hv0 = *hp0, hv1 = *hp1, hv2 = *hp2, hv3 = *hp3;
    unsigned short* he0 = reinterpret_cast<unsigned short*>(&hv0);
    unsigned short* he1 = reinterpret_cast<unsigned short*>(&hv1);
    unsigned short* he2 = reinterpret_cast<unsigned short*>(&hv2);
    unsigned short* he3 = reinterpret_cast<unsigned short*>(&hv3);
#pragma unroll
    for (int j = 0; j < 8; ++j) he0[j] = f2bf(bf2f(he0[j]) + g0 * v[j]);
    *hp0 = hv0;
#pragma unroll
    for (int j = 0; j < 8; ++j) he1[j] = f2bf(bf2f(he1[j]) + g1 * v[j]);
    *hp1 = hv1;
#pragma unroll
    for (int j = 0; j < 8; ++j) he2[j] = f2bf(bf2f(he2[j]) + g2 * v[j]);
    *hp2 = hv2;
#pragma unroll
    for (int j = 0; j < 8; ++j) he3[j] = f2bf(bf2f(he3[j]) + g3 * v[j]);
    *hp3 = hv3;
  } else {
    for (int c = 0; c < hc; ++c) {
      const float g = bf2f(inj[(long)row * irow + c]);
      int4* hp = reinterpret_cast<int4*>(h + (long)row * hrow + (long)c * n + i0);
      int4 hv = *hp;
      unsigned short* he = reinterpret_cast<unsigned short*>(&hv);
#pragma unroll
      for (int j = 0; j < 8; ++j) he[j] = f2bf(bf2f(he[j]) + g * v[j]);
      *hp = hv;
    }
  }
}

// The write's operands read ahead of the handshake, for a kernel whose threads each own one word
// (r4d_ar_hc_write_reg_kernel): a row's gains and the word's hc stream words depend on nothing the
// peer sends, so their loads ride under the push and the flag round trip instead of following the
// reduce. r4d_ar_hc_write_apply is r4d_ar_hc_write_word over those registers: the same values in
// the same arithmetic, so the same bytes.
#define R4D_ARHC_MAX 8
struct R4dArHcPre {
  float g[R4D_ARHC_MAX];
  int4  hv[R4D_ARHC_MAX];
};
struct R4dArHcPre4 {
  unsigned short g_raw[4];
  int4 hv[4];
};
__device__ __forceinline__ void r4d_ar_hc_write_load4(const unsigned short* __restrict__ inj,
                                                      const unsigned short* __restrict__ h, int row,
                                                      int i0, int n, long irow, long hrow,
                                                      R4dArHcPre4& p) {
  const unsigned short* const ip = inj + (long)row * irow;
  const uint2 g4 = *reinterpret_cast<const uint2*>(ip);
  p.g_raw[0] = (unsigned short)(g4.x & 0xffffu);
  p.g_raw[1] = (unsigned short)(g4.x >> 16);
  p.g_raw[2] = (unsigned short)(g4.y & 0xffffu);
  p.g_raw[3] = (unsigned short)(g4.y >> 16);
  const unsigned short* const hb = h + (long)row * hrow + i0;
  p.hv[0] = *reinterpret_cast<const int4*>(hb);
  p.hv[1] = *reinterpret_cast<const int4*>(hb + (long)n);
  p.hv[2] = *reinterpret_cast<const int4*>(hb + (long)n * 2);
  p.hv[3] = *reinterpret_cast<const int4*>(hb + (long)n * 3);
}
__device__ __forceinline__ void r4d_ar_hc_write_apply4(unsigned short* __restrict__ h, int row,
                                                       int i0, int n, long hrow,
                                                       const unsigned short* yv, R4dArHcPre4& p) {
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = bf2f(yv[j]);
  unsigned short* const hb = h + (long)row * hrow + i0;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float gc = bf2f(p.g_raw[c]);
    int4 hv = p.hv[c];
    unsigned short* he = reinterpret_cast<unsigned short*>(&hv);
#pragma unroll
    for (int j = 0; j < 8; ++j) he[j] = f2bf(bf2f(he[j]) + gc * v[j]);
    *reinterpret_cast<int4*>(hb + (long)c * n) = hv;
  }
}
__device__ __forceinline__ void r4d_ar_hc_write_load(const unsigned short* __restrict__ inj,
                                                     const unsigned short* __restrict__ h, int row,
                                                     int i0, int n, int hc, long irow, long hrow,
                                                     R4dArHcPre& p) {
#pragma unroll
  for (int c = 0; c < R4D_ARHC_MAX; ++c) {
    if (c >= hc) break;
    p.g[c] = bf2f(inj[(long)row * irow + c]);
    p.hv[c] = *reinterpret_cast<const int4*>(h + (long)row * hrow + (long)c * n + i0);
  }
}
__device__ __forceinline__ void r4d_ar_hc_write_apply(unsigned short* __restrict__ h, int row,
                                                      int i0, int n, int hc, long hrow,
                                                      const unsigned short* yv, R4dArHcPre& p) {
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = bf2f(yv[j]);
#pragma unroll
  for (int c = 0; c < R4D_ARHC_MAX; ++c) {
    if (c >= hc) break;
    int4 hv = p.hv[c];
    unsigned short* he = reinterpret_cast<unsigned short*>(&hv);
#pragma unroll
    for (int j = 0; j < 8; ++j) he[j] = f2bf(bf2f(he[j]) + p.g[c] * v[j]);
    *reinterpret_cast<int4*>(h + (long)row * hrow + (long)c * n + i0) = hv;
  }
}
