// r4d_ggml_wmma.hip -- gemm_nt_ggml / logits_gemm_ggml at decode heights (M <= 48) over IQ2_XXS and
// Q8_0 blocks with the bf16 WMMA, gfx1201. The weight is llama.cpp's blocks row after row, as
// r4d_ds41_ggml_layout stores it; x is bf16, y bf16 (gemm) or f32 (logits).
//
// Shared by both types: one block is one 16-column tile (16 weight rows n) and 8 waves that split K
// (wave, wave + 8, ... over a type's unit of work). The weight is the WMMA B operand: lane
// (n = lane % 16, half h = lane / 16) holds 8 k of column n, and in the D fragment the 8 values of a
// lane share that column, so one block scale a lane folds into the f32 accumulator with an FMA after
// the WMMAs of the scale's 32 k. The weight values are exact in bf16 (IQ2_XXS: +-grid 8, 25, 43;
// Q8_0: int8), so each product is exact and only the f32 sums round, in an order that depends on K
// alone: a row's bits are the same at every M, as the decode kernel's are.
//
// IQ2_XXS: a 66-byte block a 256 k. Half h loads units 4h..4h+3 (32 bytes), permlanex16 hands over
// the other four. A group's 8 bf16 are the grid row (LDS table, 256 x 8 bf16) XOR its sign mask (LDS,
// 128 masks with the parity bit), db = d (0.5 + scale) 0.25 as llama.cpp, exact in f32.
// Q8_0: a 34-byte block a 32 k; a wave owns quads of 4 blocks (136 bytes of a row), half h loads
// blocks 2h, 2h+1 (68 bytes) and hands the other half its k-half words. An int8 becomes bf16 by a
// magic-number float (2^23 + v + 128, minus 2^23 + 128), exact.
#include "r4d.h"
#include "r4d_chain.h"
#include "r4d_emit.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace {
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
typedef unsigned u2 __attribute__((ext_vector_type(2)));
typedef unsigned u4a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef u2 __attribute__((aligned(4))) u2a4;
typedef u2 __attribute__((aligned(2))) u2a2;
typedef __attribute__((address_space(1))) const u2a2* gu2a2;
typedef unsigned __attribute__((ext_vector_type(4), aligned(2))) u4a2;
typedef __attribute__((address_space(1))) const u4a2* gu4a2;
typedef uint16_t __attribute__((aligned(2))) u16a2;
constexpr int KW = 8;

constexpr uint64_t kGwIq2xxsGrid[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};

__device__ __forceinline__ unsigned swap16(unsigned v) {
    return (unsigned)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210, (int)0xfedcba98, false, false);
}
/* IEEE half -> float exactly (subnormals, infinities, NaN payloads), as r4d_ds41_ggml's gg_h2f. */
__device__ __forceinline__ float h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    const float sub = __uint_as_float(__float_as_uint((float)m * 0x1p-24f) | s);
    const uint32_t nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : __uint_as_float(nb);
}
/* The two tables, built at compile time: 256 grid rows as 8 bf16 (8, 25, 43 are 0x4100, 0x41C8,
 * 0x422C), then 128 sign masks (bit 7 the parity of the 7 sign bits, as ksigns_iq2xs). */
struct GwTab { uint32_t v[384][4]; };
constexpr uint32_t gw_bf(uint32_t b) { return b == 0x08u ? 0x4100u : b == 0x19u ? 0x41C8u : 0x422Cu; }
constexpr GwTab gw_make() {
    GwTab t{};
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 4; ++j) {
            const uint64_t e = kGwIq2xxsGrid[i];
            t.v[i][j] = gw_bf((uint32_t)(e >> (16 * j)) & 0xffu) | (gw_bf((uint32_t)(e >> (16 * j + 8)) & 0xffu) << 16);
        }
    for (int i = 0; i < 128; ++i) {
        uint32_t pc = 0;
        for (int b = 0; b < 7; ++b) pc += (uint32_t)(i >> b) & 1u;
        const uint32_t sg = (uint32_t)i | ((pc & 1u) << 7);
        for (int j = 0; j < 4; ++j) t.v[256 + i][j] = (((sg >> (2 * j)) & 1u) << 15) | (((sg >> (2 * j + 1)) & 1u) << 31);
    }
    return t;
}
__constant__ __attribute__((aligned(16))) GwTab kGwTab = gw_make();
/* Word j of sign mask `sx` (7 sign bits, bit 7 their parity) computed instead of read from the
 * table's second half: bit 2j in bit 15, bit 2j + 1 in bit 31. The table's words for every code
 * (checked below), so a WMMA reads the same operand with one load fewer. */
__host__ __device__ constexpr uint32_t gw_sign_word(uint32_t sx, int j) {
    const uint32_t sg = sx | (((uint32_t)__builtin_popcount(sx) & 1u) << 7);
    return ((sg << (15 - 2 * j)) | (sg << (30 - 2 * j))) & 0x80008000u;
}
constexpr bool gw_sign_words_ok() {
    const GwTab t = gw_make();
    for (uint32_t i = 0; i < 128; ++i)
        for (int j = 0; j < 4; ++j)
            if (gw_sign_word(i, j) != t.v[256 + i][j]) return false;
    return true;
}
static_assert(gw_sign_words_ok(), "gw_sign_word must give kGwTab's sign words");
/* One wave's share of a 16-column tile: weight row `row` (column n of the lane), activation row
 * `xr` of the lane's token (null: a row of zeros), blocks wave, wave + KW, ... The gemm and the moe
 * kernel both run this, so an expert's output row has the bits of the gemm's for that row.
 * UL (the moe kernel): every lane loads, xr is never null and a `dead` lane turns what it loaded
 * into the zeros a null xr gives; the same A, so the same bits. SA: the sign words computed
 * (gw_sign_word), the same values. */
struct Iq2Blk { u4a2 w0, w1; uint32_t dv; };
__device__ __forceinline__ Iq2Blk iq2w_load_blk(const uint8_t* __restrict__ row, int b, int h) {
    const uint8_t* blk = row + (size_t)b * 66;
    Iq2Blk r;
    r.dv = *(const u16a2*)blk;
    r.w0 = *(gu4a2)(const void*)(blk + 2 + 32 * h);
    r.w1 = *(gu4a2)(const void*)(blk + 18 + 32 * h);
    return r;
}

template <int MR, bool UL = false, bool SA = false>
__device__ __forceinline__ v8f iq2w_tile(const uint8_t* __restrict__ row,
                                         const __hip_bfloat16* __restrict__ xr, int K, int wave, int kw, int h,
                                         bool dead = false, const u4* __restrict__ s_iq2 = nullptr) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    const u4* gt = (const u4*)(const void*)&kGwTab;   /* constant memory, read through the vector cache */
    Iq2Blk cur = {};
    if (wave < nb) cur = iq2w_load_blk(row, wave, h);
    for (int b = wave; b < nb; b += kw) {
        const u2 own[4] = {
            { cur.w0.x, cur.w0.y }, { cur.w0.z, cur.w0.w },
            { cur.w1.x, cur.w1.y }, { cur.w1.z, cur.w1.w },
        };
        const uint32_t own_dv = cur.dv;
        if (b + kw < nb) cur = iq2w_load_blk(row, b + kw, h);
        const float d = h2f(own_dv);
#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            const u2 ow = own[u & 3];
            const u2 sw = { swap16(ow.x), swap16(ow.y) };
            const u2 au = ((u >> 2) == h) ? ow : sw;
            const float db = d * (0.5f + (float)(au.y >> 28)) * 0.25f;
            v4f a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
            if constexpr (UL) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
                if (dead) { a0 = v4f{0.f, 0.f, 0.f, 0.f}; a1 = v4f{0.f, 0.f, 0.f, 0.f}; }
            } else if (xr) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
            }
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int G = 2 * s + h;
                const unsigned gi = (au.x >> (8 * G)) & 255u, sx = (au.y >> (7 * G)) & 127u;
                u4 sw;
                if constexpr (SA) {
                    sw.x = gw_sign_word(sx, 0); sw.y = gw_sign_word(sx, 1);
                    sw.z = gw_sign_word(sx, 2); sw.w = gw_sign_word(sx, 3);
                } else {
                    sw = gt[256 + sx];
                }
                const u4 bw = (s_iq2 ? s_iq2[gi] : gt[gi]) ^ sw;
                const v4f bf = __builtin_bit_cast(v4f, bw);
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(s ? a1 : a0, bf, s ? dd : zero);
            }
#pragma unroll
            for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db, acc[j]);
        }
    }
    return acc;
}

/* Waves a tile: 8, or the 256-k blocks of a row where fewer (a short K leaves no wave idle: the block
 * then holds 8 / kw tiles). Depends on K alone, so the sum order does too. */
__device__ __forceinline__ int iq2w_kw(int K) {
    const int nb = K >> 8;
    return nb >= 8 ? 8 : nb >= 4 ? 4 : nb >= 2 ? 2 : 1;
}
/* The tile's kw partials summed in a fixed order, row r < M written to yrow(r)[n0 + column]. */
template <typename OT, int SR = 16, typename F>
__device__ __forceinline__ void tile_out(float (*sP)[SR][16], const v8f& acc, int wave, int kw, int c, int h,
                                         int M, F&& yrow, int n0, bool live) {
    if constexpr (SR == 8) {
        if (h == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) sP[wave][j][c] = acc[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) sP[wave][h * 8 + j][c] = acc[j];
    }
    __syncthreads();
    const int w0 = wave - wave % kw, ln = (int)threadIdx.x - w0 * 32;   /* this tile's waves, my index */
    for (int e = ln; e < SR * 16 && live; e += kw * 32) {
        const int r = e >> 4, cc = e & 15;
        if (r >= M) continue;
        float sum = 0.f;
        for (int w = 0; w < kw; ++w) sum += sP[w0 + w][r][cc];
        OT* yp = yrow(r) + n0 + cc;
        if constexpr (sizeof(OT) == 4) *yp = sum;
        else *yp = __float2bfloat16(sum);
    }
}

/* CH `r4dchain`: the chained form (r4d_chain.h), here and in the two kernels below; no block of
 * these returns before its add. */
template <int MT, int MR, typename OT, class CH>
__global__ __launch_bounds__(KW * 32) void iq2w_kernel(const uint8_t* __restrict__ W,
        const __hip_bfloat16* __restrict__ x, long x_ld, OT* __restrict__ y, long y_ld, int M, int N, int K) {
    static_assert(MT == 1, "one 16-row token tile a launch");
    if (CH::on) r4d_chain_wait();
    __shared__ float sP[KW][16][16];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    v8f acc = iq2w_tile<MR>(W + (size_t)(n0 + c) * (K >> 8) * 66,
                            c < M ? x + (size_t)c * x_ld : nullptr, K, wave % kw, kw, h);
    tile_out<OT>(sP, acc, wave, kw, c, h, M, [&](int r) { return y + (size_t)r * y_ld; }, n0, live);
    if (CH::on) r4d_chain_done();
}

/* moe_gemm_ggml over IQ2_XXS experts: block (tile, y) takes the y-th expert that has rows and every
 * gridDim.y-th after it (gridDim.y = min(ne, T), a slot a block, is one expert a block), each in
 * passes of 16 of its sorted rows. a row reads a[row(i)] (a_order), a dropped slot a row of zeros.
 * The experts with rows are a bit each in LDS, found in one round of loads by all the waves, and a
 * pass costs one barrier; the tile loads without a branch. A lane without a token reads x's row 0
 * (AR >= 1), its rows are not written. */


constexpr int kGwNe = 1024;   /* experts a launch, a bit each in the block's LDS: gg_moe's kGgMaxExpert */
template <class CH>
__global__ __launch_bounds__(KW * 32) void iq2w_moe_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    /* A pass's partials alternate between two slots: a slow wave still sums pass p while a fast one
     * writes p + 1. */
    __shared__ float sP[2][KW][16][16];
    __shared__ unsigned s_has[kGwNe / 32];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    const int L = ne < T ? ne : T;   /* the experts that can have rows */
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    int skip = (int)blockIdx.y, k = 0, pp = 0;   /* block-uniform: every wave walks the same bits */
    for (int wi = 0; wi * 32 < ne && k < L; ++wi) {
        for (unsigned m = (unsigned)__builtin_amdgcn_readfirstlane((int)s_has[wi]); m && k < L; m &= m - 1u) {
            ++k;
            if (skip) { --skip; continue; }
            skip = (int)gridDim.y - 1;
            const int e = wi * 32 + __builtin_ctz(m);
            int r0 = __builtin_amdgcn_readfirstlane(off[e]), r1 = __builtin_amdgcn_readfirstlane(off[e + 1]);
            r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
            r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
            const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
            const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * 66;
            for (int p0 = r0; p0 < r1; p0 += 16, ++pp) {
                const int Mp = r1 - p0 < 16 ? r1 - p0 : 16;
                const __hip_bfloat16* xr = x;
                bool dead = false;   /* a dropped slot */
                if (c < Mp) {
                    const int i = p0 + c, flat = sorted[i];
                    const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
                    if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
                    else dead = true;
                }
                const v8f acc = iq2w_tile<8, true>(row, xr, K, wave % kw, kw, h, dead);
                tile_out<__hip_bfloat16>(sP[pp & 1], acc, wave, kw, c, h, Mp,
                                         [&](int r) { return y + (size_t)(p0 + r) * y_ld; }, n0, live);
            }
        }
    }
    /* Zero dropped / remote-EP slots outside [off[0], off[ne]) so stale arena values never leak. */
    if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

/* iq2w_moe_kernel's passes, each the same tile of the same expert rows in the same order, so the
 * same bytes, with two changes. The block's first thread lists its passes in LDS once (expert,
 * first row, rows: one word a pass), so the waves no longer walk the expert bits between passes
 * (the walk kept the kernel at 175 VGPRs, 8 waves a SIMD; listed, 10), and the tile computes its
 * sign words (iq2w_tile's SA). The host keeps the walking kernel when a block's passes could
 * outgrow the list. */
constexpr int kGwListMax = 320;
template <class CH, bool M8 = false>
__global__ __launch_bounds__(KW * 32) void iq2w_moe_sa_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K, int rot_shift) {
    if (CH::on) r4d_chain_wait();
    constexpr int SR = M8 ? 8 : 16;
    constexpr int kPassCap = M8 ? 128 : kGwListMax;
    __shared__ float sP[KW][SR][16];
    __shared__ u4 s_iq2[256];
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ int s_pass[kPassCap];
    __shared__ int s_np;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    s_iq2[tid] = ((const u4*)(const void*)&kGwTab)[tid];
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    const int L = ne < T ? ne : T;
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (threadIdx.x == 0) {   /* the passes iq2w_moe_kernel's walk takes, in its order */
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int p0 = r0; p0 < r1 && np < kPassCap; p0 += SR)
                    s_pass[np++] = e | (p0 << 10) | (((r1 - p0 < SR ? r1 - p0 : SR) - 1) << 20);
            }
        s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(s_np);
    const int q0 = (rot_shift >= 0 && np > 1) ? ((int)(blockIdx.x >> rot_shift) % np) : 0;
    for (int q = 0; q < np; ++q) {
        const int qi = (q + q0 >= np) ? (q + q0 - np) : (q + q0);
        const int pk = __builtin_amdgcn_readfirstlane(s_pass[qi]);
        const int e = pk & 1023, p0 = (pk >> 10) & 1023, Mp = (pk >> 20) + 1;
        const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
        const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * 66;
        const __hip_bfloat16* xr = x;
        bool dead = false;   /* a dropped slot */
        if (c < Mp) {
            const int i = p0 + c, flat = sorted[i];
            const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
            if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
            else dead = true;
        }
        const v8f acc = iq2w_tile<8, true, true>(row, xr, K, wave % kw, kw, h, dead, s_iq2);
        if (q > 0) __syncthreads();
        tile_out<__hip_bfloat16, SR>(sP, acc, wave, kw, c, h, Mp,
                                     [&](int r) { return y + (size_t)(p0 + r) * y_ld; }, n0, live);
    }
    /* Zero dropped / remote-EP slots outside [off[0], off[ne]) so stale arena values never leak. */
    if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

/* A one-token launch whose rows hold 9 to 14 256-k blocks (DeepSeek V4's down projection: 9; 16
 * measured slower than iq2w_moe_sa_kernel).
 * iq2w_tile's 8 waves hand the blocks past the eighth to waves 0.., so the tile takes two block
 * times; here nb waves take one block each. A block's per-unit WMMA result for the pass's row (dd[0] of lanes 0-15) and its scale go to LDS; partial w then folds blocks w, w + 8
 * unit by unit with iq2w_tile's fmaf chain, and the 8 partials are summed in tile_out's order: the
 * same bits. A pass is one routed row (a row's bits don't depend on the tile's other rows), so any
 * routing is right; one token is where it is faster. Sign words computed (gw_sign_word). */
constexpr int kGwDxMaxNb = 14;
template <class CH>
__global__ __launch_bounds__(kGwDxMaxNb * 32) void iq2w_moe_dx_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    __shared__ float s_dd[kGwDxMaxNb][8][16], s_db[kGwDxMaxNb][8][16], s_acc[KW][16];
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ int s_pass[kGwListMax];
    __shared__ int s_np;
    const int nb = K >> 8;   /* = the block's waves */
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const bool live = (int)blockIdx.x * 16 < N;
    const int n0 = (live ? (int)blockIdx.x : 0) * 16;
    const int L = ne < T ? ne : T;
    for (int wi = wave; wi * 32 < ne; wi += nb) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (threadIdx.x == 0) {   /* iq2w_moe_kernel's walk of the experts, each expert's rows a pass apiece */
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int i = r0; i < r1 && np < kGwListMax; ++i) s_pass[np++] = e | (i << 10);
            }
        s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(s_np);
    const u4* gt = (const u4*)(const void*)&kGwTab;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    u2 wv[4] = {};
    uint32_t dv = 0;
    auto load = [&](int q) {   /* this wave's block of pass q's weight row */
        const int e = __builtin_amdgcn_readfirstlane(s_pass[q]) & 1023;
        const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
        const uint8_t* blk = we + ((size_t)(n0 + c) * nb + wave) * 66;
        dv = *(const u16a2*)blk;
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = *(gu2a2)(const void*)(blk + 2 + 8 * (4 * h + i));
    };
    if (np > 0) load(0);
    for (int q = 0; q < np; ++q) {
        const int i = __builtin_amdgcn_readfirstlane(s_pass[q]) >> 10;
        const __hip_bfloat16* xr = x;
        bool dead = c != 0;   /* only matrix-A row 0 (c == 0) feeds dd[0]; dropped slots also zero */
        if (c == 0) {
            const int flat = sorted[i];
            const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
            if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
            else dead = true;
        }
        u2 own[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) own[k] = wv[k];
        const float d = h2f(dv);
        if (q + 1 < np) load(q + 1);
        u2 rcv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { rcv[k].x = swap16(own[k].x); rcv[k].y = swap16(own[k].y); }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const u2 au = ((u >> 2) == h) ? own[u & 3] : rcv[u & 3];
            const float db = d * (0.5f + (float)(au.y >> 28)) * 0.25f;
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int G = 2 * s + h;
                const unsigned gi = (au.x >> (8 * G)) & 255u, sx = (au.y >> (7 * G)) & 127u;
                u4 sw;
                sw.x = gw_sign_word(sx, 0); sw.y = gw_sign_word(sx, 1);
                sw.z = gw_sign_word(sx, 2); sw.w = gw_sign_word(sx, 3);
                const u4 bw = gt[gi] ^ sw;
                const v4f bf = __builtin_bit_cast(v4f, bw);
                v4f a = *(const v4f*)(xr + wave * 256 + u * 32 + s * 16 + h * 8);
                if (dead) a = v4f{0.f, 0.f, 0.f, 0.f};
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd : zero);
            }
            /* Keep all 32 lanes active across the cross-lane Wave32 WMMA: without an
             * unconditional use of dd[0], LLVM sinks WMMA and its operand setup inside `if (h == 0)`
             * (`s_and_saveexec_b32`), leaving lanes 16..31 uncomputed and producing -NaN on gfx1201. */
            float d0 = dd[0];
            asm volatile("" : "+v"(d0));
            if (h == 0) { s_dd[wave][u][c] = d0; s_db[wave][u][c] = db; }
        }
        __syncthreads();
        if ((int)threadIdx.x < KW * 16) {   /* partial w of column cc: blocks w, w + 8, unit by unit */
            const int w = threadIdx.x >> 4, cc = threadIdx.x & 15;
            float acc = 0.f;
            for (int j = w; j < nb; j += KW)
#pragma unroll
                for (int u = 0; u < 8; ++u) acc = __builtin_fmaf(s_dd[j][u][cc], s_db[j][u][cc], acc);
            s_acc[w][cc] = acc;
        }
        __syncthreads();
        if (threadIdx.x < 16 && live) {
            float sum = 0.f;
            for (int w = 0; w < KW; ++w) sum += s_acc[w][threadIdx.x];
            y[(size_t)i * y_ld + n0 + threadIdx.x] = __float2bfloat16(sum);
        }
    }
    /* Zero dropped / remote-EP slots outside [off[0], off[ne]) so stale arena values never leak. */
    if (blockIdx.y == 0 && live && wave == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}


__device__ __forceinline__ unsigned bf_pair(unsigned u, int i) {   // bytes i, i+1 of u (v + 128) -> 2 bf16
    const float f0 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i)) - 8388736.0f;
    const float f1 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i + 1)) - 8388736.0f;
    return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
}
__device__ __forceinline__ v4f dec8_q8(unsigned lo, unsigned hi) {   // 8 int8 (k order) -> 8 bf16
    lo ^= 0x80808080u; hi ^= 0x80808080u;
    u4 o; o.x = bf_pair(lo, 0); o.y = bf_pair(lo, 2); o.z = bf_pair(hi, 0); o.w = bf_pair(hi, 2);
    return __builtin_bit_cast(v4f, o);
}
template <int MT, int MR, typename OT, class CH>
__global__ __launch_bounds__(KW * 32) void q8w_kernel(const uint8_t* __restrict__ W,
        const __hip_bfloat16* __restrict__ x, long x_ld, OT* __restrict__ y, long y_ld, int M, int N, int K) {
    if (CH::on) r4d_chain_wait();
    constexpr bool USE_SX = (MT == 1 && MR <= 6);
    __shared__ union {
        float sP[KW][MT][16][16];
        v4f   sX[KW][8][2][USE_SX ? MR : 1];
    } smem;
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int n = blockIdx.x * 16 + c;
    const int nq = K >> 7;
    const uint8_t* __restrict__ row = W + (size_t)n * (size_t)(K >> 5) * 34 + 68 * h;
    const __hip_bfloat16* __restrict__ xr = (USE_SX && c < M) ? (x + (size_t)c * x_ld) : nullptr;
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    u4a4 D0 = {}, D1 = {}, D2 = {}, D3 = {};
    unsigned D4 = 0;
#define Q8W_LOAD(q) do { const uint8_t* p_ = row + (size_t)(q) * 136; \
        D0 = *(const u4a4*)(p_); D1 = *(const u4a4*)(p_ + 16); D2 = *(const u4a4*)(p_ + 32); \
        D3 = *(const u4a4*)(p_ + 48); D4 = *(const unsigned*)(p_ + 64); } while (0)
    if (wave < nq) Q8W_LOAD(wave);
    for (int q = wave; q < nq; q += KW) {
        if constexpr (USE_SX) {
            if (xr) {
                const __hip_bfloat16* xq = xr + q * 128 + h * 8;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const v4f v0 = *(const v4f*)(xq + (2 * p) * 16);
                    const v4f v1 = *(const v4f*)(xq + (2 * p + 1) * 16);
                    smem.sX[wave][2 * p][h][c] = v0;
                    smem.sX[wave][2 * p + 1][h][c] = v1;
                }
            }
        }
        const unsigned C[17] = {D0.x, D0.y, D0.z, D0.w, D1.x, D1.y, D1.z, D1.w, D2.x, D2.y, D2.z, D2.w,
                                D3.x, D3.y, D3.z, D3.w, D4};
        if (q + KW < nq) Q8W_LOAD(q + KW);
        // my two blocks (2h, 2h+1): block A bytes 0..33, block B bytes 34..67 of my 68.
        // qs dwords (aligned): A: bytes 2+4i -> alignbyte(C[i+1], C[i], 2); B: C[9+i].
        unsigned qa[8], qb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { qa[i] = __builtin_amdgcn_alignbyte(C[i + 1], C[i], 2); qb[i] = C[9 + i]; }
        const unsigned dA = C[0] & 0xffffu, dB = C[8] >> 16;
        // the partner (other half) needs, of each of my blocks, its own k-half of both steps:
        // step s, half hh: qs dwords 4s + 2hh, 4s + 2hh + 1.  I send hh = 1 - h, receive mine.
        unsigned ra[4], rb[4];
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                ra[2*s+e] = swap16(h ? qa[4*s + e] : qa[4*s + 2 + e]);
                rb[2*s+e] = swap16(h ? qb[4*s + e] : qb[4*s + 2 + e]);
            }
        const unsigned rdA = swap16(dA), rdB = swap16(dB);
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {   // block j of the quad: owner half j >> 1
            const bool mine = (j >> 1) == h;
            const bool isB = j & 1;
            const float db = h2f(mine ? (isB ? dB : dA) : (isB ? rdB : rdA));
            v8f dd[MT];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned lo, hi;
                if (mine) {
                    const unsigned a0 = isB ? qb[4*s] : qa[4*s], a1 = isB ? qb[4*s + 1] : qa[4*s + 1];
                    const unsigned a2 = isB ? qb[4*s + 2] : qa[4*s + 2], a3 = isB ? qb[4*s + 3] : qa[4*s + 3];
                    lo = h ? a2 : a0; hi = h ? a3 : a1;
                }
                else      { lo = isB ? rb[2*s] : ra[2*s]; hi = isB ? rb[2*s + 1] : ra[2*s + 1]; }
                const v4f bf = dec8_q8(lo, hi);
                if constexpr (USE_SX) {
                    const v4f a = (c < M) ? smem.sX[wave][j * 2 + s][h][c] : v4f{0.f, 0.f, 0.f, 0.f};
                    dd[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd[0] : zero);
                } else {
                    const int k0 = q * 128 + j * 32 + s * 16 + h * 8;
#pragma unroll
                    for (int t = 0; t < MT; ++t) {
                        const int m = t * 16 + c;
                        v4f a = {0.f, 0.f, 0.f, 0.f};
                        if (m < M) a = *(const v4f*)(x + (size_t)m * x_ld + k0);
                        dd[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd[t] : zero);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t)
#pragma unroll
                for (int jj = 0; jj < MR; ++jj) acc[t][jj] = __builtin_fmaf(dd[t][jj], db, acc[t][jj]);
        }
    }
    if constexpr (USE_SX) __syncthreads();
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) smem.sP[wave][t][h * 8 + j][c] = acc[t][j];
    __syncthreads();
    for (int e = threadIdx.x; e < MT * 256; e += KW * 32) {
        const int t = e >> 8, r = (e >> 4) & 15, cc = e & 15;
        const int m = t * 16 + r;
        if (m >= M) continue;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < KW; ++w) sum += smem.sP[w][t][r][cc];
        if constexpr (sizeof(OT) == 4) y[(size_t)m * y_ld + blockIdx.x * 16 + cc] = sum;
        else y[(size_t)m * y_ld + blockIdx.x * 16 + cc] = __float2bfloat16(sum);
    }
    if (CH::on) r4d_chain_done();
}

__device__ __forceinline__ unsigned bf_pair_bias(unsigned u, int i, float bias) {
    const float f0 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i)) - bias;
    const float f1 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i + 1)) - bias;
    return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
}
__device__ __forceinline__ v4f dec8_bias(unsigned lo, unsigned hi, float bias) {
    u4 o;
    o.x = bf_pair_bias(lo, 0, bias); o.y = bf_pair_bias(lo, 2, bias);
    o.z = bf_pair_bias(hi, 0, bias); o.w = bf_pair_bias(hi, 2, bias);
    return __builtin_bit_cast(v4f, o);
}

/* Q6_K decode-band BF16 WMMA: w = d * sc * (q6 - 32), q6 - 32 in [-32..+31] (100% exact in BF16).
 * Waves split K at 128-element half-blocks (nh = K >> 7) so K=1024/1280 still fills all 8 waves.
 * Every load uses 2-byte aligned types because block_q6_K is 210 bytes (2 mod 4). */
template <int MT, int MR, typename OT, class CH>
__global__ __launch_bounds__(KW * 32) void q6w_kernel(const uint8_t* __restrict__ W,
        const __hip_bfloat16* __restrict__ x, long x_ld, OT* __restrict__ y, long y_ld, int M, int N, int K) {
    static_assert(MT == 1, "one 16-row token tile a launch");
    if (CH::on) r4d_chain_wait();
    constexpr int SR = (MR <= 6) ? 8 : 16;
    constexpr bool USE_SX = (MR <= 6);
    __shared__ union {
        float sP[KW][SR][16];
        v4f   sX[KW][8][2][USE_SX ? MR : 1];
    } smem;
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int n = blockIdx.x * 16 + c;
    const int nh = K >> 7;
    const uint8_t* __restrict__ row = W + (size_t)n * (size_t)(K >> 8) * 210;
    const __hip_bfloat16* __restrict__ xr = (c < M) ? (x + (size_t)c * x_ld) : nullptr;
    v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    u4a2 qla = {}, qlb = {}, qha = {};
    u2 scv = {};
    uint32_t dv = 0;
#define Q6W_LOAD(q_) do {                                                                 \
        const uint8_t* b_ = row + (size_t)((q_) >> 1) * 210;                              \
        const int H_ = (q_) & 1;                                                          \
        qla = *(gu4a2)(const void*)(b_ + 64 * H_ + 32 * h);                               \
        qlb = *(gu4a2)(const void*)(b_ + 64 * H_ + 32 * h + 16);                          \
        qha = *(gu4a2)(const void*)(b_ + 128 + 32 * H_ + 16 * h);                         \
        scv = *(gu2a2)(const void*)(b_ + 192 + 8 * H_);                                   \
        dv  = *(const u16a2*)(b_ + 208);                                                  \
    } while (0)
    if (wave < nh) Q6W_LOAD(wave);
    for (int q = wave; q < nh; q += KW) {
        if constexpr (USE_SX) {
            if (xr) {
                const __hip_bfloat16* xq = xr + q * 128 + h * 8;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const v4f v0 = *(const v4f*)(xq + (2 * p) * 16);
                    const v4f v1 = *(const v4f*)(xq + (2 * p + 1) * 16);
                    smem.sX[wave][2 * p][h][c] = v0;
                    smem.sX[wave][2 * p + 1][h][c] = v1;
                }
            }
        }
        const u4a2 r_qla = qla, r_qlb = qlb, r_qha = qha;
        const u2 c_sc = scv;
        const float d = h2f(dv);
        const u2 sw_al = { swap16(r_qla.x), swap16(r_qla.y) }, sw_ah = { swap16(r_qla.z), swap16(r_qla.w) };
        const u2 sw_bl = { swap16(r_qlb.x), swap16(r_qlb.y) }, sw_bh = { swap16(r_qlb.z), swap16(r_qlb.w) };
        const u2 sw_hl = { swap16(r_qha.x), swap16(r_qha.y) }, sw_hh = { swap16(r_qha.z), swap16(r_qha.w) };
        const u2 c_ql0 = h ? sw_ah : u2{ r_qla.x, r_qla.y };
        const u2 c_ql1 = h ? sw_bh : u2{ r_qlb.x, r_qlb.y };
        const u2 c_ql2 = h ? u2{ r_qla.z, r_qla.w } : sw_al;
        const u2 c_ql3 = h ? u2{ r_qlb.z, r_qlb.w } : sw_bl;
        const u2 c_qh0 = h ? sw_hh : u2{ r_qha.x, r_qha.y };
        const u2 c_qh1 = h ? u2{ r_qha.z, r_qha.w } : sw_hl;
        if (q + KW < nh) Q6W_LOAD(q + KW);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const unsigned scw = (g < 2) ? c_sc.x : c_sc.y;
#pragma unroll
            for (int lh = 0; lh < 2; ++lh) {
                const u2 qlp = (g & 1) ? (lh ? c_ql3 : c_ql2) : (lh ? c_ql1 : c_ql0);
                const u2 qhp = lh ? c_qh1 : c_qh0;
                const unsigned lo = ((g >= 2) ? ((qlp.x >> 4) & 0x0F0F0F0Fu) : (qlp.x & 0x0F0F0F0Fu))
                                  | (((qhp.x >> (2 * g)) & 0x03030303u) << 4);
                const unsigned hi = ((g >= 2) ? ((qlp.y >> 4) & 0x0F0F0F0Fu) : (qlp.y & 0x0F0F0F0Fu))
                                  | (((qhp.y >> (2 * g)) & 0x03030303u) << 4);
                const v4f bf = dec8_bias(lo, hi, 8388640.0f);
                const int sc_i = (int)(int8_t)((scw >> (8 * (2 * (g & 1) + lh))) & 0xffu);
                const float ds = d * (float)sc_i;
                v4f a = {0.f, 0.f, 0.f, 0.f};
                if constexpr (USE_SX) {
                    if (xr) a = smem.sX[wave][2 * g + lh][h][c];
                } else if (xr) {
                    a = *(const v4f*)(xr + q * 128 + g * 32 + lh * 16 + h * 8);
                }
                const v8f dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, zero);
#pragma unroll
                for (int jj = 0; jj < MR; ++jj) acc[jj] = __builtin_fmaf(dd[jj], ds, acc[jj]);
            }
        }
    }
#undef Q6W_LOAD
    if constexpr (USE_SX) __syncthreads();
    if constexpr (SR == 8) {
        if (h == 0) {
#pragma unroll
            for (int j = 0; j < MR; ++j) smem.sP[wave][j][c] = acc[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) smem.sP[wave][h * 8 + j][c] = acc[j];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < SR * 16; e += KW * 32) {
        const int r = (e >> 4) & 15, cc = e & 15;
        if (r >= M) continue;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < KW; ++w) sum += smem.sP[w][r][cc];
        if constexpr (sizeof(OT) == 4) y[(size_t)r * y_ld + blockIdx.x * 16 + cc] = sum;
        else y[(size_t)r * y_ld + blockIdx.x * 16 + cc] = __float2bfloat16(sum);
    }
    if (CH::on) r4d_chain_done();
}

/* Q5_K decode-band BF16 WMMA: w = d*sc*q5 - dmin*mn, q5 in [0..31] (100% exact in BF16).
 * Group sum sum_{32}(x) is computed directly in the WMMA D-fragment layout via WMMA(a, 1.0bf16).
 * Waves split K at 128-element half-blocks (nh = K >> 7). block_q5_K is 176 bytes (4-byte aligned). */
template <int MT, int MR, typename OT, class CH>
__global__ __launch_bounds__(KW * 32) void q5w_kernel(const uint8_t* __restrict__ W,
        const __hip_bfloat16* __restrict__ x, long x_ld, OT* __restrict__ y, long y_ld, int M, int N, int K) {
    static_assert(MT == 1, "one 16-row token tile a launch");
    if (CH::on) r4d_chain_wait();
    constexpr int SR = (MR <= 6) ? 8 : 16;
    constexpr bool USE_SX = (MR <= 6);
    __shared__ union {
        float sP[KW][SR][16];
        v4f   sX[KW][8][2][USE_SX ? MR : 1];
    } smem;
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int n = blockIdx.x * 16 + c;
    const int nh = K >> 7;
    const uint8_t* __restrict__ row = W + (size_t)n * (size_t)(K >> 8) * 176;
    const __hip_bfloat16* __restrict__ xr = (c < M) ? (x + (size_t)c * x_ld) : nullptr;
    v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const v4f ones = __builtin_bit_cast(v4f, u4{0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u});
    u4a4 hdr = {}, qha = {}, qla = {}, qlb = {};
#define Q5W_LOAD(q_) do {                                                                 \
        const uint8_t* b_ = row + (size_t)((q_) >> 1) * 176;                              \
        const int H_ = (q_) & 1;                                                          \
        hdr = *(const u4a4*)(b_);                                                         \
        qha = *(const u4a4*)(b_ + 16 + 16 * h);                                           \
        qla = *(const u4a4*)(b_ + 48 + 64 * H_ + 32 * h);                                 \
        qlb = *(const u4a4*)(b_ + 48 + 64 * H_ + 32 * h + 16);                            \
    } while (0)
    if (wave < nh) Q5W_LOAD(wave);
    for (int q = wave; q < nh; q += KW) {
        if constexpr (USE_SX) {
            if (xr) {
                const __hip_bfloat16* xq = xr + q * 128 + h * 8;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const v4f v0 = *(const v4f*)(xq + (2 * p) * 16);
                    const v4f v1 = *(const v4f*)(xq + (2 * p + 1) * 16);
                    smem.sX[wave][2 * p][h][c] = v0;
                    smem.sX[wave][2 * p + 1][h][c] = v1;
                }
            }
        }
        const u4a4 c_hd = hdr, r_qha = qha, r_qla = qla, r_qlb = qlb;
        const u2 sw_hl = { swap16(r_qha.x), swap16(r_qha.y) }, sw_hh = { swap16(r_qha.z), swap16(r_qha.w) };
        const u2 sw_al = { swap16(r_qla.x), swap16(r_qla.y) }, sw_ah = { swap16(r_qla.z), swap16(r_qla.w) };
        const u2 sw_bl = { swap16(r_qlb.x), swap16(r_qlb.y) }, sw_bh = { swap16(r_qlb.z), swap16(r_qlb.w) };
        const u2 c_qh0 = h ? sw_hh : u2{ r_qha.x, r_qha.y };
        const u2 c_qh1 = h ? u2{ r_qha.z, r_qha.w } : sw_hl;
        const u2 c_ql0 = h ? sw_ah : u2{ r_qla.x, r_qla.y };
        const u2 c_ql1 = h ? sw_bh : u2{ r_qlb.x, r_qlb.y };
        const u2 c_ql2 = h ? u2{ r_qla.z, r_qla.w } : sw_al;
        const u2 c_ql3 = h ? u2{ r_qlb.z, r_qlb.w } : sw_bl;
        const int H = q & 1;
        const float d = h2f(c_hd.x & 0xffffu), dmin = h2f(c_hd.x >> 16);
        if (q + KW < nh) Q5W_LOAD(q + KW);
#pragma unroll 1
        for (int G = 0; G < 4; ++G) {
            const int JL = G >> 1, HI = G & 1;
            const unsigned qa = (c_hd.y >> (8 * G)) & 0xffu;
            const unsigned qb = (c_hd.z >> (8 * G)) & 0xffu;
            const unsigned qc = (c_hd.w >> (8 * G)) & 0xffu;
            const unsigned sc = H ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
            const unsigned mn = H ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
            const float d1 = d * (float)sc, m1 = dmin * (float)mn;
            const int hs = 4 * H + G;
            v8f dd, xs;
#pragma unroll
            for (int lh = 0; lh < 2; ++lh) {
                const u2 qlp = JL ? (lh ? c_ql3 : c_ql2) : (lh ? c_ql1 : c_ql0);
                const u2 qhp = lh ? c_qh1 : c_qh0;
                const unsigned lo = ((qlp.x >> (4 * HI)) & 0x0F0F0F0Fu) | (((qhp.x >> hs) & 0x01010101u) << 4);
                const unsigned hi = ((qlp.y >> (4 * HI)) & 0x0F0F0F0Fu) | (((qhp.y >> hs) & 0x01010101u) << 4);
                const v4f bf = dec8_bias(lo, hi, 8388608.0f);
                v4f a = {0.f, 0.f, 0.f, 0.f};
                if constexpr (USE_SX) {
                    if (xr) a = smem.sX[wave][2 * G + lh][h][c];
                } else if (xr) {
                    a = *(const v4f*)(xr + q * 128 + G * 32 + lh * 16 + h * 8);
                }
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, lh ? dd : zero);
                xs = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, ones, lh ? xs : zero);
            }
#pragma unroll
            for (int jj = 0; jj < MR; ++jj)
                acc[jj] = __builtin_fmaf(dd[jj], d1, __builtin_fmaf(xs[jj], -m1, acc[jj]));
        }
    }
#undef Q5W_LOAD
    if constexpr (USE_SX) __syncthreads();
    if constexpr (SR == 8) {
        if (h == 0) {
#pragma unroll
            for (int j = 0; j < MR; ++j) smem.sP[wave][j][c] = acc[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) smem.sP[wave][h * 8 + j][c] = acc[j];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < SR * 16; e += KW * 32) {
        const int r = (e >> 4) & 15, cc = e & 15;
        if (r >= M) continue;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < KW; ++w) sum += smem.sP[w][r][cc];
        if constexpr (sizeof(OT) == 4) y[(size_t)r * y_ld + blockIdx.x * 16 + cc] = sum;
        else y[(size_t)r * y_ld + blockIdx.x * 16 + cc] = __float2bfloat16(sum);
    }
    if (CH::on) r4d_chain_done();
}


/* Rows in passes of 16 (one 16-row token tile a launch): the weight is read once a pass.
 * ty: 0 = Q8_0, 1 = IQ2_XXS, 2 = Q5_K, 3 = Q6_K. */
template <typename OT, class CH>
int launch(int ty, const uint8_t* w, const __hip_bfloat16* x, long x_ld, OT* y, long y_ld, int M,
           int N, int K, RadStream s) {
    const int tpb = (ty == 1) ? 8 / (K / 256 >= 8 ? 8 : K / 256 >= 4 ? 4 : K / 256 >= 2 ? 2 : 1) : 1;
    const dim3 g((unsigned)((N / 16 + tpb - 1) / tpb)), b(KW * 32);
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int Mp = M - m0 < 16 ? M - m0 : 16;
        const __hip_bfloat16* xp = x + (size_t)m0 * x_ld;
        OT* yp = y + (size_t)m0 * y_ld;
        int rc;
#define GW_L(KER, MR) R4D_EMIT(s, (KER<1, MR, OT, CH>), g, b, 0, w, xp, x_ld, yp, y_ld, Mp, N, K)
        if (ty == 1)      rc = Mp == 1 ? GW_L(iq2w_kernel, 1) : Mp <= 2 ? GW_L(iq2w_kernel, 2) : Mp <= 4 ? GW_L(iq2w_kernel, 4) : GW_L(iq2w_kernel, 8);
        else if (ty == 2) rc = Mp <= 2 ? GW_L(q5w_kernel, 2)  : Mp <= 4 ? GW_L(q5w_kernel, 4)  : Mp <= 6 ? GW_L(q5w_kernel, 6) : GW_L(q5w_kernel, 8);
        else if (ty == 3) rc = Mp <= 2 ? GW_L(q6w_kernel, 2)  : Mp <= 4 ? GW_L(q6w_kernel, 4)  : Mp <= 6 ? GW_L(q6w_kernel, 6) : GW_L(q6w_kernel, 8);
        else              rc = Mp == 1 ? GW_L(q8w_kernel, 1)  : Mp <= 2 ? GW_L(q8w_kernel, 2)  : Mp <= 4 ? GW_L(q8w_kernel, 4)  : GW_L(q8w_kernel, 8);
#undef GW_L
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}

/* ================================================================== IQ1_S & IQ3_XXS BF16 WMMA MoE */
__constant__ __attribute__((aligned(16))) uint16_t kIq1sPack[2048] = {
    0x0000u, 0x0002u, 0x0005u, 0x0008u, 0x000au, 0x0011u, 0x0015u, 0x0020u, 0x0022u, 0x0028u, 0x002au, 0x0045u, 0x0051u, 0x0054u, 0x0056u, 0x0065u,
    0x0080u, 0x0082u, 0x0088u, 0x008au, 0x0095u, 0x00a0u, 0x00a2u, 0x00a8u, 0x00aau, 0x0104u, 0x0105u, 0x0111u, 0x0114u, 0x0116u, 0x0119u, 0x011au,
    0x0125u, 0x0141u, 0x0146u, 0x0149u, 0x0152u, 0x0155u, 0x015au, 0x0161u, 0x0164u, 0x0166u, 0x0168u, 0x0185u, 0x0191u, 0x0194u, 0x0196u, 0x01a5u,
    0x0200u, 0x0202u, 0x0208u, 0x020au, 0x0215u, 0x0220u, 0x0222u, 0x0228u, 0x022au, 0x0245u, 0x0251u, 0x0259u, 0x0264u, 0x0269u, 0x0280u, 0x0282u,
    0x0288u, 0x028au, 0x0291u, 0x0295u, 0x0299u, 0x02a0u, 0x02a2u, 0x02a8u, 0x02aau, 0x0411u, 0x0414u, 0x0416u, 0x0425u, 0x0441u, 0x0449u, 0x0455u,
    0x045au, 0x0464u, 0x0465u, 0x0491u, 0x0499u, 0x04a5u, 0x0501u, 0x0504u, 0x0505u, 0x0506u, 0x0515u, 0x0518u, 0x051au, 0x0529u, 0x0540u, 0x0545u,
    0x054au, 0x0550u, 0x0551u, 0x0554u, 0x0555u, 0x0556u, 0x0559u, 0x0560u, 0x0562u, 0x0565u, 0x0568u, 0x056au, 0x0581u, 0x0591u, 0x0595u, 0x0598u,
    0x059au, 0x05a1u, 0x05a4u, 0x05a5u, 0x05a6u, 0x05a9u, 0x0614u, 0x0619u, 0x0641u, 0x0644u, 0x0650u, 0x0652u, 0x0655u, 0x0658u, 0x0660u, 0x0661u,
    0x0666u, 0x0669u, 0x0685u, 0x0691u, 0x0694u, 0x0699u, 0x0800u, 0x0802u, 0x0808u, 0x080au, 0x0815u, 0x0820u, 0x0822u, 0x0828u, 0x082au, 0x0845u,
    0x0851u, 0x0856u, 0x0865u, 0x0880u, 0x0882u, 0x0888u, 0x088au, 0x0895u, 0x08a0u, 0x08a2u, 0x08a8u, 0x08aau, 0x0905u, 0x0911u, 0x0914u, 0x0919u,
    0x0924u, 0x0925u, 0x0941u, 0x0950u, 0x0951u, 0x0955u, 0x0961u, 0x0964u, 0x0969u, 0x0991u, 0x0994u, 0x0996u, 0x0999u, 0x09a5u, 0x0a00u, 0x0a02u,
    0x0a08u, 0x0a0au, 0x0a15u, 0x0a20u, 0x0a22u, 0x0a28u, 0x0a2au, 0x0a45u, 0x0a51u, 0x0a59u, 0x0a61u, 0x0a65u, 0x0a80u, 0x0a82u, 0x0a85u, 0x0a88u,
    0x0a8au, 0x0a95u, 0x0aa0u, 0x0aa2u, 0x0aa8u, 0x0aaau, 0x1010u, 0x1011u, 0x1014u, 0x1019u, 0x1024u, 0x1025u, 0x1041u, 0x1044u, 0x1050u, 0x1055u,
    0x1058u, 0x1061u, 0x1064u, 0x1065u, 0x1069u, 0x1091u, 0x1094u, 0x1096u, 0x10a1u, 0x10a5u, 0x1101u, 0x1104u, 0x1106u, 0x1109u, 0x1110u, 0x1112u,
    0x1115u, 0x1118u, 0x1121u, 0x1124u, 0x1129u, 0x1145u, 0x114au, 0x1150u, 0x1151u, 0x1152u, 0x1154u, 0x1155u, 0x1156u, 0x1159u, 0x1160u, 0x1165u,
    0x1184u, 0x1192u, 0x1195u, 0x11a1u, 0x11a4u, 0x1211u, 0x1214u, 0x1216u, 0x1225u, 0x1240u, 0x1246u, 0x1249u, 0x1252u, 0x1255u, 0x1258u, 0x125au,
    0x1264u, 0x1266u, 0x1285u, 0x1291u, 0x1294u, 0x1296u, 0x12a5u, 0x1401u, 0x1406u, 0x1409u, 0x1414u, 0x1415u, 0x1418u, 0x1419u, 0x1421u, 0x1426u,
    0x1441u, 0x1445u, 0x1446u, 0x1448u, 0x144au, 0x1451u, 0x1454u, 0x1455u, 0x1456u, 0x1459u, 0x1462u, 0x1465u, 0x1468u, 0x1484u, 0x1489u, 0x1490u,
    0x1494u, 0x1495u, 0x1498u, 0x1499u, 0x149au, 0x14a1u, 0x14a4u, 0x14a5u, 0x14a9u, 0x1502u, 0x1505u, 0x150au, 0x1511u, 0x1514u, 0x1515u, 0x1516u,
    0x1519u, 0x1520u, 0x1522u, 0x1525u, 0x1528u, 0x152au, 0x1541u, 0x1544u, 0x1545u, 0x1546u, 0x1551u, 0x1552u, 0x1554u, 0x1555u, 0x1556u, 0x1559u,
    0x155au, 0x1561u, 0x1564u, 0x1565u, 0x1566u, 0x1569u, 0x1580u, 0x1582u, 0x1584u, 0x1585u, 0x1588u, 0x158au, 0x1590u, 0x1591u, 0x1594u, 0x1595u,
    0x1596u, 0x1599u, 0x159au, 0x15a0u, 0x15a2u, 0x15a5u, 0x1601u, 0x1604u, 0x1605u, 0x1606u, 0x1615u, 0x1616u, 0x1618u, 0x161au, 0x1621u, 0x1626u,
    0x1640u, 0x1642u, 0x1644u, 0x1645u, 0x1648u, 0x164au, 0x1651u, 0x1655u, 0x1656u, 0x1658u, 0x1659u, 0x1661u, 0x1664u, 0x1665u, 0x1668u, 0x1669u,
    0x166au, 0x1686u, 0x168au, 0x1692u, 0x1695u, 0x16a4u, 0x16a9u, 0x1811u, 0x1816u, 0x1825u, 0x1841u, 0x1844u, 0x1846u, 0x1849u, 0x1850u, 0x1855u,
    0x1858u, 0x185au, 0x1860u, 0x1861u, 0x1864u, 0x1866u, 0x1869u, 0x1885u, 0x1891u, 0x1894u, 0x18a5u, 0x1910u, 0x1912u, 0x1915u, 0x191au, 0x1921u,
    0x1925u, 0x1942u, 0x1944u, 0x1945u, 0x1948u, 0x1951u, 0x1954u, 0x1955u, 0x1956u, 0x1959u, 0x195au, 0x1960u, 0x1965u, 0x196au, 0x1989u, 0x1991u,
    0x1992u, 0x1995u, 0x1998u, 0x19a1u, 0x19a6u, 0x19a9u, 0x1a09u, 0x1a16u, 0x1a24u, 0x1a26u, 0x1a44u, 0x1a46u, 0x1a49u, 0x1a50u, 0x1a52u, 0x1a55u,
    0x1a58u, 0x1a61u, 0x1a66u, 0x1a69u, 0x1a85u, 0x1a91u, 0x1a96u, 0x1a9au, 0x2000u, 0x2002u, 0x2008u, 0x200au, 0x2015u, 0x2020u, 0x2022u, 0x2025u,
    0x2028u, 0x202au, 0x2045u, 0x2051u, 0x2059u, 0x2061u, 0x2065u, 0x2080u, 0x2082u, 0x2088u, 0x208au, 0x2095u, 0x20a0u, 0x20a2u, 0x20a5u, 0x20a8u,
    0x20aau, 0x2105u, 0x2111u, 0x2114u, 0x2119u, 0x2125u, 0x2142u, 0x2144u, 0x2149u, 0x2155u, 0x2158u, 0x215au, 0x2161u, 0x2164u, 0x2165u, 0x2166u,
    0x2185u, 0x2190u, 0x2196u, 0x2199u, 0x21a5u, 0x2201u, 0x2208u, 0x220au, 0x2211u, 0x2215u, 0x2220u, 0x2222u, 0x2228u, 0x222au, 0x2245u, 0x2251u,
    0x2256u, 0x2259u, 0x2265u, 0x2281u, 0x2288u, 0x228au, 0x2291u, 0x2295u, 0x22a0u, 0x22a2u, 0x22a8u, 0x22aau, 0x2405u, 0x2414u, 0x2416u, 0x2419u,
    0x2425u, 0x2444u, 0x2445u, 0x2446u, 0x2449u, 0x2452u, 0x2455u, 0x2458u, 0x245au, 0x2466u, 0x2485u, 0x2491u, 0x2494u, 0x2499u, 0x24a1u, 0x24a5u,
    0x2509u, 0x2515u, 0x2521u, 0x2529u, 0x2540u, 0x2545u, 0x2548u, 0x2551u, 0x2554u, 0x2555u, 0x2559u, 0x2562u, 0x2565u, 0x2568u, 0x2589u, 0x2590u,
    0x2594u, 0x2595u, 0x2598u, 0x259au, 0x25a1u, 0x25a4u, 0x25a6u, 0x25a9u, 0x2605u, 0x2610u, 0x2612u, 0x2619u, 0x2625u, 0x2641u, 0x2649u, 0x2655u,
    0x2660u, 0x2661u, 0x2669u, 0x2684u, 0x2686u, 0x2690u, 0x269au, 0x2800u, 0x2802u, 0x2808u, 0x280au, 0x2815u, 0x2820u, 0x2822u, 0x2828u, 0x282au,
    0x2845u, 0x2851u, 0x2854u, 0x2865u, 0x2880u, 0x2882u, 0x2888u, 0x288au, 0x28a0u, 0x28a2u, 0x28a8u, 0x28aau, 0x2909u, 0x2911u, 0x2914u, 0x2919u,
    0x2925u, 0x2946u, 0x2949u, 0x2952u, 0x2955u, 0x2961u, 0x2964u, 0x2966u, 0x2969u, 0x2985u, 0x2990u, 0x2996u, 0x2999u, 0x29a4u, 0x29a5u, 0x2a00u,
    0x2a02u, 0x2a08u, 0x2a0au, 0x2a20u, 0x2a22u, 0x2a28u, 0x2a2au, 0x2a45u, 0x2a51u, 0x2a56u, 0x2a59u, 0x2a65u, 0x2a80u, 0x2a82u, 0x2a88u, 0x2a8au,
    0x2a95u, 0x2aa0u, 0x2aa2u, 0x2aa8u, 0x2aaau, 0x4005u, 0x4011u, 0x4016u, 0x4025u, 0x4049u, 0x4052u, 0x4055u, 0x4058u, 0x405au, 0x4061u, 0x4064u,
    0x4066u, 0x4094u, 0x4099u, 0x40a1u, 0x40a6u, 0x4100u, 0x4101u, 0x4104u, 0x4106u, 0x4109u, 0x4112u, 0x4115u, 0x4116u, 0x4118u, 0x411au, 0x4121u,
    0x4126u, 0x4129u, 0x4145u, 0x4148u, 0x414au, 0x4151u, 0x4154u, 0x4155u, 0x4156u, 0x4159u, 0x415au, 0x4165u, 0x4168u, 0x416au, 0x4181u, 0x4184u,
    0x4186u, 0x4190u, 0x4192u, 0x4195u, 0x41a0u, 0x41a1u, 0x41a2u, 0x4205u, 0x4211u, 0x4214u, 0x4216u, 0x4225u, 0x4241u, 0x4252u, 0x4255u, 0x425au,
    0x4264u, 0x4269u, 0x4289u, 0x4294u, 0x42a5u, 0x4401u, 0x4415u, 0x4419u, 0x4429u, 0x4445u, 0x4448u, 0x444au, 0x4451u, 0x4454u, 0x4455u, 0x4456u,
    0x4461u, 0x4462u, 0x4465u, 0x4468u, 0x446au, 0x4481u, 0x4486u, 0x4489u, 0x4490u, 0x4492u, 0x4495u, 0x44a0u, 0x44a1u, 0x44a9u, 0x4501u, 0x4502u,
    0x4505u, 0x450au, 0x4511u, 0x4514u, 0x4515u, 0x4516u, 0x4519u, 0x4520u, 0x4525u, 0x452au, 0x4541u, 0x4544u, 0x4545u, 0x4546u, 0x4549u, 0x4550u,
    0x4551u, 0x4554u, 0x4555u, 0x4556u, 0x4558u, 0x4559u, 0x4561u, 0x4564u, 0x4565u, 0x4566u, 0x4569u, 0x4582u, 0x4584u, 0x4585u, 0x4588u, 0x4591u,
    0x4594u, 0x4595u, 0x4596u, 0x4599u, 0x459au, 0x45a5u, 0x45a8u, 0x45aau, 0x4601u, 0x4605u, 0x4609u, 0x4614u, 0x4615u, 0x4618u, 0x461au, 0x4621u,
    0x4624u, 0x4629u, 0x4640u, 0x4642u, 0x4645u, 0x4648u, 0x4650u, 0x4651u, 0x4652u, 0x4655u, 0x4656u, 0x4659u, 0x4662u, 0x4665u, 0x4668u, 0x4681u,
    0x4685u, 0x468au, 0x4694u, 0x4695u, 0x46a1u, 0x46a4u, 0x46a6u, 0x4805u, 0x4811u, 0x4815u, 0x481au, 0x4825u, 0x4842u, 0x4849u, 0x4850u, 0x4855u,
    0x4858u, 0x4861u, 0x4864u, 0x4866u, 0x4869u, 0x4885u, 0x4891u, 0x4894u, 0x4896u, 0x4899u, 0x48a5u, 0x4901u, 0x4905u, 0x4906u, 0x490au, 0x4910u,
    0x4914u, 0x4915u, 0x4918u, 0x4921u, 0x4924u, 0x4926u, 0x4940u, 0x4945u, 0x494au, 0x4951u, 0x4952u, 0x4954u, 0x4955u, 0x4956u, 0x4959u, 0x4960u,
    0x4962u, 0x4965u, 0x4966u, 0x496au, 0x4986u, 0x4989u, 0x4992u, 0x4995u, 0x4996u, 0x4998u, 0x49a1u, 0x49a4u, 0x49a6u, 0x49a9u, 0x4a16u, 0x4a44u,
    0x4a46u, 0x4a49u, 0x4a55u, 0x4a58u, 0x4a5au, 0x4a64u, 0x4a69u, 0x4a94u, 0x4aa5u, 0x5001u, 0x5004u, 0x5005u, 0x5006u, 0x5009u, 0x5012u, 0x5015u,
    0x501au, 0x5021u, 0x5024u, 0x5029u, 0x5040u, 0x5045u, 0x5048u, 0x5051u, 0x5054u, 0x5055u, 0x5056u, 0x5059u, 0x5065u, 0x5068u, 0x5086u, 0x5089u,
    0x5095u, 0x5098u, 0x50a0u, 0x50a1u, 0x50a6u, 0x50a9u, 0x5105u, 0x5108u, 0x5109u, 0x510au, 0x5111u, 0x5114u, 0x5115u, 0x5116u, 0x5118u, 0x5119u,
    0x5120u, 0x5125u, 0x5126u, 0x5128u, 0x512au, 0x5141u, 0x5144u, 0x5145u, 0x5146u, 0x5149u, 0x5150u, 0x5151u, 0x5152u, 0x5154u, 0x5155u, 0x5156u,
    0x5158u, 0x5159u, 0x515au, 0x5161u, 0x5164u, 0x5165u, 0x5166u, 0x5169u, 0x5182u, 0x5185u, 0x5191u, 0x5194u, 0x5195u, 0x5196u, 0x5199u, 0x51a0u,
    0x51a5u, 0x51aau, 0x5201u, 0x5206u, 0x5212u, 0x5215u, 0x521au, 0x5221u, 0x5224u, 0x5242u, 0x5245u, 0x524au, 0x5251u, 0x5254u, 0x5255u, 0x5256u,
    0x5259u, 0x5262u, 0x5265u, 0x5285u, 0x5290u, 0x5292u, 0x5295u, 0x5299u, 0x529au, 0x52a4u, 0x5404u, 0x5405u, 0x5411u, 0x5414u, 0x5415u, 0x5416u,
    0x5418u, 0x5419u, 0x5421u, 0x5425u, 0x5428u, 0x542au, 0x5441u, 0x5444u, 0x5445u, 0x5446u, 0x5449u, 0x544au, 0x5450u, 0x5451u, 0x5454u, 0x5455u,
    0x5456u, 0x5458u, 0x5459u, 0x545au, 0x5461u, 0x5462u, 0x5464u, 0x5465u, 0x5466u, 0x5469u, 0x5480u, 0x5488u, 0x548au, 0x5491u, 0x5494u, 0x5495u,
    0x5496u, 0x5499u, 0x54a1u, 0x54a4u, 0x54a5u, 0x54aau, 0x5501u, 0x5502u, 0x5504u, 0x5505u, 0x5506u, 0x5509u, 0x5510u, 0x5511u, 0x5512u, 0x5514u,
    0x5515u, 0x5516u, 0x5519u, 0x551au, 0x5521u, 0x5524u, 0x5525u, 0x5526u, 0x5529u, 0x5540u, 0x5541u, 0x5542u, 0x5544u, 0x5545u, 0x5546u, 0x5548u,
    0x5549u, 0x5550u, 0x5551u, 0x5552u, 0x5554u, 0x5555u, 0x5556u, 0x5558u, 0x5559u, 0x555au, 0x5560u, 0x5561u, 0x5564u, 0x5565u, 0x5566u, 0x5568u,
    0x5569u, 0x556au, 0x5581u, 0x5584u, 0x5585u, 0x5589u, 0x558au, 0x5590u, 0x5591u, 0x5594u, 0x5595u, 0x5596u, 0x5598u, 0x5599u, 0x55a1u, 0x55a4u,
    0x55a5u, 0x55a6u, 0x55a9u, 0x5600u, 0x5601u, 0x5602u, 0x5604u, 0x5606u, 0x5608u, 0x5609u, 0x5611u, 0x5614u, 0x5615u, 0x5618u, 0x5619u, 0x5620u,
    0x5621u, 0x5622u, 0x5624u, 0x5625u, 0x5626u, 0x5628u, 0x5629u, 0x5641u, 0x5645u, 0x5646u, 0x5648u, 0x5649u, 0x564au, 0x5650u, 0x5651u, 0x5652u,
    0x5654u, 0x5655u, 0x5656u, 0x5658u, 0x5659u, 0x565au, 0x5661u, 0x5664u, 0x5665u, 0x5669u, 0x5682u, 0x5685u, 0x5686u, 0x5688u, 0x5689u, 0x568au,
    0x5691u, 0x5695u, 0x569au, 0x56a2u, 0x56a5u, 0x56a6u, 0x56a8u, 0x56a9u, 0x5804u, 0x5805u, 0x5806u, 0x5809u, 0x5810u, 0x5815u, 0x5818u, 0x5821u,
    0x582au, 0x5845u, 0x5848u, 0x584au, 0x5851u, 0x5854u, 0x5855u, 0x5856u, 0x5858u, 0x5859u, 0x5860u, 0x5862u, 0x5864u, 0x5865u, 0x5882u, 0x5889u,
    0x5890u, 0x5892u, 0x5895u, 0x5898u, 0x58a1u, 0x58a9u, 0x5901u, 0x5902u, 0x5905u, 0x590au, 0x5911u, 0x5914u, 0x5915u, 0x5916u, 0x5919u, 0x5925u,
    0x5941u, 0x5944u, 0x5945u, 0x5946u, 0x5949u, 0x5950u, 0x5951u, 0x5952u, 0x5954u, 0x5955u, 0x5956u, 0x5958u, 0x5959u, 0x595au, 0x5961u, 0x5964u,
    0x5965u, 0x5966u, 0x5969u, 0x5981u, 0x5985u, 0x5989u, 0x5991u, 0x5994u, 0x5995u, 0x5996u, 0x5998u, 0x5999u, 0x59a5u, 0x5a04u, 0x5a08u, 0x5a15u,
    0x5a1au, 0x5a20u, 0x5a25u, 0x5a26u, 0x5a29u, 0x5a45u, 0x5a48u, 0x5a49u, 0x5a51u, 0x5a55u, 0x5a56u, 0x5a58u, 0x5a59u, 0x5a62u, 0x5a65u, 0x5a68u,
    0x5a6au, 0x5a81u, 0x5a8au, 0x5a92u, 0x5a95u, 0x5a96u, 0x5a98u, 0x5a9au, 0x5aa1u, 0x6005u, 0x6014u, 0x6016u, 0x6019u, 0x6025u, 0x6044u, 0x6050u,
    0x6055u, 0x6056u, 0x6058u, 0x605au, 0x6061u, 0x6064u, 0x6066u, 0x6069u, 0x6081u, 0x6096u, 0x60a5u, 0x6101u, 0x6104u, 0x6106u, 0x6109u, 0x6112u,
    0x6115u, 0x6121u, 0x6122u, 0x6126u, 0x6129u, 0x6145u, 0x6149u, 0x6151u, 0x6155u, 0x6156u, 0x6159u, 0x6165u, 0x6166u, 0x616au, 0x6184u, 0x618au,
    0x6192u, 0x6195u, 0x61a1u, 0x61a6u, 0x61a9u, 0x6211u, 0x6216u, 0x6219u, 0x6240u, 0x6241u, 0x6246u, 0x6255u, 0x6256u, 0x6258u, 0x6260u, 0x6285u,
    0x6291u, 0x6296u, 0x62a5u, 0x6411u, 0x6412u, 0x6415u, 0x6416u, 0x641au, 0x6421u, 0x6426u, 0x6429u, 0x6440u, 0x6442u, 0x6445u, 0x6448u, 0x644au,
    0x6451u, 0x6454u, 0x6455u, 0x6456u, 0x6459u, 0x645au, 0x6460u, 0x6462u, 0x6465u, 0x6484u, 0x6485u, 0x6489u, 0x6490u, 0x6492u, 0x6494u, 0x6495u,
    0x6496u, 0x6498u, 0x649au, 0x64a1u, 0x64a4u, 0x64a9u, 0x6505u, 0x6508u, 0x650au, 0x6511u, 0x6515u, 0x6516u, 0x6519u, 0x6544u, 0x6545u, 0x6546u,
    0x6549u, 0x6550u, 0x6551u, 0x6554u, 0x6555u, 0x6556u, 0x6559u, 0x6561u, 0x6564u, 0x6565u, 0x6566u, 0x6569u, 0x6586u, 0x6589u, 0x658au, 0x6591u,
    0x6595u, 0x6596u, 0x6599u, 0x659au, 0x65a2u, 0x65a5u, 0x65a6u, 0x65a8u, 0x6602u, 0x6609u, 0x6615u, 0x6620u, 0x6626u, 0x6628u, 0x6629u, 0x6640u,
    0x6645u, 0x6648u, 0x664au, 0x6651u, 0x6654u, 0x6655u, 0x6656u, 0x6658u, 0x665au, 0x6660u, 0x6665u, 0x6668u, 0x6680u, 0x6682u, 0x6685u, 0x668au,
    0x6694u, 0x6696u, 0x6698u, 0x6699u, 0x66a0u, 0x66a4u, 0x66a6u, 0x66aau, 0x6816u, 0x6819u, 0x6825u, 0x6841u, 0x6852u, 0x6855u, 0x685au, 0x6861u,
    0x6869u, 0x6885u, 0x6891u, 0x6898u, 0x68a6u, 0x6901u, 0x6904u, 0x6910u, 0x6915u, 0x6921u, 0x6924u, 0x6926u, 0x6929u, 0x6940u, 0x6941u, 0x6945u,
    0x6946u, 0x6948u, 0x6951u, 0x6954u, 0x6955u, 0x6956u, 0x6959u, 0x6960u, 0x6965u, 0x696au, 0x6982u, 0x6984u, 0x698au, 0x6995u, 0x69a1u, 0x69a4u,
    0x69a5u, 0x69a9u, 0x6a11u, 0x6a16u, 0x6a18u, 0x6a41u, 0x6a44u, 0x6a49u, 0x6a50u, 0x6a55u, 0x6a58u, 0x6a5au, 0x6a64u, 0x6a65u, 0x6a69u, 0x6a86u,
    0x6a94u, 0x6a98u, 0x6a9au, 0x6aa6u, 0x8000u, 0x8002u, 0x8008u, 0x800au, 0x8020u, 0x8022u, 0x8028u, 0x802au, 0x8045u, 0x8050u, 0x8051u, 0x8054u,
    0x8056u, 0x8059u, 0x8065u, 0x8080u, 0x8082u, 0x8088u, 0x808au, 0x8095u, 0x80a0u, 0x80a2u, 0x80a8u, 0x80aau, 0x8105u, 0x8111u, 0x8114u, 0x8116u,
    0x8119u, 0x8125u, 0x8141u, 0x8144u, 0x8149u, 0x8150u, 0x8152u, 0x8155u, 0x8156u, 0x8158u, 0x8159u, 0x8164u, 0x8166u, 0x8169u, 0x8185u, 0x8189u,
    0x8194u, 0x8196u, 0x8199u, 0x81a5u, 0x8200u, 0x8202u, 0x8208u, 0x820au, 0x8215u, 0x8220u, 0x8222u, 0x8228u, 0x822au, 0x8251u, 0x8254u, 0x8259u,
    0x8265u, 0x8280u, 0x8282u, 0x8288u, 0x828au, 0x8295u, 0x82a0u, 0x82a2u, 0x82a8u, 0x82aau, 0x8414u, 0x8419u, 0x8441u, 0x8444u, 0x8451u, 0x8455u,
    0x845au, 0x8461u, 0x8464u, 0x8469u, 0x8494u, 0x8499u, 0x8501u, 0x8509u, 0x8512u, 0x8515u, 0x851au, 0x8526u, 0x8529u, 0x8540u, 0x8541u, 0x8545u,
    0x8548u, 0x8551u, 0x8554u, 0x8555u, 0x8556u, 0x8559u, 0x855au, 0x8565u, 0x8566u, 0x8568u, 0x856au, 0x8581u, 0x8584u, 0x8586u, 0x8589u, 0x8590u,
    0x8592u, 0x8595u, 0x8598u, 0x85a6u, 0x8611u, 0x8616u, 0x8619u, 0x8625u, 0x8641u, 0x8644u, 0x8649u, 0x864au, 0x8650u, 0x8655u, 0x8659u, 0x865au,
    0x8661u, 0x8666u, 0x866au, 0x8685u, 0x8691u, 0x869au, 0x86a4u, 0x8800u, 0x8802u, 0x8808u, 0x880au, 0x8815u, 0x8820u, 0x8822u, 0x8828u, 0x882au,
    0x8841u, 0x8845u, 0x8851u, 0x8854u, 0x8859u, 0x8865u, 0x8869u, 0x8880u, 0x8882u, 0x8888u, 0x888au, 0x8895u, 0x88a0u, 0x88a2u, 0x88a8u, 0x88aau,
    0x8905u, 0x8906u, 0x8911u, 0x8914u, 0x8916u, 0x8925u, 0x8941u, 0x8944u, 0x8946u, 0x8949u, 0x8950u, 0x8952u, 0x8955u, 0x895au, 0x8961u, 0x8964u,
    0x8985u, 0x8996u, 0x8999u, 0x89a5u, 0x8a00u, 0x8a02u, 0x8a08u, 0x8a0au, 0x8a15u, 0x8a20u, 0x8a22u, 0x8a28u, 0x8a2au, 0x8a45u, 0x8a51u, 0x8a54u,
    0x8a56u, 0x8a80u, 0x8a82u, 0x8a88u, 0x8a8au, 0x8a95u, 0x8aa0u, 0x8aa2u, 0x8aa8u, 0x8aaau, 0x9005u, 0x9011u, 0x9016u, 0x9018u, 0x9019u, 0x9025u,
    0x9041u, 0x9046u, 0x9049u, 0x9055u, 0x9058u, 0x905au, 0x9069u, 0x906au, 0x9085u, 0x9091u, 0x9094u, 0x9096u, 0x9099u, 0x90a5u, 0x9101u, 0x9104u,
    0x9106u, 0x9109u, 0x9110u, 0x9115u, 0x9118u, 0x911au, 0x9121u, 0x9124u, 0x9126u, 0x9129u, 0x9140u, 0x9145u, 0x9150u, 0x9151u, 0x9154u, 0x9155u,
    0x9156u, 0x9159u, 0x9162u, 0x9165u, 0x9184u, 0x9186u, 0x9192u, 0x9195u, 0x9198u, 0x91a1u, 0x91a4u, 0x91a6u, 0x91a9u, 0x9205u, 0x9211u, 0x9214u,
    0x9219u, 0x9225u, 0x9244u, 0x9246u, 0x9249u, 0x9250u, 0x9252u, 0x9255u, 0x9258u, 0x9266u, 0x9269u, 0x9285u, 0x9294u, 0x9296u, 0x92a9u, 0x9401u,
    0x9404u, 0x9406u, 0x9410u, 0x9415u, 0x9418u, 0x9426u, 0x9440u, 0x944au, 0x9451u, 0x9454u, 0x9455u, 0x9456u, 0x9458u, 0x9459u, 0x9460u, 0x9461u,
    0x9462u, 0x9465u, 0x9484u, 0x9486u, 0x9492u, 0x9494u, 0x9495u, 0x9498u, 0x94a1u, 0x94a9u, 0x9500u, 0x9505u, 0x9508u, 0x950au, 0x9510u, 0x9511u,
    0x9514u, 0x9515u, 0x9516u, 0x9519u, 0x9521u, 0x9525u, 0x9529u, 0x952au, 0x9541u, 0x9544u, 0x9545u, 0x9546u, 0x9549u, 0x9550u, 0x9551u, 0x9552u,
    0x9554u, 0x9555u, 0x9556u, 0x9558u, 0x9559u, 0x955au, 0x9561u, 0x9564u, 0x9565u, 0x9566u, 0x9569u, 0x9581u, 0x9585u, 0x9588u, 0x9591u, 0x9592u,
    0x9594u, 0x9595u, 0x9596u, 0x9599u, 0x959au, 0x95a0u, 0x95a2u, 0x95a5u, 0x95a8u, 0x95aau, 0x9601u, 0x9604u, 0x9610u, 0x9615u, 0x9619u, 0x9620u,
    0x9626u, 0x9629u, 0x9645u, 0x9648u, 0x9649u, 0x9651u, 0x9652u, 0x9655u, 0x9656u, 0x9659u, 0x9665u, 0x9668u, 0x9682u, 0x9684u, 0x9689u, 0x968au,
    0x9692u, 0x9694u, 0x9695u, 0x96a4u, 0x96a6u, 0x96a9u, 0x9805u, 0x9816u, 0x9819u, 0x9825u, 0x9841u, 0x9846u, 0x9850u, 0x9852u, 0x9855u, 0x9856u,
    0x985au, 0x9864u, 0x9865u, 0x9885u, 0x9891u, 0x9896u, 0x9899u, 0x98a5u, 0x9904u, 0x9906u, 0x9909u, 0x9910u, 0x9912u, 0x9915u, 0x9918u, 0x991au,
    0x9920u, 0x9921u, 0x9924u, 0x9926u, 0x9940u, 0x9942u, 0x9945u, 0x9948u, 0x994au, 0x9951u, 0x9954u, 0x9955u, 0x9956u, 0x9959u, 0x9962u, 0x9965u,
    0x9966u, 0x996au, 0x9981u, 0x9984u, 0x9990u, 0x9992u, 0x9995u, 0x999au, 0x99a1u, 0x99a6u, 0x9a05u, 0x9a15u, 0x9a25u, 0x9a44u, 0x9a46u, 0x9a49u,
    0x9a50u, 0x9a55u, 0x9a58u, 0x9a61u, 0x9a85u, 0x9a91u, 0x9a94u, 0x9a95u, 0x9a96u, 0xa000u, 0xa002u, 0xa008u, 0xa00au, 0xa015u, 0xa020u, 0xa022u,
    0xa028u, 0xa02au, 0xa045u, 0xa051u, 0xa054u, 0xa056u, 0xa059u, 0xa080u, 0xa082u, 0xa088u, 0xa08au, 0xa095u, 0xa0a0u, 0xa0a2u, 0xa0a8u, 0xa0aau,
    0xa105u, 0xa109u, 0xa111u, 0xa114u, 0xa116u, 0xa119u, 0xa11au, 0xa146u, 0xa149u, 0xa151u, 0xa155u, 0xa158u, 0xa15au, 0xa161u, 0xa164u, 0xa185u,
    0xa190u, 0xa192u, 0xa196u, 0xa199u, 0xa202u, 0xa208u, 0xa20au, 0xa210u, 0xa219u, 0xa222u, 0xa228u, 0xa22au, 0xa245u, 0xa251u, 0xa256u, 0xa259u,
    0xa265u, 0xa280u, 0xa282u, 0xa288u, 0xa28au, 0xa295u, 0xa2a0u, 0xa2a2u, 0xa2a8u, 0xa2aau, 0xa419u, 0xa425u, 0xa441u, 0xa444u, 0xa450u, 0xa454u,
    0xa455u, 0xa458u, 0xa45au, 0xa461u, 0xa465u, 0xa466u, 0xa468u, 0xa469u, 0xa485u, 0xa506u, 0xa509u, 0xa510u, 0xa512u, 0xa515u, 0xa518u, 0xa526u,
    0xa529u, 0xa542u, 0xa545u, 0xa551u, 0xa554u, 0xa555u, 0xa556u, 0xa559u, 0xa565u, 0xa56au, 0xa581u, 0xa584u, 0xa585u, 0xa586u, 0xa589u, 0xa592u,
    0xa595u, 0xa598u, 0xa605u, 0xa611u, 0xa616u, 0xa61au, 0xa621u, 0xa625u, 0xa644u, 0xa646u, 0xa64au, 0xa652u, 0xa655u, 0xa656u, 0xa658u, 0xa660u,
    0xa662u, 0xa686u, 0xa690u, 0xa695u, 0xa696u, 0xa699u, 0xa6a1u, 0xa6a4u, 0xa6a6u, 0xa800u, 0xa802u, 0xa808u, 0xa80au, 0xa820u, 0xa822u, 0xa828u,
    0xa82au, 0xa851u, 0xa854u, 0xa856u, 0xa859u, 0xa880u, 0xa882u, 0xa888u, 0xa88au, 0xa895u, 0xa8a0u, 0xa8a2u, 0xa8a8u, 0xa8aau, 0xa905u, 0xa914u,
    0xa919u, 0xa921u, 0xa925u, 0xa941u, 0xa950u, 0xa955u, 0xa95au, 0xa961u, 0xa966u, 0xa969u, 0xa990u, 0xa996u, 0xaa00u, 0xaa02u, 0xaa08u, 0xaa0au,
    0xaa20u, 0xaa22u, 0xaa28u, 0xaa2au, 0xaa51u, 0xaa54u, 0xaa56u, 0xaa80u, 0xaa82u, 0xaa88u, 0xaa8au, 0xaa95u, 0xaaa0u, 0xaaa2u, 0xaaa8u, 0xaaaau,
};
__constant__ __attribute__((aligned(16))) uint32_t kIq1sPair[2][16] = {
    { 0xbf60bf60u, 0xbf603e00u, 0xbf603f90u, 0xbf600000u, 0x3e00bf60u, 0x3e003e00u, 0x3e003f90u, 0x3e000000u, 0x3f90bf60u, 0x3f903e00u, 0x3f903f90u, 0x3f900000u, 0x0000bf60u, 0x00003e00u, 0x00003f90u, 0x00000000u },
    { 0xbf90bf90u, 0xbf90be00u, 0xbf903f60u, 0xbf900000u, 0xbe00bf90u, 0xbe00be00u, 0xbe003f60u, 0xbe000000u, 0x3f60bf90u, 0x3f60be00u, 0x3f603f60u, 0x3f600000u, 0x0000bf90u, 0x0000be00u, 0x00003f60u, 0x00000000u },
};
__constant__ __attribute__((aligned(16))) u2 kIq3xxsBf16[256] = {
    {0x40804080u, 0x40804080u}, {0x408041a0u, 0x40804080u}, {0x40804210u, 0x40804080u}, {0x41404140u, 0x40804080u},
    {0x414041e0u, 0x40804080u}, {0x41404278u, 0x40804080u}, {0x41a04080u, 0x40804080u}, {0x41a041a0u, 0x40804080u},
    {0x41e04140u, 0x40804080u}, {0x421041a0u, 0x40804080u}, {0x427841e0u, 0x40804080u}, {0x42784230u, 0x40804080u},
    {0x40804140u, 0x40804140u}, {0x408041e0u, 0x40804140u}, {0x41404080u, 0x40804140u}, {0x414041a0u, 0x40804140u},
    {0x41a04140u, 0x40804140u}, {0x41a04230u, 0x40804140u}, {0x41e04080u, 0x40804140u}, {0x41e041a0u, 0x40804140u},
    {0x42104140u, 0x40804140u}, {0x42304210u, 0x40804140u}, {0x42784080u, 0x40804140u}, {0x40804080u, 0x408041a0u},
    {0x408041a0u, 0x408041a0u}, {0x40804210u, 0x408041a0u}, {0x41404140u, 0x408041a0u}, {0x41a04080u, 0x408041a0u},
    {0x41a041a0u, 0x408041a0u}, {0x41e04140u, 0x408041a0u}, {0x41e041e0u, 0x408041a0u}, {0x41e04278u, 0x408041a0u},
    {0x42304140u, 0x408041a0u}, {0x42304278u, 0x408041a0u}, {0x42784230u, 0x408041a0u}, {0x40804140u, 0x408041e0u},
    {0x40804278u, 0x408041e0u}, {0x41404080u, 0x408041e0u}, {0x414041a0u, 0x408041e0u}, {0x41a04230u, 0x408041e0u},
    {0x42784080u, 0x408041e0u}, {0x414041e0u, 0x40804210u}, {0x41e04278u, 0x40804210u}, {0x42104210u, 0x40804210u},
    {0x42304278u, 0x40804210u}, {0x427841e0u, 0x40804210u}, {0x42784230u, 0x40804210u}, {0x40804140u, 0x40804230u},
    {0x40804278u, 0x40804230u}, {0x41e041a0u, 0x40804230u}, {0x423041a0u, 0x40804230u}, {0x41e04230u, 0x40804250u},
    {0x42504210u, 0x40804250u}, {0x41404080u, 0x40804278u}, {0x41404210u, 0x40804278u}, {0x41404250u, 0x40804278u},
    {0x421041e0u, 0x40804278u}, {0x42504140u, 0x40804278u}, {0x40804140u, 0x41404080u}, {0x408041e0u, 0x41404080u},
    {0x41404080u, 0x41404080u}, {0x414041a0u, 0x41404080u}, {0x41a04140u, 0x41404080u}, {0x41a041e0u, 0x41404080u},
    {0x41e04080u, 0x41404080u}, {0x41e041a0u, 0x41404080u}, {0x41e04210u, 0x41404080u}, {0x42104278u, 0x41404080u},
    {0x42304080u, 0x41404080u}, {0x40804080u, 0x41404140u}, {0x408041a0u, 0x41404140u}, {0x41404140u, 0x41404140u},
    {0x41a04080u, 0x41404140u}, {0x41a041a0u, 0x41404140u}, {0x40804140u, 0x414041a0u}, {0x408041e0u, 0x414041a0u},
    {0x41404080u, 0x414041a0u}, {0x414041a0u, 0x414041a0u}, {0x41a04140u, 0x414041a0u}, {0x41e04080u, 0x414041a0u},
    {0x427841a0u, 0x414041a0u}, {0x40804080u, 0x414041e0u}, {0x408041a0u, 0x414041e0u}, {0x41a04080u, 0x414041e0u},
    {0x41e04140u, 0x414041e0u}, {0x42104250u, 0x414041e0u}, {0x42504250u, 0x414041e0u}, {0x40804140u, 0x41404210u},
    {0x40804230u, 0x41404210u}, {0x42304080u, 0x41404210u}, {0x41a04080u, 0x41404230u}, {0x41a04210u, 0x41404230u},
    {0x42104250u, 0x41404230u}, {0x42784140u, 0x41404230u}, {0x40804230u, 0x41404250u}, {0x41a041a0u, 0x41404278u},
    {0x42104080u, 0x41404278u}, {0x40804080u, 0x41a04080u}, {0x408041a0u, 0x41a04080u}, {0x41404140u, 0x41a04080u},
    {0x414041e0u, 0x41a04080u}, {0x41a04080u, 0x41a04080u}, {0x41a041a0u, 0x41a04080u}, {0x41a04250u, 0x41a04080u},
    {0x41e04140u, 0x41a04080u}, {0x421041a0u, 0x41a04080u}, {0x40804140u, 0x41a04140u}, {0x408041e0u, 0x41a04140u},
    {0x40804230u, 0x41a04140u}, {0x41404080u, 0x41a04140u}, {0x414041a0u, 0x41a04140u}, {0x41a04140u, 0x41a04140u},
    {0x41e04080u, 0x41a04140u}, {0x425041e0u, 0x41a04140u}, {0x42504278u, 0x41a04140u}, {0x42784080u, 0x41a04140u},
    {0x40804080u, 0x41a041a0u}, {0x408041a0u, 0x41a041a0u}, {0x41404140u, 0x41a041a0u}, {0x41404278u, 0x41a041a0u},
    {0x41a04080u, 0x41a041a0u}, {0x41a041a0u, 0x41a041a0u}, {0x41e04278u, 0x41a041a0u}, {0x42104080u, 0x41a041a0u},
    {0x42304230u, 0x41a041a0u}, {0x40804140u, 0x41a041e0u}, {0x41404080u, 0x41a041e0u}, {0x41404210u, 0x41a041e0u},
    {0x42784080u, 0x41a041e0u}, {0x42784210u, 0x41a041e0u}, {0x41e04230u, 0x41a04210u}, {0x423041e0u, 0x41a04210u},
    {0x408041e0u, 0x41a04230u}, {0x41a04278u, 0x41a04230u}, {0x42104140u, 0x41a04230u}, {0x42784210u, 0x41a04230u},
    {0x40804140u, 0x41a04278u}, {0x408041e0u, 0x41a04278u}, {0x41404250u, 0x41a04278u}, {0x42104230u, 0x41a04278u},
    {0x40804140u, 0x41e04080u}, {0x41404080u, 0x41e04080u}, {0x414041a0u, 0x41e04080u}, {0x41a04140u, 0x41e04080u},
    {0x41a041e0u, 0x41e04080u}, {0x42304080u, 0x41e04080u}, {0x42504230u, 0x41e04080u}, {0x427841a0u, 0x41e04080u},
    {0x40804080u, 0x41e04140u}, {0x408041a0u, 0x41e04140u}, {0x41a04080u, 0x41e04140u}, {0x41e04140u, 0x41e04140u},
    {0x42104210u, 0x41e04140u}, {0x42104250u, 0x41e04140u}, {0x40804140u, 0x41e041a0u}, {0x408041e0u, 0x41e041a0u},
    {0x41404080u, 0x41e041a0u}, {0x41a04230u, 0x41e041a0u}, {0x423041a0u, 0x41e041a0u}, {0x427841a0u, 0x41e041a0u},
    {0x41404140u, 0x41e041e0u}, {0x41e041e0u, 0x41e041e0u}, {0x41e04080u, 0x41e04210u}, {0x42104278u, 0x41e04210u},
    {0x427841a0u, 0x41e04210u}, {0x40804080u, 0x41e04230u}, {0x40804250u, 0x41e04230u}, {0x41a041a0u, 0x41e04230u},
    {0x42304230u, 0x41e04230u}, {0x41404210u, 0x41e04250u}, {0x41e04250u, 0x41e04250u}, {0x425041e0u, 0x41e04250u},
    {0x41e041e0u, 0x41e04278u}, {0x42504080u, 0x41e04278u}, {0x40804210u, 0x42104080u}, {0x41404278u, 0x42104080u},
    {0x41e04230u, 0x42104080u}, {0x41e04278u, 0x42104080u}, {0x423041e0u, 0x42104080u}, {0x42304278u, 0x42104080u},
    {0x42784210u, 0x42104140u}, {0x41a04080u, 0x421041a0u}, {0x41e04278u, 0x421041a0u}, {0x42104080u, 0x421041a0u},
    {0x42504080u, 0x421041a0u}, {0x42504250u, 0x421041a0u}, {0x40804278u, 0x421041e0u}, {0x42104230u, 0x421041e0u},
    {0x40804210u, 0x42104210u}, {0x42304140u, 0x42104210u}, {0x42504210u, 0x42104210u}, {0x41a04230u, 0x42104230u},
    {0x421041e0u, 0x42104230u}, {0x42784080u, 0x42104230u}, {0x40804230u, 0x42104278u}, {0x41404080u, 0x42104278u},
    {0x414041a0u, 0x42104278u}, {0x41e04080u, 0x42104278u}, {0x414041a0u, 0x42304080u}, {0x42104140u, 0x42304080u},
    {0x42784080u, 0x42304080u}, {0x40804080u, 0x42304140u}, {0x40804250u, 0x42304140u}, {0x41a04250u, 0x42304140u},
    {0x42304230u, 0x42304140u}, {0x41404210u, 0x423041a0u}, {0x41e041a0u, 0x423041a0u}, {0x427841a0u, 0x423041a0u},
    {0x408041a0u, 0x423041e0u}, {0x423041e0u, 0x423041e0u}, {0x41404080u, 0x42304210u}, {0x41a041e0u, 0x42304210u},
    {0x41a04278u, 0x42304210u}, {0x427841a0u, 0x42304210u}, {0x408041a0u, 0x42304230u}, {0x41e04140u, 0x42304230u},
    {0x42304080u, 0x42304250u}, {0x41a04210u, 0x42304278u}, {0x421041a0u, 0x42304278u}, {0x41a04210u, 0x42504080u},
    {0x42104210u, 0x42504080u}, {0x42104250u, 0x42504080u}, {0x42504210u, 0x42504080u}, {0x41a04140u, 0x42504140u},
    {0x42504140u, 0x42504140u}, {0x41404278u, 0x425041a0u}, {0x42504210u, 0x425041a0u}, {0x41e04080u, 0x425041e0u},
    {0x41e04250u, 0x425041e0u}, {0x42104210u, 0x42504210u}, {0x40804230u, 0x42504230u}, {0x423041a0u, 0x42504230u},
    {0x41e041e0u, 0x42504250u}, {0x408041e0u, 0x42504278u}, {0x41a04140u, 0x42504278u}, {0x408041e0u, 0x42784080u},
    {0x40804230u, 0x42784080u}, {0x40804278u, 0x42784080u}, {0x41404080u, 0x42784080u}, {0x41e041a0u, 0x42784080u},
    {0x423041a0u, 0x42784080u}, {0x41a04250u, 0x42784140u}, {0x42104080u, 0x42784140u}, {0x414041a0u, 0x427841a0u},
    {0x42104230u, 0x427841a0u}, {0x423041a0u, 0x427841a0u}, {0x40804080u, 0x427841e0u}, {0x41404230u, 0x427841e0u},
    {0x41e041e0u, 0x427841e0u}, {0x42504080u, 0x427841e0u}, {0x41a04140u, 0x42784210u}, {0x42104140u, 0x42784210u},
    {0x40804080u, 0x42784230u}, {0x408041a0u, 0x42784230u}, {0x41a04210u, 0x42784230u}, {0x41e04080u, 0x42784250u},
};
struct Iq1Blk { u4a2 qs; u2 qh; uint32_t dv; };
__device__ __forceinline__ Iq1Blk iq1w_load_blk(const uint8_t* __restrict__ row, int b, int h) {
    const uint8_t* blk = row + (size_t)b * 50;
    Iq1Blk r;
    r.dv = *(const u16a2*)blk;
    r.qs = *(gu4a2)(const void*)(blk + 2 + 16 * h);
    r.qh = *(gu2a2)(const void*)(blk + 34 + 8 * h);
    return r;
}

template <int MR, bool UL = false>
__device__ __forceinline__ v8f iq1w_tile(const uint8_t* __restrict__ row,
                                         const __hip_bfloat16* __restrict__ xr, int K, int wave, int kw, int h,
                                         const uint16_t* __restrict__ s_iq1, const uint32_t* __restrict__ s_pair,
                                         bool dead = false) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    Iq1Blk cur = {};
    if (wave < nb) cur = iq1w_load_blk(row, wave, h);
    for (int b = wave; b < nb; b += kw) {
        const u2 own_qs0 = { cur.qs.x, cur.qs.y }, own_qs1 = { cur.qs.z, cur.qs.w }, own_qh = cur.qh;
        const uint32_t own_dv = cur.dv;
        if (b + kw < nb) cur = iq1w_load_blk(row, b + kw, h);
        const float d = h2f(own_dv);
#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            const int u3 = u & 3;
            const uint32_t oqs = (u3 == 0) ? own_qs0.x : (u3 == 1) ? own_qs0.y : (u3 == 2) ? own_qs1.x : own_qs1.y;
            const uint32_t oqh = (u3 == 0) ? (own_qh.x & 0xffffu) : (u3 == 1) ? (own_qh.x >> 16) : (u3 == 2) ? (own_qh.y & 0xffffu) : (own_qh.y >> 16);
            const uint32_t sqs = swap16(oqs);
            const uint32_t sqh = swap16(oqh);
            const bool mine = (u >> 2) == h;
            const uint32_t qsu = mine ? oqs : sqs;
            const uint32_t qhu = mine ? oqh : sqh;
            const float dl = d * (float)(int)(2 * ((qhu >> 12) & 7u) + 1);
            const uint32_t* lut = s_pair + (((qhu >> 15) & 1u) << 4);
            v4f a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
            if constexpr (UL) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
                if (dead) { a0 = v4f{0.f, 0.f, 0.f, 0.f}; a1 = v4f{0.f, 0.f, 0.f, 0.f}; }
            } else if (xr) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
            }
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int G = 2 * s + h;
                const unsigned gi = ((qsu >> (8 * G)) & 255u) | (((qhu >> (3 * G)) & 7u) << 8);
                const unsigned pk = s_iq1[gi];
                const u4 bw = { lut[pk & 15u], lut[(pk >> 4) & 15u], lut[(pk >> 8) & 15u], lut[(pk >> 12) & 15u] };
                const v4f bf = __builtin_bit_cast(v4f, bw);
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(s ? a1 : a0, bf, s ? dd : zero);
            }
#pragma unroll
            for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], dl, acc[j]);
        }
    }
    return acc;
}

struct Iq3Blk { u4a2 c0, c1, av; uint32_t dv; };
__device__ __forceinline__ Iq3Blk iq3w_load_blk(const uint8_t* __restrict__ row, int b, int h) {
    const uint8_t* blk = row + (size_t)b * 98;
    Iq3Blk r;
    r.dv = *(const u16a2*)blk;
    r.c0 = *(gu4a2)(const void*)(blk + 2 + 32 * h);
    r.c1 = *(gu4a2)(const void*)(blk + 18 + 32 * h);
    r.av = *(gu4a2)(const void*)(blk + 66 + 16 * h);
    return r;
}

template <int MR, bool UL = false>
__device__ __forceinline__ v8f iq3w_tile(const uint8_t* __restrict__ row,
                                         const __hip_bfloat16* __restrict__ xr, int K, int wave, int kw, int h,
                                         const u2* __restrict__ s_iq3, bool dead = false) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    Iq3Blk cur = {};
    if (wave < nb) cur = iq3w_load_blk(row, wave, h);
    for (int b = wave; b < nb; b += kw) {
        const u2 own_c[4] = {
            { cur.c0.x, cur.c0.y }, { cur.c0.z, cur.c0.w },
            { cur.c1.x, cur.c1.y }, { cur.c1.z, cur.c1.w },
        };
        const u2 own_a0 = { cur.av.x, cur.av.y }, own_a1 = { cur.av.z, cur.av.w };
        const uint32_t own_dv = cur.dv;
        if (b + kw < nb) cur = iq3w_load_blk(row, b + kw, h);
        const float d = h2f(own_dv);
        const uint32_t a_lo[4] = { own_a0.x, own_a0.y, own_a1.x, own_a1.y };
#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            const bool mine = (u >> 2) == h;
            const u2 oc = own_c[u & 3];
            const u2 sc = { swap16(oc.x), swap16(oc.y) };
            const u2 cw = mine ? oc : sc;
            const uint32_t oa = a_lo[u & 3];
            const uint32_t sa = swap16(oa);
            const uint32_t aux = mine ? oa : sa;
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int G = 2 * s + h;
                const uint32_t cword = s ? cw.y : cw.x;
                const unsigned gi0 = (cword >> (16 * h)) & 255u;
                const unsigned gi1 = (cword >> (16 * h + 8)) & 255u;
                const unsigned sx = (aux >> (7 * G)) & 127u;
                const u2 g0 = s_iq3[gi0], g1 = s_iq3[gi1];
                const u4 bw = {
                    g0.x ^ gw_sign_word(sx, 0), g0.y ^ gw_sign_word(sx, 1),
                    g1.x ^ gw_sign_word(sx, 2), g1.y ^ gw_sign_word(sx, 3)
                };
                const v4f bf = __builtin_bit_cast(v4f, bw);
                v4f a = {0.f, 0.f, 0.f, 0.f};
                if constexpr (UL) {
                    a = *(const v4f*)(xr + b * 256 + u * 32 + s * 16 + h * 8);
                    if (dead) a = v4f{0.f, 0.f, 0.f, 0.f};
                } else if (xr) a = *(const v4f*)(xr + b * 256 + u * 32 + s * 16 + h * 8);
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd : zero);
            }
#pragma unroll
            for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db, acc[j]);
        }
    }
    return acc;
}

__constant__ __attribute__((aligned(16))) uint16_t kIq2xsPack[512] = {
    0x0000u, 0x0002u, 0x0005u, 0x0008u, 0x000au, 0x0011u, 0x0014u, 0x0016u, 0x0019u, 0x0020u, 0x0022u, 0x0025u,
    0x0028u, 0x0041u, 0x0044u, 0x0046u, 0x0049u, 0x0050u, 0x0052u, 0x0055u, 0x0058u, 0x0061u, 0x0064u, 0x0080u,
    0x0082u, 0x0085u, 0x0088u, 0x0091u, 0x0094u, 0x0099u, 0x00a0u, 0x0101u, 0x0104u, 0x0106u, 0x0109u, 0x0110u,
    0x0112u, 0x0115u, 0x0118u, 0x011au, 0x0121u, 0x0124u, 0x0140u, 0x0142u, 0x0145u, 0x0148u, 0x0151u, 0x0154u,
    0x0160u, 0x0168u, 0x0181u, 0x0184u, 0x0190u, 0x0200u, 0x0202u, 0x0205u, 0x0208u, 0x0211u, 0x0214u, 0x0220u,
    0x0241u, 0x0244u, 0x0250u, 0x0255u, 0x0280u, 0x028au, 0x0401u, 0x0404u, 0x0406u, 0x0409u, 0x0410u, 0x0412u,
    0x0415u, 0x0418u, 0x0421u, 0x0424u, 0x0440u, 0x0442u, 0x0445u, 0x0448u, 0x0451u, 0x0454u, 0x0456u, 0x0460u,
    0x0481u, 0x0484u, 0x0490u, 0x0500u, 0x0502u, 0x0505u, 0x0508u, 0x0511u, 0x0514u, 0x0520u, 0x0541u, 0x0544u,
    0x0550u, 0x0561u, 0x0580u, 0x0601u, 0x0604u, 0x0610u, 0x0626u, 0x0640u, 0x0642u, 0x0684u, 0x0800u, 0x0802u,
    0x0805u, 0x0808u, 0x080au, 0x0811u, 0x0814u, 0x0820u, 0x0825u, 0x0841u, 0x0844u, 0x0850u, 0x0858u, 0x0880u,
    0x08a0u, 0x08aau, 0x0901u, 0x0904u, 0x0910u, 0x0940u, 0x0981u, 0x0989u, 0x0a00u, 0x0a20u, 0x0a28u, 0x0a96u,
    0x0aa0u, 0x1001u, 0x1004u, 0x1006u, 0x1009u, 0x1010u, 0x1012u, 0x1015u, 0x1018u, 0x1021u, 0x1024u, 0x1040u,
    0x1042u, 0x1045u, 0x1048u, 0x1051u, 0x1054u, 0x1060u, 0x106au, 0x1081u, 0x1084u, 0x1090u, 0x1100u, 0x1102u,
    0x1105u, 0x1108u, 0x1111u, 0x1114u, 0x1120u, 0x1141u, 0x1144u, 0x1150u, 0x1180u, 0x1194u, 0x1196u, 0x1201u,
    0x1204u, 0x1206u, 0x1210u, 0x1240u, 0x1260u, 0x1400u, 0x1402u, 0x1405u, 0x1408u, 0x1411u, 0x1414u, 0x1420u,
    0x1441u, 0x1444u, 0x1449u, 0x1450u, 0x1464u, 0x1480u, 0x1501u, 0x1504u, 0x1510u, 0x1540u, 0x1600u, 0x1614u,
    0x1649u, 0x1801u, 0x1804u, 0x1810u, 0x1812u, 0x1840u, 0x1854u, 0x1886u, 0x1900u, 0x1905u, 0x1966u, 0x1a51u,
    0x1aa9u, 0x2000u, 0x2002u, 0x2005u, 0x2008u, 0x200au, 0x2011u, 0x2014u, 0x2020u, 0x2041u, 0x2044u, 0x2050u,
    0x2080u, 0x20a0u, 0x2101u, 0x2104u, 0x2110u, 0x2140u, 0x2148u, 0x2165u, 0x2200u, 0x2222u, 0x2280u, 0x22a8u,
    0x2401u, 0x2404u, 0x2410u, 0x2429u, 0x2440u, 0x2500u, 0x2541u, 0x2552u, 0x2599u, 0x2601u, 0x261au, 0x26a6u,
    0x2800u, 0x2808u, 0x280au, 0x2820u, 0x2855u, 0x2888u, 0x28a2u, 0x2968u, 0x2990u, 0x2a08u, 0x2a20u, 0x2a82u,
    0x2a88u, 0x2a8au, 0x4001u, 0x4004u, 0x4006u, 0x4009u, 0x4010u, 0x4012u, 0x4015u, 0x4018u, 0x4021u, 0x4024u,
    0x4040u, 0x4042u, 0x4045u, 0x4048u, 0x404au, 0x4051u, 0x4054u, 0x4060u, 0x4065u, 0x4081u, 0x4084u, 0x4090u,
    0x4100u, 0x4102u, 0x4105u, 0x4108u, 0x4111u, 0x4114u, 0x4120u, 0x4141u, 0x4144u, 0x4150u, 0x4180u, 0x4185u,
    0x41a2u, 0x4201u, 0x4204u, 0x4210u, 0x4212u, 0x4229u, 0x4240u, 0x4400u, 0x4402u, 0x4405u, 0x4408u, 0x4411u,
    0x4414u, 0x4419u, 0x4420u, 0x4441u, 0x4444u, 0x4450u, 0x4480u, 0x4494u, 0x4501u, 0x4504u, 0x4510u, 0x4524u,
    0x4540u, 0x459au, 0x4600u, 0x460au, 0x4644u, 0x4650u, 0x4801u, 0x4804u, 0x4810u, 0x4840u, 0x4845u, 0x4854u,
    0x4862u, 0x4900u, 0x4911u, 0x4944u, 0x4950u, 0x4969u, 0x4a04u, 0x5000u, 0x5002u, 0x5005u, 0x5008u, 0x5011u,
    0x5014u, 0x5020u, 0x5028u, 0x5041u, 0x5044u, 0x5050u, 0x5080u, 0x5101u, 0x5104u, 0x5110u, 0x5115u, 0x5140u,
    0x5142u, 0x5200u, 0x5244u, 0x52aau, 0x5401u, 0x5404u, 0x5410u, 0x5421u, 0x5440u, 0x5460u, 0x5481u, 0x54a1u,
    0x5500u, 0x5508u, 0x5580u, 0x5588u, 0x5621u, 0x5668u, 0x56a1u, 0x5800u, 0x5814u, 0x5841u, 0x5850u, 0x5899u,
    0x591au, 0x5940u, 0x5942u, 0x5a85u, 0x6001u, 0x6004u, 0x6010u, 0x6040u, 0x6054u, 0x6062u, 0x6086u, 0x60a9u,
    0x6100u, 0x6224u, 0x624au, 0x6292u, 0x6400u, 0x6416u, 0x6510u, 0x6540u, 0x6545u, 0x65a4u, 0x6801u, 0x686au,
    0x6925u, 0x6a06u, 0x6a54u, 0x6a62u, 0x8000u, 0x8002u, 0x8005u, 0x8008u, 0x8011u, 0x8014u, 0x8020u, 0x802au,
    0x8041u, 0x8044u, 0x8050u, 0x8080u, 0x8082u, 0x80a8u, 0x80aau, 0x8101u, 0x8104u, 0x8106u, 0x8110u, 0x8140u,
    0x8151u, 0x8159u, 0x8200u, 0x8220u, 0x8280u, 0x8282u, 0x82a0u, 0x82a8u, 0x8401u, 0x8404u, 0x8410u, 0x8412u,
    0x8415u, 0x8440u, 0x8460u, 0x8489u, 0x8500u, 0x8544u, 0x85a5u, 0x8618u, 0x866au, 0x8800u, 0x8808u, 0x8825u,
    0x885au, 0x8880u, 0x8882u, 0x88a8u, 0x8906u, 0x8a22u, 0x8a80u, 0x8a88u, 0x8a96u, 0x8aa8u, 0x9001u, 0x9004u,
    0x9010u, 0x9040u, 0x9056u, 0x9084u, 0x9100u, 0x9122u, 0x9164u, 0x9256u, 0x9289u, 0x9400u, 0x9405u, 0x9444u,
    0x9450u, 0x9458u, 0x9529u, 0x9590u, 0x9592u, 0x9641u, 0x9851u, 0x98a6u, 0x9949u, 0x9a15u, 0x9a60u, 0xa000u,
    0xa002u, 0xa008u, 0xa00au, 0xa020u, 0xa02au, 0xa0a0u, 0xa151u, 0xa159u, 0xa1a6u, 0xa200u, 0xa202u, 0xa208u,
    0xa22au, 0xa280u, 0xa2a0u, 0xa440u, 0xa495u, 0xa665u, 0xa698u, 0xa80au, 0xa820u, 0xa822u, 0xa828u, 0xa8a0u,
    0xa8a8u, 0xa904u, 0xa984u, 0xa986u, 0xaa28u, 0xaa2au, 0xaa91u, 0xaaaau,
};
__constant__ __attribute__((aligned(16))) uint16_t kIq2sPack[1024] = {
    0x0000u, 0x0002u, 0x0005u, 0x0008u, 0x000au, 0x0011u, 0x0014u, 0x0016u, 0x0019u, 0x0020u, 0x0022u, 0x0025u,
    0x0028u, 0x0041u, 0x0044u, 0x0046u, 0x0049u, 0x0050u, 0x0052u, 0x0055u, 0x0058u, 0x0061u, 0x0064u, 0x0066u,
    0x0069u, 0x0080u, 0x0082u, 0x0085u, 0x0088u, 0x0091u, 0x0094u, 0x00a0u, 0x00a5u, 0x00aau, 0x0101u, 0x0104u,
    0x0106u, 0x0109u, 0x0110u, 0x0112u, 0x0115u, 0x0118u, 0x0121u, 0x0124u, 0x0140u, 0x0142u, 0x0145u, 0x0148u,
    0x0151u, 0x0154u, 0x0156u, 0x0159u, 0x0160u, 0x0165u, 0x0168u, 0x0181u, 0x0184u, 0x0190u, 0x0192u, 0x0195u,
    0x01a1u, 0x01a4u, 0x0200u, 0x0202u, 0x0205u, 0x0208u, 0x0211u, 0x0214u, 0x0220u, 0x022au, 0x0241u, 0x0244u,
    0x0246u, 0x0249u, 0x0250u, 0x0255u, 0x0280u, 0x0285u, 0x028au, 0x0294u, 0x02a2u, 0x0401u, 0x0404u, 0x0406u,
    0x0409u, 0x0410u, 0x0412u, 0x0415u, 0x0418u, 0x0421u, 0x0424u, 0x0426u, 0x0429u, 0x0440u, 0x0442u, 0x0445u,
    0x0448u, 0x044au, 0x0451u, 0x0454u, 0x0456u, 0x0459u, 0x0460u, 0x0462u, 0x0465u, 0x0481u, 0x0484u, 0x0486u,
    0x0489u, 0x0490u, 0x0495u, 0x0498u, 0x04a1u, 0x04a4u, 0x0500u, 0x0502u, 0x0505u, 0x0508u, 0x050au, 0x0511u,
    0x0514u, 0x0516u, 0x0519u, 0x0520u, 0x0525u, 0x0528u, 0x0541u, 0x0544u, 0x0546u, 0x0549u, 0x0550u, 0x0552u,
    0x0555u, 0x0558u, 0x0561u, 0x0564u, 0x0580u, 0x0582u, 0x0585u, 0x0588u, 0x0591u, 0x0594u, 0x05a0u, 0x0601u,
    0x0604u, 0x0606u, 0x0609u, 0x0610u, 0x0615u, 0x0640u, 0x0645u, 0x0648u, 0x0651u, 0x0654u, 0x0660u, 0x0681u,
    0x0684u, 0x0690u, 0x0800u, 0x0802u, 0x0805u, 0x0808u, 0x0811u, 0x0814u, 0x0816u, 0x0819u, 0x0820u, 0x0825u,
    0x082au, 0x0841u, 0x0844u, 0x0846u, 0x0849u, 0x0850u, 0x0852u, 0x0855u, 0x0858u, 0x0861u, 0x0864u, 0x0880u,
    0x0885u, 0x0894u, 0x08aau, 0x0901u, 0x0904u, 0x0910u, 0x0912u, 0x0915u, 0x0918u, 0x0921u, 0x0940u, 0x0945u,
    0x0948u, 0x0951u, 0x0954u, 0x0960u, 0x0981u, 0x0990u, 0x0a00u, 0x0a11u, 0x0a14u, 0x0a22u, 0x0a28u, 0x0a2au,
    0x0a50u, 0x0a99u, 0x1001u, 0x1004u, 0x1006u, 0x1009u, 0x1010u, 0x1012u, 0x1015u, 0x1018u, 0x1021u, 0x1024u,
    0x1026u, 0x1040u, 0x1042u, 0x1045u, 0x1048u, 0x1051u, 0x1054u, 0x1056u, 0x1059u, 0x1060u, 0x1062u, 0x1065u,
    0x1068u, 0x1081u, 0x1084u, 0x1086u, 0x1090u, 0x1095u, 0x1098u, 0x10a1u, 0x10a4u, 0x1100u, 0x1102u, 0x1105u,
    0x1108u, 0x110au, 0x1111u, 0x1114u, 0x1116u, 0x1119u, 0x1120u, 0x1122u, 0x1125u, 0x1128u, 0x1141u, 0x1144u,
    0x1146u, 0x1149u, 0x1150u, 0x1152u, 0x1155u, 0x1158u, 0x1161u, 0x1164u, 0x1180u, 0x1182u, 0x1185u, 0x1188u,
    0x1191u, 0x1194u, 0x1201u, 0x1204u, 0x1209u, 0x1210u, 0x1215u, 0x1221u, 0x1224u, 0x1240u, 0x1245u, 0x1251u,
    0x1254u, 0x1281u, 0x1284u, 0x1290u, 0x1400u, 0x1402u, 0x1405u, 0x1408u, 0x1411u, 0x1414u, 0x1416u, 0x1419u,
    0x1420u, 0x1425u, 0x1428u, 0x1441u, 0x1444u, 0x1446u, 0x1449u, 0x1450u, 0x1452u, 0x1455u, 0x1458u, 0x1461u,
    0x1464u, 0x1480u, 0x1482u, 0x1485u, 0x1488u, 0x1491u, 0x1494u, 0x14a0u, 0x1501u, 0x1504u, 0x1506u, 0x1509u,
    0x1510u, 0x1512u, 0x1515u, 0x1518u, 0x1521u, 0x1524u, 0x1540u, 0x1542u, 0x1545u, 0x1548u, 0x1551u, 0x1554u,
    0x1560u, 0x1581u, 0x1584u, 0x1590u, 0x1600u, 0x1605u, 0x1608u, 0x1611u, 0x1614u, 0x1620u, 0x1641u, 0x1644u,
    0x1650u, 0x1680u, 0x16aau, 0x1801u, 0x1804u, 0x1806u, 0x1809u, 0x1810u, 0x1815u, 0x1818u, 0x1821u, 0x1840u,
    0x1842u, 0x1845u, 0x1848u, 0x1851u, 0x1854u, 0x1860u, 0x1881u, 0x1884u, 0x1900u, 0x1902u, 0x1905u, 0x1908u,
    0x1911u, 0x1914u, 0x1920u, 0x1941u, 0x1944u, 0x1950u, 0x1969u, 0x19a2u, 0x1a04u, 0x1a10u, 0x1a40u, 0x1a56u,
    0x2000u, 0x2002u, 0x2005u, 0x2008u, 0x2011u, 0x2014u, 0x2016u, 0x2019u, 0x2020u, 0x2025u, 0x202au, 0x2041u,
    0x2044u, 0x2050u, 0x2052u, 0x2055u, 0x2064u, 0x2080u, 0x208au, 0x2094u, 0x20aau, 0x2101u, 0x2104u, 0x2110u,
    0x2112u, 0x2115u, 0x2121u, 0x2140u, 0x2142u, 0x2145u, 0x2151u, 0x2154u, 0x2160u, 0x2181u, 0x2184u, 0x2190u,
    0x2200u, 0x220au, 0x2222u, 0x2228u, 0x222au, 0x2244u, 0x2250u, 0x2288u, 0x228au, 0x22a8u, 0x2401u, 0x2404u,
    0x2406u, 0x2409u, 0x2410u, 0x2415u, 0x2418u, 0x2421u, 0x2424u, 0x2440u, 0x2442u, 0x2445u, 0x2448u, 0x2451u,
    0x2454u, 0x2460u, 0x2481u, 0x2484u, 0x2490u, 0x2500u, 0x2505u, 0x2508u, 0x2511u, 0x2514u, 0x2520u, 0x2541u,
    0x2544u, 0x2550u, 0x2566u, 0x2580u, 0x2601u, 0x2604u, 0x2610u, 0x2640u, 0x2659u, 0x2800u, 0x2805u, 0x2811u,
    0x2814u, 0x2841u, 0x2844u, 0x2850u, 0x288au, 0x28aau, 0x2901u, 0x2904u, 0x2910u, 0x2995u, 0x2a0au, 0x2a22u,
    0x2a64u, 0x2a88u, 0x2a8au, 0x4001u, 0x4004u, 0x4006u, 0x4009u, 0x4010u, 0x4012u, 0x4015u, 0x4018u, 0x401au,
    0x4021u, 0x4024u, 0x4026u, 0x4040u, 0x4042u, 0x4045u, 0x4048u, 0x404au, 0x4051u, 0x4054u, 0x4056u, 0x4059u,
    0x4060u, 0x4062u, 0x4065u, 0x4081u, 0x4084u, 0x4090u, 0x4095u, 0x4098u, 0x40a1u, 0x40a4u, 0x4100u, 0x4102u,
    0x4105u, 0x4108u, 0x4111u, 0x4114u, 0x4116u, 0x4119u, 0x4120u, 0x4122u, 0x4125u, 0x4141u, 0x4144u, 0x4146u,
    0x4149u, 0x4150u, 0x4152u, 0x4155u, 0x4158u, 0x4161u, 0x4164u, 0x4180u, 0x4182u, 0x4185u, 0x4188u, 0x4191u,
    0x4194u, 0x41a0u, 0x4201u, 0x4204u, 0x4210u, 0x4212u, 0x4215u, 0x4218u, 0x4224u, 0x4240u, 0x4245u, 0x4248u,
    0x4251u, 0x4254u, 0x4260u, 0x4281u, 0x4284u, 0x4400u, 0x4402u, 0x4405u, 0x4408u, 0x440au, 0x4411u, 0x4414u,
    0x4416u, 0x4419u, 0x4420u, 0x4422u, 0x4425u, 0x4428u, 0x4441u, 0x4444u, 0x4446u, 0x4449u, 0x4450u, 0x4452u,
    0x4455u, 0x4458u, 0x4461u, 0x4464u, 0x4480u, 0x4482u, 0x4485u, 0x4488u, 0x4491u, 0x4494u, 0x44a0u, 0x4501u,
    0x4504u, 0x4506u, 0x4509u, 0x4510u, 0x4512u, 0x4515u, 0x4518u, 0x4521u, 0x4524u, 0x4540u, 0x4542u, 0x4545u,
    0x4548u, 0x4551u, 0x4554u, 0x4560u, 0x456au, 0x4581u, 0x4584u, 0x4590u, 0x4600u, 0x4602u, 0x4605u, 0x4608u,
    0x4611u, 0x4614u, 0x4620u, 0x4641u, 0x4644u, 0x4650u, 0x4680u, 0x46a5u, 0x4801u, 0x4804u, 0x4809u, 0x4810u,
    0x4812u, 0x4815u, 0x4818u, 0x4821u, 0x4824u, 0x4840u, 0x4842u, 0x4845u, 0x4848u, 0x4851u, 0x4854u, 0x4860u,
    0x4884u, 0x4890u, 0x4900u, 0x4902u, 0x4905u, 0x4908u, 0x4911u, 0x4914u, 0x4920u, 0x4941u, 0x4944u, 0x4950u,
    0x4980u, 0x4996u, 0x4a01u, 0x4a04u, 0x4a10u, 0x4a40u, 0x5000u, 0x5002u, 0x5005u, 0x5008u, 0x5011u, 0x5014u,
    0x5016u, 0x5019u, 0x5020u, 0x5022u, 0x5025u, 0x5028u, 0x5041u, 0x5044u, 0x5046u, 0x5049u, 0x5050u, 0x5052u,
    0x5055u, 0x5058u, 0x5061u, 0x5064u, 0x5080u, 0x5082u, 0x5085u, 0x5088u, 0x5091u, 0x5094u, 0x5101u, 0x5104u,
    0x5106u, 0x5109u, 0x5110u, 0x5112u, 0x5115u, 0x5118u, 0x5121u, 0x5124u, 0x5140u, 0x5142u, 0x5145u, 0x5148u,
    0x5151u, 0x5154u, 0x5160u, 0x5181u, 0x5184u, 0x5190u, 0x5200u, 0x5205u, 0x5208u, 0x5211u, 0x5214u, 0x5220u,
    0x5241u, 0x5244u, 0x5250u, 0x5269u, 0x5280u, 0x5401u, 0x5404u, 0x5406u, 0x5409u, 0x5410u, 0x5412u, 0x5415u,
    0x5418u, 0x5421u, 0x5424u, 0x5440u, 0x5442u, 0x5445u, 0x5448u, 0x5451u, 0x5454u, 0x5460u, 0x5481u, 0x5484u,
    0x5490u, 0x5500u, 0x5502u, 0x5505u, 0x5508u, 0x5511u, 0x5514u, 0x5520u, 0x5541u, 0x5544u, 0x5550u, 0x5580u,
    0x5601u, 0x5604u, 0x5610u, 0x5626u, 0x5640u, 0x5800u, 0x5802u, 0x5805u, 0x5808u, 0x5811u, 0x5814u, 0x5820u,
    0x5841u, 0x5844u, 0x5850u, 0x585au, 0x5880u, 0x5901u, 0x5904u, 0x5910u, 0x5940u, 0x5a00u, 0x5a19u, 0x5a85u,
    0x5aa8u, 0x6001u, 0x6004u, 0x6006u, 0x6010u, 0x6012u, 0x6015u, 0x6018u, 0x6021u, 0x6024u, 0x6040u, 0x6045u,
    0x6048u, 0x6051u, 0x6054u, 0x6060u, 0x6084u, 0x6090u, 0x6100u, 0x6102u, 0x6105u, 0x6108u, 0x6111u, 0x6114u,
    0x6120u, 0x6141u, 0x6144u, 0x6150u, 0x6180u, 0x6199u, 0x6204u, 0x6210u, 0x6240u, 0x6256u, 0x62a1u, 0x6400u,
    0x6405u, 0x6408u, 0x6411u, 0x6414u, 0x6420u, 0x6441u, 0x6444u, 0x6450u, 0x6480u, 0x6501u, 0x6504u, 0x6510u,
    0x6540u, 0x654au, 0x6568u, 0x6592u, 0x6600u, 0x6694u, 0x6801u, 0x6804u, 0x6810u, 0x6865u, 0x6898u, 0x6900u,
    0x692au, 0x6a42u, 0x6aa1u, 0x8000u, 0x8002u, 0x8005u, 0x8008u, 0x8011u, 0x8014u, 0x8019u, 0x8020u, 0x8025u,
    0x8041u, 0x8044u, 0x8050u, 0x8052u, 0x8055u, 0x8058u, 0x8061u, 0x8080u, 0x8085u, 0x8091u, 0x8094u, 0x8101u,
    0x8104u, 0x8109u, 0x8110u, 0x8112u, 0x8115u, 0x8118u, 0x8121u, 0x8124u, 0x8140u, 0x8142u, 0x8145u, 0x8148u,
    0x8151u, 0x8154u, 0x8181u, 0x8184u, 0x8190u, 0x81a9u, 0x8200u, 0x8205u, 0x820au, 0x8211u, 0x8214u, 0x8241u,
    0x8244u, 0x8250u, 0x8401u, 0x8404u, 0x8406u, 0x8409u, 0x8410u, 0x8412u, 0x8415u, 0x8418u, 0x8421u, 0x8440u,
    0x8442u, 0x8445u, 0x8448u, 0x8451u, 0x8454u, 0x8460u, 0x8481u, 0x8484u, 0x8490u, 0x8500u, 0x8502u, 0x8505u,
    0x8508u, 0x8511u, 0x8514u, 0x8520u, 0x8541u, 0x8544u, 0x8550u, 0x8580u, 0x858au, 0x8601u, 0x8604u, 0x8610u,
    0x8629u, 0x8640u, 0x8800u, 0x8805u, 0x8811u, 0x8814u, 0x8841u, 0x8844u, 0x8850u, 0x88a2u, 0x8901u, 0x8904u,
    0x8940u, 0x8965u, 0x8a22u, 0x8a58u, 0x8a5au, 0x8a82u, 0x8aa2u, 0x9001u, 0x9004u, 0x9009u, 0x9010u, 0x9012u,
    0x9015u, 0x9018u, 0x9024u, 0x9040u, 0x9042u, 0x9045u, 0x9048u, 0x9051u, 0x9054u, 0x9060u, 0x9081u, 0x9084u,
    0x9090u, 0x9100u, 0x9105u, 0x9111u, 0x9114u, 0x9141u, 0x9144u, 0x9150u, 0x915au, 0x9201u, 0x9204u, 0x9210u,
    0x9240u, 0x92a6u, 0x9400u, 0x9402u, 0x9405u, 0x9408u, 0x9411u, 0x9414u, 0x9420u, 0x9441u, 0x9444u, 0x9450u,
    0x9480u, 0x9496u, 0x9501u, 0x9504u, 0x9510u, 0x9540u, 0x9598u, 0x95a1u, 0x9600u, 0x9646u, 0x9664u, 0x9801u,
    0x9804u, 0x9810u, 0x9826u, 0x9840u, 0x98a9u, 0x9900u, 0x9949u, 0x9952u, 0x9a90u, 0xa000u, 0xa005u, 0xa00au,
    0xa014u, 0xa022u, 0xa02au, 0xa041u, 0xa044u, 0xa050u, 0xa0a2u, 0xa0aau, 0xa140u, 0xa165u, 0xa202u, 0xa20au,
    0xa222u, 0xa228u, 0xa22au, 0xa282u, 0xa288u, 0xa28au, 0xa2a8u, 0xa401u, 0xa404u, 0xa410u, 0xa440u, 0xa489u,
    0xa4a4u, 0xa500u, 0xa519u, 0xa651u, 0xa80au, 0xa828u, 0xa8a2u, 0xa954u, 0xa986u, 0xaa08u, 0xaa0au, 0xaa20u,
    0xaa22u, 0xaa28u, 0xaa88u, 0xaaaau,
};

__device__ __forceinline__ uint32_t iq2_pair_bf16(unsigned p4) {
    constexpr uint32_t m0 = 0x4100u, m1 = 0x41C8u, m2 = 0x422Cu;
    const unsigned a = p4 & 3u, b = (p4 >> 2) & 3u;
    const uint32_t lo = (a == 0u) ? m0 : (a == 1u) ? m1 : m2;
    const uint32_t hi = (b == 0u) ? m0 : (b == 1u) ? m1 : m2;
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t gw_sign_word8(unsigned sg, int p) {
    return (((sg >> (2 * p)) & 1u) << 15) | (((sg >> (2 * p + 1)) & 1u) << 31);
}

typedef uint32_t __attribute__((aligned(2))) u32a2;

struct Iq2xsBlk { u4a2 w0, w1; uint32_t sc, dv; };
__device__ __forceinline__ Iq2xsBlk iq2xs_load_blk(const uint8_t* __restrict__ row, int b, int h) {
    const uint8_t* blk = row + (size_t)b * 74;
    Iq2xsBlk r;
    r.dv = *(const u16a2*)blk;
    r.w0 = *(gu4a2)(const void*)(blk + 2 + 32 * h);
    r.w1 = *(gu4a2)(const void*)(blk + 18 + 32 * h);
    r.sc = *(const u32a2*)(const void*)(blk + 66 + 4 * h);
    return r;
}

template <int MR, bool UL = false>
__device__ __forceinline__ v8f iq2xs_tile(const uint8_t* __restrict__ row,
                                          const __hip_bfloat16* __restrict__ xr, int K, int wave, int kw, int h,
                                          const u4* __restrict__ s_iq2xs, bool dead = false) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    Iq2xsBlk cur = {};
    if (wave < nb) cur = iq2xs_load_blk(row, wave, h);
    for (int b = wave; b < nb; b += kw) {
        const u2 own[4] = {
            { cur.w0.x, cur.w0.y }, { cur.w0.z, cur.w0.w },
            { cur.w1.x, cur.w1.y }, { cur.w1.z, cur.w1.w },
        };
        const uint32_t own_sc = cur.sc, own_dv = cur.dv;
        if (b + kw < nb) cur = iq2xs_load_blk(row, b + kw, h);
        const float d = h2f(own_dv);
#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            const int u3 = u & 3;
            const u2 ow = own[u3];
            const uint32_t osc = (own_sc >> (8 * u3)) & 0xffu;
            const u2 sw_q = { swap16(ow.x), swap16(ow.y) };
            const uint32_t sw_sc = swap16(osc);
            const bool mine = (u >> 2) == h;
            const u2 au = mine ? ow : sw_q;
            const uint32_t scb = mine ? osc : sw_sc;
            const float db0 = d * (0.5f + (float)(scb & 15u)) * 0.25f;
            const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
            v4f a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
            if constexpr (UL) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
                if (dead) { a0 = v4f{0.f, 0.f, 0.f, 0.f}; a1 = v4f{0.f, 0.f, 0.f, 0.f}; }
            } else if (xr) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
            }
            {
                const unsigned q = (au.x >> (16 * h)) & 0xffffu;
                const unsigned gi = q & 511u, sx = q >> 9;
                const u4 sm = { gw_sign_word(sx, 0), gw_sign_word(sx, 1), gw_sign_word(sx, 2), gw_sign_word(sx, 3) };
                const v4f bf = __builtin_bit_cast(v4f, s_iq2xs[gi] ^ sm);
                const v8f dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bf, zero);
#pragma unroll
                for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db0, acc[j]);
            }
            {
                const unsigned q = (au.y >> (16 * h)) & 0xffffu;
                const unsigned gi = q & 511u, sx = q >> 9;
                const u4 sm = { gw_sign_word(sx, 0), gw_sign_word(sx, 1), gw_sign_word(sx, 2), gw_sign_word(sx, 3) };
                const v4f bf = __builtin_bit_cast(v4f, s_iq2xs[gi] ^ sm);
                const v8f dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bf, zero);
#pragma unroll
                for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db1, acc[j]);
            }
        }
    }
    return acc;
}

struct Iq2sBlk { u4a2 qs, sg; uint32_t qh, sc, dv; };
__device__ __forceinline__ Iq2sBlk iq2s_load_blk(const uint8_t* __restrict__ row, int b, int h) {
    const uint8_t* blk = row + (size_t)b * 82;
    Iq2sBlk r;
    r.dv = *(const u16a2*)blk;
    r.qs = *(gu4a2)(const void*)(blk + 2 + 16 * h);
    r.sg = *(gu4a2)(const void*)(blk + 34 + 16 * h);
    r.qh = *(const u32a2*)(const void*)(blk + 66 + 4 * h);
    r.sc = *(const u32a2*)(const void*)(blk + 74 + 4 * h);
    return r;
}

template <int MR, bool UL = false>
__device__ __forceinline__ v8f iq2s_tile(const uint8_t* __restrict__ row,
                                         const __hip_bfloat16* __restrict__ xr, int K, int wave, int kw, int h,
                                         const u4* __restrict__ s_iq2s, bool dead = false) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    Iq2sBlk cur = {};
    if (wave < nb) cur = iq2s_load_blk(row, wave, h);
    for (int b = wave; b < nb; b += kw) {
        const uint32_t own_qs[4] = { cur.qs.x, cur.qs.y, cur.qs.z, cur.qs.w };
        const uint32_t own_sg[4] = { cur.sg.x, cur.sg.y, cur.sg.z, cur.sg.w };
        const uint32_t own_qh = cur.qh, own_sc = cur.sc, own_dv = cur.dv;
        if (b + kw < nb) cur = iq2s_load_blk(row, b + kw, h);
        const float d = h2f(own_dv);
#pragma unroll 1
        for (int u = 0; u < 8; ++u) {
            const int u3 = u & 3;
            const uint32_t oqs = own_qs[u3], osg = own_sg[u3];
            const uint32_t oqh = (own_qh >> (8 * u3)) & 0xffu;
            const uint32_t osc = (own_sc >> (8 * u3)) & 0xffu;
            const uint32_t sqs = swap16(oqs), ssg = swap16(osg);
            const uint32_t sqh = swap16(oqh), ssc = swap16(osc);
            const bool mine = (u >> 2) == h;
            const uint32_t qsu = mine ? oqs : sqs;
            const uint32_t sgu = mine ? osg : ssg;
            const uint32_t qhu = mine ? oqh : sqh;
            const uint32_t scu = mine ? osc : ssc;
            const float db0 = d * (0.5f + (float)(scu & 15u)) * 0.25f;
            const float db1 = d * (0.5f + (float)(scu >> 4)) * 0.25f;
            v4f a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
            if constexpr (UL) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
                if (dead) { a0 = v4f{0.f, 0.f, 0.f, 0.f}; a1 = v4f{0.f, 0.f, 0.f, 0.f}; }
            } else if (xr) {
                a0 = *(const v4f*)(xr + b * 256 + u * 32 + h * 8);
                a1 = *(const v4f*)(xr + b * 256 + u * 32 + 16 + h * 8);
            }
            {
                const unsigned gi = ((qsu >> (8 * h)) & 255u) | (((qhu >> (2 * h)) & 3u) << 8);
                const unsigned sg = (sgu >> (8 * h)) & 255u;
                const u4 sm = { gw_sign_word8(sg, 0), gw_sign_word8(sg, 1), gw_sign_word8(sg, 2), gw_sign_word8(sg, 3) };
                const v4f bf = __builtin_bit_cast(v4f, s_iq2s[gi] ^ sm);
                const v8f dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bf, zero);
#pragma unroll
                for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db0, acc[j]);
            }
            {
                const unsigned gi = ((qsu >> (16 + 8 * h)) & 255u) | (((qhu >> (4 + 2 * h)) & 3u) << 8);
                const unsigned sg = (sgu >> (16 + 8 * h)) & 255u;
                const u4 sm = { gw_sign_word8(sg, 0), gw_sign_word8(sg, 1), gw_sign_word8(sg, 2), gw_sign_word8(sg, 3) };
                const v4f bf = __builtin_bit_cast(v4f, s_iq2s[gi] ^ sm);
                const v8f dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bf, zero);
#pragma unroll
                for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db1, acc[j]);
            }
        }
    }
    return acc;
}

template <int TY>
__device__ __forceinline__ void iqw_load_lds(uint16_t* s_iq1, uint32_t* s_pair, u2* s_iq3, u4* s_iq2x, int tid, int nt) {
    if constexpr (TY == 4) {
        for (int i = tid; i < 512; i += nt)
            ((u2*)s_iq1)[i] = ((const u2*)(const void*)kIq1sPack)[i];
        if (tid < 32) s_pair[tid] = ((const uint32_t*)(const void*)kIq1sPair)[tid];
    } else if constexpr (TY == 5) {
        for (int i = tid; i < 256; i += nt) s_iq3[i] = kIq3xxsBf16[i];
    } else if constexpr (TY == 6) {
        for (int i = tid; i < 512; i += nt) {
            const unsigned pk = kIq2xsPack[i];
            s_iq2x[i] = { iq2_pair_bf16(pk), iq2_pair_bf16(pk >> 4), iq2_pair_bf16(pk >> 8), iq2_pair_bf16(pk >> 12) };
        }
    } else if constexpr (TY == 7) {
        for (int i = tid; i < 1024; i += nt) {
            const unsigned pk = kIq2sPack[i];
            s_iq2x[i] = { iq2_pair_bf16(pk), iq2_pair_bf16(pk >> 4), iq2_pair_bf16(pk >> 8), iq2_pair_bf16(pk >> 12) };
        }
    }
}

/* Single-pass 5-wave kernel for nb == 5 (K == 1280, DeepSeek-V4.1 TP=2 even down projection):
 * 5 waves (160 threads) = 1 N-tile/WG, 1 block/wave, zero K-loop, zero double-buffering registers.
 * Works identically for IQ2_XXS (TY=1), IQ1_S (TY=4), and IQ3_XXS (TY=5). */
template <int TY, class CH, bool M8 = false>
__global__ __launch_bounds__(5 * 32) void iqw_moe_k5_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K, int rot_shift) {
    if (CH::on) r4d_chain_wait();
    constexpr int BB = (TY == 1) ? 66 : (TY == 4) ? 50 : (TY == 5) ? 98 : (TY == 6) ? 74 : 82;
    constexpr int SR = M8 ? 8 : 16;
    constexpr int kPassCap = M8 ? 128 : kGwListMax;
    __shared__ float sP[5][SR][16];
    __shared__ u4 s_iq2[TY == 1 ? 256 : 1];
    __shared__ u4 s_iq2x[TY == 6 ? 512 : (TY == 7 ? 1024 : 1)];
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ int s_pass[kPassCap];
    __shared__ int s_np;
    __shared__ uint16_t s_iq1[TY == 4 ? 2048 : 1];
    __shared__ uint32_t s_pair[TY == 4 ? 32 : 1];
    __shared__ u2 s_iq3[TY == 5 ? 256 : 1];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int n0 = (int)blockIdx.x * 16;
    const bool live = n0 < N;
    const int L = ne < T ? ne : T;
    iqw_load_lds<TY>(s_iq1, s_pair, s_iq3, s_iq2x, tid, 160);
    if constexpr (TY == 1) {
        for (int i = tid; i < 256; i += 160) s_iq2[i] = ((const u4*)(const void*)&kGwTab)[i];
    }
    for (int wi = wave; wi * 32 < ne; wi += 5) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (tid == 0) {
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int p0 = r0; p0 < r1 && np < kPassCap; p0 += SR)
                    s_pass[np++] = e | (p0 << 10) | (((r1 - p0 < SR ? r1 - p0 : SR) - 1) << 20);
            }
        s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(s_np);
    const int q0 = (rot_shift >= 0 && np > 1) ? ((int)(blockIdx.x >> rot_shift) % np) : 0;
    for (int q = 0; q < np; ++q) {
        const int qi = (q + q0 >= np) ? (q + q0 - np) : (q + q0);
        const int pk = __builtin_amdgcn_readfirstlane(s_pass[qi]);
        const int e = pk & 1023, p0 = (pk >> 10) & 1023, Mp = (pk >> 20) + 1;
        const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
        const uint8_t* row = we + (size_t)(live ? n0 + c : c) * 5 * BB;
        const __hip_bfloat16* xr = x;
        bool dead = false;
        if (c < Mp) {
            const int i = p0 + c, flat = sorted[i];
            const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
            if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
            else dead = true;
        }
        v8f acc;
        if constexpr (TY == 1)
            acc = iq2w_tile<8, true, true>(row, xr, 1280, wave, 5, h, dead, s_iq2);
        else if constexpr (TY == 4)
            acc = iq1w_tile<8, true>(row, xr, 1280, wave, 5, h, s_iq1, s_pair, dead);
        else if constexpr (TY == 5)
            acc = iq3w_tile<8, true>(row, xr, 1280, wave, 5, h, s_iq3, dead);
        else if constexpr (TY == 6)
            acc = iq2xs_tile<8, true>(row, xr, 1280, wave, 5, h, s_iq2x, dead);
        else
            acc = iq2s_tile<8, true>(row, xr, 1280, wave, 5, h, s_iq2x, dead);
        if (q > 0) __syncthreads();
        float (*sp)[SR][16] = sP;
        if (!M8 || h == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) sp[wave][h * 8 + j][c] = acc[j];
        }
        __syncthreads();
        for (int idx = tid; idx < SR * 16 && live; idx += 160) {
            const int r = idx >> 4, cc = idx & 15;
            if (r >= Mp) continue;
            float sum = sp[0][r][cc] + sp[1][r][cc] + sp[2][r][cc] + sp[3][r][cc] + sp[4][r][cc];
            y[(size_t)(p0 + r) * y_ld + n0 + cc] = __float2bfloat16(sum);
        }
    }
    if (blockIdx.y == 0 && live && wave == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

template <int TY, class CH>
__global__ __launch_bounds__(KW * 32) void iqw_moe_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    constexpr int BB = (TY == 4) ? 50 : (TY == 5) ? 98 : (TY == 6) ? 74 : 82;
    __shared__ float sP[2][KW][16][16];
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ uint16_t s_iq1[TY == 4 ? 2048 : 1];
    __shared__ uint32_t s_pair[TY == 4 ? 32 : 1];
    __shared__ u2 s_iq3[TY == 5 ? 256 : 1];
    __shared__ u4 s_iq2x[TY == 6 ? 512 : (TY == 7 ? 1024 : 1)];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    const int L = ne < T ? ne : T;
    iqw_load_lds<TY>(s_iq1, s_pair, s_iq3, s_iq2x, tid, KW * 32);
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    int skip = (int)blockIdx.y, k = 0, pp = 0;
    for (int wi = 0; wi * 32 < ne && k < L; ++wi) {
        for (unsigned m = (unsigned)__builtin_amdgcn_readfirstlane((int)s_has[wi]); m && k < L; m &= m - 1u) {
            ++k;
            if (skip) { --skip; continue; }
            skip = (int)gridDim.y - 1;
            const int e = wi * 32 + __builtin_ctz(m);
            int r0 = __builtin_amdgcn_readfirstlane(off[e]), r1 = __builtin_amdgcn_readfirstlane(off[e + 1]);
            r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
            r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
            const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
            const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * BB;
            for (int p0 = r0; p0 < r1; p0 += 16, ++pp) {
                const int Mp = r1 - p0 < 16 ? r1 - p0 : 16;
                const __hip_bfloat16* xr = x;
                bool dead = false;
                if (c < Mp) {
                    const int i = p0 + c, flat = sorted[i];
                    const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
                    if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
                    else dead = true;
                }
                v8f acc;
                if constexpr (TY == 4)
                    acc = iq1w_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq1, s_pair, dead);
                else if constexpr (TY == 5)
                    acc = iq3w_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq3, dead);
                else if constexpr (TY == 6)
                    acc = iq2xs_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq2x, dead);
                else
                    acc = iq2s_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq2x, dead);
                tile_out<__hip_bfloat16>(sP[pp & 1], acc, wave, kw, c, h, Mp,
                                         [&](int r) { return y + (size_t)(p0 + r) * y_ld; }, n0, live);
            }
        }
    }
    if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

template <int TY, class CH, bool M8 = false>
__global__ __launch_bounds__(KW * 32) void iqw_moe_sa_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K, int rot_shift) {
    if (CH::on) r4d_chain_wait();
    constexpr int BB = (TY == 4) ? 50 : (TY == 5) ? 98 : (TY == 6) ? 74 : 82;
    constexpr int SR = M8 ? 8 : 16;
    constexpr int kPassCap = M8 ? 128 : kGwListMax;
    __shared__ float sP[KW][SR][16];
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ int s_pass[kPassCap];
    __shared__ int s_np;
    __shared__ uint16_t s_iq1[TY == 4 ? 2048 : 1];
    __shared__ uint32_t s_pair[TY == 4 ? 32 : 1];
    __shared__ u2 s_iq3[TY == 5 ? 256 : 1];
    __shared__ u4 s_iq2x[TY == 6 ? 512 : (TY == 7 ? 1024 : 1)];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    const int L = ne < T ? ne : T;
    iqw_load_lds<TY>(s_iq1, s_pair, s_iq3, s_iq2x, tid, KW * 32);
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (tid == 0) {
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int p0 = r0; p0 < r1 && np < kPassCap; p0 += SR)
                    s_pass[np++] = e | (p0 << 10) | (((r1 - p0 < SR ? r1 - p0 : SR) - 1) << 20);
            }
        s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(s_np);
    const int q0 = (rot_shift >= 0 && np > 1) ? ((int)(blockIdx.x >> rot_shift) % np) : 0;
    for (int q = 0; q < np; ++q) {
        const int qi = (q + q0 >= np) ? (q + q0 - np) : (q + q0);
        const int pk = __builtin_amdgcn_readfirstlane(s_pass[qi]);
        const int e = pk & 1023, p0 = (pk >> 10) & 1023, Mp = (pk >> 20) + 1;
        const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
        const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * BB;
        const __hip_bfloat16* xr = x;
        bool dead = false;
        if (c < Mp) {
            const int i = p0 + c, flat = sorted[i];
            const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
            if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
            else dead = true;
        }
        v8f acc;
        if constexpr (TY == 4)
            acc = iq1w_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq1, s_pair, dead);
        else if constexpr (TY == 5)
            acc = iq3w_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq3, dead);
        else if constexpr (TY == 6)
            acc = iq2xs_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq2x, dead);
        else
            acc = iq2s_tile<8, true>(row, xr, K, wave % kw, kw, h, s_iq2x, dead);
        if (q > 0) __syncthreads();
        tile_out<__hip_bfloat16, SR>(sP, acc, wave, kw, c, h, Mp,
                                     [&](int r) { return y + (size_t)(p0 + r) * y_ld; }, n0, live);
    }
    if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

}  // namespace

/* 1 when the shape is not served here (the caller runs its own kernel), else RAD_OK or an error.
 * ty: 0 = Q8_0, 1 = IQ2_XXS, 2 = Q5_K, 3 = Q6_K.
 * w_ld: the weight's row bytes, which must be the blocks' (K / qk * block bytes). `chain`: the
 * chained forms (r4d_chain.h). */
extern "C" int r4d_ggml_wmma_gemm(int ty, const void* w, long long w_ld, const void* x, long long x_ld,
                                  void* y, long long y_ld, int f32out, int M, int N, int K, RadStream s,
                                  int chain) {
    if (M < 1 || N < 16 || N % 16 || K < 256) return 1;
    if (ty == 2 || ty == 3) {
        static const int q56_on = [] {
            const char* e = std::getenv("RADIANCE_R4D_Q56_WMMA");
            return (e && *e) ? std::atoi(e) : 1;
        }();
        static const int q56_min_m = [] {
            const char* e = std::getenv("RADIANCE_R4D_Q56_MIN_M");
            return (e && *e) ? std::atoi(e) : 1;
        }();
        if (!q56_on || M < q56_min_m) return 1;
    }
    if (ty == 0) {
        if (K % 128 || w_ld != (long long)(K / 32) * 34 || ((uintptr_t)w & 3u)) return 1;
    } else if (ty == 1) {
        if (K % 256 || w_ld != (long long)(K / 256) * 66 || ((uintptr_t)w & 3u)) return 1;
    } else if (ty == 2) {
        if (K % 256 || w_ld != (long long)(K / 256) * 176 || ((uintptr_t)w & 3u)) return 1;
    } else if (ty == 3) {
        if (K % 256 || w_ld != (long long)(K / 256) * 210 || ((uintptr_t)w & 1u)) return 1;
    } else {
        return 1;
    }
    if (((uintptr_t)x & 15u) || (x_ld & 7)) return 1;
    const uint8_t* wb = (const uint8_t*)w;
    const __hip_bfloat16* xb = (const __hip_bfloat16*)x;
#define GW_CH(OT) (chain ? launch<OT, r4dchain>(ty, wb, xb, (long)x_ld, (OT*)y, (long)y_ld, M, N, K, s) \
                        : launch<OT, R4dUnchained>(ty, wb, xb, (long)x_ld, (OT*)y, (long)y_ld, M, N, K, s))
    if (f32out) return GW_CH(float);
    return GW_CH(__hip_bfloat16);
#undef GW_CH
}

/* moe_gemm_ggml over GGML experts in the decode band; 1 = not served. W: experts back to back
 * (w_es bytes apart) or, with Wtab, a table of expert pointers. ty: 1 = IQ2_XXS. */
extern "C" int r4d_ggml_wmma_moe(int ty, const void* W, const void* const* Wtab, long long w_ld, long long w_es,
                                 const void* x, long long x_ld, const int32_t* sorted, const int32_t* off,
                                 int T, int ne, int top_k, int a_sorted, int AR, void* y, long long y_ld,
                                 int N, int K, RadStream s, int chain) {
    if (ty != 1 && ty != 4 && ty != 5 && ty != 6 && ty != 7) return 1;
    if (ty == 4 || ty == 5 || ty == 6 || ty == 7) {
        static const int iq13_on = [] {
            const char* e = std::getenv("RADIANCE_R4D_IQ13_WMMA");
            return (e && *e) ? std::atoi(e) : 1;
        }();
        if (!iq13_on) return 1;
    }
    if (T < 1 || ne < 1 || ne > kGwNe || AR < 1 || N < 16 || N % 16 || K < 256 || K % 256) return 1;
    const int bb = (ty == 1) ? 66 : (ty == 4) ? 50 : (ty == 5) ? 98 : (ty == 6) ? 74 : 82;
    if (w_ld != (long long)(K / 256) * bb) return 1;
    if (((uintptr_t)x & 15u) || (x_ld & 7)) return 1;
    const int L = ne < T ? ne : T;
    const int nb = K / 256, tpb = 8 / (nb >= 8 ? 8 : nb >= 4 ? 4 : nb >= 2 ? 2 : 1);
    const unsigned gx = (unsigned)((N / 16 + tpb - 1) / tpb);
    /* RADIANCE_R4D_MOE_LIVE=n (n >= 1), opt-in: with fewer rows than experts (T < ne, a decode step)
     * most of the L slots find no expert with rows (one chat on a 156-expert rank of three: 2.2 of 6
     * live, the other slots' blocks a quarter of the launch's time), so n rows of blocks walk the
     * experts that have rows instead: the same tiles of the same experts, the same bits. The grid
     * keeps 256 blocks where it had them, so a short N still fills the card. T >= ne keeps a slot a
     * block.
     * shortcut: an environment switch, measured on one box (3x R9700, tp 3); make it the grid once
     * other shapes and an expert streamed from the host (the block's later experts wait for it) are. */
    static const int walk = [] { const char* e = std::getenv("RADIANCE_R4D_MOE_LIVE"); return (e && *e) ? std::atoi(e) : 1; }();
    static const int moe_fill = [] { const char* e = std::getenv("RADIANCE_R4D_MOE_FILL"); return (e && *e) ? std::atoi(e) : 160; }();
    unsigned gy = (unsigned)L;
    if (walk > 0 && T < ne) {
        const unsigned fill = moe_fill > 0 ? (unsigned)((moe_fill + (int)gx - 1) / (int)gx) : 1u;
        gy = fill > (unsigned)walk ? fill : (unsigned)walk;
        if (gy > (unsigned)L) gy = (unsigned)L;
    }
    /* Single-pass 5-wave kernel for nb == 5 (K == 1280, TP=2 even down projection). */
    static const int k5_on = [] { const char* e = std::getenv("RADIANCE_R4D_IQ_K5"); return (e && *e) ? std::atoi(e) : 1; }();
    static const int rot_shift = [] { const char* e = std::getenv("RADIANCE_R4D_MOE_ROT"); return (e && *e) ? std::atoi(e) : 2; }();
    static const int m8_cap = [] { const char* e = std::getenv("RADIANCE_R4D_MOE_M8_CAP"); return (e && *e) ? std::atoi(e) : 112; }();
    const bool m8_ok = (T <= 64) || (top_k > 0 && T <= 8 * top_k && T <= m8_cap);
    if (k5_on && nb == 5 && T <= 1023 && L + (T + 15) / 16 + 1 <= kGwListMax) {
        const unsigned gx5 = (unsigned)(N / 16);
        unsigned gy5 = (unsigned)L;
        if (walk > 0 && T < ne) {
            const unsigned fill5 = moe_fill > 0 ? (unsigned)((moe_fill + (int)gx5 - 1) / (int)gx5) : 1u;
            gy5 = fill5 > (unsigned)walk ? fill5 : (unsigned)walk;
            if (gy5 > (unsigned)L) gy5 = (unsigned)L;
        }
        const dim3 g5(gx5, gy5), b5(5 * 32);
        if (m8_ok) {
#define GW_K5_8(TVAL, CH) R4D_EMIT(s, (iqw_moe_k5_kernel<TVAL, CH, true>), g5, b5, 0, (const uint8_t*)W,             (const uint8_t* const*)Wtab, w_es, (const __hip_bfloat16*)x, (long)x_ld, sorted, off,             T, ne, top_k, a_sorted, AR, (__hip_bfloat16*)y, (long)y_ld, N, K, rot_shift)
            if (ty == 1) return chain ? GW_K5_8(1, r4dchain) : GW_K5_8(1, R4dUnchained);
            if (ty == 4) return chain ? GW_K5_8(4, r4dchain) : GW_K5_8(4, R4dUnchained);
            if (ty == 5) return chain ? GW_K5_8(5, r4dchain) : GW_K5_8(5, R4dUnchained);
            if (ty == 6) return chain ? GW_K5_8(6, r4dchain) : GW_K5_8(6, R4dUnchained);
            return chain ? GW_K5_8(7, r4dchain) : GW_K5_8(7, R4dUnchained);
#undef GW_K5_8
        }
#define GW_K5(TVAL, CH) R4D_EMIT(s, (iqw_moe_k5_kernel<TVAL, CH, false>), g5, b5, 0, (const uint8_t*)W,             (const uint8_t* const*)Wtab, w_es, (const __hip_bfloat16*)x, (long)x_ld, sorted, off,             T, ne, top_k, a_sorted, AR, (__hip_bfloat16*)y, (long)y_ld, N, K, rot_shift)
        if (ty == 1) return chain ? GW_K5(1, r4dchain) : GW_K5(1, R4dUnchained);
        if (ty == 4) return chain ? GW_K5(4, r4dchain) : GW_K5(4, R4dUnchained);
        if (ty == 5) return chain ? GW_K5(5, r4dchain) : GW_K5(5, R4dUnchained);
        if (ty == 6) return chain ? GW_K5(6, r4dchain) : GW_K5(6, R4dUnchained);
        return chain ? GW_K5(7, r4dchain) : GW_K5(7, R4dUnchained);
#undef GW_K5
    }
    const dim3 g(gx, gy), b(KW * 32);
    if (ty == 4 || ty == 5 || ty == 6 || ty == 7) {
        if (nb >= 4 && m8_ok) {
#define GW_IQW_SA8(TVAL, CH) R4D_EMIT(s, (iqw_moe_sa_kernel<TVAL, CH, true>), g, b, 0, (const uint8_t*)W,             (const uint8_t* const*)Wtab, w_es, (const __hip_bfloat16*)x, (long)x_ld, sorted, off,             T, ne, top_k, a_sorted, AR, (__hip_bfloat16*)y, (long)y_ld, N, K, rot_shift)
            if (ty == 4) return chain ? GW_IQW_SA8(4, r4dchain) : GW_IQW_SA8(4, R4dUnchained);
            if (ty == 5) return chain ? GW_IQW_SA8(5, r4dchain) : GW_IQW_SA8(5, R4dUnchained);
            if (ty == 6) return chain ? GW_IQW_SA8(6, r4dchain) : GW_IQW_SA8(6, R4dUnchained);
            return chain ? GW_IQW_SA8(7, r4dchain) : GW_IQW_SA8(7, R4dUnchained);
#undef GW_IQW_SA8
        }
        if (nb >= 4 && T <= 1023 && L + (T + 15) / 16 + 1 <= kGwListMax) {
#define GW_IQW_SA(TVAL, CH) R4D_EMIT(s, (iqw_moe_sa_kernel<TVAL, CH, false>), g, b, 0, (const uint8_t*)W,             (const uint8_t* const*)Wtab, w_es, (const __hip_bfloat16*)x, (long)x_ld, sorted, off,             T, ne, top_k, a_sorted, AR, (__hip_bfloat16*)y, (long)y_ld, N, K, rot_shift)
            if (ty == 4) return chain ? GW_IQW_SA(4, r4dchain) : GW_IQW_SA(4, R4dUnchained);
            if (ty == 5) return chain ? GW_IQW_SA(5, r4dchain) : GW_IQW_SA(5, R4dUnchained);
            if (ty == 6) return chain ? GW_IQW_SA(6, r4dchain) : GW_IQW_SA(6, R4dUnchained);
            return chain ? GW_IQW_SA(7, r4dchain) : GW_IQW_SA(7, R4dUnchained);
#undef GW_IQW_SA
        }
#define GW_IQW(TVAL, CH) R4D_EMIT(s, (iqw_moe_kernel<TVAL, CH>), g, b, 0, (const uint8_t*)W,             (const uint8_t* const*)Wtab, w_es, (const __hip_bfloat16*)x, (long)x_ld, sorted, off,             T, ne, top_k, a_sorted, AR, (__hip_bfloat16*)y, (long)y_ld, N, K)
        if (ty == 4) return chain ? GW_IQW(4, r4dchain) : GW_IQW(4, R4dUnchained);
        if (ty == 5) return chain ? GW_IQW(5, r4dchain) : GW_IQW(5, R4dUnchained);
        if (ty == 6) return chain ? GW_IQW(6, r4dchain) : GW_IQW(6, R4dUnchained);
        return chain ? GW_IQW(7, r4dchain) : GW_IQW(7, R4dUnchained);
#undef GW_IQW
    }
    /* A one-token launch (T <= top_k) whose rows hold 9 to 14 blocks takes iq2w_moe_dx_kernel, a
     * wave a block; the same bytes. More tokens, or other rows, the kernels below. */
    if (nb > KW && nb <= kGwDxMaxNb && T <= top_k && T <= kGwListMax) {
        const dim3 bd(nb * 32);
#define GW_MOE_DX(CH) R4D_EMIT(s, iq2w_moe_dx_kernel<CH>, g, bd, 0, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                              (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,      \
                              (__hip_bfloat16*)y, (long)y_ld, N, K)
        return chain ? GW_MOE_DX(r4dchain) : GW_MOE_DX(R4dUnchained);
#undef GW_MOE_DX
    }
    /* iq2w_moe_sa_kernel, the same bytes, where a block takes one expert slot (gy == L, the default
     * grid; under RADIANCE_R4D_MOE_LIVE a block walks several experts and its first thread's list
     * costs more than it saves), its rows hold at least 4 blocks (3 measured slower) and its passes
     * fit the list (a pass's first row takes 10 bits); the walking kernel otherwise. */
    if (nb >= 4 && m8_ok) {
#define GW_MOE_SA8(CH) R4D_EMIT(s, (iq2w_moe_sa_kernel<CH, true>), g, b, 0, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                               (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,      \
                               (__hip_bfloat16*)y, (long)y_ld, N, K, rot_shift)
        return chain ? GW_MOE_SA8(r4dchain) : GW_MOE_SA8(R4dUnchained);
#undef GW_MOE_SA8
    }
    if (nb >= 4 && T <= 1023 && L + (T + 15) / 16 + 1 <= kGwListMax) {
#define GW_MOE_SA(CH) R4D_EMIT(s, (iq2w_moe_sa_kernel<CH, false>), g, b, 0, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                              (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,      \
                              (__hip_bfloat16*)y, (long)y_ld, N, K, rot_shift)
        return chain ? GW_MOE_SA(r4dchain) : GW_MOE_SA(R4dUnchained);
#undef GW_MOE_SA
    }
#define GW_MOE(CH) R4D_EMIT(s, iq2w_moe_kernel<CH>, g, b, 0, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                           (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,     \
                           (__hip_bfloat16*)y, (long)y_ld, N, K)
    return chain ? GW_MOE(r4dchain) : GW_MOE(R4dUnchained);
#undef GW_MOE
}
