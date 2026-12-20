// R4D attention dispatch for sixteen queries per KV head at head_dim 128 with a sliding window:
// Meta Muse Glimmer 1.5 30B (32 query heads over 2 at TP=2 -> 16 over 1, window 2048) and its
// 5-layer DFlash-2 block-diffusion drafter (block_size=16, q_len=16 -> 256 query-head rows).
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"

#define CHK16W() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define B_HEAD_DIM   128
#define B_GQA         16
#define B_BLOCK_SIZE  16
#define B_TILE        16
#define B_OPT         20207163
#define B_MAX_ROWS    1024

extern "C" long r4d_attn_decode_h128_gqa16w_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits_win(a, B_TILE), B_OPT);
}

extern "C" int r4d_attn_decode_h128_gqa16w_i8kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI8, 0, B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 1, B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_ghq_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s,
                                                      const void* gq) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 1, B_MAX_ROWS>(
        a, s, (const R4DGateQuant*)gq);
}
extern "C" int r4d_attn_tree_decode_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT | O_TREE, 1, B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_tree_decode_ghq_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s,
                                                           const void* gq) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT | O_TREE, 1, B_MAX_ROWS>(
        a, s, (const R4DGateQuant*)gq);
}

#define P_NWARPS 24
#define P_TILE   48
#define P_OPT    3430923

template <int KVP, int XOPT = 0>
static int prefill_launch_h128_gqa16w(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != B_GQA) return -2;
    constexpr int BQ = (P_NWARPS * 16) / B_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                B_BLOCK_SIZE, KVP, P_OPT | XOPT, 1>),
                       grid, dim3(P_NWARPS * 32), 0, s, *a);
    CHK16W();
    return 0;
}

extern "C" int r4d_attn_prefill_h128_gqa16w_i8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<0, O_KVI8>(a, s);
}
extern "C" int r4d_attn_prefill_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<1>(a, s);
}
extern "C" int r4d_attn_prefill_ghq_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s,
                                                       const void* gq_ptr) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != B_GQA) return -2;
    constexpr int BQ = (P_NWARPS * 16) / B_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    const R4DGateQuant gq = *(const R4DGateQuant*)gq_ptr;
    hipLaunchKernelGGL((r4d_attn_prefill_ghq_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                    B_BLOCK_SIZE, 1, P_OPT, 1>),
                       grid, dim3(P_NWARPS * 32), 0, s, *a, gq);
    CHK16W();
    return 0;
}

extern "C" int r4d_rad_attn_prefill_h128_gqa16w_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, 2 * B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa16w_i8kv(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa16w_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa16w_bf16kv(&r, (hipStream_t)s);
}
