// R4D attention at sixteen queries per KV head, head_dim 128, KV page of 8 tokens:
// Meta Muse Glimmer 1.5 30B high-compression ratio=8 QSA full-attention layers (32 query heads over
// 2 KV heads at TP=1/2). Geometry only; r4d_attn_paged_gqa8.hip is the body. Tags entry points
// `_bs8` (G8_SYM_TAG) so it coexists cleanly with bs4 and bs16.
#define R4D_ATTN_GQA       16
#define R4D_ATTN_H128      1
#define R4D_ATTN_H256      0
#define R4D_ATTN_H64       0
#define G8_BLOCK_SIZE      8
#define G8_SYM_TAG         _bs8
#define G8_MAX_DECODE_ROWS 1024
#define G8_TREE            1

#include "r4d_attn_paged_gqa8.hip"
