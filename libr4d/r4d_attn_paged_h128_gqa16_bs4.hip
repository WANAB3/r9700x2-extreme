// R4D attention at sixteen queries per KV head, head_dim 128, KV page of 4 tokens:
// Meta Muse Glimmer 1.5 30B QSA full-attention layers (32 query heads over 2 KV heads at TP=1/2).
// Geometry only; r4d_attn_paged_gqa8.hip is the body. The 4-token page matches the QSA indexer block
// size (docs/QSA.md). Tags entry points `_bs4` (G8_SYM_TAG) so it coexists cleanly with bs16.
#define R4D_ATTN_GQA       16
#define R4D_ATTN_H128      1
#define R4D_ATTN_H256      0
#define R4D_ATTN_H64       0
#define G8_BLOCK_SIZE      4
#define G8_SYM_TAG         _bs4
#define G8_MAX_DECODE_ROWS 1024
#define G8_TREE            1

#include "r4d_attn_paged_gqa8.hip"
