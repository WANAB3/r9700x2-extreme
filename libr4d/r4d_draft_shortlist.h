// r4d_draft_shortlist.h - Optional per-device hot-vocabulary shortlist for the 2-bit MTP draft head.
//
// Compacts selected rows of the 2-bit draft head (r4d.w2a8.frag.g128 + r4d.w2a8.sz.g128) into a
// smaller Infinity-Cache-resident matrix [n_hot, K], and remaps row_topk winners back to their
// original local/global token IDs before exact logit_rerank against lm_head and exact RRS verify.
// Because target verification still scores the full vocabulary, output quality is 100% lossless.
#ifndef R4D_DRAFT_SHORTLIST_H
#define R4D_DRAFT_SHORTLIST_H

#include <cstdint>

struct R4dDraftShortlist {
    int         full_N    = 0;
    int         n_hot     = 0;
    int         K         = 0;
    int         vocab_off = 0;
    bool        global_ids = false;
    const void* orig_wq   = nullptr;
    const void* orig_ws   = nullptr;
    unsigned*   hot_wq    = nullptr;
    unsigned*   hot_ws    = nullptr;
    int*        hot_lut   = nullptr;
};

extern "C" R4dDraftShortlist* r4d_draft_shortlist_slot(int dev);

extern "C" int  r4d_set_draft_head_shortlist(int dev, const void* wq, const void* ws,
                                             int K, int full_N, int vocab_off,
                                             const int* hot_local, int n_hot);
extern "C" int  r4d_set_draft_head_shortlist_prebuilt(
    int dev, const void* orig_wq, const void* orig_ws,
    int K, int full_N, int vocab_off, bool global_ids,
    const void* host_wq, const void* host_ws, const int* hot_ids, int n_hot);
extern "C" void r4d_clear_draft_head_shortlist(int dev);

#endif // R4D_DRAFT_SHORTLIST_H
