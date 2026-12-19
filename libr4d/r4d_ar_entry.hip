/* r4d_ar_entry.hip -- libr4d all-reduce host shims and init/fini.
 * Shared host implementation lives in kernelcommon/rad_ar_entry.h. */

#include "r4d_args.h"
#include "r4d_ar_gather_admit.h"
#include "r4d.h"
#include "r4d_ar_shards.h"
#include "r4d_ar_links.h"
#include "r4d_chain.h"
#include "r4d_plugin.h"

#define RAD_AR_PFX      r4d
#define RAD_AR_UPFX     R4D
#define RAD_AR_TAG      "r4d"
#define RAD_AR_LINK_T   R4DArLink
#define RAD_AR_AR8SET_T R4DAr8Settings
#define RAD_AR_CFG_T    R4dArCfg
#define RAD_AR_EXTENDED 1

#include "rad_ar_entry.h"

extern "C" int r4d_rad_mistral5_ar_wide_write_read_norm(const RadArgs* a, RadStream s) {
    const ArInst* in = (const ArInst*)(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (in->world != 2) return RAD_E_SHAPE;
    if (in->dtype != 0) return RAD_E_DTYPE;
    if (!a || a->n_t < 10) return RAD_E_INVAL;

    const RadTensor* st   = r4d_opt(a, 0);
    const RadTensor* upd  = r4d_opt(a, 1);
    const RadTensor* upd2 = r4d_opt(a, 2);
    if (!st || !upd || upd->dtype != RAD_BF16) return RAD_E_INVAL;
    const int M = (int)upd->shape[0];
    const int n = (int)r4d_geti_or(a, "n", upd->shape[upd->rank - 1]);
    if (M < 1 || n < 128 || (n & 127)) return RAD_E_SHAPE;

    R4dArCfg cfgv{};
    r4d_cfg_ar(a, &cfgv);
    traffic_uncounted_rank();

    const bool contig_u = (upd->rank < 2 || upd->stride[upd->rank - 2] == n) &&
                          (!upd2 || upd2->rank < 2 || upd2->stride[upd2->rank - 2] == n) &&
                          (((uintptr_t)upd->data & 15u) == 0u) &&
                          (!upd2 || (((uintptr_t)upd2->data & 15u) == 0u));
    const long words16 = ((long)M * n) >> 3;
    if (!in->host && n == 3072 && M <= 64 && M <= in->max_blocks && words16 <= in->slot16 && contig_u) {
        return r4d_mistral5_ar_wwrn_p2p(a, s,
                                        in->peer_scratch[0], in->my_scratch,
                                        in->peer_flags[0], in->my_flags,
                                        in->my_seq, in->slot16,
                                        in->max_blocks, cfgv.drain);
    }

    // Fallback for M > 64 (prefill chunks) or host-mailbox AR:
    // 1) optional in-place upd += upd2, 2) exact 2-rank all_reduce(upd), 3) fused wide_write_read_norm.
    if (upd2) {
        const int rc_add = r4d_mistral5_add_inplace_bf16(upd, upd2, s);
        if (rc_add != RAD_OK) return rc_add;
    }
    RadParam ar_p[4];
    int n_arp = 0;
    ar_p[n_arp++] = RAD_INT("world_size", 2);
    ar_p[n_arp++] = RAD_INT("exact", 1);
    ar_p[n_arp++] = RAD_STR("dtype", "bf16");
    RadTensor ar_t[2] = { *upd, RadTensor{} };
    RadArgs ar_a = *a;
    ar_a.p = ar_p;
    ar_a.n_p = n_arp;
    ar_a.t = ar_t;
    ar_a.n_t = 1;
    const int rc_ar = r4d_rad_ar_oneshot_2rank_exact(&ar_a, s);
    if (rc_ar != RAD_OK && rc_ar != RAD_LINK_ENDED) return rc_ar;

    RadTensor ww_t[15];
    const int nt = a->n_t < 15 ? a->n_t : 15;
    for (int i = 0; i < nt; ++i) ww_t[i] = a->t[i];
    ww_t[2] = RadTensor{}; // upd2 already folded before all_reduce!
    RadParam ww_p[16];
    int n_wwp = 0;
    for (int i = 0; i < a->n_p && n_wwp < 16; ++i) {
        if (std::strcmp(a->p[i].key, "chain") == 0) continue; // unchained after fallback AR
        ww_p[n_wwp++] = a->p[i];
    }
    RadArgs ww_a = *a;
    ww_a.t = ww_t;
    ww_a.n_t = nt;
    ww_a.p = ww_p;
    ww_a.n_p = n_wwp;
    return r4d_rad_mistral5_wide_write_read_norm(&ww_a, s);
}
