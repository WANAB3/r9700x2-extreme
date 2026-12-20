/* mistral5.cpp -- Native Radiance architecture plugin for Mistral 5 Nano (NemoChonk-95B-A7B).
 *
 * Architecture:
 *   - 3-stream Wide Residual (dim=3072, n_stream=3, max_forget=0.1)
 *   - 40 hybrid trunk blocks parsed from `hybrid_layer_pattern` (72 sublayers):
 *       32 Gated DeltaProduct (GDP) blocks (h=24, d_k=128, d_v=64, r=3, conv_k=4)
 *        8 NoPE Sparse MQA + Lightning Indexer DSA blocks (h=16, kv=1, hd=256, topk=2048)
 *        4 Dense Clamped ReLU^2 FFN blocks (blocks 0, 1, 38, 39; ff=12288, clamp=16)
 *       28 Latent Shortcut MoE blocks (512 OCP MXFP4 experts, top-10 sigmoid+bias, scale=3.16,
 *                                      latent=768, ff_exp=4096, shared=4096, clamped ReLU^2)
 *   - 1 bundled MoE-MTP drafter block (`mtp_layers.0.*`, plain residual, MQA+DSA + Latent MoE)
 *
 * Weight formats (auto-detected per linear via LinearQ / decl_linear_bf16):
 *   - BF16 master trunk + OCP MXFP4 routed experts (baseline / CalibFull Hessian recording)
 *   - Hybrid i8a8h-g128 (or IQ8R-g256) trunk + lossless BF16x12 on sensitive layers + OCP MXFP4
 *   - Optional 2-bit DraftHeadQ2 (`mtp.draft_head.weight`) for ultra-fast MTP draft rounds
 */
#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include <arch/rad_calib_full.h>
#include <arch/rad_draft_head.h>
#include <arch/rad_block_mtp_q.h>
#include "chat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mistral5 {
using namespace rad::arch;
static constexpr int64_t kDraftTopR = 8;
static constexpr int64_t kDraftShortlistR = 32;

enum class FfnKind : uint8_t { None = 0, Dense = 1, Moe = 2 };

struct BlockSpec {
    bool    is_gdp   = false; // 'M' vs '*'
    FfnKind ffn      = FfnKind::None;
    int     sub_attn = 0;     // checkpoint layers.<sub_attn>.*
    int     sub_ffn  = 0;     // checkpoint layers.<sub_ffn>.* (sub_attn+1 for '-', sub_attn for 'E')
};

static bool parse_pattern(const char* pat, std::vector<BlockSpec>* out) {
    out->clear();
    if (!pat || !*pat) return false;
    int idx = 0;
    const int len = (int)std::strlen(pat);
    while (idx < len) {
        BlockSpec bs{};
        const char m = pat[idx];
        if (m != 'M' && m != '*') return false;
        bs.is_gdp = (m == 'M');
        bs.sub_attn = idx;
        ++idx;
        if (idx < len && (pat[idx] == '-' || pat[idx] == 'E')) {
            bs.ffn = (pat[idx] == '-') ? FfnKind::Dense : FfnKind::Moe;
            bs.sub_ffn = (pat[idx] == '-') ? idx : bs.sub_attn;
            ++idx;
        }
        out->push_back(bs);
    }
    return !out->empty();
}

static const char* relu_mode_for(const LinearQ& w2, int64_t i8_group) {
    if (w2.i8 && w2.i8_rot) return (i8_group == RAD_I8_GROUP_WIDE) ? "i8g256" : "i8g128";
    return "bf16";
}

/* ================================================================== GDP Block (M) */
struct GdpBlock {
    int        layer = 0;
    int64_t    h_local = 0;
    bool       fuse_q_o = false, skip_ar = false;
    rad_kvgroup kv_state = 0, kv_conv = 0;
    LinearQ    qkvz{}, wo{};
    rad_weight w_ab = 0, w_conv = 0, w_alog = 0, w_dtb = 0, w_onorm = 0;
    QuantAct   q_o{};
    rad_op     op_ab = 0, op_dec = 0, op_pf = 0, op_ar = 0;
    int        cs_in = -1, cs_o = -1;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int l, const char* ckpt,
                int64_t h_all, rad_kvgroup kvs, rad_kvgroup kvc,
                const ActQ& a_in, rad_buf b_qkvz, rad_buf b_ab, const ActQ& a_o, rad_buf b_out,
                CalibFull& calib, bool allow_skip_ar = false) {
        layer = l;
        kv_state = kvs;
        kv_conv = kvc;
        if (h_all % g.world) return RAD_E_UNSUPPORTED;
        h_local = h_all / g.world;
        const auto wg = grp_layer(l);
        const int sh = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int shc = g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE;

        const char* p_q = nm.ckpt("%s.attention.wq.weight", ckpt);
        const char* p_k = nm.ckpt("%s.attention.wk.weight", ckpt);
        const char* p_v = nm.ckpt("%s.attention.wv.weight", ckpt);
        const char* p_g = nm.ckpt("%s.attention.wo_gate.weight", ckpt);
        RAD_ARCH_TRY(qkvz.declare(b, nm, g, nm.f("blk.%d.gdp_qkvz", l),
                                  h_local * 768, g.n_embd, sh, wg,
                                  { p_q, p_k, p_v, p_g }, a_in, b_qkvz, g.max_tok,
                                  { h_local * 128, h_local * 384, h_local * 192, h_local * 64 }));

        const char* ab_nm = nm.f("blk.%d.gdp_ab.weight", l);
        RAD_ARCH_TRY(map_concat(b, ab_nm, {
            nm.ckpt("%s.attention.w_decay.weight", ckpt),
            nm.ckpt("%s.attention.w_beta.weight", ckpt),
        }, 0));
        w_ab = decl_w(b, ab_nm, RAD_BF16, { h_local * 4, g.n_embd },
                      RAD_ACCESS_PER_TOKEN, sh, wg, 0, { h_local, h_local * 3 });
        if (!w_ab) return RAD_E_INVAL;
        op_ab = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", h_local * 4),
                                        RAD_INT("K", g.n_embd), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(w_ab)),
                   { a_in.x }, { b_ab });
        if (!op_ab) return RAD_E_INVAL;

        const char* wc_nm = nm.f("blk.%d.gdp_conv1d.weight", l);
        RAD_ARCH_TRY(map_concat(b, wc_nm, {
            nm.ckpt("%s.attention.q_conv1d.weight", ckpt),
            nm.ckpt("%s.attention.k_conv1d.weight", ckpt),
            nm.ckpt("%s.attention.v_conv1d.weight", ckpt),
        }, 0));
        w_conv = decl_w(b, wc_nm, RAD_F32, { h_local * 704, 4 },
                        RAD_ACCESS_PER_TOKEN, sh, wg, 0,
                        { h_local * 128, h_local * 384, h_local * 192 });
        const char* al_nm = nm.f("blk.%d.gdp_a_log", l);
        const char* dt_nm = nm.f("blk.%d.gdp_dt_bias", l);
        const char* on_nm = nm.f("blk.%d.gdp_o_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, al_nm, nm.ckpt("%s.attention.decay.A_log", ckpt)));
        RAD_ARCH_TRY(map_copy(b, dt_nm, nm.ckpt("%s.attention.decay.dt_bias", ckpt)));
        RAD_ARCH_TRY(map_copy(b, on_nm, nm.ckpt("%s.attention.o_norm.weight", ckpt)));
        w_alog  = decl_w(b, al_nm, RAD_F32, { h_local },      RAD_ACCESS_PER_TOKEN, sh, wg);
        w_dtb   = decl_w(b, dt_nm, RAD_F32, { h_local },      RAD_ACCESS_PER_TOKEN, sh, wg);
        w_onorm = decl_w(b, on_nm, RAD_F32, { h_local * 64 }, RAD_ACCESS_PER_TOKEN, sh, wg);
        if (!w_conv || !w_alog || !w_dtb || !w_onorm) return RAD_E_INVAL;

        const char* wo_base = nm.f("blk.%d.gdp_wo", l);
        const char* wo_src  = nm.ckpt("%s.attention.wo.weight", ckpt);
        RAD_ARCH_TRY(wo.probe(b, nm, g, wo_base, { wo_src }));
        RadEncoding woe{};
        const bool wo_known = weight_enc(b, nm.f("%s.weight", wo_base), &woe);
        fuse_q_o = !calib.records(l) && wo_known && linear_is_w8h(woe) &&
                   a_o.q8_fed && a_o.q8_rot && (g.i8_group == 128) && ((h_local & 1) == 0);
        const int rot_p = fuse_q_o ? 1 : 0;

        const int64_t q_hi = std::min<int64_t>(g.max_tok, 14);
        op_dec = rw(b, RAD_OP(b, "mistral5_gdp_decode",
                              RAD_PARAMS(RAD_RANGE("q_len", 1, q_hi), RAD_INT("n_head", h_local),
                                         RAD_INT("head_k", 128), RAD_INT("head_v", 64),
                                         RAD_INT("r", 3), RAD_INT("conv_width", 4),
                                         RAD_F64("eps", g.eps), RAD_F64("l2_eps", 1e-6),
                                         RAD_INT("rot_i8", rot_p), RAD_INT("group", 128),
                                         RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(w_conv, w_alog, w_dtb, w_onorm)),
                    { b_qkvz, b_ab },
                    fuse_q_o ? std::initializer_list<rad_buf>{ a_o.x, a_o.cq(), a_o.cs() }
                             : std::initializer_list<rad_buf>{ a_o.x });
        op_pf  = rw(b, RAD_OP(b, "mistral5_gdp_prefill",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_head", h_local),
                                         RAD_INT("head_k", 128), RAD_INT("head_v", 64),
                                         RAD_INT("r", 3), RAD_INT("conv_width", 4),
                                         RAD_F64("eps", g.eps), RAD_F64("l2_eps", 1e-6),
                                         RAD_INT("rot_i8", rot_p), RAD_INT("group", 128),
                                         RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(w_conv, w_alog, w_dtb, w_onorm)),
                    { b_qkvz, b_ab },
                    fuse_q_o ? std::initializer_list<rad_buf>{ a_o.x, a_o.cq(), a_o.cs() }
                             : std::initializer_list<rad_buf>{ a_o.x });
        if (!op_dec || !op_pf) return RAD_E_INVAL;

        if (wo.probed_i8 && !fuse_q_o) RAD_ARCH_TRY(q_o.declare(b, g, a_o, h_local * 64));
        RAD_ARCH_TRY(wo.declare(b, nm, g, wo_base,
                                g.n_embd, h_local * 64, shc, wg,
                                { wo_src },
                                a_o, b_out, g.max_tok));
        skip_ar = allow_skip_ar && (g.world == 2);
        if (g.world > 1 && !skip_ar) {
            op_ar = decl_all_reduce(b, g, b_out);
            if (!op_ar) return RAD_E_INVAL;
        }
        if (calib.records(l)) {
            cs_in = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.gdp_in", l),
                                    nm.f("blk.%d.gdp_qkvz.weight", l),
                                    a_in.x, g.n_embd, g.n_embd));
            cs_o = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.gdp_o", l),
                                    nm.f("blk.%d.gdp_wo.weight", l),
                                    a_o.x, h_local * 64, h_all * 64));
        }
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, const ActQ& a_in, rad_buf b_qkvz,
              rad_buf b_ab, const ActQ& a_o, rad_buf b_out, CalibFull& calib) const {
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        if (cs_in >= 0) calib.tap(c, (size_t)cs_in, T);
        qkvz.step(c, a_in, b_qkvz, T);
        RAD_ISSUE_N(c, op_ab, T, brows(a_in.x, T), RAD_W(w_ab), brows(b_ab, T));

        const RadKVGroupBatch* st = kv_batch(batch, kv_state);
        const RadKVGroupBatch* cv = kv_batch(batch, kv_conv);
        const int32_t* st_idx = st ? st->state_index : nullptr;
        const int32_t* cv_idx = cv ? cv->state_index : nullptr;
        const int64_t  st_w   = st ? st->state_index_pitch : 1;

        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        const int32_t qd = batch->phase == RAD_PHASE_MIXED ? batch->max_q_len_decode : batch->max_q_len;
        const int64_t P = S - D;
        const int64_t PT = T - DT;

        if (D > 0) {
            const bool use_tree = (batch->spec_parent != nullptr &&
                               (batch->draft_pass == 0 || batch->draft_pass > 1));
            RAD_ISSUE_N(c, op_dec, std::max<int32_t>(1, qd),
                        brows(b_qkvz, DT), brows(b_ab, DT),
                        RAD_W(w_conv), RAD_W(w_alog), RAD_W(w_dtb), RAD_W(w_onorm),
                        kv_cache(kv_conv, layer), praw(cv_idx, RAD_I32, D),
                        kv_cache(kv_state, layer), praw2(st_idx, RAD_I32, D, st_w),
                        batch->num_accepted ? praw(batch->num_accepted, RAD_I32, D) : RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, D + 1),
                        use_tree ? praw(batch->spec_parent, RAD_I32, DT) : RAD_NONE,
                        brows(a_o.x, DT),
                        fuse_q_o ? brows(a_o.cq(), DT) : RAD_NONE,
                        fuse_q_o ? brows(a_o.cs(), DT) : RAD_NONE);
        }
        if (P > 0 && PT > 0) {
            RAD_ISSUE_N(c, op_pf, PT,
                        brows(b_qkvz, T), brows(b_ab, T),
                        RAD_W(w_conv), RAD_W(w_alog), RAD_W(w_dtb), RAD_W(w_onorm),
                        kv_cache(kv_conv, layer), praw(cv_idx ? cv_idx + D : nullptr, RAD_I32, P),
                        kv_cache(kv_state, layer), praw2(st_idx ? st_idx + D * st_w : nullptr, RAD_I32, P, st_w),
                        praw(batch->ctx_lens + D, RAD_I32, P),
                        praw(batch->cu_seqlens + D, RAD_I32, P + 1),
                        brows(a_o.x, T),
                        fuse_q_o ? brows(a_o.cq(), T) : RAD_NONE,
                        fuse_q_o ? brows(a_o.cs(), T) : RAD_NONE);
        }
        if (cs_o >= 0) calib.tap(c, (size_t)cs_o, T);
        if (wo.i8 && !fuse_q_o) q_o.step(c, T);
        wo.step(c, a_o, b_out, T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * wo.N, brows(b_out, T), RAD_NONE);
    }
};

/* ================================================================== NoPE Sparse MQA + DSA Block (*) */
struct MqaBlock {
    int        layer = 0;
    int64_t    h_local = 0, topk = 2048, bs = 16;
    bool       fuse_q_o = false, skip_ar = false, have_q_o = false;
    rad_kvgroup kv_attn = 0, kv_idx = 0, kv_idx_box = 0;
    LinearQ    q_proj{}, kv_proj{}, wo{};
    LinearQ    idx_wk{}, idx_wqb{};
    rad_weight w_knorm_w = 0, w_knorm_b = 0;
    rad_weight w_qnorm_w = 0, w_qnorm_b = 0;
    rad_weight w_idx_proj = 0;
    QuantAct   q_o{};
    rad_op     op_kv_store = 0, op_idx_store = 0;
    rad_op     op_idx_qnorm = 0, op_idx_wproj = 0, op_idx_topk = 0;
    rad_op     op_mqa = 0, op_attn_fast = 0, op_ar = 0;
    int        cs_in = -1, cs_o = -1;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int l, const char* ckpt,
                int64_t h_all, int64_t dsa_topk, double dsa_eps,
                rad_kvgroup kva, rad_kvgroup kvi, rad_kvgroup kvib,
                const ActQ& a_in, rad_buf b_q, rad_buf b_kv,
                rad_buf b_idx_k, rad_buf b_idx_qin, rad_buf b_idx_q, rad_buf b_idx_w,
                rad_buf b_sel, rad_buf b_nsel,
                const ActQ& a_o, rad_buf b_out, CalibFull& calib, bool allow_skip_ar = false) {
        layer = l;
        topk = dsa_topk;
        kv_attn = kva;
        kv_idx = kvi;
        kv_idx_box = kvib;
        if (h_all % g.world) return RAD_E_UNSUPPORTED;
        h_local = h_all / g.world;
        const auto wg = grp_layer(l);
        const int sh  = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int shc = g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE;

        RAD_ARCH_TRY(q_proj.declare(b, nm, g, nm.f("blk.%d.mqa_q", l),
                                    h_local * 256, g.n_embd, sh, wg,
                                    { nm.ckpt("%s.attention.wq.weight", ckpt) },
                                    a_in, b_q, g.max_tok));
        RAD_ARCH_TRY(kv_proj.declare(b, nm, g, nm.f("blk.%d.mqa_kv", l),
                                     512, g.n_embd, RAD_SHARD_NONE, wg,
                                     { nm.ckpt("%s.attention.wk.weight", ckpt),
                                       nm.ckpt("%s.attention.wv.weight", ckpt) },
                                     a_in, b_kv, g.max_tok, { 256, 256 }));

        op_kv_store = rw(b, RAD_OP(b, "mistral5_kv_store",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_head_kv", 1),
                                              RAD_INT("head_dim", 256), RAD_INT("block_size", bs),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                         { b_kv }, {});
        if (!op_kv_store) return RAD_E_INVAL;

        // Lightning Indexer
        RAD_ARCH_TRY(idx_wk.declare(b, nm, g, nm.f("blk.%d.idx_wk", l),
                                    128, g.n_embd, RAD_SHARD_NONE, wg,
                                    { nm.ckpt("%s.attention.indexer.wk.weight", ckpt) },
                                    a_in, b_idx_k, g.max_tok));
        const char* knw = nm.f("blk.%d.idx_knorm.weight", l);
        const char* knb = nm.f("blk.%d.idx_knorm.bias", l);
        const char* qnw = nm.f("blk.%d.idx_qnorm.weight", l);
        const char* qnb = nm.f("blk.%d.idx_qnorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, knw, nm.ckpt("%s.attention.indexer.k_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, knb, nm.ckpt("%s.attention.indexer.k_norm.bias", ckpt)));
        RAD_ARCH_TRY(map_copy(b, qnw, nm.ckpt("%s.attention.indexer.q_input_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, qnb, nm.ckpt("%s.attention.indexer.q_input_norm.bias", ckpt)));
        w_knorm_w = decl_w(b, knw, RAD_F32, { 128 },      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_knorm_b = decl_w(b, knb, RAD_F32, { 128 },      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_qnorm_w = decl_w(b, qnw, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_qnorm_b = decl_w(b, qnb, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_knorm_w || !w_knorm_b || !w_qnorm_w || !w_qnorm_b) return RAD_E_INVAL;

        const int hb = (kv_idx_box != 0 && bs == 16 && topk <= 2048) ? 1 : 0;
        op_idx_store = rw(b, RAD_OP(b, "mistral5_dsa_index_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("dim", 128),
                                               RAD_INT("block_size", bs), RAD_F64("eps", dsa_eps),
                                               RAD_INT("hier_box", hb), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(w_knorm_w, w_knorm_b)),
                          { b_idx_k }, {});
        op_idx_qnorm = rw(b, RAD_OP(b, "layernorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                               RAD_F64("eps", dsa_eps), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(w_qnorm_w, w_qnorm_b)),
                          { a_in.x }, { b_idx_qin });
        ActQ qin_act{}; qin_act.x = b_idx_qin;
        RAD_ARCH_TRY(idx_wqb.declare(b, nm, g, nm.f("blk.%d.idx_wqb", l),
                                     512, g.n_embd, RAD_SHARD_NONE, wg,
                                     { nm.ckpt("%s.attention.indexer.wq_b.weight", ckpt) },
                                     qin_act, b_idx_q, g.max_tok));
        const char* iwp = nm.f("blk.%d.idx_wproj.weight", l);
        RAD_ARCH_TRY(map_copy(b, iwp, nm.ckpt("%s.attention.indexer.weights_proj.weight", ckpt)));
        w_idx_proj = decl_w(b, iwp, RAD_BF16, { 4, g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        op_idx_wproj = rw(b, RAD_OP(b, "gemm_nt_f32",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", 4),
                                               RAD_INT("K", g.n_embd), RAD_STR("dtype", "bf16"),
                                               RAD_STR("w_dtype", "bf16")),
                                    RAD_WEIGHTS(w_idx_proj)),
                          { a_in.x }, { b_idx_w });
        op_idx_topk = rw(b, RAD_OP(b, "mistral5_dsa_score_topk",
                                   RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", 4),
                                              RAD_INT("dim", 128), RAD_INT("topk", topk),
                                              RAD_INT("block_size", bs), RAD_INT("max_ctx", g.max_ctx),
                                              RAD_INT("hier_box", hb), RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                         { b_idx_q, b_idx_w }, { b_sel, b_nsel });
        if (!op_idx_store || !op_idx_qnorm || !w_idx_proj || !op_idx_wproj || !op_idx_topk)
            return RAD_E_INVAL;

        const char* wo_base = nm.f("blk.%d.mqa_wo", l);
        const char* wo_src  = nm.ckpt("%s.attention.wo.weight", ckpt);
        RAD_ARCH_TRY(wo.probe(b, nm, g, wo_base, { wo_src }));
        RadEncoding woe{};
        const bool wo_known = weight_enc(b, nm.f("%s.weight", wo_base), &woe);
        fuse_q_o = !calib.records(l) && wo_known && linear_is_w8h(woe) &&
                   a_o.q8_fed && a_o.q8_rot && (g.i8_group == 128);
        const int rot_p = fuse_q_o ? 1 : 0;

        op_mqa = rw(b, RAD_OP(b, "mistral5_mqa_sparse_h256",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_head", h_local),
                                         RAD_INT("head_dim", 256), RAD_INT("block_size", bs),
                                         RAD_INT("topk", topk), RAD_F64("scale", 0.0625),
                                         RAD_INT("rot_i8", rot_p), RAD_INT("group", 128),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { b_q, b_sel, b_nsel },
                    fuse_q_o ? std::initializer_list<rad_buf>{ a_o.x, a_o.cq(), a_o.cs() }
                             : std::initializer_list<rad_buf>{ a_o.x });
        if (!op_mqa) return RAD_E_INVAL;

        // Fast WMMA prefill when H==8 (TP=2) and ctx <= 2048 (no tree)
        if (h_local == 8 && rad_op_declared(b, "attn_paged")) {
            op_attn_fast = rw(b, RAD_OP(b, "attn_paged",
                                        RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                                   RAD_INT("head_dim", 256), RAD_INT("gqa", 8),
                                                   RAD_INT("block_size", bs), RAD_INT("causal", 1),
                                                   RAD_INT("window", 0), RAD_STR("q_dtype", "bf16"),
                                                   RAD_STR("kv_dtype", "bf16"),
                                                   RAD_F64("scale", 0.0625), RAD_INT("n_head", 8),
                                                   RAD_INT("max_ctx", g.max_ctx),
                                                   RAD_INT("max_seqs", g.max_seqs)),
                                        RAD_NOWEIGHTS),
                              { b_q }, { a_o.x });
        }

        have_q_o = wo.probed_i8 && (!fuse_q_o || op_attn_fast != 0);
        if (have_q_o) RAD_ARCH_TRY(q_o.declare(b, g, a_o, h_local * 256));
        RAD_ARCH_TRY(wo.declare(b, nm, g, wo_base,
                                g.n_embd, h_local * 256, shc, wg,
                                { wo_src },
                                a_o, b_out, g.max_tok));
        skip_ar = allow_skip_ar && (g.world == 2);
        if (g.world > 1 && !skip_ar) {
            op_ar = decl_all_reduce(b, g, b_out);
            if (!op_ar) return RAD_E_INVAL;
        }
        if (calib.records(l)) {
            cs_in = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.mqa_in", l),
                                    nm.f("blk.%d.mqa_q.weight,blk.%d.mqa_kv.weight", l, l),
                                    a_in.x, g.n_embd, g.n_embd));
            cs_o = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.mqa_o", l),
                                    nm.f("blk.%d.mqa_wo.weight", l),
                                    a_o.x, h_local * 256, h_all * 256));
        }
        return RAD_OK;
    }

    // Store KV + Indexer K only (fast MTP history pass with no draft outputs)
    void store_kv_only(RadCtx* c, const RadBatch* batch, const ActQ& a_in,
                       rad_buf b_kv, rad_buf b_idx_k) const {
        const int64_t T = batch->n_tok;
        const RadKVGroupBatch* ka = kv_batch(batch, kv_attn);
        const RadKVGroupBatch* ki = kv_batch(batch, kv_idx);
        const RadKVGroupBatch* kib = kv_idx_box ? kv_batch(batch, kv_idx_box) : nullptr;
        kv_proj.step(c, a_in, b_kv, T);
        RAD_ISSUE_N(c, op_kv_store, T,
                    bcol(b_kv, 0, 256, T), bcol(b_kv, 256, 256, T),
                    praw(ka->slot_mapping, RAD_I32, T), kv_cache(kv_attn, layer));
        idx_wk.step(c, a_in, b_idx_k, T);
        RAD_ISSUE_N(c, op_idx_store, T,
                    brows(b_idx_k, T), RAD_W(w_knorm_w), RAD_W(w_knorm_b),
                    praw(ki->slot_mapping, RAD_I32, T), kv_cache(kv_idx, layer),
                    kib ? praw(kib->slot_mapping, RAD_I32, T) : RAD_NONE,
                    kib ? kv_cache(kv_idx_box, layer) : RAD_NONE);
    }

    void step(RadCtx* c, const RadBatch* batch, const ActQ& a_in,
              rad_buf b_q, rad_buf b_kv, rad_buf b_idx_k, rad_buf b_idx_qin,
              rad_buf b_idx_q, rad_buf b_idx_w, rad_buf b_sel, rad_buf b_nsel,
              const ActQ& a_o, rad_buf b_out, CalibFull& calib) const {
        const int64_t T = batch->n_tok;
        const int64_t S = batch->n_seq;
        if (cs_in >= 0) calib.tap(c, (size_t)cs_in, T);

        const RadKVGroupBatch* ka = kv_batch(batch, kv_attn);
        const RadKVGroupBatch* ki = kv_batch(batch, kv_idx);
        const RadKVGroupBatch* kib = kv_idx_box ? kv_batch(batch, kv_idx_box) : nullptr;
        int64_t max_used = (int64_t)batch->max_ctx_len + batch->max_q_len;
        if (ka && ka->seqused_h) {
            for (int64_t s = 0; s < S; ++s) max_used = std::max<int64_t>(max_used, ka->seqused_h[s]);
        } else if (max_used <= 0) {
            max_used = topk + 1;
        }
        const bool use_tree = (batch->spec_parent != nullptr &&
                               (batch->draft_pass == 0 || batch->draft_pass > 1));
        const bool sparse = (max_used > topk);
        bool used_fast = false;

        // Wavefront 1: issue all independent projections reading a_in concurrently!
        q_proj.step(c, a_in, b_q, T);
        kv_proj.step(c, a_in, b_kv, T);
        idx_wk.step(c, a_in, b_idx_k, T);
        if (sparse) {
            RAD_ISSUE_N(c, op_idx_qnorm, T, brows(a_in.x, T),
                        RAD_W(w_qnorm_w), RAD_W(w_qnorm_b), brows(b_idx_qin, T));
            RAD_ISSUE_N(c, op_idx_wproj, T, brows(a_in.x, T), RAD_W(w_idx_proj), brows(b_idx_w, T));
        }

        // Wavefront 2: concurrent KV + DSA index cache stores (+ idx_wqb when sparse)
        RAD_ISSUE_N(c, op_kv_store, T,
                    bcol(b_kv, 0, 256, T), bcol(b_kv, 256, 256, T),
                    praw(ka->slot_mapping, RAD_I32, T), kv_cache(kv_attn, layer));
        RAD_ISSUE_N(c, op_idx_store, T,
                    brows(b_idx_k, T), RAD_W(w_knorm_w), RAD_W(w_knorm_b),
                    praw(ki->slot_mapping, RAD_I32, T), kv_cache(kv_idx, layer),
                    kib ? praw(kib->slot_mapping, RAD_I32, T) : RAD_NONE,
                    kib ? kv_cache(kv_idx_box, layer) : RAD_NONE);

        if (!sparse && !use_tree && op_attn_fast && T > 32 && batch->max_q_len > 1) {
            used_fast = true;
            RAD_ISSUE_N(c, op_attn_fast, batch->max_q_len,
                        brows(b_q, T), kv_cache(kv_attn, layer),
                        praw2(ka->block_table, RAD_I32, S, ka->block_table_pitch),
                        praw(ka->seqused, RAD_I32, S),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        brows(a_o.x, T));
        } else if (!sparse) {
            RAD_ISSUE_N(c, op_mqa, T,
                        brows(b_q, T), kv_cache(kv_attn, layer),
                        praw2(ka->block_table, RAD_I32, S, ka->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        RAD_NONE, RAD_NONE,
                        use_tree ? praw(batch->spec_parent, RAD_I32, T) : RAD_NONE,
                        brows(a_o.x, T),
                        fuse_q_o ? brows(a_o.cq(), T) : RAD_NONE,
                        fuse_q_o ? brows(a_o.cs(), T) : RAD_NONE);
        } else {
            ActQ qin_act{}; qin_act.x = b_idx_qin;
            idx_wqb.step(c, qin_act, b_idx_q, T);
            RAD_ISSUE_N(c, op_idx_topk, T,
                        brows(b_idx_q, T), brows(b_idx_w, T), kv_cache(kv_idx, layer),
                        praw2(ki->block_table, RAD_I32, S, ki->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        use_tree ? praw(batch->spec_parent, RAD_I32, T) : RAD_NONE,
                        brows(b_sel, T), brows(b_nsel, T),
                        (ki && ki->seqused) ? praw(ki->seqused, RAD_I32, S) : RAD_NONE,
                        kib ? kv_cache(kv_idx_box, layer) : RAD_NONE,
                        kib ? praw2(kib->block_table, RAD_I32, S, kib->block_table_pitch) : RAD_NONE);
            RAD_ISSUE_N(c, op_mqa, T,
                        brows(b_q, T), kv_cache(kv_attn, layer),
                        praw2(ka->block_table, RAD_I32, S, ka->block_table_pitch),
                        praw(batch->positions, RAD_I32, T),
                        praw(batch->cu_seqlens, RAD_I32, S + 1),
                        brows(b_sel, T), brows(b_nsel, T),
                        use_tree ? praw(batch->spec_parent, RAD_I32, T) : RAD_NONE,
                        brows(a_o.x, T),
                        fuse_q_o ? brows(a_o.cq(), T) : RAD_NONE,
                        fuse_q_o ? brows(a_o.cs(), T) : RAD_NONE);
        }

        if (cs_o >= 0) calib.tap(c, (size_t)cs_o, T);
        if (wo.i8 && (!fuse_q_o || used_fast)) q_o.step(c, T);
        wo.step(c, a_o, b_out, T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * wo.N, brows(b_out, T), RAD_NONE);
    }
};

/* ================================================================== Dense Clamped ReLU^2 FFN (-) */
struct DenseFfnBlock {
    int     layer = 0;
    int64_t ff_local = 0;
    bool    skip_ar = false;
    LinearQ w1{}, w2{};
    rad_op  op_act = 0, op_ar = 0;
    int     cs_in = -1, cs_ff = -1;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int l, const char* ckpt,
                int64_t ff_all, double clamp,
                const ActQ& a_in, rad_buf b_up, const ActQ& a_ff, rad_buf b_out,
                CalibFull& calib, bool allow_skip_ar = false) {
        layer = l;
        if (ff_all % g.world) return RAD_E_UNSUPPORTED;
        ff_local = ff_all / g.world;
        const auto wg = grp_layer(l);
        const int sh  = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int shc = g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE;

        RAD_ARCH_TRY(w1.declare(b, nm, g, nm.f("blk.%d.ffn_w1", l),
                                ff_local, g.n_embd, sh, wg,
                                { nm.ckpt("%s.ffn.ffn.w1.weight", ckpt) },
                                a_in, b_up, g.max_tok));
        RAD_ARCH_TRY(w2.declare(b, nm, g, nm.f("blk.%d.ffn_w2", l),
                                g.n_embd, ff_local, shc, wg,
                                { nm.ckpt("%s.ffn.ffn.w2.weight", ckpt) },
                                a_ff, b_out, g.max_tok));
        const char* mode = relu_mode_for(w2, g.i8_group);
        const bool qout = (std::strcmp(mode, "bf16") != 0);
        op_act = rw(b, RAD_OP(b, "mistral5_relu_sqr_clamp",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", ff_local),
                                         RAD_F64("clamp", clamp), RAD_STR("out_mode", mode),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { b_up },
                    qout ? std::initializer_list<rad_buf>{ a_ff.x, a_ff.cq(), a_ff.cs() }
                         : std::initializer_list<rad_buf>{ a_ff.x });
        if (!op_act) return RAD_E_INVAL;
        skip_ar = allow_skip_ar && (g.world == 2);
        if (g.world > 1 && !skip_ar) {
            op_ar = decl_all_reduce(b, g, b_out);
            if (!op_ar) return RAD_E_INVAL;
        }
        if (calib.records(l)) {
            cs_in = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.ffn_in", l),
                                    nm.f("blk.%d.ffn_w1.weight", l),
                                    a_in.x, g.n_embd, g.n_embd));
            cs_ff = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.ffn_mid", l),
                                    nm.f("blk.%d.ffn_w2.weight", l),
                                    a_ff.x, ff_local, ff_all));
        }
        return RAD_OK;
    }

    void step(RadCtx* c, int64_t T, const ActQ& a_in, rad_buf b_up,
              const ActQ& a_ff, rad_buf b_out, CalibFull& calib) const {
        if (cs_in >= 0) calib.tap(c, (size_t)cs_in, T);
        w1.step(c, a_in, b_up, T);
        const bool qout = (w2.i8 && w2.i8_rot);
        RAD_ISSUE_N(c, op_act, T, brows(b_up, T),
                    (!qout || cs_ff >= 0) ? brows(a_ff.x, T) : RAD_NONE,
                    qout ? brows(a_ff.cq(), T) : RAD_NONE,
                    qout ? brows(a_ff.cs(), T) : RAD_NONE);
        if (cs_ff >= 0) calib.tap(c, (size_t)cs_ff, T);
        w2.step(c, a_ff, b_out, T);
        if (op_ar) RAD_ISSUE_N(c, op_ar, T * w2.N, brows(b_out, T), RAD_NONE);
    }
};

/* ================================================================== Latent Shortcut MoE Block (E) */
struct MoeWire {
    rad_buf r_bf16 = 0, r_logits = 0, ids = 0, ew = 0;
    rad_buf eoff = 0, ecnt = 0, sorted = 0, inv = 0;
    rad_buf lat_raw = 0, lat_q = 0, lat_s = 0;
    rad_buf e_up = 0, e_q = 0, e_s = 0, e_dn = 0;
    rad_buf lat_out = 0;
    ActQ    lat_norm{};
    rad_buf sh_up = 0;
    ActQ    sh_ff{};
    rad_buf sh_out = 0, up_out = 0;
};

struct MoeBlock {
    int        layer = 0;
    int64_t    n_exp = 512, topk = 10, latent = 768, ff_exp = 4096, ff_sh = 4096;
    int64_t    pass_rows = 512, topk_scatter_rows = 0;
    bool       router_x12 = false;
    bool       up_sharded = false;
    bool       rnorm_fused_i8 = false;
    bool       rnorm_fused_ar = false;
    bool       skip_ar_out = false;
    bool       fold_wwrn = false;
    int64_t    up_k_local = 768, up_k_off = 0;

    rad_weight w_router = 0, w_rbias = 0, w_rnorm = 0;
    std::vector<rad_weight> w_e1_even, w_e1_odd, ws_e1_even, ws_e1_odd;
    std::vector<rad_weight> w_e2_even, w_e2_odd, ws_e2_even, ws_e2_odd;
    LinearQ    lat_down{}, lat_up{}, sh_w1{}, sh_w2{};
    QuantAct   q_lat_norm{};
    rad_op     op_router = 0, op_rcast = 0, op_topk = 0, op_topk_scatter = 0;
    rad_op     op_lat_q = 0, op_scatter = 0, op_e1 = 0, op_eact = 0, op_e2 = 0, op_gather = 0;
    rad_op     op_ar_lat = 0, op_rnorm = 0;
    rad_op     op_sh_act = 0, op_add = 0, op_ar_out = 0;
    int        cs_sc = -1, cs_ffn = -1, cs_sh = -1, cs_ln = -1;

    int declare(RadBuilder* b, Names& nm, const Geom& g, int l, const char* ckpt,
                int64_t n_experts, int64_t top_k, int64_t lat_dim, int64_t ff_exp_all,
                int64_t ff_sh_all, double route_scale, double clamp, int64_t moe_pass_rows,
                const ActQ& a_ffn, const ActQ& a_sc, const MoeWire& mw, rad_buf b_out,
                CalibFull& calib, bool allow_skip_ar_out = false, bool allow_wwrn_fold = false) {
        layer = l;
        n_exp = n_experts;
        topk = top_k;
        latent = lat_dim;
        pass_rows = moe_pass_rows;
        if (ff_exp_all % g.world || ff_sh_all % g.world) return RAD_E_UNSUPPORTED;
        ff_exp = ff_exp_all / g.world;
        ff_sh  = ff_sh_all / g.world;
        const auto wg = grp_layer(l);
        const int sh  = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int shc = g.world > 1 ? RAD_SHARD_COL : RAD_SHARD_NONE;

        // 1. Latent down projection + per-32 UE8M0 MXFP8 quantisation (independent of router, keeps router+scatter adjacent!)
        RAD_ARCH_TRY(lat_down.declare(b, nm, g, nm.f("blk.%d.moe_lat_down", l),
                                      latent, g.n_embd, RAD_SHARD_NONE, wg,
                                      { nm.ckpt("%s.routed_expert_down_proj.weight", ckpt) },
                                      a_sc, mw.lat_raw, g.max_tok));
        op_lat_q = rw(b, RAD_OP(b, "quant_act_fp8",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", latent),
                                           RAD_INT("group", 32), RAD_INT("ue8m0", 1),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { mw.lat_raw }, { mw.lat_q, mw.lat_s });
        if (!op_lat_q) return RAD_E_INVAL;

        // 2. Router + Top-K (+ fused single-WG chained router_sigmoid_topk_scatter for M*top_k <= 1024!)
        const char* r_nm = nm.f("blk.%d.moe_router.weight", l);
        const char* rb_nm = nm.f("blk.%d.moe_router_bias", l);
        RAD_ARCH_TRY(map_copy(b, r_nm, nm.ckpt("%s.gate.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, rb_nm, nm.ckpt("%s.router_biases", ckpt)));
        LinearBF16 rl = decl_linear_bf16(b, g, r_nm, { n_exp, g.n_embd }, RAD_SHARD_NONE, wg);
        w_router = rl.w;
        router_x12 = (std::strcmp(rl.dtype, "bf16x12") == 0);
        w_rbias = decl_w(b, rb_nm, RAD_F32, { n_exp }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_router || !w_rbias) return RAD_E_INVAL;
        if (router_x12) {
            op_router = rw(b, RAD_OP(b, "gemm_nt",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", n_exp),
                                                RAD_INT("K", g.n_embd), RAD_STR("dtype", "bf16x12")),
                                     RAD_WEIGHTS(w_router)),
                           { a_sc.x }, { mw.r_bf16 });
            op_rcast  = cast_op(b, g.max_tok, n_exp, "bf16", "f32", mw.r_bf16, mw.r_logits);
        } else {
            op_router = rw(b, RAD_OP(b, "gemm_nt_f32",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", n_exp),
                                                RAD_INT("K", g.n_embd), RAD_STR("dtype", "bf16"),
                                                RAD_STR("w_dtype", "bf16")),
                                     RAD_WEIGHTS(w_router)),
                           { a_sc.x }, { mw.r_logits });
        }
        op_topk = rw(b, RAD_OP(b, "router_scored_topk",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_expert", n_exp),
                                          RAD_INT("top_k", topk), RAD_INT("norm", 1),
                                          RAD_F64("route_scale", route_scale),
                                          RAD_STR("score", "sigmoid"), RAD_STR("dtype", "f32")),
                               RAD_WEIGHTS(w_rbias)),
                     { mw.r_logits }, { mw.ids, mw.ew });
        if (!op_router || (router_x12 && !op_rcast) || !op_topk) return RAD_E_INVAL;

        topk_scatter_rows = (!calib.on && n_exp <= 512 && rad_op_declared(b, "router_sigmoid_topk_scatter"))
                                ? std::min<int64_t>(pass_rows, 1024 / topk)
                                : 0;
        if (topk_scatter_rows >= 1) {
            op_topk_scatter = rw(b, RAD_OP(b, "router_sigmoid_topk_scatter",
                                           RAD_PARAMS(RAD_RANGE("M", 1, topk_scatter_rows),
                                                      RAD_INT("n_expert", n_exp),
                                                      RAD_INT("top_k", topk),
                                                      RAD_INT("norm", 1),
                                                      RAD_F64("route_scale", route_scale),
                                                      RAD_STR("dtype", "f32"),
                                                      RAD_INT("expert_base", 0)),
                                           RAD_WEIGHTS(w_rbias)),
                                 { mw.r_logits },
                                 { mw.ids, mw.ew, mw.sorted, mw.eoff, mw.ecnt, mw.inv });
            if (!op_topk_scatter) topk_scatter_rows = 0;
        }

        // 3. Scatter + OCP MXFP4 routed experts (TP-sharded equally across ranks for 0% imbalance!)
        op_scatter = rw(b, RAD_OP(b, "moe_scatter_inv",
                                  RAD_PARAMS(RAD_RANGE("M", 1, pass_rows), RAD_INT("n_expert", n_exp),
                                             RAD_INT("top_k", topk), RAD_INT("expert_base", 0)),
                                  RAD_NOWEIGHTS),
                        { mw.ids }, { mw.sorted, mw.eoff, mw.ecnt, mw.inv });
        if (!op_scatter) return RAD_E_INVAL;

        const int64_t half_e = n_exp / 2;
        w_e1_even.resize(half_e); w_e1_odd.resize(half_e);
        ws_e1_even.resize(half_e); ws_e1_odd.resize(half_e);
        w_e2_even.resize(half_e); w_e2_odd.resize(half_e);
        ws_e2_even.resize(half_e); ws_e2_odd.resize(half_e);

        // Name maps first for all 512 experts
        for (int64_t e = 0; e < n_exp; ++e) {
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.moe_e1.%lld.weight", l, (long long)e),
                                  nm.ckpt("%s.experts.%lld.w1.weight", ckpt, (long long)e)));
            RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.moe_e2.%lld.weight", l, (long long)e),
                                  nm.ckpt("%s.experts.%lld.w2.weight", ckpt, (long long)e)));
        }
        // Consecutive handle runs per parity table (required by RAD_WTAB!)
        for (int q = 0; q < 2; ++q) {
            auto& tv = (q == 0) ? w_e1_even : w_e1_odd;
            for (int64_t j = 0; j < half_e; ++j) {
                const int64_t e = j * 2 + q;
                tv[j] = decl_view(b, nm.f("blk.%d.moe_e1.%lld.weight", l, (long long)e),
                                  nullptr, "codes", RAD_FP4E2M1, { ff_exp, latent },
                                  RAD_ACCESS_CONDITIONAL, sh, grp_expert_slot(l, (int)e, 0));
                if (!tv[j]) return RAD_E_INVAL;
            }
        }
        for (int q = 0; q < 2; ++q) {
            auto& tv = (q == 0) ? ws_e1_even : ws_e1_odd;
            for (int64_t j = 0; j < half_e; ++j) {
                const int64_t e = j * 2 + q;
                tv[j] = decl_view(b, nm.f("blk.%d.moe_e1.%lld.scale", l, (long long)e),
                                  nm.f("blk.%d.moe_e1.%lld.weight", l, (long long)e),
                                  "scale", RAD_E8M0, { ff_exp, latent / 32 },
                                  RAD_ACCESS_CONDITIONAL, sh, grp_expert_slot(l, (int)e, 0));
                if (!tv[j]) return RAD_E_INVAL;
            }
        }
        for (int q = 0; q < 2; ++q) {
            auto& tv = (q == 0) ? w_e2_even : w_e2_odd;
            for (int64_t j = 0; j < half_e; ++j) {
                const int64_t e = j * 2 + q;
                tv[j] = decl_view(b, nm.f("blk.%d.moe_e2.%lld.weight", l, (long long)e),
                                  nullptr, "codes", RAD_FP4E2M1, { latent, ff_exp },
                                  RAD_ACCESS_CONDITIONAL, shc, grp_expert_slot(l, (int)e, 1));
                if (!tv[j]) return RAD_E_INVAL;
            }
        }
        for (int q = 0; q < 2; ++q) {
            auto& tv = (q == 0) ? ws_e2_even : ws_e2_odd;
            for (int64_t j = 0; j < half_e; ++j) {
                const int64_t e = j * 2 + q;
                tv[j] = decl_view(b, nm.f("blk.%d.moe_e2.%lld.scale", l, (long long)e),
                                  nm.f("blk.%d.moe_e2.%lld.weight", l, (long long)e),
                                  "scale", RAD_E8M0, { latent, ff_exp / 32 },
                                  RAD_ACCESS_CONDITIONAL, shc, grp_expert_slot(l, (int)e, 1));
                if (!tv[j]) return RAD_E_INVAL;
            }
        }

        std::vector<rad_weight> wt1, wt2;
        wt1.reserve((size_t)(2 * n_exp));
        wt2.reserve((size_t)(2 * n_exp));
        wt1.insert(wt1.end(), w_e1_even.begin(), w_e1_even.end());
        wt1.insert(wt1.end(), ws_e1_even.begin(), ws_e1_even.end());
        wt1.insert(wt1.end(), w_e1_odd.begin(), w_e1_odd.end());
        wt1.insert(wt1.end(), ws_e1_odd.begin(), ws_e1_odd.end());
        wt2.insert(wt2.end(), w_e2_even.begin(), w_e2_even.end());
        wt2.insert(wt2.end(), ws_e2_even.begin(), ws_e2_even.end());
        wt2.insert(wt2.end(), w_e2_odd.begin(), w_e2_odd.end());
        wt2.insert(wt2.end(), ws_e2_odd.begin(), ws_e2_odd.end());

        op_e1 = rw(b, rad_decl_op(b, "moe_gemm_q",
                                  RAD_PARAMS(RAD_RANGE("M", 1, pass_rows), RAD_INT("N", ff_exp),
                                             RAD_INT("K", latent), RAD_INT("n_expert", n_exp),
                                             RAD_INT("top_k", topk), RAD_INT("group", 128),
                                             RAD_INT("a_group", 32), RAD_INT("parts", 1),
                                             RAD_STR("a_order", "token"), RAD_STR("dtype", "mxfp4a8")),
                                  wt1.data(), (int)wt1.size()),
                   { mw.lat_q, mw.lat_s, mw.sorted, mw.eoff }, { mw.e_up });
        op_eact = rw(b, RAD_OP(b, "mistral5_relu_sqr_clamp",
                               RAD_PARAMS(RAD_RANGE("M", 1, pass_rows * topk), RAD_INT("n", ff_exp),
                                          RAD_F64("clamp", clamp), RAD_STR("out_mode", "mxfp8"),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { mw.e_up }, { mw.e_q, mw.e_s });
        op_e2 = rw(b, rad_decl_op(b, "moe_gemm_q",
                                  RAD_PARAMS(RAD_RANGE("M", 1, pass_rows), RAD_INT("N", latent),
                                             RAD_INT("K", ff_exp), RAD_INT("n_expert", n_exp),
                                             RAD_INT("top_k", topk), RAD_INT("group", 128),
                                             RAD_INT("a_group", 32), RAD_INT("parts", 1),
                                             RAD_STR("a_order", "sorted"), RAD_STR("dtype", "mxfp4a8")),
                                  wt2.data(), (int)wt2.size()),
                   { mw.e_q, mw.e_s, mw.sorted, mw.eoff }, { mw.e_dn });
        op_gather = rw(b, RAD_OP(b, "moe_gather_inv",
                                 RAD_PARAMS(RAD_RANGE("M", 1, pass_rows), RAD_INT("n", latent),
                                            RAD_INT("top_k", topk), RAD_STR("dtype", "bf16"),
                                            RAD_STR("act", "none")),
                                 RAD_NOWEIGHTS),
                       { mw.e_dn, mw.inv, mw.ew }, { mw.lat_out });
        if (!op_e1 || !op_eact || !op_e2 || !op_gather) return RAD_E_INVAL;

        // Probe lat_up early so op_ar_lat + op_rnorm + q_lat_norm can fuse into 1 kernel!
        const char* up_base = nm.f("blk.%d.moe_lat_up", l);
        const char* up_src  = nm.ckpt("%s.routed_expert_up_proj.weight", ckpt);
        RAD_ARCH_TRY(lat_up.probe(b, nm, g, up_base, { up_src }));
        RadEncoding upe{};
        const bool up_known = weight_enc(b, nm.f("%s.weight", up_base), &upe);
        const bool up_x12 = up_known && rad_enc_is(&upe, "bf16x12");
        const bool up_w8h = up_known && linear_is_w8h(upe) && mw.lat_norm.q8_fed && mw.lat_norm.q8_rot;
        const int64_t qgrp = g.i8_group ? g.i8_group : 128;

        const char* rn_nm = nm.f("blk.%d.moe_routed_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, rn_nm, nm.ckpt("%s.routed_expert_norm.weight", ckpt)));
        w_rnorm = decl_w(b, rn_nm, RAD_F32, { latent }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_rnorm) return RAD_E_INVAL;

        const bool want_calib_ln = calib.records(l);
        if (!want_calib_ln && up_w8h && g.world == 2 && rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")) {
            rnorm_fused_i8 = true;
            rnorm_fused_ar = true;
            op_rnorm = RAD_OP(b, "ar_rmsnorm_had_quant_i8g",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", latent),
                                         RAD_F64("eps", g.eps), RAD_INT("group", qgrp),
                                         RAD_INT("world_size", g.world),
                                         RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                              RAD_WEIGHTS(w_rnorm));
            if (!op_rnorm) return RAD_E_INVAL;
            rad_buf rd[1] = { mw.lat_out };
            rad_buf wr[4] = { mw.lat_norm.cq(), mw.lat_norm.cs(), mw.lat_norm.x, mw.lat_out };
            RAD_ARCH_TRY(rad_op_reads(b, op_rnorm, rd, 1));
            RAD_ARCH_TRY(rad_op_writes(b, op_rnorm, wr, 4));
        } else if (!want_calib_ln && up_w8h && g.world == 1 && rad_op_declared(b, "rmsnorm_had_quant_i8g")) {
            rnorm_fused_i8 = true;
            rnorm_fused_ar = false;
            op_rnorm = rw(b, RAD_OP(b, "rmsnorm_had_quant_i8g",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", latent),
                                               RAD_F64("eps", g.eps), RAD_INT("group", qgrp),
                                               RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                    RAD_WEIGHTS(w_rnorm)),
                          { mw.lat_out }, { mw.lat_norm.cq(), mw.lat_norm.cs(), mw.lat_norm.x });
            if (!op_rnorm) return RAD_E_INVAL;
        } else {
            if (g.world > 1) {
                op_ar_lat = decl_all_reduce(b, g, mw.lat_out, latent, g.max_tok, "bf16");
                if (!op_ar_lat) return RAD_E_INVAL;
            }
            op_rnorm = rw(b, RAD_OP(b, "rmsnorm",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", latent),
                                               RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                                               RAD_F64("wadd", 0.0)),
                                    RAD_WEIGHTS(w_rnorm)),
                          { mw.lat_out }, { mw.lat_norm.x });
            if (!op_rnorm) return RAD_E_INVAL;
        }

        // 4. Shared expert (clamped ReLU^2, TP-sharded)
        RAD_ARCH_TRY(sh_w1.declare(b, nm, g, nm.f("blk.%d.moe_sh_w1", l),
                                   ff_sh, g.n_embd, sh, wg,
                                   { nm.ckpt("%s.shared_experts.w1.weight", ckpt) },
                                   a_ffn, mw.sh_up, g.max_tok));
        RAD_ARCH_TRY(sh_w2.declare(b, nm, g, nm.f("blk.%d.moe_sh_w2", l),
                                   g.n_embd, ff_sh, shc, wg,
                                   { nm.ckpt("%s.shared_experts.w2.weight", ckpt) },
                                   mw.sh_ff, mw.sh_out, g.max_tok));
        const char* smode = relu_mode_for(sh_w2, g.i8_group);
        const bool sqout = (std::strcmp(smode, "bf16") != 0);
        op_sh_act = rw(b, RAD_OP(b, "mistral5_relu_sqr_clamp",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", ff_sh),
                                            RAD_F64("clamp", clamp), RAD_STR("out_mode", smode),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { mw.sh_up },
                       sqout ? std::initializer_list<rad_buf>{ mw.sh_ff.x, mw.sh_ff.cq(), mw.sh_ff.cs() }
                             : std::initializer_list<rad_buf>{ mw.sh_ff.x });
        if (!op_sh_act) return RAD_E_INVAL;

        // 5. Latent up projection (col-sharded when 768/world divides quant group and encoding supports pitched A -> merges AR with shared!)
        up_sharded = (g.world > 1) && !up_x12 && (latent % g.world == 0) &&
                     ((latent / g.world) % qgrp == 0);
        up_k_local = up_sharded ? (latent / g.world) : latent;
        up_k_off   = up_sharded ? ((int64_t)g.rank * up_k_local) : 0;
        if (up_sharded) {
            lat_up.a_col_off = up_k_off;
            lat_up.a_full_k  = latent;
        }
        RAD_ARCH_TRY(lat_up.declare(b, nm, g, up_base,
                                    g.n_embd, up_k_local, up_sharded ? RAD_SHARD_COL : RAD_SHARD_NONE, wg,
                                    { up_src }, mw.lat_norm, mw.up_out, g.max_tok));
        if (lat_up.i8 && !rnorm_fused_i8) RAD_ARCH_TRY(q_lat_norm.declare(b, g, mw.lat_norm, latent));

        fold_wwrn = allow_wwrn_fold && (g.world == 1 || (g.world == 2 && up_sharded));
        if (!fold_wwrn) {
            op_add = rw(b, RAD_OP(b, "add",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { mw.sh_out, mw.up_out }, { b_out });
            if (!op_add) return RAD_E_INVAL;
        }
        skip_ar_out = fold_wwrn ||
                      (allow_skip_ar_out && up_sharded && (g.world == 2) && rad_op_declared(b, "ar_rmsnorm"));
        if (g.world > 1 && !skip_ar_out) {
            op_ar_out = decl_all_reduce(b, g, up_sharded ? b_out : mw.sh_out);
            if (!op_ar_out) return RAD_E_INVAL;
        }

        if (calib.records(l)) {
            cs_sc = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.moe_sc", l),
                                    nm.f("blk.%d.moe_lat_down.weight", l),
                                    a_sc.x, g.n_embd, g.n_embd));
            cs_ffn = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.moe_ffn_in", l),
                                    nm.f("blk.%d.moe_sh_w1.weight", l),
                                    a_ffn.x, g.n_embd, g.n_embd));
            cs_sh = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.moe_sh_mid", l),
                                    nm.f("blk.%d.moe_sh_w2.weight", l),
                                    mw.sh_ff.x, ff_sh, ff_sh_all));
            cs_ln = (int)calib.sites.size();
            RAD_ARCH_TRY(calib.site(b, g, l, nm.f("blk.%d.moe_lat_norm", l),
                                    nm.f("blk.%d.moe_lat_up.weight", l),
                                    mw.lat_norm.x, latent, latent));
        }
        return RAD_OK;
    }

    void step(RadCtx* c, int64_t T, const ActQ& a_ffn, const ActQ& a_sc,
              const MoeWire& mw, rad_buf b_out, CalibFull& calib) const {
        const bool has_calib = (cs_sc >= 0 || cs_ffn >= 0 || cs_sh >= 0 || cs_ln >= 0);
        const bool fused_rs = (op_topk_scatter != 0 && T <= topk_scatter_rows);
        const bool sqout = (sh_w2.i8 && sh_w2.i8_rot);
        const int64_t half_e = n_exp / 2;

        if (!has_calib && !router_x12) {
            // Level-synchronous wavefront schedule: overlaps independent branches on idle CUs
            // and erases 5 AQL barrier stalls per MoE layer (140 trunk barriers + 5 MTP barriers)!
            // Wavefront 1: lat_down (768x3072) || op_router (512x3072) || sh_w1 (2048x3072)
            lat_down.step(c, a_sc, mw.lat_raw, T);
            RAD_ISSUE_N(c, op_router, T, brows(a_sc.x, T), RAD_W(w_router), brows(mw.r_logits, T));
            sh_w1.step(c, a_ffn, mw.sh_up, T);

            // Wavefront 2: op_lat_q || op_topk_scatter (or op_topk) || op_sh_act
            RAD_ISSUE_N(c, op_lat_q, T, brows(mw.lat_raw, T), brows(mw.lat_q, T), brows(mw.lat_s, T));
            if (fused_rs) {
                RAD_ISSUE_N(c, op_topk_scatter, T, brows(mw.r_logits, T), RAD_W(w_rbias),
                            brows(mw.ids, T), brows(mw.ew, T),
                            brows(mw.sorted, T * topk), brows(mw.eoff, n_exp + 1),
                            brows(mw.ecnt, n_exp), RAD_NONE, brows(mw.inv, T * topk));
            } else {
                RAD_ISSUE_N(c, op_topk, T, brows(mw.r_logits, T), RAD_W(w_rbias),
                            brows(mw.ids, T), brows(mw.ew, T));
            }
            RAD_ISSUE_N(c, op_sh_act, T, brows(mw.sh_up, T),
                        !sqout ? brows(mw.sh_ff.x, T) : RAD_NONE,
                        sqout ? brows(mw.sh_ff.cq(), T) : RAD_NONE,
                        sqout ? brows(mw.sh_ff.cs(), T) : RAD_NONE);

            // Wavefront 3+: sh_w2 overlaps with routed experts (op_scatter/op_e1)!
            sh_w2.step(c, mw.sh_ff, mw.sh_out, T);
            for (int64_t r0 = 0; r0 < T; r0 += pass_rows) {
                const int64_t nr = std::min(pass_rows, T - r0);
                const int64_t nslot = nr * topk;
                if (!fused_rs) {
                    RAD_ISSUE_N(c, op_scatter, nr,
                                brow_slice(mw.ids, r0, nr, topk),
                                brows(mw.sorted, nslot), brows(mw.eoff, n_exp + 1),
                                brows(mw.ecnt, n_exp), brows(mw.inv, nslot));
                }
                RAD_ISSUE_N(c, op_e1, nr,
                            brow_slice(mw.lat_q, r0, nr, latent),
                            brow_slice(mw.lat_s, r0, nr, latent / 32),
                            RAD_WTAB(w_e1_even[0], (int)half_e), RAD_WTAB(ws_e1_even[0], (int)half_e),
                            brows(mw.sorted, nslot), brows(mw.eoff, n_exp + 1),
                            RAD_WTAB(w_e1_odd[0], (int)half_e), RAD_WTAB(ws_e1_odd[0], (int)half_e),
                            brows(mw.e_up, nslot), RAD_NONE);
                RAD_ISSUE_N(c, op_eact, nslot,
                            brows(mw.e_up, nslot), RAD_NONE,
                            brows(mw.e_q, nslot), brows(mw.e_s, nslot));
                RAD_ISSUE_N(c, op_e2, nr,
                            brows(mw.e_q, nslot), brows(mw.e_s, nslot),
                            RAD_WTAB(w_e2_even[0], (int)half_e), RAD_WTAB(ws_e2_even[0], (int)half_e),
                            brows(mw.sorted, nslot), brows(mw.eoff, n_exp + 1),
                            RAD_WTAB(w_e2_odd[0], (int)half_e), RAD_WTAB(ws_e2_odd[0], (int)half_e),
                            brows(mw.e_dn, nslot), RAD_NONE);
                RAD_ISSUE_N(c, op_gather, nr,
                            brows(mw.e_dn, nslot), brow_slice(mw.ew, r0, nr, topk),
                            brows(mw.inv, nslot), RAD_NONE, RAD_NONE,
                            brow_slice(mw.lat_out, r0, nr, latent));
            }
            if (rnorm_fused_i8) {
                RAD_ISSUE_N(c, op_rnorm, T, brows(mw.lat_out, T), RAD_NONE, RAD_W(w_rnorm),
                            brows(mw.lat_norm.cq(), T), brows(mw.lat_norm.cs(), T), RAD_NONE);
            } else {
                if (op_ar_lat) RAD_ISSUE_N(c, op_ar_lat, T * latent, brows(mw.lat_out, T), RAD_NONE);
                RAD_ISSUE_N(c, op_rnorm, T, brows(mw.lat_out, T), RAD_W(w_rnorm), brows(mw.lat_norm.x, T));
            }
            if (lat_up.i8 && !rnorm_fused_i8) q_lat_norm.step(c, T);
            lat_up.step(c, mw.lat_norm, mw.up_out, T);
        } else {
            if (cs_sc >= 0) calib.tap(c, (size_t)cs_sc, T);
            lat_down.step(c, a_sc, mw.lat_raw, T);
            RAD_ISSUE_N(c, op_lat_q, T, brows(mw.lat_raw, T), brows(mw.lat_q, T), brows(mw.lat_s, T));

            if (router_x12) {
                RAD_ISSUE_N(c, op_router, T, brows(a_sc.x, T), RAD_W(w_router), brows(mw.r_bf16, T));
                RAD_ISSUE_N(c, op_rcast, T, brows(mw.r_bf16, T), brows(mw.r_logits, T));
            } else {
                RAD_ISSUE_N(c, op_router, T, brows(a_sc.x, T), RAD_W(w_router), brows(mw.r_logits, T));
            }
            if (fused_rs) {
                RAD_ISSUE_N(c, op_topk_scatter, T, brows(mw.r_logits, T), RAD_W(w_rbias),
                            brows(mw.ids, T), brows(mw.ew, T),
                            brows(mw.sorted, T * topk), brows(mw.eoff, n_exp + 1),
                            brows(mw.ecnt, n_exp), RAD_NONE, brows(mw.inv, T * topk));
            } else {
                RAD_ISSUE_N(c, op_topk, T, brows(mw.r_logits, T), RAD_W(w_rbias),
                            brows(mw.ids, T), brows(mw.ew, T));
            }

            for (int64_t r0 = 0; r0 < T; r0 += pass_rows) {
                const int64_t nr = std::min(pass_rows, T - r0);
                const int64_t nslot = nr * topk;
                if (!fused_rs) {
                    RAD_ISSUE_N(c, op_scatter, nr,
                                brow_slice(mw.ids, r0, nr, topk),
                                brows(mw.sorted, nslot), brows(mw.eoff, n_exp + 1),
                                brows(mw.ecnt, n_exp), brows(mw.inv, nslot));
                }
                RAD_ISSUE_N(c, op_e1, nr,
                            brow_slice(mw.lat_q, r0, nr, latent),
                            brow_slice(mw.lat_s, r0, nr, latent / 32),
                            RAD_WTAB(w_e1_even[0], (int)half_e), RAD_WTAB(ws_e1_even[0], (int)half_e),
                            brows(mw.sorted, nslot), brows(mw.eoff, n_exp + 1),
                            RAD_WTAB(w_e1_odd[0], (int)half_e), RAD_WTAB(ws_e1_odd[0], (int)half_e),
                            brows(mw.e_up, nslot), RAD_NONE);
                RAD_ISSUE_N(c, op_eact, nslot,
                            brows(mw.e_up, nslot), RAD_NONE,
                            brows(mw.e_q, nslot), brows(mw.e_s, nslot));
                RAD_ISSUE_N(c, op_e2, nr,
                            brows(mw.e_q, nslot), brows(mw.e_s, nslot),
                            RAD_WTAB(w_e2_even[0], (int)half_e), RAD_WTAB(ws_e2_even[0], (int)half_e),
                            brows(mw.sorted, nslot), brows(mw.eoff, n_exp + 1),
                            RAD_WTAB(w_e2_odd[0], (int)half_e), RAD_WTAB(ws_e2_odd[0], (int)half_e),
                            brows(mw.e_dn, nslot), RAD_NONE);
                RAD_ISSUE_N(c, op_gather, nr,
                            brows(mw.e_dn, nslot), brow_slice(mw.ew, r0, nr, topk),
                            brows(mw.inv, nslot), RAD_NONE, RAD_NONE,
                            brow_slice(mw.lat_out, r0, nr, latent));
            }
            if (rnorm_fused_i8) {
                RAD_ISSUE_N(c, op_rnorm, T, brows(mw.lat_out, T), RAD_NONE, RAD_W(w_rnorm),
                            brows(mw.lat_norm.cq(), T), brows(mw.lat_norm.cs(), T), RAD_NONE);
            } else {
                if (op_ar_lat) RAD_ISSUE_N(c, op_ar_lat, T * latent, brows(mw.lat_out, T), RAD_NONE);
                RAD_ISSUE_N(c, op_rnorm, T, brows(mw.lat_out, T), RAD_W(w_rnorm), brows(mw.lat_norm.x, T));
            }

            if (cs_ffn >= 0) calib.tap(c, (size_t)cs_ffn, T);
            sh_w1.step(c, a_ffn, mw.sh_up, T);
            RAD_ISSUE_N(c, op_sh_act, T, brows(mw.sh_up, T),
                        (!sqout || cs_sh >= 0) ? brows(mw.sh_ff.x, T) : RAD_NONE,
                        sqout ? brows(mw.sh_ff.cq(), T) : RAD_NONE,
                        sqout ? brows(mw.sh_ff.cs(), T) : RAD_NONE);
            if (cs_sh >= 0) calib.tap(c, (size_t)cs_sh, T);
            sh_w2.step(c, mw.sh_ff, mw.sh_out, T);

            if (cs_ln >= 0) calib.tap(c, (size_t)cs_ln, T);
            if (lat_up.i8 && !rnorm_fused_i8) q_lat_norm.step(c, T);
            lat_up.step(c, mw.lat_norm, mw.up_out, T);
        }

        if (!fold_wwrn) {
            if (up_sharded) {
                RAD_ISSUE_N(c, op_add, T, brows(mw.sh_out, T), brows(mw.up_out, T), brows(b_out, T));
                if (op_ar_out) RAD_ISSUE_N(c, op_ar_out, T * lat_up.N, brows(b_out, T), RAD_NONE);
            } else {
                if (op_ar_out) RAD_ISSUE_N(c, op_ar_out, T * sh_w2.N, brows(mw.sh_out, T), RAD_NONE);
                RAD_ISSUE_N(c, op_add, T, brows(mw.sh_out, T), brows(mw.up_out, T), brows(b_out, T));
            }
        }
    }
};

/* ================================================================== Fused Wide Write + Read + Norm */
struct WwrnOp {
    rad_op     op = 0;
    int        dual = 0;
    int        rot  = 0;
    rad_buf    u1 = 0, u2 = 0;
    rad_weight w_write = 0, w_ret = 0;
    rad_weight w_r1 = 0, w_n1 = 0, w_r2 = 0, w_n2 = 0;
    rad_buf    o1_x = 0, o1_q = 0, o1_s = 0;
    rad_buf    o2_x = 0, o2_q = 0, o2_s = 0;

    int declare(RadBuilder* b, int64_t T, int64_t n, int world, bool do_ar,
                double max_forget, double eps, int64_t grp_i8, rad_buf b_streams) {
        const char* op_nm = (do_ar && world == 2)
                                ? "mistral5_ar_wide_write_read_norm"
                                : "mistral5_wide_write_read_norm";
        std::vector<rad_weight> ws = { w_write, w_ret, w_r1, w_n1 };
        if (dual) { ws.push_back(w_r2); ws.push_back(w_n2); }
        if (do_ar && world == 2) {
            op = rad_decl_op(b, op_nm,
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", n),
                                        RAD_INT("world_size", world), RAD_INT("n_stream", 3),
                                        RAD_F64("max_forget", max_forget), RAD_F64("eps", eps),
                                        RAD_INT("dual", dual), RAD_INT("rot_i8", rot),
                                        RAD_INT("group", grp_i8), RAD_STR("dtype", "bf16")),
                             ws.data(), (int)ws.size());
        } else {
            op = rad_decl_op(b, op_nm,
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", n),
                                        RAD_INT("n_stream", 3),
                                        RAD_F64("max_forget", max_forget), RAD_F64("eps", eps),
                                        RAD_INT("dual", dual), RAD_INT("rot_i8", rot),
                                        RAD_INT("group", grp_i8), RAD_STR("dtype", "bf16")),
                             ws.data(), (int)ws.size());
        }
        if (!op) return RAD_E_INVAL;
        std::vector<rad_buf> rds = { b_streams, u1 };
        if (u2) rds.push_back(u2);
        std::vector<rad_buf> wrs = { b_streams, u1, o1_x };
        if (rot)  { wrs.push_back(o1_q); wrs.push_back(o1_s); }
        if (dual) {
            wrs.push_back(o2_x);
            if (rot) { wrs.push_back(o2_q); wrs.push_back(o2_s); }
        }
        RAD_ARCH_TRY(rad_op_reads(b, op, rds.data(), (int)rds.size()));
        RAD_ARCH_TRY(rad_op_writes(b, op, wrs.data(), (int)wrs.size()));
        return RAD_OK;
    }

    void step(RadCtx* c, int64_t T, rad_buf b_streams) const {
        RAD_ISSUE_N(c, op, T,
                    brows(b_streams, T),
                    brows(u1, T),
                    u2 ? brows(u2, T) : RAD_NONE,
                    RAD_W(w_write), RAD_W(w_ret),
                    RAD_W(w_r1), RAD_W(w_n1),
                    dual ? RAD_W(w_r2) : RAD_NONE,
                    dual ? RAD_W(w_n2) : RAD_NONE,
                    brows(o1_x, T),
                    rot ? brows(o1_q, T) : RAD_NONE,
                    rot ? brows(o1_s, T) : RAD_NONE,
                    dual ? brows(o2_x, T) : RAD_NONE,
                    (dual && rot) ? brows(o2_q, T) : RAD_NONE,
                    (dual && rot) ? brows(o2_s, T) : RAD_NONE);
    }
};

/* ================================================================== Trunk Layer */
struct TrunkLayer {
    BlockSpec spec{};
    rad_weight w_attn_r = 0, w_attn_n = 0, w_attn_w = 0, w_attn_ret = 0;
    rad_weight w_sc_r = 0, w_sc_n = 0;
    rad_weight w_ffn_r = 0, w_ffn_n = 0, w_ffn_w = 0, w_ffn_ret = 0;
    rad_op     op_read_attn = 0, op_write_attn = 0;
    rad_op     op_read_ffn = 0, op_write_ffn = 0;
    WwrnOp     wwrn_attn{}, wwrn_ffn{};
    GdpBlock      gdp{};
    MqaBlock      mqa{};
    DenseFfnBlock dense{};
    MoeBlock      moe{};
};

/* ================================================================== Bundled MoE-MTP Drafter */
struct MtpDrafter {
    int        layer = 0;
    bool       q2 = false, coupled = false, fuse_eh_q = false, fuse_ar_fnorm = false;
    rad_weight w_enorm = 0, w_hnorm = 0, w_anorm = 0, w_fnorm = 0, w_scnorm = 0, w_outnorm = 0;
    LinearQ    eh_proj{};
    QuantAct   q_eh{};
    MqaBlock   mqa{};
    MoeBlock   moe{};
    DraftHeadQ2 dhead{};
    rad_op     op_gather = 0, op_embed = 0, op_embed_ar = 0;
    rad_op     op_enorm = 0, op_hnorm = 0, op_anorm = 0, op_fnorm = 0, op_scnorm = 0;
    rad_op     op_mqa_ar = 0, op_ar_fnorm = 0;
    rad_op     op_add1 = 0, op_add2 = 0, op_outnorm = 0, op_ar_outnorm = 0, op_ar_outnorm_x = 0;
    rad_op     op_dsel_res = 0, op_dsel_x = 0, op_dback_res = 0, op_dback_x = 0;
    rad_op     op_tree_carry = 0, op_tree_carry_back = 0;
    rad_op     op_logits = 0, op_lcast = 0;
    bool       logits_x12 = false;
    rad_buf    couple_draws = 0, couple_state = 0;
    rad_op     op_couple[RAD_MTP_COUPLE_MAX_ROUNDS] = {};
};

/* ================================================================== Top-level Model */
struct Model {
    Names  nm{};
    Geom   g{};
    int64_t n_layers = 40;
    int64_t n_head = 16, head_dim = 256;
    int64_t gdp_h = 24, dsa_topk = 2048;
    int64_t n_exp = 512, topk = 10, latent = 768, ff_dense = 12288, ff_exp = 4096, ff_sh = 4096;
    double  route_scale = 3.16, relu_clamp = 16.0, dsa_eps = 1e-6, max_forget = 0.1;
    bool    rot_i8 = false;
    bool    embed_rep = false;
    bool    fuse_wwrn = false;
    bool    lm_x12 = false, lm_i8 = false;
    bool    have_mtp = false;

    std::vector<TrunkLayer> layers;
    rad_kvgroup kv_attn = 0, kv_idx = 0, kv_idx_box = 0, kv_gdp_state = 0, kv_gdp_conv = 0;

    rad_weight w_tok = 0, w_lm = 0, w_lm_s = 0, w_final_r = 0, w_final_n = 0;
    rad_op     op_embed = 0, op_embed_ar = 0, op_init_streams = 0;
    rad_op     op_final_read = 0, op_gather = 0, op_logits = 0, op_lcast = 0;

    // Shared trunk buffers
    rad_buf b_emb = 0, b_streams = 0, b_upd = 0;
    ActQ    a_in{}, a_sc{}, a_gdp_o{}, a_mqa_o{}, a_dense_ff{};
    rad_buf b_gdp_qkvz = 0, b_gdp_ab = 0;
    rad_buf b_mqa_q = 0, b_mqa_kv = 0;
    rad_buf b_idx_k = 0, b_idx_qin = 0, b_idx_q = 0, b_idx_w = 0, b_sel = 0, b_nsel = 0;
    rad_buf b_dense_up = 0;
    MoeWire mw{};
    rad_buf b_final = 0, b_logit_in = 0, b_logits_bf16 = 0, b_logits = 0;

    // MTP buffers
    MtpDrafter mtp{};
    rad_buf b_mtp_h = 0, b_mtp_e = 0, b_mtp_x = 0, b_mtp_res = 0, b_mtp_tmp = 0;
    ActQ    a_mtp_c{};
    rad_buf b_mtp_dq = 0, b_mtp_ds = 0, b_mtp_dsum = 0, b_mtp_dlog = 0;
    rad_buf b_mtp_sidx = 0, b_mtp_sval = 0;
    rad_buf b_mtp_dpair = 0, b_mtp_dgath = 0, b_mtp_didx = 0, b_mtp_dval = 0;

    CalibFull calib{};
};

static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

/* ================================================================== declare() */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    auto mp = std::make_unique<Model>();
    Model& m = *mp;
    Names& nm = m.nm;
    Geom&  g  = m.g;

    const char* pat = meta_text_gets(meta, "hybrid_layer_pattern", nullptr);
    std::vector<BlockSpec> specs;
    if (!parse_pattern(pat, &specs)) {
        fprintf(stderr, "radiance: mistral5: invalid or missing hybrid_layer_pattern\n");
        return RAD_E_INVAL;
    }

    m.n_layers    = (int64_t)specs.size();
    m.n_head      = meta_text_geti(meta, "num_attention_heads", 16);
    m.head_dim    = meta_text_geti(meta, "head_dim", 256);
    m.gdp_h       = meta_text_geti(meta, "gdp_num_qk_heads", 24);
    m.dsa_topk    = meta_text_geti(meta, "dsa_topk", 2048);
    m.n_exp       = meta_text_geti(meta, "num_local_experts", 512);
    m.topk        = meta_text_geti(meta, "num_experts_per_tok", 10);
    m.latent      = meta_text_geti(meta, "moe_latent_size", 768);
    m.ff_dense    = meta_text_geti(meta, "intermediate_size", 12288);
    m.ff_exp      = meta_text_geti(meta, "moe_intermediate_size", 4096);
    m.ff_sh       = m.ff_exp;
    m.route_scale = meta_text_getf(meta, "routed_scaling_factor", 3.16);
    m.relu_clamp  = meta_text_getf(meta, "relu_clamp_scale", 16.0);
    m.dsa_eps     = meta_text_getf(meta, "dsa_norm_eps", 1e-6);
    m.max_forget  = meta_text_getf(meta, "wide_residual_max_forget", 0.1);

    g.n_layer       = m.n_layers;
    g.n_embd        = meta_text_geti(meta, "hidden_size", 3072);
    g.n_head_all    = m.n_head;
    g.n_head_kv_all = 1;
    g.head_dim      = m.head_dim;
    g.n_ff_all      = m.ff_dense;
    g.n_vocab_all   = meta_text_geti(meta, "vocab_size", 262144);
    g.eps           = (float)meta_text_getf(meta, "rms_norm_eps", 1e-5);
    g.world         = ctx->world_size > 0 ? ctx->world_size : 1;
    g.rank          = ctx->rank;
    g.max_tok       = ctx->max_tok > 0 ? ctx->max_tok : 2048;
    g.max_ctx       = ctx->max_ctx > 0 ? ctx->max_ctx : 32768;
    g.max_seqs      = ctx->max_seqs > 0 ? ctx->max_seqs : 8;
    g.max_spec      = ctx->max_spec > 0 ? ctx->max_spec : 0;
    g.kv_resident   = ctx->kv_resident_blocks;
    g.kv_host_tokens = ctx->kv_host_tokens;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.dtype         = "bf16";
    g.act_dtype     = RAD_BF16;
    g.wire_exact    = !ctx->tp_wire_lossy;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;

    if (m.n_head % g.world || m.gdp_h % g.world || m.ff_dense % g.world ||
        m.ff_exp % g.world || g.n_vocab_all % g.world) {
        fprintf(stderr, "radiance: mistral5: world_size %d does not divide model dims\n", g.world);
        return RAD_E_UNSUPPORTED;
    }
    g.n_head    = m.n_head / g.world;
    g.n_head_kv = 1;
    g.n_ff      = m.ff_dense / g.world;
    g.n_vocab   = shard_extent(g.n_vocab_all, g.world, g.rank);
    g.vocab_off = shard_begin(g.n_vocab_all, g.world, g.rank);

    // Auto-detect trunk quantization format by probing block 4's GDP qkvz (middle layer, always quantised in i8a8h/IQ8R!)
    {
        int probe_l = std::min<int>(4, (int)m.n_layers - 1);
        for (int i = 0; i < (int)m.n_layers; ++i) {
            if (specs[i].is_gdp && specs[i].ffn == FfnKind::Moe) { probe_l = i; break; }
        }
        const char* ck = nm.ckpt("layers.%d", specs[probe_l].sub_attn);
        LinearQ probe_lin{};
        RAD_ARCH_TRY(probe_lin.probe(b, nm, g, nm.f("blk.%d.gdp_qkvz", probe_l), {
            nm.ckpt("%s.attention.wq.weight", ck), nm.ckpt("%s.attention.wk.weight", ck),
            nm.ckpt("%s.attention.wv.weight", ck), nm.ckpt("%s.attention.wo_gate.weight", ck),
        }));
        if (probe_lin.probed_i8) {
            g.i8_group = probe_lin.probed_g8;
            g.w_bf16 = false;
            m.rot_i8 = true;
        } else {
            g.i8_group = 0;
            g.w_bf16 = true;
            m.rot_i8 = false;
        }
    }

    // 1. Declare KV groups
    {
        RadKVGroupDecl ka{};
        ka.kind = RAD_KV_FULL; ka.dtype = RAD_BF16;
        ka.n_head_kv = 1; ka.head_dim = 256;
        m.kv_attn = rad_decl_kv_group(b, nm.f("kv_attn"), &ka);

        RadKVGroupDecl ki{};
        ki.kind = RAD_KV_FULL; ki.dtype = RAD_BF16;
        ki.n_head_kv = 1; ki.head_dim = 64; // 2*64 = 128 bf16 per token!
        m.kv_idx = rad_decl_kv_group(b, nm.f("kv_idx"), &ki);

        RadKVGroupDecl kib{};
        kib.kind = RAD_KV_FULL; kib.dtype = RAD_BF16;
        kib.n_head_kv = 1; kib.head_dim = 8; // 16 * (2*8) = 256 bf16/page: [page_mid[128], page_rad[128]]!
        m.kv_idx_box = rad_decl_kv_group(b, nm.f("kv_idx_box"), &kib);

        RadKVGroupDecl ks{};
        ks.kind = RAD_KV_LINEAR; ks.dtype = RAD_F32;
        ks.n_head_kv = m.gdp_h / g.world;
        ks.state_dim[0] = 64; ks.state_dim[1] = 128;
        m.kv_gdp_state = rad_decl_kv_group(b, nm.f("kv_gdp_state"), &ks);

        RadKVGroupDecl kc{};
        kc.kind = RAD_KV_CONV; kc.dtype = RAD_BF16;
        kc.n_head_kv = m.gdp_h / g.world; kc.head_dim = 704; kc.conv_width = 4;
        m.kv_gdp_conv = rad_decl_kv_group(b, nm.f("kv_gdp_conv"), &kc);

        if (!m.kv_attn || !m.kv_idx || !m.kv_idx_box || !m.kv_gdp_state || !m.kv_gdp_conv) return RAD_E_INVAL;
        if (g.world > 1) {
            RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_attn));
            RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_idx));
            RAD_ARCH_TRY(rad_kv_group_replicated(b, m.kv_idx_box));
        }
    }

    // 2. Calibration setup (when --calib-dir is passed on BF16 master container)
    if (ctx->calib_dir && *ctx->calib_dir) {
        const int64_t clo = ctx->calib_layer_hi ? ctx->calib_layer_lo : 0;
        const int64_t chi = ctx->calib_layer_hi ? std::min<int64_t>(ctx->calib_layer_hi, m.n_layers) : m.n_layers;
        int64_t widest = std::max<int64_t>({ g.n_embd, m.ff_sh, m.n_head * 256 });
        for (int64_t l = clo; l < chi; ++l) {
            if (specs[(size_t)l].ffn == FfnKind::Dense)
                widest = std::max<int64_t>(widest, m.ff_dense);
        }
        RAD_ARCH_TRY(m.calib.begin(b, nm, g, ctx, m.n_layers, widest, widest));
    }

    // 3. Shared activation buffers
    const int64_t T = g.max_tok;
    const int64_t h_gdp_loc = m.gdp_h / g.world;
    const int64_t h_mqa_loc = g.n_head;
    const int64_t ff_d_loc  = m.ff_dense / g.world;
    const int64_t ff_e_loc  = m.ff_exp / g.world;
    const int64_t ff_s_loc  = m.ff_sh / g.world;
    const int64_t moe_pass  = std::min<int64_t>(T, m.rot_i8 ? 8192 : 512);
    const int64_t slots     = moe_pass * m.topk;

    auto decl_actq = [&](ActQ& a, const char* name, int64_t width) -> int {
        a.x = decl_b(b, nm.f("%s.x", name), RAD_BF16, { T, width });
        if (!a.x) return RAD_E_INVAL;
        if (m.rot_i8) {
            a.g8 = g.i8_group;
            a.q8 = decl_b(b, nm.f("%s.q8", name), RAD_I8, { T, width });
            a.s8 = decl_b(b, nm.f("%s.s8", name), RAD_F32, { T, width / g.i8_group });
            a.q8_fed = true;
            a.q8_rot = true;
            if (!a.q8 || !a.s8) return RAD_E_INVAL;
        }
        return RAD_OK;
    };

    m.b_emb     = decl_b(b, nm.f("emb"),     RAD_BF16, { T, g.n_embd });
    m.b_streams = decl_b(b, nm.f("streams"), RAD_BF16, { T, 3, g.n_embd });
    m.b_upd     = decl_b(b, nm.f("upd"),     RAD_BF16, { T, g.n_embd });
    RAD_ARCH_TRY(decl_actq(m.a_in,       "act_in",   g.n_embd));
    RAD_ARCH_TRY(decl_actq(m.a_sc,       "act_sc",   g.n_embd));
    RAD_ARCH_TRY(decl_actq(m.a_gdp_o,    "gdp_o",    h_gdp_loc * 64));
    RAD_ARCH_TRY(decl_actq(m.a_mqa_o,    "mqa_o",    h_mqa_loc * 256));
    RAD_ARCH_TRY(decl_actq(m.a_dense_ff, "dense_ff", ff_d_loc));

    m.b_gdp_qkvz = decl_b(b, nm.f("gdp_qkvz"), RAD_BF16, { T, h_gdp_loc * 768 });
    m.b_gdp_ab   = decl_b(b, nm.f("gdp_ab"),   RAD_BF16, { T, h_gdp_loc * 4 });
    m.b_mqa_q    = decl_b(b, nm.f("mqa_q"),    RAD_BF16, { T, h_mqa_loc * 256 });
    m.b_mqa_kv   = decl_b(b, nm.f("mqa_kv"),   RAD_BF16, { T, 512 });
    m.b_idx_k    = decl_b(b, nm.f("idx_k"),    RAD_BF16, { T, 128 });
    m.b_idx_qin  = decl_b(b, nm.f("idx_qin"),  RAD_BF16, { T, g.n_embd });
    m.b_idx_q    = decl_b(b, nm.f("idx_q"),    RAD_BF16, { T, 512 });
    m.b_idx_w    = decl_b(b, nm.f("idx_w"),    RAD_F32,  { T, 4 });
    m.b_sel      = decl_b(b, nm.f("dsa_sel"),  RAD_I32,  { T, m.dsa_topk });
    m.b_nsel     = decl_b(b, nm.f("dsa_nsel"), RAD_I32,  { T });
    m.b_dense_up = decl_b(b, nm.f("dense_up"), RAD_BF16, { T, ff_d_loc });

    m.mw.r_bf16   = decl_b(b, nm.f("moe_rbf16"),  RAD_BF16,   { T, m.n_exp });
    m.mw.r_logits = decl_b(b, nm.f("moe_rlog"),   RAD_F32,    { T, m.n_exp });
    m.mw.ids      = decl_b(b, nm.f("moe_ids"),    RAD_I32,    { T, m.topk });
    m.mw.ew       = decl_b(b, nm.f("moe_ew"),     RAD_F32,    { T, m.topk });
    m.mw.eoff     = decl_b(b, nm.f("moe_eoff"),   RAD_I32,    { m.n_exp + 1 });
    m.mw.ecnt     = decl_b(b, nm.f("moe_ecnt"),   RAD_I32,    { m.n_exp });
    m.mw.sorted   = decl_b(b, nm.f("moe_sorted"), RAD_I32,    { slots });
    m.mw.inv      = decl_b(b, nm.f("moe_inv"),    RAD_I32,    { slots });
    m.mw.lat_raw  = decl_b(b, nm.f("moe_lraw"),   RAD_BF16,   { T, m.latent });
    m.mw.lat_q    = decl_b(b, nm.f("moe_lq"),     RAD_F8E4M3, { T, m.latent });
    m.mw.lat_s    = decl_b(b, nm.f("moe_ls"),     RAD_F32,    { T, m.latent / 32 });
    m.mw.e_up     = decl_b(b, nm.f("moe_eup"),    RAD_BF16,   { slots, ff_e_loc });
    m.mw.e_q      = decl_b(b, nm.f("moe_eq"),     RAD_F8E4M3, { slots, ff_e_loc });
    m.mw.e_s      = decl_b(b, nm.f("moe_es"),     RAD_F32,    { slots, ff_e_loc / 32 });
    m.mw.e_dn     = decl_b(b, nm.f("moe_edn"),    RAD_BF16,   { slots, m.latent });
    m.mw.lat_out  = decl_b(b, nm.f("moe_lout"),   RAD_BF16,   { T, m.latent });
    RAD_ARCH_TRY(decl_actq(m.mw.lat_norm, "moe_lnorm", m.latent));
    m.mw.sh_up    = decl_b(b, nm.f("moe_shup"),   RAD_BF16,   { T, ff_s_loc });
    RAD_ARCH_TRY(decl_actq(m.mw.sh_ff, "moe_shff", ff_s_loc));
    m.mw.sh_out   = decl_b(b, nm.f("moe_shout"),  RAD_BF16,   { T, g.n_embd });
    m.mw.up_out   = decl_b(b, nm.f("moe_upout"),  RAD_BF16,   { T, g.n_embd });

    m.b_final       = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, g.n_embd }, RAD_BUF_PERSIST);
    m.b_logit_in    = decl_b(b, nm.f("logit_in"),     RAD_BF16, { g.max_logit_rows, g.n_embd });
    m.b_logits_bf16 = decl_b(b, nm.f("logits_bf16"),  RAD_BF16, { g.max_logit_rows, g.n_vocab });
    m.b_logits      = decl_b(b, nm.f("logits"),       RAD_F32,  { g.max_logit_rows, g.n_vocab });
    if (!m.b_final || !m.b_logit_in || !m.b_logits_bf16 || !m.b_logits) return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    // 4. Embedding + stream broadcast (replicated across TP ranks by default to eliminate op_embed_ar on trunk + MTP)
    RAD_ARCH_TRY(map_copy(b, "token_embd.weight", "tok_embeddings.weight"));
    const char* sh_emb_env = std::getenv("RADIANCE_M5_SHARD_EMBED");
    m.embed_rep = (g.world > 1) && (!sh_emb_env || !*sh_emb_env || std::strcmp(sh_emb_env, "0") == 0);
    const int64_t tok_vocab = m.embed_rep ? g.n_vocab_all : g.n_vocab;
    const int64_t tok_off   = m.embed_rep ? 0 : g.vocab_off;
    m.w_tok = decl_w(b, "token_embd.weight", RAD_BF16, { tok_vocab, g.n_embd },
                     RAD_ACCESS_VOCAB, (!m.embed_rep && g.world > 1) ? RAD_SHARD_ROW : RAD_SHARD_NONE, grp_model());
    if (!m.w_tok) return RAD_E_INVAL;
    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", tok_vocab),
                                         RAD_INT("vocab_offset", tok_off),
                                         RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_emb });
    if (g.world > 1 && !m.embed_rep) m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_emb, g.n_embd, T, "bf16");
    m.op_init_streams = rw(b, RAD_OP(b, "mistral5_wide_write",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                RAD_INT("n_stream", 3), RAD_INT("init", 1),
                                                RAD_F64("max_forget", m.max_forget),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { m.b_emb }, { m.b_streams });
    if (!m.op_embed || (g.world > 1 && !m.embed_rep && !m.op_embed_ar) || !m.op_init_streams) return RAD_E_INVAL;

    // 5. All 40 Trunk Layers + Final Readout Weights
    m.layers.resize((size_t)m.n_layers);
    const int64_t grp_i8 = m.rot_i8 ? g.i8_group : 128;
    const int rot = m.rot_i8 ? 1 : 0;
    const char* no_wwrn_env = std::getenv("RADIANCE_M5_NO_WWRN");
    const bool allow_wwrn = !no_wwrn_env || !*no_wwrn_env || std::strcmp(no_wwrn_env, "0") == 0;
    m.fuse_wwrn = allow_wwrn && !m.calib.on &&
                  ((g.world == 1 && rad_op_declared(b, "mistral5_wide_write_read_norm")) ||
                   (g.world == 2 && rad_op_declared(b, "mistral5_ar_wide_write_read_norm") &&
                    rad_op_declared(b, "mistral5_wide_write_read_norm")));

    // Pre-declare all trunk wide-residual connection/norm weights + final readout weights
    // so fused transition ops at layer l can directly bind layer (l+1)'s reader weights.
    for (int l = 0; l < (int)m.n_layers; ++l) {
        TrunkLayer& L = m.layers[(size_t)l];
        L.spec = specs[(size_t)l];
        const auto wg = grp_layer(l);
        const char* ck_a = nm.ckpt("layers.%d", L.spec.sub_attn);
        const char* ck_f = nm.ckpt("layers.%d", L.spec.sub_ffn);

        const char* ar_nm = nm.f("blk.%d.attn_read", l);
        const char* an_nm = nm.f("blk.%d.attn_norm.weight", l);
        const char* aw_nm = nm.f("blk.%d.attn_write", l);
        const char* ad_nm = nm.f("blk.%d.attn_ret", l);
        RAD_ARCH_TRY(map_copy(b, ar_nm, nm.ckpt("%s.attention_connection.reader.read_logit", ck_a)));
        RAD_ARCH_TRY(map_copy(b, an_nm, nm.ckpt("%s.attention_norm.weight", ck_a)));
        RAD_ARCH_TRY(map_copy(b, aw_nm, nm.ckpt("%s.attention_connection.writer.write_logit", ck_a)));
        RAD_ARCH_TRY(map_copy(b, ad_nm, nm.ckpt("%s.attention_connection.writer.discount.retention_logit", ck_a)));
        L.w_attn_r   = decl_w(b, ar_nm, RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        L.w_attn_n   = decl_w(b, an_nm, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        L.w_attn_w   = decl_w(b, aw_nm, RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        L.w_attn_ret = decl_w(b, ad_nm, RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!L.w_attn_r || !L.w_attn_n || !L.w_attn_w || !L.w_attn_ret) return RAD_E_INVAL;

        if (L.spec.ffn == FfnKind::Moe) {
            const char* sr_nm = nm.f("blk.%d.sc_read", l);
            const char* sn_nm = nm.f("blk.%d.sc_norm.weight", l);
            RAD_ARCH_TRY(map_copy(b, sr_nm, nm.ckpt("%s.shortcut_moe_reader.read_logit", ck_f)));
            RAD_ARCH_TRY(map_copy(b, sn_nm, nm.ckpt("%s.shortcut_moe_pre_norm.weight", ck_f)));
            L.w_sc_r = decl_w(b, sr_nm, RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            L.w_sc_n = decl_w(b, sn_nm, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            if (!L.w_sc_r || !L.w_sc_n) return RAD_E_INVAL;
        }
        if (L.spec.ffn != FfnKind::None) {
            const char* fr_nm = nm.f("blk.%d.ffn_read", l);
            const char* fn_nm = nm.f("blk.%d.ffn_norm.weight", l);
            const char* fw_nm = nm.f("blk.%d.ffn_write", l);
            const char* fd_nm = nm.f("blk.%d.ffn_ret", l);
            RAD_ARCH_TRY(map_copy(b, fr_nm, nm.ckpt("%s.ffn_connection.reader.read_logit", ck_f)));
            RAD_ARCH_TRY(map_copy(b, fn_nm, nm.ckpt("%s.ffn_norm.weight", ck_f)));
            RAD_ARCH_TRY(map_copy(b, fw_nm, nm.ckpt("%s.ffn_connection.writer.write_logit", ck_f)));
            RAD_ARCH_TRY(map_copy(b, fd_nm, nm.ckpt("%s.ffn_connection.writer.discount.retention_logit", ck_f)));
            L.w_ffn_r   = decl_w(b, fr_nm, RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            L.w_ffn_n   = decl_w(b, fn_nm, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            L.w_ffn_w   = decl_w(b, fw_nm, RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            L.w_ffn_ret = decl_w(b, fd_nm, RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
            if (!L.w_ffn_r || !L.w_ffn_n || !L.w_ffn_w || !L.w_ffn_ret) return RAD_E_INVAL;
        }
    }
    RAD_ARCH_TRY(map_copy(b, "output_read.weight", "wide_residual_readout.read_logit"));
    RAD_ARCH_TRY(map_copy(b, "output_norm.weight", "norm.weight"));
    m.w_final_r = decl_w(b, "output_read.weight", RAD_F32, { 3 },        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_final_n = decl_w(b, "output_norm.weight", RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    if (!m.w_final_r || !m.w_final_n) return RAD_E_INVAL;

    auto populate_next_layer_read = [&](WwrnOp& wop, int next_l) {
        if (next_l < (int)m.n_layers) {
            const TrunkLayer& NL = m.layers[(size_t)next_l];
            const bool next_moe = (NL.spec.ffn == FfnKind::Moe);
            wop.dual = next_moe ? 1 : 0;
            wop.rot  = rot;
            wop.w_r1 = NL.w_attn_r;
            wop.w_n1 = NL.w_attn_n;
            wop.o1_x = m.a_in.x;
            wop.o1_q = m.rot_i8 ? m.a_in.cq() : 0;
            wop.o1_s = m.rot_i8 ? m.a_in.cs() : 0;
            if (next_moe) {
                wop.w_r2 = NL.w_sc_r;
                wop.w_n2 = NL.w_sc_n;
                wop.o2_x = m.a_sc.x;
                wop.o2_q = m.rot_i8 ? m.a_sc.cq() : 0;
                wop.o2_s = m.rot_i8 ? m.a_sc.cs() : 0;
            }
        } else {
            wop.dual = 0;
            wop.rot  = 0;
            wop.w_r1 = m.w_final_r;
            wop.w_n1 = m.w_final_n;
            wop.o1_x = m.b_final;
        }
    };

    for (int l = 0; l < (int)m.n_layers; ++l) {
        TrunkLayer& L = m.layers[(size_t)l];
        const char* ck_a = nm.ckpt("layers.%d", L.spec.sub_attn);
        const char* ck_f = nm.ckpt("layers.%d", L.spec.sub_ffn);
        const bool has_moe = (L.spec.ffn == FfnKind::Moe);
        const int dual = has_moe ? 1 : 0;

        if (!m.fuse_wwrn || l == 0) {
            std::vector<rad_weight> rw_w = { L.w_attn_r, L.w_attn_n };
            if (has_moe) { rw_w.push_back(L.w_sc_r); rw_w.push_back(L.w_sc_n); }
            std::vector<rad_buf> rw_out = { m.a_in.x };
            if (m.rot_i8) { rw_out.push_back(m.a_in.cq()); rw_out.push_back(m.a_in.cs()); }
            if (has_moe) {
                rw_out.push_back(m.a_sc.x);
                if (m.rot_i8) { rw_out.push_back(m.a_sc.cq()); rw_out.push_back(m.a_sc.cs()); }
            }
            L.op_read_attn = rad_decl_op(b, "mistral5_wide_read_norm",
                                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                    RAD_INT("n_stream", 3), RAD_F64("eps", g.eps),
                                                    RAD_INT("dual", dual), RAD_INT("rot_i8", rot),
                                                    RAD_INT("group", grp_i8), RAD_STR("dtype", "bf16")),
                                         rw_w.data(), (int)rw_w.size());
            if (!L.op_read_attn) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_op_reads(b, L.op_read_attn, &m.b_streams, 1));
            RAD_ARCH_TRY(rad_op_writes(b, L.op_read_attn, rw_out.data(), (int)rw_out.size()));
        }

        if (L.spec.is_gdp) {
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv_gdp_state));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv_gdp_conv));
            RAD_ARCH_TRY(L.gdp.declare(b, nm, g, l, ck_a, m.gdp_h, m.kv_gdp_state, m.kv_gdp_conv,
                                       m.a_in, m.b_gdp_qkvz, m.b_gdp_ab, m.a_gdp_o, m.b_upd,
                                       m.calib, m.fuse_wwrn));
        } else {
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv_attn));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv_idx));
            RAD_ARCH_TRY(rad_bind_layer_kv(b, l, m.kv_idx_box));
            RAD_ARCH_TRY(L.mqa.declare(b, nm, g, l, ck_a, m.n_head, m.dsa_topk, m.dsa_eps,
                                       m.kv_attn, m.kv_idx, m.kv_idx_box, m.a_in, m.b_mqa_q, m.b_mqa_kv,
                                       m.b_idx_k, m.b_idx_qin, m.b_idx_q, m.b_idx_w,
                                       m.b_sel, m.b_nsel, m.a_mqa_o, m.b_upd,
                                       m.calib, m.fuse_wwrn));
        }

        if (m.fuse_wwrn) {
            L.wwrn_attn.u1      = m.b_upd;
            L.wwrn_attn.u2      = 0;
            L.wwrn_attn.w_write = L.w_attn_w;
            L.wwrn_attn.w_ret   = L.w_attn_ret;
            if (L.spec.ffn != FfnKind::None) {
                L.wwrn_attn.dual = 0;
                L.wwrn_attn.rot  = rot;
                L.wwrn_attn.w_r1 = L.w_ffn_r;
                L.wwrn_attn.w_n1 = L.w_ffn_n;
                L.wwrn_attn.o1_x = m.a_in.x;
                L.wwrn_attn.o1_q = m.rot_i8 ? m.a_in.cq() : 0;
                L.wwrn_attn.o1_s = m.rot_i8 ? m.a_in.cs() : 0;
            } else {
                populate_next_layer_read(L.wwrn_attn, l + 1);
            }
            RAD_ARCH_TRY(L.wwrn_attn.declare(b, T, g.n_embd, g.world, g.world == 2,
                                             m.max_forget, g.eps, grp_i8, m.b_streams));
        } else {
            L.op_write_attn = rw(b, RAD_OP(b, "mistral5_wide_write",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                      RAD_INT("n_stream", 3), RAD_INT("init", 0),
                                                      RAD_F64("max_forget", m.max_forget),
                                                      RAD_STR("dtype", "bf16")),
                                           RAD_WEIGHTS(L.w_attn_w, L.w_attn_ret)),
                                 { m.b_streams, m.b_upd }, { m.b_streams });
            if (!L.op_write_attn) return RAD_E_INVAL;
        }

        // Optional FFN (Dense '-' or Latent MoE 'E')
        if (L.spec.ffn != FfnKind::None) {
            if (!m.fuse_wwrn) {
                std::vector<rad_buf> fout = { m.a_in.x };
                if (m.rot_i8) { fout.push_back(m.a_in.cq()); fout.push_back(m.a_in.cs()); }
                L.op_read_ffn = rad_decl_op(b, "mistral5_wide_read_norm",
                                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                       RAD_INT("n_stream", 3), RAD_F64("eps", g.eps),
                                                       RAD_INT("dual", 0), RAD_INT("rot_i8", rot),
                                                       RAD_INT("group", grp_i8), RAD_STR("dtype", "bf16")),
                                            RAD_WEIGHTS(L.w_ffn_r, L.w_ffn_n));
                if (!L.op_read_ffn) return RAD_E_INVAL;
                RAD_ARCH_TRY(rad_op_reads(b, L.op_read_ffn, &m.b_streams, 1));
                RAD_ARCH_TRY(rad_op_writes(b, L.op_read_ffn, fout.data(), (int)fout.size()));
            }

            bool ffn_needs_ar = false;
            if (L.spec.ffn == FfnKind::Dense) {
                RAD_ARCH_TRY(L.dense.declare(b, nm, g, l, ck_f, m.ff_dense, m.relu_clamp,
                                             m.a_in, m.b_dense_up, m.a_dense_ff, m.b_upd,
                                             m.calib, m.fuse_wwrn));
                ffn_needs_ar = L.dense.skip_ar;
            } else {
                RAD_ARCH_TRY(L.moe.declare(b, nm, g, l, ck_f, m.n_exp, m.topk, m.latent,
                                           m.ff_exp, m.ff_sh, m.route_scale, m.relu_clamp,
                                           moe_pass, m.a_in, m.a_sc, m.mw, m.b_upd,
                                           m.calib, false, m.fuse_wwrn));
                ffn_needs_ar = L.moe.fold_wwrn && (g.world == 2);
            }

            if (m.fuse_wwrn) {
                if (L.spec.ffn == FfnKind::Moe && L.moe.fold_wwrn) {
                    L.wwrn_ffn.u1 = m.mw.sh_out;
                    L.wwrn_ffn.u2 = m.mw.up_out;
                } else {
                    L.wwrn_ffn.u1 = m.b_upd;
                    L.wwrn_ffn.u2 = 0;
                }
                L.wwrn_ffn.w_write = L.w_ffn_w;
                L.wwrn_ffn.w_ret   = L.w_ffn_ret;
                populate_next_layer_read(L.wwrn_ffn, l + 1);
                RAD_ARCH_TRY(L.wwrn_ffn.declare(b, T, g.n_embd, g.world, ffn_needs_ar,
                                                m.max_forget, g.eps, grp_i8, m.b_streams));
            } else {
                L.op_write_ffn = rw(b, RAD_OP(b, "mistral5_wide_write",
                                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                         RAD_INT("n_stream", 3), RAD_INT("init", 0),
                                                         RAD_F64("max_forget", m.max_forget),
                                                         RAD_STR("dtype", "bf16")),
                                              RAD_WEIGHTS(L.w_ffn_w, L.w_ffn_ret)),
                                    { m.b_streams, m.b_upd }, { m.b_streams });
                if (!L.op_write_ffn) return RAD_E_INVAL;
            }
        }
    }

    // 6. Final readout (unfused mode only) + LM Head (auto-handles BF16, lossless BF16x12, and unrotated i8!)
    if (!m.fuse_wwrn) {
        m.op_final_read = rw(b, RAD_OP(b, "mistral5_wide_read_norm",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                  RAD_INT("n_stream", 3), RAD_F64("eps", g.eps),
                                                  RAD_INT("dual", 0), RAD_INT("rot_i8", 0),
                                                  RAD_INT("group", 128), RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(m.w_final_r, m.w_final_n)),
                             { m.b_streams }, { m.b_final });
        if (!m.op_final_read) return RAD_E_INVAL;
    }
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.b_final }, { m.b_logit_in });

    RAD_ARCH_TRY(map_copy(b, "output.weight", "output.weight"));
    {
        RadEncoding lme{};
        const bool known = weight_enc(b, "output.weight", &lme);
        const int sh = g.world > 1 ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        m.lm_x12 = known && rad_enc_is(&lme, "bf16x12") && lme.n_planes > 0;
        m.lm_i8  = known && linear_is_w8(lme);
        if (m.lm_x12) {
            m.w_lm = decl_w(b, "output.weight", lme.plane[0].dtype, { g.n_vocab, g.n_embd },
                            RAD_ACCESS_PER_TOKEN, sh, grp_model());
            m.op_logits = rw(b, RAD_OP(b, "gemm_nt",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                  RAD_INT("N", g.n_vocab), RAD_INT("K", g.n_embd),
                                                  RAD_STR("dtype", "bf16x12")),
                                       RAD_WEIGHTS(m.w_lm)),
                             { m.b_logit_in }, { m.b_logits_bf16 });
            m.op_lcast = cast_op(b, g.max_logit_rows, g.n_vocab, "bf16", "f32",
                                 m.b_logits_bf16, m.b_logits);
        } else if (m.lm_i8) {
            m.w_lm = decl_view(b, "output.weight", nullptr, "codes,scale", RAD_I8,
                               { g.n_vocab, g.n_embd }, RAD_ACCESS_PER_TOKEN, sh, grp_model());
            m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                  RAD_INT("n_vocab", g.n_vocab),
                                                  RAD_INT("n_embd", g.n_embd),
                                                  RAD_STR("dtype", "i8a16")),
                                       RAD_WEIGHTS(m.w_lm)),
                             { m.b_logit_in }, { m.b_logits });
        } else {
            m.w_lm = decl_w(b, "output.weight", RAD_BF16, { g.n_vocab, g.n_embd },
                            RAD_ACCESS_PER_TOKEN, sh, grp_model());
            m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                  RAD_INT("n_vocab", g.n_vocab),
                                                  RAD_INT("n_embd", g.n_embd),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(m.w_lm)),
                             { m.b_logit_in }, { m.b_logits });
        }
        if (!m.w_lm || !m.op_logits || (m.lm_x12 && !m.op_lcast)) return RAD_E_INVAL;
    }

    // 7. Bundled 1-layer MoE-MTP Drafter (`mtp_layers.0.*`, when max_spec > 0)
    const int64_t n_mtp = meta_text_geti(meta, "mtp_num_hidden_layers", 0);
    if (g.max_spec > 0 && n_mtp >= 1) {
        const int ml = (int)m.n_layers;
        MtpDrafter& mtp = m.mtp;
        mtp.layer = ml;
        const auto wg = grp_layer(ml);
        RAD_ARCH_TRY(rad_bind_layer_kv(b, ml, m.kv_attn));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, ml, m.kv_idx));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, ml, m.kv_idx_box));

        m.b_mtp_h   = decl_b(b, nm.f("mtp_h"),   RAD_BF16, { T, g.n_embd }, RAD_BUF_PERSIST);
        m.b_mtp_e   = decl_b(b, nm.f("mtp_e"),   RAD_BF16, { T, g.n_embd });
        m.b_mtp_x   = decl_b(b, nm.f("mtp_x"),   RAD_BF16, { T, g.n_embd });
        m.b_mtp_res = decl_b(b, nm.f("mtp_res"), RAD_BF16, { T, g.n_embd });
        m.b_mtp_tmp = decl_b(b, nm.f("mtp_tmp"), RAD_BF16, { T, g.n_embd });
        RAD_ARCH_TRY(decl_actq(m.a_mtp_c, "mtp_c", 2 * g.n_embd));

        RAD_ARCH_TRY(map_copy(b, "mtp.enorm.weight",   "mtp_norm_e.weight"));
        RAD_ARCH_TRY(map_copy(b, "mtp.hnorm.weight",   "mtp_norm_h.weight"));
        RAD_ARCH_TRY(map_copy(b, "mtp.anorm.weight",   "mtp_layers.0.attention_norm.weight"));
        RAD_ARCH_TRY(map_copy(b, "mtp.fnorm.weight",   "mtp_layers.0.ffn_norm.weight"));
        RAD_ARCH_TRY(map_copy(b, "mtp.scnorm.weight",  "mtp_layers.0.shortcut_moe_pre_norm.weight"));
        RAD_ARCH_TRY(map_copy(b, "mtp.outnorm.weight", "mtp_norm.weight"));
        mtp.w_enorm   = decl_w(b, "mtp.enorm.weight",   RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        mtp.w_hnorm   = decl_w(b, "mtp.hnorm.weight",   RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        mtp.w_anorm   = decl_w(b, "mtp.anorm.weight",   RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        mtp.w_fnorm   = decl_w(b, "mtp.fnorm.weight",   RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        mtp.w_scnorm  = decl_w(b, "mtp.scnorm.weight",  RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        mtp.w_outnorm = decl_w(b, "mtp.outnorm.weight", RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);

        mtp.op_gather = rw(b, RAD_OP(b, "gather_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { m.b_final }, { m.b_mtp_h });
        mtp.op_tree_carry = rw(b, RAD_OP(b, "gather_rows",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", "bf16")),
                                         RAD_NOWEIGHTS),
                               { m.b_mtp_h }, { m.b_mtp_tmp });
        mtp.op_tree_carry_back = cast_op(b, g.max_logit_rows, g.n_embd, "bf16", "bf16",
                                         m.b_mtp_tmp, m.b_mtp_h);
        mtp.op_embed  = rw(b, RAD_OP(b, "embed_lookup",
                                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", g.n_embd),
                                                RAD_INT("n_vocab", tok_vocab),
                                                RAD_INT("vocab_offset", tok_off),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_WEIGHTS(m.w_tok)),
                           {}, { m.b_mtp_e });
        if (g.world > 1 && !m.embed_rep) mtp.op_embed_ar = decl_all_reduce_exact(b, g, m.b_mtp_e, g.n_embd, T, "bf16");
        RAD_ARCH_TRY(mtp.eh_proj.declare(b, nm, g, "mtp.eh_proj",
                                         g.n_embd, 2 * g.n_embd, RAD_SHARD_NONE, wg,
                                         { "mtp_linear.weight" }, m.a_mtp_c, m.b_mtp_x, T));
        mtp.fuse_eh_q = mtp.eh_proj.i8 && mtp.eh_proj.i8_rot && m.rot_i8 &&
                        m.a_mtp_c.q8_fed && rad_op_declared(b, "rmsnorm_had_quant_i8g");
        if (mtp.fuse_eh_q) {
            mtp.op_enorm = rw(b, RAD_OP(b, "rmsnorm_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                   RAD_F64("eps", g.eps), RAD_INT("group", grp_i8),
                                                   RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                        RAD_WEIGHTS(mtp.w_enorm)),
                              { m.b_mtp_e }, { m.a_mtp_c.cq(), m.a_mtp_c.cs(), m.a_mtp_c.x });
            mtp.op_hnorm = rw(b, RAD_OP(b, "rmsnorm_had_quant_i8g",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                   RAD_F64("eps", g.eps), RAD_INT("group", grp_i8),
                                                   RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                        RAD_WEIGHTS(mtp.w_hnorm)),
                              { m.b_mtp_h }, { m.a_mtp_c.cq(), m.a_mtp_c.cs(), m.a_mtp_c.x });
        } else {
            mtp.op_enorm = rw(b, RAD_OP(b, "rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                   RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                                                   RAD_F64("wadd", 0.0)),
                                        RAD_WEIGHTS(mtp.w_enorm)),
                              { m.b_mtp_e }, { m.a_mtp_c.x });
            mtp.op_hnorm = rw(b, RAD_OP(b, "rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                   RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                                                   RAD_F64("wadd", 0.0)),
                                        RAD_WEIGHTS(mtp.w_hnorm)),
                              { m.b_mtp_h }, { m.a_mtp_c.x });
            if (mtp.eh_proj.i8) RAD_ARCH_TRY(mtp.q_eh.declare(b, g, m.a_mtp_c, 2 * g.n_embd));
        }

        auto decl_rn_q = [&](rad_weight wn, rad_buf src, const ActQ& dst) -> rad_op {
            if (m.rot_i8 && rad_op_declared(b, "rmsnorm_had_quant_i8g")) {
                return rw(b, RAD_OP(b, "rmsnorm_had_quant_i8g",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                               RAD_F64("eps", g.eps), RAD_INT("group", grp_i8),
                                               RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                    RAD_WEIGHTS(wn)),
                          { src }, { dst.cq(), dst.cs(), dst.x });
            }
            return rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                                           RAD_F64("wadd", 0.0)),
                                RAD_WEIGHTS(wn)),
                      { src }, { dst.x });
        };

        mtp.op_anorm = decl_rn_q(mtp.w_anorm, m.b_mtp_x, m.a_in);
        const bool want_ar_fnorm = (g.world == 2 && m.rot_i8 && m.a_in.q8_fed &&
                                    rad_op_declared(b, "ar_rmsnorm_had_quant_i8g") &&
                                    rad_op_declared(b, "ar_rmsnorm"));
        RAD_ARCH_TRY(mtp.mqa.declare(b, nm, g, ml, "mtp_layers.0", m.n_head, m.dsa_topk, m.dsa_eps,
                                     m.kv_attn, m.kv_idx, m.kv_idx_box, m.a_in, m.b_mqa_q, m.b_mqa_kv,
                                     m.b_idx_k, m.b_idx_qin, m.b_idx_q, m.b_idx_w,
                                     m.b_sel, m.b_nsel, m.a_mqa_o, m.b_upd, m.calib, want_ar_fnorm));
        if (mtp.mqa.skip_ar) {
            mtp.fuse_ar_fnorm = true;
            mtp.op_mqa_ar = decl_all_reduce(b, g, m.b_upd);
            if (!mtp.op_mqa_ar) return RAD_E_INVAL;
            mtp.op_ar_fnorm = rw(b, RAD_OP(b, "ar_rmsnorm_had_quant_i8g",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                      RAD_F64("eps", g.eps), RAD_INT("group", grp_i8),
                                                      RAD_INT("world_size", g.world),
                                                      RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                           RAD_WEIGHTS(mtp.w_fnorm)),
                                 { m.b_upd, m.b_mtp_x },
                                 { m.a_in.cq(), m.a_in.cs(), m.a_in.x, m.b_upd, m.b_mtp_x });
            if (!mtp.op_ar_fnorm) return RAD_E_INVAL;
        }
        mtp.op_add1 = rw(b, RAD_OP(b, "add",
                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                              RAD_STR("dtype", "bf16")),
                                   RAD_NOWEIGHTS),
                         { m.b_mtp_x, m.b_upd }, { m.b_mtp_res });

        mtp.op_dsel_res = rw(b, RAD_OP(b, "gather_rows",
                                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS),
                             { m.b_mtp_res }, { m.b_mtp_tmp });
        mtp.op_dback_res = cast_op(b, g.max_logit_rows, g.n_embd, "bf16", "bf16",
                                   m.b_mtp_tmp, m.b_mtp_res);
        mtp.op_dsel_x = rw(b, RAD_OP(b, "gather_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { m.b_mtp_x }, { m.b_mtp_tmp });
        mtp.op_dback_x = cast_op(b, g.max_logit_rows, g.n_embd, "bf16", "bf16",
                                 m.b_mtp_tmp, m.b_mtp_x);

        mtp.op_fnorm  = decl_rn_q(mtp.w_fnorm,  m.b_mtp_res, m.a_in);
        mtp.op_scnorm = decl_rn_q(mtp.w_scnorm, m.b_mtp_x,   m.a_sc);
        RAD_ARCH_TRY(mtp.moe.declare(b, nm, g, ml, "mtp_layers.0", m.n_exp, m.topk, m.latent,
                                     m.ff_exp, m.ff_sh, m.route_scale, m.relu_clamp,
                                     moe_pass, m.a_in, m.a_sc, m.mw, m.b_upd, m.calib, true));
        if (mtp.moe.skip_ar_out) {
            mtp.op_ar_outnorm = rw(b, RAD_OP(b, "ar_rmsnorm",
                                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                        RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                                        RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                             RAD_WEIGHTS(mtp.w_outnorm)),
                                   { m.b_upd, m.b_mtp_res }, { m.b_upd, m.b_mtp_res, m.b_mtp_h });
            if (!mtp.op_ar_outnorm) return RAD_E_INVAL;
            if (mtp.fuse_ar_fnorm) {
                mtp.op_ar_outnorm_x = rw(b, RAD_OP(b, "ar_rmsnorm",
                                                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                              RAD_F64("eps", g.eps), RAD_INT("world_size", g.world),
                                                              RAD_STR("dtype", "bf16"), RAD_F64("wadd", 0.0)),
                                                   RAD_WEIGHTS(mtp.w_outnorm)),
                                         { m.b_upd, m.b_mtp_x }, { m.b_upd, m.b_mtp_x, m.b_mtp_h });
                if (!mtp.op_ar_outnorm_x) return RAD_E_INVAL;
            }
        } else {
            mtp.op_add2 = rw(b, RAD_OP(b, "add",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS),
                             { m.b_mtp_res, m.b_upd }, { m.b_mtp_res });
            mtp.op_outnorm = rw(b, RAD_OP(b, "rmsnorm",
                                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                                     RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16"),
                                                     RAD_F64("wadd", 0.0)),
                                          RAD_WEIGHTS(mtp.w_outnorm)),
                                { m.b_mtp_res }, { m.b_mtp_h });
            if (!mtp.op_add2 || !mtp.op_outnorm) return RAD_E_INVAL;
        }

        // Optional 2-bit DraftHeadQ2 (mtp.draft_head.weight) for ultra-fast MTP draft rounds!
        const char* bf16_mtp_env = std::getenv("RADIANCE_M5_MTP_BF16");
        const bool force_mtp_bf16 = bf16_mtp_env && *bf16_mtp_env && std::strcmp(bf16_mtp_env, "0") != 0;
        mtp.q2 = !force_mtp_bf16 && mtp_draft_head_q2(b, "mtp.draft_head.weight", "output.weight");
        mtp.coupled = mtp.q2 && (ctx->draft_coupling != 0);
        const int pitch = kDraftTopR;

        if (mtp.q2) {
            const bool dh_shard = vocab_head_sharded(g);
            const int  dh_split = dh_shard ? RAD_SHARD_ROW : RAD_SHARD_NONE;
            const int64_t hrows = vocab_head_rows(g);
            const int64_t dmpad = (g.max_logit_rows + 15) & ~15LL;
            const bool can_rerank = (!m.lm_x12 && !m.lm_i8);
            const int s_pitch = (dh_shard && can_rerank) ? (int)kDraftShortlistR : pitch;
            m.b_mtp_dq   = decl_b(b, nm.f("mtp_dq"),   RAD_I8,   { g.max_logit_rows, g.n_embd });
            m.b_mtp_ds   = decl_b(b, nm.f("mtp_ds"),   RAD_F32,  { g.max_logit_rows, 1 });
            m.b_mtp_dsum = decl_b(b, nm.f("mtp_dsum"), RAD_F32,  { g.n_embd / 128, dmpad });
            m.b_mtp_dlog = decl_b(b, nm.f("mtp_dlog"), RAD_BF16, { g.max_logit_rows, hrows });
            if (dh_shard) {
                m.b_mtp_dpair = decl_b(b, nm.f("mtp_dpair"), RAD_F32,
                                       { g.max_logit_rows, s_pitch, 2 });
                m.b_mtp_dgath = decl_b(b, nm.f("mtp_dgath"), RAD_F32,
                                       { g.max_logit_rows, (int64_t)g.world * s_pitch, 2 });
            }
            if (s_pitch > pitch) {
                m.b_mtp_sidx = decl_b(b, nm.f("mtp_sidx"), RAD_I32, { g.max_logit_rows, s_pitch });
                m.b_mtp_sval = decl_b(b, nm.f("mtp_sval"), RAD_F32, { g.max_logit_rows, s_pitch });
            }
            m.b_mtp_didx = decl_b(b, nm.f("mtp_didx"), RAD_I32,  { g.max_logit_rows, pitch }, RAD_BUF_PERSIST);
            m.b_mtp_dval = decl_b(b, nm.f("mtp_dval"), RAD_F32,  { g.max_logit_rows, pitch }, RAD_BUF_PERSIST);
            RAD_ARCH_TRY(mtp.dhead.declare_weights(b, "mtp.draft_head.weight", "mtp.draft_head.scale",
                                                   hrows, g.n_embd, dh_split, wg,
                                                   false, true));
            RAD_ARCH_TRY(mtp.dhead.declare_gemm(b, g, g.max_logit_rows, hrows,
                                                m.b_mtp_h, m.b_mtp_dq, m.b_mtp_ds, m.b_mtp_dsum, m.b_mtp_dlog));
            rad_buf tk_idx = (s_pitch > pitch) ? m.b_mtp_sidx : m.b_mtp_didx;
            rad_buf tk_val = (s_pitch > pitch) ? m.b_mtp_sval : m.b_mtp_dval;
            RAD_ARCH_TRY(mtp.dhead.topk.declare_topk(b, g, g.max_logit_rows, hrows, s_pitch,
                                                     "bf16", dh_shard,
                                                     m.b_mtp_dlog, tk_idx, tk_val, m.b_mtp_dpair));
            if (can_rerank) {
                RAD_ARCH_TRY(mtp.dhead.declare_rerank(b, g, g.max_logit_rows, s_pitch, g.n_vocab,
                                                      dh_shard, m.w_lm, m.b_mtp_h,
                                                      tk_idx, tk_val, m.b_mtp_dpair));
            }
            if (s_pitch > pitch) {
                mtp.dhead.topk.op_gather = rw(b, RAD_OP(b, "all_gather",
                                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                                          RAD_INT("numel", g.max_logit_rows * s_pitch * 2),
                                                          RAD_STR("dtype", "f32"),
                                                          RAD_INT("row", s_pitch * 2)),
                                               RAD_NOWEIGHTS),
                                           { m.b_mtp_dpair }, { m.b_mtp_dgath });
                mtp.dhead.topk.op_merge = rw(b, RAD_OP(b, "row_topk_merge",
                                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                         RAD_INT("R", pitch),
                                                         RAD_INT("world_size", g.world * (s_pitch / pitch)),
                                                         RAD_STR("dtype", "f32")),
                                              RAD_NOWEIGHTS),
                                          { m.b_mtp_dgath }, { m.b_mtp_didx, m.b_mtp_dval });
                if (!mtp.dhead.topk.op_gather || !mtp.dhead.topk.op_merge) return RAD_E_INVAL;
            } else {
                RAD_ARCH_TRY(mtp.dhead.topk.declare_gather_merge(b, g, g.max_logit_rows, pitch,
                                                                 "f32", m.b_mtp_dpair, m.b_mtp_dgath,
                                                                 m.b_mtp_didx, m.b_mtp_dval));
            }
            if (mtp.coupled) {
                mtp.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                          { g.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS }, RAD_BUF_PERSIST);
                mtp.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                          { g.max_spec, g.max_seqs, RAD_MTP_COUPLE_STATE_WORDS }, RAD_BUF_PERSIST);
                for (int rd = 1; rd <= g.max_spec; ++rd) {
                    mtp.op_couple[rd - 1] = rw(b, RAD_OP(b, "mtp_couple_propose",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n_vocab", g.n_vocab_all),
                                   RAD_INT("round", rd), RAD_INT("max_rounds", g.max_spec)),
                        RAD_NOWEIGHTS), { m.b_mtp_didx, m.b_mtp_dval, mtp.couple_draws },
                        { m.b_mtp_didx, mtp.couple_state });
                }
            }
        } else {
            mtp.logits_x12 = m.lm_x12;
            if (m.lm_x12) {
                mtp.op_logits = rw(b, RAD_OP(b, "gemm_nt",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                        RAD_INT("N", g.n_vocab), RAD_INT("K", g.n_embd),
                                                        RAD_STR("dtype", "bf16x12")),
                                             RAD_WEIGHTS(m.w_lm)),
                                   { m.b_mtp_h }, { m.b_logits_bf16 });
                mtp.op_lcast = cast_op(b, g.max_logit_rows, g.n_vocab, "bf16", "f32",
                                       m.b_logits_bf16, m.b_logits);
            } else {
                mtp.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                                        RAD_INT("n_vocab", g.n_vocab),
                                                        RAD_INT("n_embd", g.n_embd),
                                                        RAD_STR("dtype", m.lm_i8 ? "i8a16" : "bf16")),
                                             RAD_WEIGHTS(m.w_lm)),
                                   { m.b_mtp_h }, { m.b_logits });
            }
        }

        m.have_mtp = true;
        RadDrafterDecl dd{};
        dd.name           = "mtp";
        dd.kind           = RAD_DRAFT_SERIAL;
        dd.depth          = g.max_spec;
        dd.proposal       = mtp.q2 ? m.b_mtp_didx : 0;
        dd.proposal_pitch = mtp.q2 ? pitch : 0;
        dd.mask_token     = -1;
        RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
        const char* tree_env = std::getenv("RADIANCE_MTP_TREE");
        const bool tree_want = tree_env && *tree_env && std::strcmp(tree_env, "0") != 0 &&
                               std::strcmp(tree_env, "off") != 0;
        if (tree_want) {
            RAD_ARCH_TRY(rad_drafter_tree(b, RAD_NULL_HANDLE));
            rad_note(b, "Mistral 5 MTP tree: enabled (RADIANCE_MTP_TREE=%s)", tree_env);
        }
    }

    rad_note(b, "Mistral 5 Nano (NemoChonk): TP%d, %lld blocks, trunk=%s, lm_head=%s, mtp=%s%s",
             g.world, (long long)m.n_layers,
             m.rot_i8 ? (g.i8_group == 256 ? "IQ8R-g256" : "i8a8h-g128") : "BF16/BF16x12",
             m.lm_x12 ? "BF16x12" : (m.lm_i8 ? "i8" : "BF16"),
             m.have_mtp ? "on" : "off",
             (m.have_mtp && m.mtp.q2) ? "(Q2 draft_head)" : "");

    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::move(mp);
    return RAD_OK;
}

/* ================================================================== step() */
static void step_mtp(RadCtx* c, Model& m, const RadBatch* batch) {
    const int64_t T = batch->n_tok;
    const int r = batch->draft_pass;
    const Geom& g = m.g;
    MtpDrafter& mtp = m.mtp;

    if (r < 0 && batch->n_out > 0) {
        RAD_ISSUE_N(c, mtp.op_gather, batch->n_out,
                    RAD_B(m.b_final), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_mtp_h, batch->n_out));
    } else if (r > 1 && batch->n_out > 0 && batch->out_ids && mtp.op_tree_carry) {
        RAD_ISSUE_N(c, mtp.op_tree_carry, batch->n_out,
                    RAD_B(m.b_mtp_h), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_mtp_tmp, batch->n_out));
        RAD_ISSUE_N(c, mtp.op_tree_carry_back, batch->n_out,
                    brows(m.b_mtp_tmp, batch->n_out), brows(m.b_mtp_h, batch->n_out));
    }
    RAD_ISSUE_N(c, mtp.op_embed, T, praw(batch->token_ids, RAD_I32, T),
                RAD_W(m.w_tok), brows(m.b_mtp_e, T));
    if (mtp.op_embed_ar) RAD_ISSUE_N(c, mtp.op_embed_ar, T * g.n_embd, brows(m.b_mtp_e, T), RAD_NONE);

    // Concat order: [enorm(e) || hnorm(h)] (verified from ref_nemochonk.cpp:278!)
    if (mtp.fuse_eh_q) {
        const int64_t sb = g.n_embd / (g.i8_group ? g.i8_group : 128);
        RAD_ISSUE_N(c, mtp.op_enorm, T, brows(m.b_mtp_e, T), RAD_NONE, RAD_W(mtp.w_enorm),
                    bcol(m.a_mtp_c.cq(), 0, g.n_embd, T),
                    bcol(m.a_mtp_c.cs(), 0, sb, T),
                    bcol(m.a_mtp_c.x, 0, g.n_embd, T));
        RAD_ISSUE_N(c, mtp.op_hnorm, T, brows(m.b_mtp_h, T), RAD_NONE, RAD_W(mtp.w_hnorm),
                    bcol(m.a_mtp_c.cq(), g.n_embd, g.n_embd, T),
                    bcol(m.a_mtp_c.cs(), sb, sb, T),
                    bcol(m.a_mtp_c.x, g.n_embd, g.n_embd, T));
    } else {
        RAD_ISSUE_N(c, mtp.op_enorm, T, brows(m.b_mtp_e, T), RAD_W(mtp.w_enorm),
                    bcol(m.a_mtp_c.x, 0, g.n_embd, T));
        RAD_ISSUE_N(c, mtp.op_hnorm, T, brows(m.b_mtp_h, T), RAD_W(mtp.w_hnorm),
                    bcol(m.a_mtp_c.x, g.n_embd, g.n_embd, T));
        if (mtp.eh_proj.i8) mtp.q_eh.step(c, T);
    }
    mtp.eh_proj.step(c, m.a_mtp_c, m.b_mtp_x, T);

    auto issue_rn = [&](rad_op op, rad_weight wn, rad_buf src, const ActQ& dst, int64_t rows) {
        if (m.rot_i8 && dst.q8_fed) {
            RAD_ISSUE_N(c, op, rows, brows(src, rows), RAD_NONE, RAD_W(wn),
                        brows(dst.cq(), rows), brows(dst.cs(), rows), brows(dst.x, rows));
        } else {
            RAD_ISSUE_N(c, op, rows, brows(src, rows), RAD_W(wn), brows(dst.x, rows));
        }
    };

    issue_rn(mtp.op_anorm, mtp.w_anorm, m.b_mtp_x, m.a_in, T);
    if (r < 0 && batch->n_draft_out <= 0) {
        mtp.mqa.store_kv_only(c, batch, m.a_in, m.b_mqa_kv, m.b_idx_k);
        return;
    }

    int64_t L = T;
    const bool fast_round = (r >= 1 && mtp.fuse_ar_fnorm && mtp.op_ar_outnorm_x != 0);
    if (fast_round) {
        // Launch scnorm concurrently alongside anorm/mqa before b_mtp_x becomes in-place residual!
        issue_rn(mtp.op_scnorm, mtp.w_scnorm, m.b_mtp_x, m.a_sc, T);
        mtp.mqa.step(c, batch, m.a_in, m.b_mqa_q, m.b_mqa_kv, m.b_idx_k, m.b_idx_qin,
                     m.b_idx_q, m.b_idx_w, m.b_sel, m.b_nsel, m.a_mqa_o, m.b_upd, m.calib);
        RAD_ISSUE_N(c, mtp.op_ar_fnorm, T, brows(m.b_upd, T), brows(m.b_mtp_x, T),
                    RAD_W(mtp.w_fnorm),
                    brows(m.a_in.cq(), T), brows(m.a_in.cs(), T), brows(m.a_in.x, T));
        mtp.moe.step(c, T, m.a_in, m.a_sc, m.mw, m.b_upd, m.calib);
        RAD_ISSUE_N(c, mtp.op_ar_outnorm_x, T, brows(m.b_upd, T), brows(m.b_mtp_x, T),
                    RAD_W(mtp.w_outnorm), brows(m.b_mtp_h, T));
    } else {
        mtp.mqa.step(c, batch, m.a_in, m.b_mqa_q, m.b_mqa_kv, m.b_idx_k, m.b_idx_qin,
                     m.b_idx_q, m.b_idx_w, m.b_sel, m.b_nsel, m.a_mqa_o, m.b_upd, m.calib);
        if (mtp.op_mqa_ar) RAD_ISSUE_N(c, mtp.op_mqa_ar, T * g.n_embd, brows(m.b_upd, T), RAD_NONE);
        RAD_ISSUE_N(c, mtp.op_add1, T, brows(m.b_mtp_x, T), brows(m.b_upd, T), brows(m.b_mtp_res, T));

        if (r < 0) {
            L = batch->n_draft_out;
            RAD_ISSUE_N(c, mtp.op_dsel_res, L, RAD_B(m.b_mtp_res),
                        praw(batch->draft_out_ids, RAD_I32, L), brows(m.b_mtp_tmp, L));
            RAD_ISSUE_N(c, mtp.op_dback_res, L, brows(m.b_mtp_tmp, L), brows(m.b_mtp_res, L));
            RAD_ISSUE_N(c, mtp.op_dsel_x, L, RAD_B(m.b_mtp_x),
                        praw(batch->draft_out_ids, RAD_I32, L), brows(m.b_mtp_tmp, L));
            RAD_ISSUE_N(c, mtp.op_dback_x, L, brows(m.b_mtp_tmp, L), brows(m.b_mtp_x, L));
        }

        issue_rn(mtp.op_fnorm,  mtp.w_fnorm,  m.b_mtp_res, m.a_in, L);
        issue_rn(mtp.op_scnorm, mtp.w_scnorm, m.b_mtp_x,   m.a_sc, L);
        mtp.moe.step(c, L, m.a_in, m.a_sc, m.mw, m.b_upd, m.calib);
        if (mtp.op_ar_outnorm) {
            RAD_ISSUE_N(c, mtp.op_ar_outnorm, L, brows(m.b_upd, L), brows(m.b_mtp_res, L),
                        RAD_W(mtp.w_outnorm), brows(m.b_mtp_h, L));
        } else {
            RAD_ISSUE_N(c, mtp.op_add2, L, brows(m.b_mtp_res, L), brows(m.b_upd, L), brows(m.b_mtp_res, L));
            RAD_ISSUE_N(c, mtp.op_outnorm, L, brows(m.b_mtp_res, L), RAD_W(mtp.w_outnorm), brows(m.b_mtp_h, L));
        }
    }

    if (mtp.q2) {
        mtp.dhead.step_logits(c, L, m.b_mtp_h, m.b_mtp_dq, m.b_mtp_ds, m.b_mtp_dsum, m.b_mtp_dlog);
        if (m.b_mtp_sidx) {
            mtp.dhead.topk.step_topk(c, L, m.b_mtp_dlog, m.b_mtp_sidx, m.b_mtp_sval, m.b_mtp_dpair);
            RAD_ISSUE_N(c, mtp.dhead.op_drerank, L, brows(m.b_mtp_h, L), RAD_W(m.w_lm),
                        brows(m.b_mtp_sidx, L), brows(m.b_mtp_sidx, L),
                        brows(m.b_mtp_sval, L), brows(m.b_mtp_dpair, L));
            mtp.dhead.topk.step_merge(c, L, m.b_mtp_dpair, m.b_mtp_dgath, m.b_mtp_didx, m.b_mtp_dval);
        } else {
            mtp.dhead.step_topk_rerank_merge(c, L, m.b_mtp_h, m.b_mtp_dlog,
                                             m.b_mtp_didx, m.b_mtp_dval,
                                             m.b_mtp_dpair, m.b_mtp_dgath, m.w_lm);
        }
        if (mtp.coupled && !(r > 1 && batch->spec_parent)) {
            const int rd = r < 0 ? 1 : r;
            RAD_ISSUE_N(c, mtp.op_couple[rd - 1], L, brows(m.b_mtp_didx, L), brows(m.b_mtp_dval, L),
                        praw(batch->seq_ids, RAD_I32, batch->n_seq),
                        brows(mtp.couple_draws, L), RAD_B(mtp.couple_state));
        }
    } else if (mtp.logits_x12) {
        RAD_ISSUE_N(c, mtp.op_logits, L, brows(m.b_mtp_h, L), RAD_W(m.w_lm), brows(m.b_logits_bf16, L));
        RAD_ISSUE_N(c, mtp.op_lcast, L, brows(m.b_logits_bf16, L), brows(m.b_logits, L));
    } else {
        RAD_ISSUE_N(c, mtp.op_logits, L, brows(m.b_mtp_h, L), RAD_W(m.w_lm), brows(m.b_logits, L));
    }
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = *models[rad_slot(c)];
    if (batch->draft_pass != 0 && m.have_mtp) {
        step_mtp(c, m, batch);
        return;
    }

    const int64_t T = batch->n_tok;
    const Geom& g = m.g;

    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T),
                RAD_W(m.w_tok), brows(m.b_emb, T));
    if (m.op_embed_ar) RAD_ISSUE_N(c, m.op_embed_ar, T * g.n_embd, brows(m.b_emb, T), RAD_NONE);
    RAD_ISSUE_N(c, m.op_init_streams, T, brows(m.b_streams, T), brows(m.b_emb, T), RAD_NONE, RAD_NONE);

    for (int l = 0; l < (int)m.n_layers; ++l) {
        const TrunkLayer& L = m.layers[(size_t)l];
        const bool has_moe = (L.spec.ffn == FfnKind::Moe);
        if (!m.fuse_wwrn || l == 0) {
            RAD_ISSUE_N(c, L.op_read_attn, T,
                        brows(m.b_streams, T),
                        RAD_W(L.w_attn_r), RAD_W(L.w_attn_n),
                        has_moe ? RAD_W(L.w_sc_r) : RAD_NONE,
                        has_moe ? RAD_W(L.w_sc_n) : RAD_NONE,
                        brows(m.a_in.x, T),
                        m.rot_i8 ? brows(m.a_in.cq(), T) : RAD_NONE,
                        m.rot_i8 ? brows(m.a_in.cs(), T) : RAD_NONE,
                        has_moe ? brows(m.a_sc.x, T) : RAD_NONE,
                        (has_moe && m.rot_i8) ? brows(m.a_sc.cq(), T) : RAD_NONE,
                        (has_moe && m.rot_i8) ? brows(m.a_sc.cs(), T) : RAD_NONE);
        }

        if (L.spec.is_gdp) {
            L.gdp.step(c, batch, m.a_in, m.b_gdp_qkvz, m.b_gdp_ab, m.a_gdp_o, m.b_upd, m.calib);
        } else {
            L.mqa.step(c, batch, m.a_in, m.b_mqa_q, m.b_mqa_kv, m.b_idx_k, m.b_idx_qin,
                       m.b_idx_q, m.b_idx_w, m.b_sel, m.b_nsel, m.a_mqa_o, m.b_upd, m.calib);
        }

        if (m.fuse_wwrn) {
            L.wwrn_attn.step(c, T, m.b_streams);
        } else {
            RAD_ISSUE_N(c, L.op_write_attn, T,
                        brows(m.b_streams, T), brows(m.b_upd, T),
                        RAD_W(L.w_attn_w), RAD_W(L.w_attn_ret));
        }

        if (L.spec.ffn != FfnKind::None) {
            if (!m.fuse_wwrn) {
                RAD_ISSUE_N(c, L.op_read_ffn, T,
                            brows(m.b_streams, T),
                            RAD_W(L.w_ffn_r), RAD_W(L.w_ffn_n),
                            RAD_NONE, RAD_NONE,
                            brows(m.a_in.x, T),
                            m.rot_i8 ? brows(m.a_in.cq(), T) : RAD_NONE,
                            m.rot_i8 ? brows(m.a_in.cs(), T) : RAD_NONE,
                            RAD_NONE, RAD_NONE, RAD_NONE);
            }

            if (L.spec.ffn == FfnKind::Dense) {
                L.dense.step(c, T, m.a_in, m.b_dense_up, m.a_dense_ff, m.b_upd, m.calib);
            } else {
                L.moe.step(c, T, m.a_in, m.a_sc, m.mw, m.b_upd, m.calib);
            }

            if (m.fuse_wwrn) {
                L.wwrn_ffn.step(c, T, m.b_streams);
            } else {
                RAD_ISSUE_N(c, L.op_write_ffn, T,
                            brows(m.b_streams, T), brows(m.b_upd, T),
                            RAD_W(L.w_ffn_w), RAD_W(L.w_ffn_ret));
            }
        }
    }

    if (!m.fuse_wwrn) {
        RAD_ISSUE_N(c, m.op_final_read, T,
                    brows(m.b_streams, T), RAD_W(m.w_final_r), RAD_W(m.w_final_n),
                    RAD_NONE, RAD_NONE, brows(m.b_final, T),
                    RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE);
    }

    if (batch->n_out > 0) {
        const int64_t R = batch->n_out;
        RAD_ISSUE_N(c, m.op_gather, R, brows(m.b_final, T),
                    praw(batch->out_ids, RAD_I32, R), brows(m.b_logit_in, R));
        if (m.lm_x12) {
            RAD_ISSUE_N(c, m.op_logits, R, brows(m.b_logit_in, R), RAD_W(m.w_lm), brows(m.b_logits_bf16, R));
            RAD_ISSUE_N(c, m.op_lcast, R, brows(m.b_logits_bf16, R), brows(m.b_logits, R));
        } else {
            RAD_ISSUE_N(c, m.op_logits, R, brows(m.b_logit_in, R), RAD_W(m.w_lm), brows(m.b_logits, R));
        }
    }
    m.calib.after_step(c, T);
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->draft_depth = (int)meta_text_geti(meta, "mtp_depth", 5);
    out->draft_depth_fixed = 0;
    return RAD_OK;
}

inline const RadChatFormat* chat_format(const RadModelMeta*) { return mistral5_chat_format(); }

}  /* namespace mistral5 */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(mistral5)
RAD_ARCH_CHAT_FORMAT(mistral5)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(mistral5, "mistral5", "", "0.1.0",
                "Mistral 5 Nano (NemoChonk-95B-A7B): 3-stream wide residual, GDP r=3, NoPE MQA+DSA, MXFP4 latent MoE, MTP")
#endif
