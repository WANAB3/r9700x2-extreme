/* museglimmer_ct.cpp -- Meta's Muse Glimmer 30B under compressed-tensors quantisation.
 *
 * The same graph arch/museglimmer/museglimmer.cpp declares at the unquantised release, with every trunk
 * linear encoding-aware (arch/gemma3's G3Linear shape, gemma4_bf16's G4Linear grids): the weight's
 * container encoding picks the op. Plain bf16 rides `gemm_nt`; the symmetric int4/int8 grid the
 * museglimmer-30b-w4a8 recipe writes (`codes=i4/i8 group=128 scale=f16`) rides quant_act_i8 +
 * gemm_nt_q at w4a8 / w8a8; asymmetric int4/int5 affine per
 * [1 x 128] (`codes=u4/u5 zero=u8 group=128 scale=f16`) rides quant_act_i8g + gemm_nt_q at
 * w4a8i8_asym / w5a8i8, with the a16 low-latency decode form w4a16_asym / w5a16 under 64 rows;
 * int8 a 128 (i8g) rides gemm_nt_q at i8a8. Anything else is refused by name. A vision linear is
 * BF16, or int8 with a bf16 scale per (row, 128 of K) read by gemm_i8a8_row; block FP8 is retired.
 * The stem, position table, norms and biases stay BF16 and are refused by name if quantised.
 *
 * Rotated i8a8h trunks are whole-trunk forms, detected from layer 0's q projection before any
 * activation is declared. IQ8R uses a 256-column scale group; computed-trellis IQR (including
 * IQ4R-V4) uses 128. Both reuse LinearQ's encoding-aware IQR views and GEMMs. The two centered
 * pre-norms produce rotated int8 pairs, the gated product produces the down-projection pair, and
 * o_proj quantises its gated attention input. q, gate, k and v share one pair. Every trunk linear
 * must use the same rotated family; mixed encodings fail at declaration with the offending name.
 *
 * The lm_head is declared at whatever the model holds (weight_codes_dtype): bf16, or a recipe-made
 * int8 head (`codes=i8 group=128 scale=bf16`), which `logits_gemm` then reads with the int8 head
 * kernel. The drafter reads the same declared head.
 */
#include <arch/rad_arch.h>
#include "../qwen4exp_fp8/rad_qsa.h"
#include <arch/rad_linear.h>
#include <arch/rad_block_hc.h>
#include "rad_block_museglimmer_vision.h"
#include <arch/rad_block_dflash2.h>
#include <arch/rad_block_dflash1.h>
#include <arch/rad_calib_full.h>
#include "rad_museglimmer_chat.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace museglimmer {

using namespace rad::arch;

static bool muse_draft_is_dflash2(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2");
}

/* The family's shape, as the bf16 plugin states it: 52 layers, hidden 6656, ffn 19968, vocab
 * 202048; sliding_window 2048 with the sliding layers owning the rotary; q and the output gate
 * separate checkpoint tensors; four centered norms a layer; a weightless q/k RMS norm with
 * qk_scale_factor on the query; a weightless embedding norm; a plain-gain final norm carrying
 * output_multiplier before the tanh softcap.
 */

/* ---- one trunk linear, encoding-aware (shared with gemma3 / gemma4 via rad_gemma_linear.h). */
#include <arch/rad_gemma_linear.h>
using MlLinear = G4Linear;

/* One trunk layer. The rope ops exist only where layer_rope_theta says so; the branch is fixed
 * per layer by the model. */
struct Layer {
    int full = 0;      /* full attention (no window, no rope in this family) */
    int rope = 0;      /* carries a rotary (the sliding layers) */

    rad_weight w_norm = 0, w_post = 0;
    rad_weight w_fnorm = 0, w_fpost = 0;
    MlLinear lq, lgate, lk, lv, lo, lgu, ldown;

    /* The seven rotated linears in an IQ8R or IQR trunk, at gemm_nt_q i8a8h. The pre-norms
     * write their int8 pair as rmsnorm_had_quant_i8g when available; the gated product writes the
     * down-projection pair as gated_had_quant_i8g. Otherwise the first consumer quantises with
     * had_quant_act_i8g. `rot_group` is 256 for IQ8R, 128 for computed-trellis IQR. */
    LinearQ    rq, rgate, rk, rv, ro, rgu, rdown;
    NormQuant nq_attn, nq_ffn;
    GateQuant gq_ffn;
    HcProject proj{};

    rad_op op_norm = 0, op_anorm_q8 = 0, op_qkvg_multi = 0, op_qg_multi = 0, op_kv_multi = 0, op_qkr_kv = 0;
    rad_op op_o_wide = 0, op_down_wide = 0;
    rad_op op_qn = 0, op_kn = 0, op_rq = 0, op_rk = 0;
    QsaIndexer qsa{};
    rad_buf b_l2_mid = 0, b_l2_rad = 0, b_l2_tag = 0;
    rad_op op_kv = 0, op_attn = 0, op_attn_ghq = 0, op_attn_qsa_ghq = 0, op_attn_qsa_tghq = 0, op_attn_tree = 0, op_attn_tree_ghq = 0, op_gq = 0, op_sig = 0, op_mul = 0;
    rad_op op_ar = 0, op_post = 0, op_ar_post = 0, op_add = 0;
    rad_op op_fnorm = 0, op_fnorm_q8 = 0, op_ar_fnorm_q8 = 0, op_ar_fnorm_q8_rs = 0, op_ar_fnorm_q8_pipe = 0;
    rad_op op_gug = 0, op_act = 0;
    int64_t multi_rows = 0, qg_multi_rows = 0, kv_multi_rows = 0, gated_rows = 0;
    rad_op op_far = 0, op_fpost = 0, op_far_post = 0, op_far_post_add = 0, op_fadd = 0;
    rad_op op_far_anorm_q8 = 0, op_far_anorm_q8_rs = 0, op_far_anorm_q8_pipe = 0;

    /* The layer's calibration inputs (rad_calib_full.h): -1 where the run does not record it. */
    int cs_in = -1, cs_o = -1, cs_mlp = -1, cs_down = -1;
};

struct Model {
    Names nm{""};
    Geom  g{};        /* the trunk geometry, the rank's shard of it */
    Geom  g_rope{};   /* the same, with the sliding layers' rotary base (decl_rope reads theta) */
    float qk_mult  = 0;   /* qk_scale_factor */
    float post_eps = 0;   /* post_norm_eps */
    float out_mult = 0;   /* output_multiplier */
    float softcap  = 0;   /* final_logit_softcapping; 0: none */
    int64_t window = 0;   /* sliding_window */

    rad_kvgroup kv_win = 0, kv_full = 0;

    /* Optional QSA (Qwen Sparse Attention) indexer on the full-attention layers. */
    bool               qsa_on = false;
    Geom               g_qsa{};
    QsaIndexer::Config qsacfg{};
    QsaIndexer::Wire   qsaw{};
    rad_kvgroup        kv_qsa_bkey = 0;
    int64_t            qsa_exact_to = 0;
    rad_buf            b_qsa_in = 0, b_qsa_cs = 0;
    rad_op             op_qsa_cs = 0;
    rad_buf            b_qsa_win_cu = 0;
    int32_t*           qsa_win_cu_h = nullptr;
    bool               qsa_win_cu_tried = false;
    int32_t*           qsa_wmeta_h = nullptr;
    bool               qsa_wmeta_tried = false;
    uint32_t           qsa_wmeta_ring = 0;
    static constexpr int64_t kQsaRows = 256;
    int64_t qsa_rows() const { return g.max_seqs > kQsaRows ? g.max_seqs : kQsaRows; }
    int64_t qsa_gq_rows() const { return g.max_tok > qsa_rows() ? g.max_tok : qsa_rows(); }

    /* the residual stream, control-vector switch, and the two vocabulary edges */
    rad_buf b_x = 0, b_proj_on = 0, b_h = 0, b_hout = 0, b_logits = 0;
    rad_buf b_q = 0, b_gate = 0, b_k = 0, b_v = 0, b_attn = 0;
    rad_buf b_gu = 0, b_ffn = 0;

    /* A whole-trunk rotated-int8 mode selected from layer 0's q projection. `iq8r` is the
     * wide-group (256) case; IQR-V4 is computed trellis/MAD at group 128. */
    bool   rotated_i8 = false, iq8r = false, iq8r_v4 = false, iqr_v4 = false;
    int64_t rot_group = RAD_SCALE_GROUP;
    ActQ a_h{}, a_attn{}, a_ffn{};

    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_embed_norm = 0, op_ar_ov = 0;
    rad_op op_final_norm = 0, op_gather = 0, op_logits = 0, op_cap = 0;

    /* 2-lane ping-pong prefill (step_pipelined) with 2-shot INT8+Scale All-Gather. */
    bool     pipe_on = false;
    rad_buf  b_pipe_cu = 0;
    int32_t* pipe_ring = nullptr;
    uint32_t pipe_ring_idx = 0;
    bool     pipe_noted = false;
    bool     pipe_serial_noted = false;

    /* ---- media (arch/museglimmer/rad_block_museglimmer_vision.h): the vision tower and the scatter of
     * its rows, declared only when the container carries a tower and the deployment asked for
     * media. The tower is declared last, so its activations share the arena with every buffer
     * above. */
    bool      media = false;
    rad_op    op_media_rows = 0;
    MuseTower vit{};

    /* ---- Meta's DFlash or incoai's DFlash2, selected by draft.architectures. */
    bool        have_df = false, have_df2 = false, tree = false;
    MuseDflash  df{};
    MuseDflash::Wire dfw{};
    Dflash2     df2{};
    Dflash2::Wire df2w{};
    MuseTaps    taps{};
    rad_kvgroup kv_draft = 0;

    std::vector<Layer> layers;

    /* --calib-dir: the whole Hessian of every linear's input over a --calib-corpus run. */
    CalibFull calib;
    int       cs_head = -1;
};

/* Declare runs once per rank of an instance, on the rank's own thread (spec §1, §9); every
 * instance's state is its slot's (rad_build_slot / rad_slot). */
static Model g_model[MAX_SLOTS];

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    if (m.pipe_ring) {
        rad_dev_free(m.pipe_ring, RAD_MEM_HOST_PINNED);
        m.pipe_ring = nullptr;
    }
    if (m.qsa_win_cu_h) {
        rad_dev_free(m.qsa_win_cu_h, RAD_MEM_HOST_PINNED);
        m.qsa_win_cu_h = nullptr;
    }
    if (m.qsa_wmeta_h) {
        rad_dev_free(m.qsa_wmeta_h, RAD_MEM_HOST_PINNED);
        m.qsa_wmeta_h = nullptr;
    }
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    /* A routed model is not this family. */
    if (meta->n_expert > 0) {
        fprintf(stderr, "radiance: museglimmer refuses a checkpoint with %lld experts\n",
                (long long)meta->n_expert);
        return RAD_E_UNSUPPORTED;
    }

    Geom&  g  = m.g;
    Names& nm = m.nm;

    /* ---- the family's own config. Everything that changes the mathematics is required or read
     * from the family defaults the reference config class states; a wrong default yields fluent
     * wrong text, so nothing here falls back to a "reasonable" value silently. */
    m.qk_mult  = (float)meta_text_getf(meta, "qk_scale_factor", 3.87);
    m.post_eps = (float)meta_text_getf(meta, "post_norm_eps", 1e-8);
    m.out_mult = (float)meta_text_getf(meta, "output_multiplier", 0.19611613513818404);
    m.softcap  = (float)meta_text_getf(meta, "final_logit_softcapping", 20.0);
    m.window   = meta_text_geti(meta, "sliding_window", 2048);
    const double theta_rope = meta_text_getf(meta, "rope_parameters.rope_theta",
                                    meta_text_getf(meta, "rope_theta", 0.0));
    if (!(m.qk_mult > 0.0f) || !(m.out_mult > 0.0f) || !(m.post_eps > 0.0f) || m.window <= 0 ||
        !(theta_rope > 0.0)) {
        fprintf(stderr, "radiance: museglimmer: qk_scale_factor %g output_multiplier %g "
                        "post_norm_eps %g sliding_window %lld rope theta %g are all required\n",
                (double)m.qk_mult, (double)m.out_mult, (double)m.post_eps,
                (long long)m.window, theta_rope);
        return RAD_E_INVAL;
    }
    if (g.rope_mc) {
        fprintf(stderr, "radiance: museglimmer: the trunk has one-component rotary; a container "
                        "with mrope_section is not this family\n");
        return RAD_E_UNSUPPORTED;
    }

    /* The rotary width is the full head: rope_parameters has no partial_rotary_factor and the
     * reference rotates all of head_dim. */
    const int64_t n_rot = g.head_dim;

    /* ---- layer kinds. The config ships `layer_types`; where it does not (a GGUF container), the
     * interval rule stands in. The two must agree where both exist: the schedule decides which
     * layers keep a long context, and a wrong layer still generates fluent text. */
    std::vector<int> full;
    const char* kinds = meta_text_gets(meta, "layer_types", nullptr);
    if (kinds && *kinds)
        RAD_ARCH_TRY(parse_layer_kinds("museglimmer", kinds, {"full_attention"},
                                       "sliding_attention", &full));
    const int64_t interval = 4;
    if ((int64_t)full.size() < g.n_layer) {
        full.assign((size_t)g.n_layer, 0);
        for (int64_t l = 0; l < g.n_layer; ++l) full[(size_t)l] = is_full_attention(l, interval);
        if (kinds && *kinds)
            rad_note(b, "the container's layer_types named %zu layers and the model has %lld; "
                        "building the full-attention layers by the interval %lld",
                    full.size() - (size_t)g.n_layer + (size_t)g.n_layer, (long long)g.n_layer,
                    (long long)interval);
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l) {
            if ((full[(size_t)l] != 0) != is_full_attention(l, interval)) {
                fprintf(stderr, "radiance: museglimmer: layer_types makes layer %lld %s and "
                                "full_attention_interval %lld makes it %s\n",
                        (long long)l, full[(size_t)l] ? "full" : "sliding", (long long)interval,
                        is_full_attention(l, interval) ? "full" : "sliding");
                return RAD_E_UNSUPPORTED;
            }
        }
    }

    /* Per-layer rotary: the shipped `layer_rope_theta`, else the family pattern (theta on the
     * sliding layers, 0 -- NoPE -- on the full ones). */
    std::vector<float> theta((size_t)g.n_layer, 0.0f);
    const char* thetas = meta_text_gets(meta, "layer_rope_theta", nullptr);
    if (thetas && *thetas) {
        size_t i = 0;
        for_each_token(thetas, [&](const char* t, size_t n) {
            if (i >= theta.size()) return false;
            const std::string tok(t, n);
            char* e = nullptr;
            const double v = std::strtod(tok.c_str(), &e);
            theta[i++] = e == tok.c_str() ? -1.0f : (float)v;
            return true;
        });
        if (i < theta.size()) {
            fprintf(stderr, "radiance: museglimmer: layer_rope_theta names %zu layers and the "
                            "model has %lld\n", i, (long long)g.n_layer);
            return RAD_E_INVAL;
        }
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l)
            theta[(size_t)l] = full[(size_t)l] ? 0.0f : (float)theta_rope;
    }
    for (int64_t l = 0; l < g.n_layer; ++l) {
        if (!(theta[(size_t)l] >= 0.0f)) {
            fprintf(stderr, "radiance: museglimmer: layer_rope_theta[%lld] is not a number\n",
                    (long long)l);
            return RAD_E_INVAL;
        }
    }

    /* The rotary scaling is read into the rope Geom, against the sliding layers' own base: the
     * extension reaches their rope and leaves the NoPE full layers untouched (they have no rotary
     * to scale); the mechanical extension past the trained positions is the no-keys default. */
    m.g_rope          = g;
    m.g_rope.theta    = (float)theta_rope;
    RAD_ARCH_TRY(yarn_from(m.g_rope, meta, "", g.head_dim));

    const int64_t q_dim  = g.q_dim();
    const int64_t kv_dim = g.kv_dim();

    /* ---- two KV groups (spec §7.2): the sliding layers' pool recycles blocks below the window,
     * the full layers' does not. A group with no bound layers is a declare error. */
    const char* qsa_env = std::getenv("RADIANCE_MUSE_QSA");
    const bool allow_qsa = !qsa_env || std::strcmp(qsa_env, "0") != 0;
    const int64_t qsa_budget = meta_text_geti(meta, "indexer_budget", 0);
    const int64_t qsa_ratio  = meta_text_geti(meta, "indexer_compress_ratio", 0);
    const int64_t qsa_heads  = meta_text_geti(meta, "indexer_n_heads", 0);
    const int64_t qsa_hdim   = meta_text_geti(meta, "indexer_head_dim", 0);
    const int64_t qsa_rot    = meta_text_geti(meta, "indexer_rotary_dim", 64);
    const double  qsa_theta  = meta_text_getf(meta, "indexer_rope_theta", 10000000.0);
    if (allow_qsa && qsa_budget > 0 && qsa_ratio > 0 && qsa_heads > 0 && qsa_hdim > 0) {
        m.qsa_on            = true;
        m.g_qsa             = g;
        m.g_qsa.theta       = (float)qsa_theta;
        m.g_qsa.rope_scale  = 1.0f;
        std::snprintf(m.g_qsa.rope_mode, sizeof m.g_qsa.rope_mode, "neox");
        m.g_qsa.wadd_qk     = 1.0f;
        m.g_qsa.w_bf16      = true;
        m.qsacfg.budget     = qsa_budget;
        m.qsacfg.ratio      = qsa_ratio;
        m.qsacfg.heads      = qsa_heads;
        m.qsacfg.head_dim   = qsa_hdim;
        m.qsacfg.rot        = qsa_rot;
        m.qsacfg.mode       = "neox";
        m.qsacfg.topk       = qsa_budget / qsa_ratio;
        m.qsacfg.max_blocks = (g.max_ctx + qsa_ratio - 1) / qsa_ratio;
        m.qsacfg.max_work   = (g.max_tok + qsa_ratio - 1) / qsa_ratio +
                              g.max_seqs * ((g.max_spec + qsa_ratio) / qsa_ratio + 2);
        m.qsacfg.ring       = qsa_ratio + 2 * (g.max_spec + 1) + 2;
        m.qsacfg.attn_head_dim  = g.head_dim;
        m.qsacfg.attn_n_head_kv = g.n_head_kv;
        const char* qh_env = std::getenv("RADIANCE_QSA_HIER");
        if (qh_env && std::strcmp(qh_env, "exact") == 0)
            m.qsacfg.hier_mode = (qsa_hdim == 128 && qsa_heads == 4 && (qsa_ratio == 4 || qsa_ratio == 8)) ? 1 : 0;
        else if (qh_env && std::strcmp(qh_env, "topn") == 0)
            m.qsacfg.hier_mode = (qsa_hdim == 128 && qsa_heads == 4 && (qsa_ratio == 4 || qsa_ratio == 8)) ? 2 : 0;
        else
            m.qsacfg.hier_mode = 0;
        const char* nsup_env = std::getenv("RADIANCE_MUSE_QSA_NSUP");
        const int64_t nsup_v = (nsup_env && *nsup_env) ? std::atoll(nsup_env) : 48;
        m.qsacfg.hier_group      = 16;
        m.qsacfg.hier_nsup       = nsup_v >= 32 ? nsup_v : 48;
        m.qsacfg.hier_min_blocks = 768;
        m.qsacfg.l2_rows         = g.max_tok;
        m.qsa_exact_to           = qsa_budget + qsa_ratio - 1;
    }

    const uint32_t kvdt = rad_kv_cache_dtype(ctx, RAD_BF16);
    RadKVGroupDecl sd{};
    sd.kind      = RAD_KV_WINDOW;
    sd.dtype     = kvdt;
    sd.window    = m.window;
    sd.n_head_kv = g.n_head_kv;
    sd.head_dim  = g.head_dim;
    m.kv_win = rad_decl_kv_group(b, nm.f("kv_sliding"), &sd);
    RadKVGroupDecl gd{};
    gd.kind      = RAD_KV_FULL;
    gd.dtype     = kvdt;
    gd.n_head_kv = g.n_head_kv;
    gd.head_dim  = g.head_dim;
    if (!m.qsa_on) {
        m.kv_full = rad_decl_kv_group(b, nm.f("kv_full"), &gd);
    }
    g.kv_dtype = rad_dtype_name(kvdt);
    if (m.kv_win == 0 || (!m.qsa_on && m.kv_full == 0)) {
        fprintf(stderr, "radiance: museglimmer: a KV group failed to declare\n");
        return RAD_E_INVAL;
    }

    /* ---- the trunk's form, read from layer 0's q projection before any activation is declared:
     * IQ8R and computed-trellis IQR activations carry an int8 code pair. The probe maps layer 0's
     * q weight, so neither linear maps it again. */
    const char* const pre = "model.language_model.layers";
    m.layers.resize((size_t)g.n_layer);
    RAD_ARCH_TRY(m.layers[0].rq.probe(b, nm, g, nm.f("blk.0.attn_q"),
                                      { nm.ckpt("%s.0.self_attn.q_proj.weight", pre) }));
    {
        RadEncoding e0{};
        const bool known = weight_enc(b, nm.f("blk.0.attn_q.weight"), &e0);
        const W8hForm form = known ? linear_w8h_form(e0) : W8hForm::None;
        m.iq8r = known && linear_is_iq8r(e0);
        m.iq8r_v4 = known && !m.iq8r && form == W8hForm::I8 &&
                    linear_w8h_group(e0) == RAD_SCALE_GROUP;
        m.iqr_v4 = known && !m.iq8r && !m.iq8r_v4 &&
                   ((form == W8hForm::Trellis && linear_w8h_mad(e0)) ||
                    ((form == W8hForm::Table || form == W8hForm::Zero || form == W8hForm::Signed) &&
                     linear_w8h_group(e0) == RAD_SCALE_GROUP));
        m.rotated_i8 = m.iq8r || m.iq8r_v4 || m.iqr_v4;
        if (m.rotated_i8) m.rot_group = linear_w8h_group(e0);
    }
    if (m.rotated_i8 && (g.n_embd % m.rot_group || q_dim % m.rot_group ||
                         g.n_ff % m.rot_group)) {
        fprintf(stderr, "radiance: museglimmer: the rotated trunk's %lld-column activation group "
                        "does not divide this rank's widths (hidden %lld, attention %lld, "
                        "feed-forward %lld)\n", (long long)m.rot_group, (long long)g.n_embd,
                (long long)q_dim, (long long)g.n_ff);
        return RAD_E_UNSUPPORTED;
    }

    /* ---- activation buffers, sized at max_tok and shared by every layer; liveness over the
     * declared read and write sets fits them in one arena (spec §3.1). */
    m.b_x    = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_h    = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.b_q    = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.b_gate = decl_b(b, nm.f("attn_gate"),g.act_dtype, {g.max_tok, q_dim});
    m.b_k    = decl_b(b, nm.f("attn_k"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_v    = decl_b(b, nm.f("attn_v"),   g.act_dtype, {g.max_tok, kv_dim});
    m.b_attn = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});
    m.b_gu   = decl_b(b, nm.f("gate_up"),  g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.b_ffn  = decl_b(b, nm.f("ffn"),      g.act_dtype, {g.max_tok, g.n_ff});
    if (m.qsa_on) {
        const int64_t hd = m.qsacfg.head_dim, rt = m.qsacfg.ratio, wk = m.qsacfg.max_work;
        m.b_qsa_in   = decl_b(b, nm.f("qsa_in"),    g.act_dtype, {g.max_tok, g.n_embd});
        m.qsaw.qk    = decl_b(b, nm.f("qsa_qk"),    g.act_dtype, {g.max_tok, (m.qsacfg.heads + 1) * hd});
        m.qsaw.q     = decl_b(b, nm.f("qsa_q"),     g.act_dtype, {g.max_tok, m.qsacfg.heads * hd});
        m.qsaw.stage = decl_b(b, nm.f("qsa_stage"), g.act_dtype, {wk * rt, hd});
        m.qsaw.page  = decl_b(b, nm.f("qsa_page"),  RAD_I32,     {wk});
        m.qsaw.bpos  = decl_b(b, nm.f("qsa_bpos"),  RAD_I32,     {wk});
        m.qsaw.nc    = decl_b(b, nm.f("qsa_nc"),    RAD_I32,     {g.max_seqs});
        const char* tps_env = std::getenv("RADIANCE_QSA_TP_SPLIT");
        const bool want_tp_qsa = (!tps_env || std::strcmp(tps_env, "0") != 0) &&
                                 g.world == 2 && m.qsacfg.hier_mode == 0 &&
                                 m.qsacfg.topk <= 512 && m.qsacfg.max_blocks > 0 &&
                                 rad_op_declared(b, "qsa_select_local") &&
                                 rad_op_declared(b, "qsa_select_merge");
        int64_t qsa_rows = g.max_tok;
        int64_t qsa_cols = m.qsacfg.max_blocks;
        if (want_tp_qsa) {
            qsa_cols = ((m.qsacfg.max_blocks + 1) / 2 + 31) & ~int64_t(15);
            const int64_t pr_cap = (m.qsacfg.ratio >= 8 && m.qsacfg.max_blocks >= 4096 && qsa_cols <= 66000) ? 128 : 64;
            if (qsa_rows > pr_cap) qsa_rows = pr_cap;
            m.qsacfg.score_cols = qsa_cols;
            const int64_t tp_rw = 2 * m.qsacfg.topk + 4;
            m.qsaw.tp_loc  = decl_b(b, nm.f("qsa_tp_loc"),  RAD_F32, {g.max_tok, tp_rw});
            m.qsaw.tp_gath = decl_b(b, nm.f("qsa_tp_gath"), RAD_F32, {g.max_tok, 2 * tp_rw});
        } else {
            int64_t cap_mib = 512;
            if (const char* cev = std::getenv("RADIANCE_QSA_SCORE_MIB"))
                cap_mib = std::strtoll(cev, nullptr, 10);
            if (cap_mib > 0 && m.qsacfg.max_blocks > 0 &&
                qsa_rows * m.qsacfg.max_blocks * 4 > (cap_mib << 20)) {
                int64_t cap_rows = ((cap_mib << 20) / 4) / m.qsacfg.max_blocks;
                const int64_t min_r = g.max_tok < 64 ? g.max_tok : 64;
                if (cap_rows < min_r) cap_rows = min_r;
                if (cap_rows < qsa_rows) qsa_rows = cap_rows;
            }
        }
        m.qsacfg.plane_rows = qsa_rows < g.max_tok ? qsa_rows : 0;
        m.b_qsa_win_cu = decl_b(b, nm.f("qsa_win_cu"), RAD_I32, {2}, RAD_BUF_PERSIST);
        m.qsaw.wcu     = decl_b(b, nm.f("qsa_wcu"),    RAD_I32, {g.max_seqs + 1});
        const int64_t qsa_pr_eff = qsa_rows > 0 ? qsa_rows : 64;
        const int64_t qsa_wmeta_cap = ((g.max_tok + qsa_pr_eff - 1) / qsa_pr_eff + 4) * 2;
        m.qsaw.wmeta   = decl_b(b, nm.f("qsa_wmeta"),  RAD_I32, {qsa_wmeta_cap}, RAD_BUF_PERSIST);
        m.qsaw.score   = decl_b(b, nm.f("qsa_score"),  RAD_F32, {qsa_rows, qsa_cols});
        if (m.qsacfg.hier_mode > 0) {
            const int64_t max_sb = (m.qsacfg.max_blocks + m.qsacfg.hier_group - 1) / m.qsacfg.hier_group;
            m.qsaw.l2_ub = decl_b(b, nm.f("qsa_l2_ub"), RAD_F32, {m.qsacfg.l2_rows, max_sb});
        }
        if (ctx->draft_tree != 0 && ctx->max_spec > 0 && (rt == 4 || rt == 8)) {
            const int64_t thi = g.max_tok < 64 ? g.max_tok : 64;
            m.qsaw.tree_bk = decl_b(b, nm.f("qsa_tree_bk"), g.act_dtype, {thi * 17, hd});
            m.qsaw.tree_kv = decl_b(b, nm.f("qsa_tree_kv"), g.act_dtype,
                                    {thi * 18, g.n_head_kv, rt, 2 * g.head_dim});
        }
        m.qsaw.sel     = decl_b(b, nm.f("qsa_sel"),    RAD_I32, {g.max_tok, m.qsacfg.topk + 1});
        m.qsaw.nsel    = decl_b(b, nm.f("qsa_nsel"),   RAD_I32, {g.max_tok});
        m.qsaw.sequ    = decl_b(b, nm.f("qsa_sequ"),   RAD_I32, {g.max_tok});
    }
    /* Rotated int8 pairs, one scale per row and `rot_group` columns. The two centered pre-norms
     * can fuse normalization and quantisation; the gated product can fuse its quantiser. The
     * attention gate/multiply stays BF16, so o_proj quantises that product separately. */
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    const rad_buf row_gates = HcProject::declare_row_gates(b, nm.f("cvec_row_gates"), g, ctx->cvec);
    if (m.rotated_i8) {
        m.a_h.x = m.b_h;
        RAD_ARCH_TRY(m.a_h.declare_qs(b, nm, g, "h", g.n_embd, 0, true, false, m.rot_group));
        m.a_h.q8_fed = m.a_h.q8_rot = rad_op_declared(b, "rmsnorm_had_quant_i8g") != 0;
        m.a_attn.x = m.b_attn;
        RAD_ARCH_TRY(m.a_attn.declare_qs(b, nm, g, "attn_out", q_dim, 0, true, false,
                                         m.rot_group));
        m.a_attn.q8_fed = m.a_attn.q8_rot =
            rad_op_declared(b, "gate_had_quant_i8g") != 0 &&
            rad_op_declared(b, "had_quant_act_i8g") != 0;
        m.a_ffn.x = m.b_ffn;
        RAD_ARCH_TRY(m.a_ffn.declare_qs(b, nm, g, "ffn", g.n_ff, 0, true, false, m.rot_group));
        m.a_ffn.q8_fed = m.a_ffn.q8_rot = rad_op_declared(b, "gated_had_quant_i8g") != 0;
    }
    /* The lm_head runs over the sampled rows only (RadBatch::out_ids), not the whole step. */
    m.b_hout   = decl_b(b, nm.f("h_out"),   g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.b_logits = decl_b(b, nm.f("logits"),  RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the drafter's taps, declared before the trunk's layers: the buffer planner takes
     * lifetimes in declaration order (see the bf16 plugin's note). */
    if (ctx->max_spec > 0 && m.taps.read(meta, g.n_layer) > 0) {
        RAD_ARCH_TRY(m.taps.declare(b, nm, g, g.max_tok, m.b_x, g.act_dtype));
        if (m.taps.n <= 0) {
            fprintf(stderr, "radiance: museglimmer: the container carries a drafter whose "
                            "draft.target_layer_ids name no layer of this %lld-layer trunk\n",
                    (long long)g.n_layer);
            return RAD_E_INVAL;
        }
    }


    /* ---- vocabulary edges, both row-sharded. The 30B does not tie its head; the second source
     * serves family members that do, first present wins. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"),
                          nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"),
                          nm.ckpt("model.language_model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.language_model.embed_tokens.weight")));

    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    /* A plain RMSNorm with a gain: declared at f32, cast at load, read with wadd 0. */
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_lm_head  = decl_w(b, nm.f("output.weight"),
                          weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                          {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});

    /* Calibration begin before pipe_on check so --calib-dir disables pipelined prefill cleanly. */
    RAD_ARCH_TRY(m.calib.begin(b, nm, g, ctx, g.n_layer,
                               std::max({g.n_embd, q_dim * g.world, g.n_ff * g.world}),
                               std::max({g.n_embd, q_dim * g.world, g.n_ff * g.world})));

    const char* far_env = std::getenv("RADIANCE_MUSE_FUSE_FAR");
    const bool want_far = (!far_env || std::strcmp(far_env, "0") != 0) &&
                          g.world == 2 && m.rotated_i8 && m.a_h.q8_fed &&
                          g.head_dim == 128 && g.gqa() == 16 &&
                          rad_op_declared(b, "ar_rmsnorm_had_quant_i8g");
    const bool cvec_simple_ok = !ctx->cvec ||
                                (ctx->cvec->mode != RAD_CVEC_MODE_CAST &&
                                 ctx->cvec->tgate_n_gates <= 0 &&
                                 !ctx->cvec->per_stream &&
                                 (ctx->cvec->rank <= 1));
    const char* pipe_env = std::getenv("RADIANCE_MUSE_PIPE");
    const bool want_pipe = (!pipe_env || std::strcmp(pipe_env, "0") != 0);
    m.pipe_on = want_pipe &&
                want_far && cvec_simple_ok && !m.calib.on &&
                g.wire_exact && g.max_tok >= 1024;

    if (m.pipe_on) {
        RAD_ARCH_TRY(rad_lane1_window_begin(b));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_x));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_h));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.q8));
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.a_h.s8));
        if (m.b_qsa_in) RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_qsa_in));
        if (m.b_proj_on) RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_proj_on));
        m.b_pipe_cu = decl_b(b, nm.f("pipe_cu"), RAD_I32, {7});
        RAD_ARCH_TRY(rad_buf_concurrent(b, m.b_pipe_cu));
    }

    if (g.world > 1)
        m.op_embed_ar = decl_all_reduce_exact(b, g, m.b_x);
    /* The embedding norm, after the vocabulary shard's reduction: a weightless RMS norm at
     * rms_norm_eps, in place. Weightless because MuseGlimmerTextNormedEmbedding has no gain. */
    m.op_embed_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                         {m.b_x}, {m.b_x});

    /* The encoder's rows overwrite the lookup before its reduction (as rad_block_vit.h's
     * MediaRows): declared only when the tower is served, issued on the passes that carry rows,
     * so the reduction counts each row once. */
    m.media = MuseTower::present(meta) && ctx->max_enc_patches > 0;
    if (m.media)
        m.op_media_rows = rw(b, RAD_OP(b, "scatter_rows",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.b_x}, {m.b_x});

    if (m.pipe_on)
        m.op_ar_ov = decl_all_reduce_overlap(b, g, m.b_h, 1);

    if (m.qsa_on && g.max_tok > 0 && rad_op_declared(b, "rope_table")) {
        m.b_qsa_cs = decl_b(b, nm.f("qsa_rope_cs"), RAD_F32,
                            {rope_table_rows(m.g_qsa), m.qsacfg.rot});
        const rad_op hcs = decl_rotary(
            b, m.g_qsa, "rope_table",
            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                       RAD_INT("rot", m.qsacfg.rot), RAD_F64("theta", m.g_qsa.theta),
                       RAD_F64("scale", m.g_qsa.rope_scale), RAD_STR("dtype", "f32")),
            RAD_NOWEIGHTS, /*optional=*/true);
        if (hcs && rad_op_resolved(b, hcs)) {
            m.op_qsa_cs = rw(b, hcs, {}, {m.b_qsa_cs});
            m.qsaw.cos_sin = m.b_qsa_cs;
            m.qsacfg.qprep_rows = g.max_tok;
        }
    }

    /* ---- the layers. */
    /* The attention scale stays 1/sqrt(head_dim): the query's qk_scale_factor rides the q norm's
     * `mult`. */

    /* One rotated linear: wide-group IQ8R (256) stays IQ8R; group=128 FWHT-128 trunks may
     * freely mix i8 (IQ8R-V4) and computed MAD-trellis (u2..u7 IQR-V4) per linear since both
     * consume the exact same rotated int8 activation pair. */
    auto is_iqr_tiles = [&](const char* wn) -> bool {
        RadEncoding e{};
        if (!weight_enc(b, wn, &e)) return false;
        const W8hForm f = linear_w8h_form(e);
        if (f == W8hForm::Trellis && linear_w8h_mad(e)) return true;
        if (f == W8hForm::Table && e.n_planes >= 2 &&
            (e.plane[0].dtype == RAD_U4 || e.plane[0].dtype == RAD_U5))
            return true;
        return false;
    };
    auto rot_multi_key = [&](const char* wn) -> uint64_t {
        RadEncoding e{};
        if (!weight_enc(b, wn, &e)) return 0ULL;
        const uint64_t f = (uint64_t)linear_w8h_form(e);
        const uint64_t dt = e.n_planes > 0 ? (uint64_t)e.plane[0].dtype : 0ULL;
        const RadEncPlane* sc = rad_enc_plane(&e, "scale");
        const uint64_t sdt = sc ? (uint64_t)sc->dtype : 0ULL;
        return (f << 32) | (dt << 16) | sdt;
    };
    auto rot_linear = [&](int64_t l, LinearQ& L, const char* base,
                          std::initializer_list<const char*> src, int64_t n_out, int64_t n_in,
                          int shard, const ActQ& a, rad_buf y,
                          std::initializer_list<int64_t> parts) -> int {
        if (!L.mapped) RAD_ARCH_TRY(L.probe(b, nm, g, base, src));
        const char* wn = nm.f("%s.weight", base);
        RadEncoding e{};
        const bool known = weight_enc(b, wn, &e);
        const W8hForm form = known ? linear_w8h_form(e) : W8hForm::None;
        const bool is_i8_g128 = form == W8hForm::I8 && !linear_is_iq8r(e);
        const bool is_mad_g128 = form == W8hForm::Trellis && linear_w8h_mad(e);
        const bool is_iqr_g128 = form == W8hForm::Table || form == W8hForm::Zero || form == W8hForm::Signed;
        const bool valid = known && (m.iq8r ? linear_is_iq8r(e)
                                            : ((m.iq8r_v4 || m.iqr_v4) && (is_i8_g128 || is_mad_g128 || is_iqr_g128)));
        if (!valid || linear_w8h_group(e) != m.rot_group) {
            char en[256] = "plain bf16";
            if (known) rad_enc_format(&e, en, sizeof en);
            fprintf(stderr, "radiance: '%s' is %s, which does not match this container's whole "
                            "rotated trunk (layer 0 attn_q selects %s)\n", wn, en,
                    m.iq8r ? "IQ8R" : (m.iq8r_v4 ? "IQ8R-V4/IQR-V4" : "computed-trellis IQR-V4/IQ8R-V4"));
            return RAD_E_DTYPE;
        }
        return L.declare(b, nm, g, base, n_out, n_in, shard, grp_layer((int)l), src, a, y, 0,
                         parts);
    };
    /* The pre-norms' geometry for NormQuant, which reads `wadd` from it: this family's input
     * and pre-feed-forward norms are centered, x_hat * (1 + w), at rms_norm_eps. */
    Geom gn = g;
    gn.wadd = 1.0f;

    for (int l = 0; l < g.n_layer; ++l) {
        Layer&   lay  = m.layers[(size_t)l];
        lay.full     = full[(size_t)l];
        lay.rope     = theta[(size_t)l] > 0.0f;
        const bool   glob = lay.full;
        const bool   has_qsa = glob && m.qsa_on;
        const int64_t kv_bs = has_qsa ? m.qsacfg.ratio : (int64_t)RAD_KV_BLOCK;
        rad_kvgroup  kg   = glob ? m.kv_full : m.kv_win;
        const Geom&  gr   = lay.rope ? m.g_rope : m.g;

        /* -- weights. Shapes are [out, in]; gemm_nt reads B transposed. The linears are declared
         * encoding-aware; the norm gains stay f32 whatever the trunk quantises. q is declared
         * first: gate, k and v quantise its same norm output and, on the grouped grids, read its
         * int8 pair (MlLinear::in_from). */
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),
                              nm.ckpt("%s.%lld.input_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_post.weight", l),
                              nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l),
                              nm.ckpt("%s.%lld.pre_feedforward_layernorm.weight", pre, (long long)l)));
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_post.weight", l),
                              nm.ckpt("%s.%lld.post_feedforward_layernorm.weight", pre, (long long)l)));

        lay.w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        lay.w_post = decl_w(b, nm.f("blk.%d.attn_post.weight", l), RAD_F32, {g.n_embd},
                            RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        lay.w_fnorm  = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        lay.w_fpost  = decl_w(b, nm.f("blk.%d.ffn_post.weight", l), RAD_F32, {g.n_embd},
                              RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));

        /* -- ops, in run order except attn_paged, declared before kv_store like every family: the
         * two touch disjoint buffers and the block size comes from the resolved kernel. */
        const bool rec_l = m.calib.records(l);
        /* A rotated trunk fuses the centered norm and its int8 pair into one pass, omitting
         * the unread bf16 plane unless calibration taps record it. */
        if (m.rotated_i8 && m.a_h.q8_fed) {
            const rad_op h = RAD_OP_OPT(
                b, "rmsnorm_had_quant_i8g",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", g.eps), RAD_INT("group", m.rot_group),
                           RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0)),
                RAD_WEIGHTS(lay.w_norm));
            if (h && rad_op_resolved(b, h)) {
                const rad_buf rd[1] = { m.b_x };
                const rad_buf y_dst = rec_l ? m.b_h : (has_qsa ? m.b_qsa_in : 0);
                const rad_buf wr[3] = { m.a_h.q8, m.a_h.s8, y_dst };
                rad_op_reads(b, h, rd, 1);
                rad_op_writes(b, h, wr, y_dst ? 3 : 2);
                lay.op_anorm_q8 = h;
            } else {
                RAD_ARCH_TRY(lay.nq_attn.declare(b, gn, lay.w_norm, m.b_x, m.a_h, g.n_embd));
            }
        } else {
            lay.op_norm = rw(b, RAD_OP(b, "rmsnorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_F64("eps", g.eps), RAD_F64("wadd", 1.0),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(lay.w_norm)),
                            {m.b_x}, {m.b_h});
        }
        const char* const src_q = nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l);
        const char* const src_gate =
            nm.ckpt("%s.%lld.self_attn.gate_proj.weight", pre, (long long)l);
        const char* const src_k = nm.ckpt("%s.%lld.self_attn.k_proj.weight", pre, (long long)l);
        const char* const src_v = nm.ckpt("%s.%lld.self_attn.v_proj.weight", pre, (long long)l);
        if (m.rotated_i8) {
            /* q, gate, k and v read one int8 pair of the norm output: the norm's, or q's own
             * quantiser's where the norm writes none. The three after q read it as fed. */
            ActQ h_shared = m.a_h;
            h_shared.q8_fed = h_shared.q8_rot = true;
            RAD_ARCH_TRY(rot_linear(l, lay.rq, nm.f("blk.%d.attn_q", (int)l), {src_q}, q_dim,
                                    g.n_embd, RAD_SHARD_ROW, m.a_h, m.b_q, {}));
            RAD_ARCH_TRY(rot_linear(l, lay.rgate, nm.f("blk.%d.attn_gate", (int)l), {src_gate},
                                    q_dim, g.n_embd, RAD_SHARD_ROW, h_shared, m.b_gate, {}));
            RAD_ARCH_TRY(rot_linear(l, lay.rk, nm.f("blk.%d.attn_k", (int)l), {src_k}, kv_dim,
                                    g.n_embd, RAD_SHARD_ROW, h_shared, m.b_k, {}));
            RAD_ARCH_TRY(rot_linear(l, lay.rv, nm.f("blk.%d.attn_v", (int)l), {src_v}, kv_dim,
                                    g.n_embd, RAD_SHARD_ROW, h_shared, m.b_v, {}));
            const char* qm_env = std::getenv("RADIANCE_MUSE_QKV_MULTI");
            const bool want_qkv_multi = !qm_env || std::strcmp(qm_env, "0") != 0;
            const bool qkv_lora = rad_lora_source_targeted(b, src_q) ||
                                  rad_lora_source_targeted(b, src_gate) ||
                                  rad_lora_source_targeted(b, src_k) ||
                                  rad_lora_source_targeted(b, src_v);
            if (want_qkv_multi && m.rotated_i8 && !qkv_lora && m.a_h.q8_fed &&
                (q_dim % 16) == 0 && (kv_dim % 16) == 0 &&
                !lay.rq.op_q && !lay.rgate.op_q && !lay.rk.op_q && !lay.rv.op_q &&
                !lay.rq.viewed && !lay.rgate.viewed && !lay.rk.viewed && !lay.rv.viewed &&
                rad_op_declared(b, "gemm_nt_q_multi")) {
                const bool qkv_128 = (q_dim % 128) == 0 && (kv_dim % 128) == 0;
                const uint64_t q_mk = rot_multi_key(nm.f("blk.%d.attn_q.weight", (int)l));
                const uint64_t g_mk = rot_multi_key(nm.f("blk.%d.attn_gate.weight", (int)l));
                const uint64_t k_mk = rot_multi_key(nm.f("blk.%d.attn_k.weight", (int)l));
                const uint64_t v_mk = rot_multi_key(nm.f("blk.%d.attn_v.weight", (int)l));
                const bool q_tr = is_iqr_tiles(nm.f("blk.%d.attn_q.weight", (int)l));
                const bool k_tr = is_iqr_tiles(nm.f("blk.%d.attn_k.weight", (int)l));
                if (q_mk != 0 && q_mk == g_mk && q_mk == k_mk && q_mk == v_mk) {
                    const int64_t m_cap_qkv = ((m.iq8r_v4 || m.iq8r || m.iqr_v4) && qkv_128) ? g.max_tok
                                            : (q_tr ? 256 : 64);
                    const int64_t m_hi = g.max_tok < m_cap_qkv ? g.max_tok : m_cap_qkv;
                    const rad_op hm = RAD_OP_OPT(
                        b, "gemm_nt_q_multi",
                        RAD_PARAMS(RAD_RANGE("M", 1, m_hi), RAD_INT("K", g.n_embd),
                                   RAD_INT("group", m.rot_group), RAD_STR("dtype", "i8a8h"),
                                   RAD_INT("N0", q_dim), RAD_INT("N1", q_dim),
                                   RAD_INT("N2", kv_dim), RAD_INT("N3", kv_dim),
                                   RAD_INT("src0", 0), RAD_INT("src1", 0),
                                   RAD_INT("src2", 0), RAD_INT("src3", 0)),
                        RAD_WEIGHTS(lay.rq.w, lay.rq.ws, lay.rgate.w, lay.rgate.ws,
                                    lay.rk.w, lay.rk.ws, lay.rv.w, lay.rv.ws));
                    if (hm && rad_op_resolved(b, hm)) {
                        lay.op_qkvg_multi = rw(b, hm, {m.a_h.q8, m.a_h.s8},
                                               {m.b_q, m.b_gate, m.b_k, m.b_v});
                        lay.multi_rows = m_hi;
                    }
                }
                if (!lay.op_qkvg_multi) {
                    if (q_mk != 0 && q_mk == g_mk) {
                        const int64_t m_cap_qg = ((m.iq8r_v4 || m.iq8r || m.iqr_v4) && qkv_128) ? g.max_tok
                                               : (q_tr ? 256 : 64);
                        const int64_t m_hi_qg = g.max_tok < m_cap_qg ? g.max_tok : m_cap_qg;
                        const rad_op hqg = RAD_OP_OPT(
                            b, "gemm_nt_q_multi",
                            RAD_PARAMS(RAD_RANGE("M", 1, m_hi_qg), RAD_INT("K", g.n_embd),
                                       RAD_INT("group", m.rot_group), RAD_STR("dtype", "i8a8h"),
                                       RAD_INT("N0", q_dim), RAD_INT("N1", q_dim),
                                       RAD_INT("src0", 0), RAD_INT("src1", 0)),
                            RAD_WEIGHTS(lay.rq.w, lay.rq.ws, lay.rgate.w, lay.rgate.ws));
                        if (hqg && rad_op_resolved(b, hqg)) {
                            lay.op_qg_multi = rw(b, hqg, {m.a_h.q8, m.a_h.s8}, {m.b_q, m.b_gate});
                            lay.qg_multi_rows = m_hi_qg;
                        }
                    }
                    if (k_mk != 0 && k_mk == v_mk) {
                        const int64_t m_cap_kv = ((m.iq8r_v4 || m.iq8r || m.iqr_v4) && qkv_128) ? g.max_tok
                                               : (k_tr ? 256 : 64);
                        const int64_t m_hi_kv = g.max_tok < m_cap_kv ? g.max_tok : m_cap_kv;
                        const rad_op hkv = RAD_OP_OPT(
                            b, "gemm_nt_q_multi",
                            RAD_PARAMS(RAD_RANGE("M", 1, m_hi_kv), RAD_INT("K", g.n_embd),
                                       RAD_INT("group", m.rot_group), RAD_STR("dtype", "i8a8h"),
                                       RAD_INT("N0", kv_dim), RAD_INT("N1", kv_dim),
                                       RAD_INT("src0", 0), RAD_INT("src1", 0)),
                            RAD_WEIGHTS(lay.rk.w, lay.rk.ws, lay.rv.w, lay.rv.ws));
                        if (hkv && rad_op_resolved(b, hkv)) {
                            lay.op_kv_multi = rw(b, hkv, {m.a_h.q8, m.a_h.s8}, {m.b_k, m.b_v});
                            lay.kv_multi_rows = m_hi_kv;
                        }
                    }
                }
            }
        } else {
            /* The linears, declared in run order after the norm that feeds them: q first, so
             * gate, k and v quantise its same norm output and, on the grouped grids, read its
             * int8 pair (MlLinear::in_from). o and down are cut along K, in whole scale groups.
             * Layer 0's q was mapped by the trunk probe. */
            if (l == 0)
                RAD_ARCH_TRY(lay.lq.declare(b, nm, g, nm.f("blk.%d.attn_q", (int)l), {}, q_dim,
                                            g.n_embd, RAD_SHARD_ROW, grp_layer((int)l), m.b_h,
                                            m.b_q));
            else
                RAD_ARCH_TRY(lay.lq.declare(b, nm, g, nm.f("blk.%d.attn_q", (int)l), {src_q},
                                            q_dim, g.n_embd, RAD_SHARD_ROW, grp_layer((int)l),
                                            m.b_h, m.b_q));
            RAD_ARCH_TRY(lay.lgate.declare(b, nm, g, nm.f("blk.%d.attn_gate", (int)l), {src_gate},
                              q_dim, g.n_embd, RAD_SHARD_ROW, grp_layer((int)l), m.b_h, m.b_gate,
                              {}, &lay.lq));
            RAD_ARCH_TRY(lay.lk.declare(b, nm, g, nm.f("blk.%d.attn_k", (int)l), {src_k},
                              kv_dim, g.n_embd, RAD_SHARD_ROW, grp_layer((int)l), m.b_h, m.b_k,
                              {}, &lay.lq));
            RAD_ARCH_TRY(lay.lv.declare(b, nm, g, nm.f("blk.%d.attn_v", (int)l), {src_v},
                              kv_dim, g.n_embd, RAD_SHARD_ROW, grp_layer((int)l), m.b_h, m.b_v,
                              {}, &lay.lq));
        }
        /* the q/k norms are weightless (no gain operand), the query carrying qk_scale_factor on
         * `mult`. Both run in place: a row's scale is computed before the row is written. */
        lay.op_qn = rw(b, RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                     RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                     RAD_F64("mult", (double)m.qk_mult), RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                      {m.b_q}, {m.b_q});
        lay.op_kn = rw(b, RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head_kv),
                                     RAD_INT("n", g.head_dim), RAD_F64("eps", g.eps),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_NOWEIGHTS),
                      {m.b_k}, {m.b_k});

        if (lay.rope) {
            lay.op_rq = rw(b, decl_rope(b, gr, g.max_tok, g.head_dim, g.n_head, 0, n_rot, "neox"),
                           {m.b_q}, {m.b_q});
            lay.op_rk = rw(b, decl_rope(b, gr, g.max_tok, g.head_dim, g.n_head_kv, 0, n_rot, "neox"),
                           {m.b_k}, {m.b_k});
        }

        if (glob && m.kv_full == 0) {
            m.kv_full = rad_decl_kv_group(b, nm.f("kv_full"), &gd);
            if (m.kv_full == 0) {
                fprintf(stderr, "radiance: museglimmer: kv_full failed to declare\n");
                return RAD_E_INVAL;
            }
            kg = m.kv_full;
        }
        lay.op_attn = rad_decl_op(b, "attn_paged",
                          RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                     RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                     RAD_INT("causal", 1),
                                     RAD_INT("window", glob ? 0 : m.window),
                                     RAD_INT("n_head", g.n_head),
                                     RAD_INT("block_size", kv_bs),
                                     RAD_INT("max_seqs", has_qsa ? m.qsa_rows() : g.max_seqs),
                                     RAD_INT("max_ctx", g.max_ctx),
                                     RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                          RAD_NOWEIGHTS);
        if (lay.op_attn) {
            const rad_buf rd[4] = { m.b_q, m.qsaw.sel, m.qsaw.sequ, m.qsaw.nsel };
            rad_op_reads(b, lay.op_attn, rd, has_qsa ? 4 : 1);
            rad_op_writes(b, lay.op_attn, &m.b_attn, 1);
        }

        lay.op_kv = rw(b, RAD_OP(b, "kv_store",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                      RAD_INT("n_head_kv", g.n_head_kv),
                                      RAD_INT("block_size", rad_kv_block_size(b, kg)),
                                      RAD_STR("kv_dtype", g.kv_dtype)),
                           RAD_NOWEIGHTS),
                       {m.b_k, m.b_v}, {});
        if (!g.rope_mc && m.g_rope.yarn.factor == 0.0f && g.head_dim == 128 &&
            !std::strcmp(g.dtype, "bf16") && g.kv_dtype &&
            (!std::strcmp(g.kv_dtype, "bf16") || !std::strcmp(g.kv_dtype, "i8")) &&
            rad_op_declared(b, "qkv_norm_rope_kv_store")) {
            const rad_op hq = RAD_OP_OPT(
                b, "qkv_norm_rope_kv_store",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                           RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                           RAD_INT("rotary_dim", lay.rope ? n_rot : (int64_t)0),
                           RAD_F64("theta", (double)(lay.rope ? m.g_rope.theta : 10000.0f)),
                           RAD_F64("eps", g.eps), RAD_F64("scale", (double)m.g_rope.rope_scale),
                           RAD_STR("mode", "neox"), RAD_F64("wadd", 0.0),
                           RAD_F64("q_mult", (double)m.qk_mult), RAD_STR("dtype", g.dtype),
                           RAD_INT("v_norm", 0),
                           RAD_INT("block_size", rad_kv_block_size(b, kg)),
                           RAD_STR("kv_dtype", g.kv_dtype)),
                RAD_NOWEIGHTS);
            if (hq && rad_op_resolved(b, hq))
                lay.op_qkr_kv = rw(b, hq, {m.b_q, m.b_k, m.b_v}, {m.b_q, m.b_k});
        }

        /* out = attn * sigmoid(gate): fused with o_proj's Hadamard quantiser (gate_had_quant_i8g,
         * byte-identical to sigmoid + mul + had_quant_act_i8g) on a rotated trunk. */
        if (m.rotated_i8 && m.a_attn.q8_fed) {
            const rad_op h = RAD_OP_OPT(
                b, "gate_had_quant_i8g",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                           RAD_INT("group", m.rot_group), RAD_STR("dtype", g.dtype),
                           RAD_STR("act", "sigmoid")),
                RAD_NOWEIGHTS);
            if (h && rad_op_resolved(b, h)) {
                const rad_buf rd[2] = { m.b_gate, m.b_attn };
                const rad_buf wr[3] = { m.a_attn.q8, m.a_attn.s8, m.b_attn };
                rad_op_reads(b, h, rd, 2);
                rad_op_writes(b, h, wr, rec_l ? 3 : 2);
                lay.op_gq = h;
            }
            const char* ghq_env = std::getenv("RADIANCE_MUSE_ATTN_GHQ");
            const bool want_ghq = !ghq_env || std::strcmp(ghq_env, "0") != 0;
            if (want_ghq && !rec_l && lay.op_gq && m.rot_group == RAD_SCALE_GROUP &&
                g.head_dim == 128 && g.gqa() == 16 &&
                rad_op_declared(b, "attn_paged_gate_had_quant")) {
                const int64_t qhi = g.max_tok;
                const rad_op hghq = RAD_OP_OPT(
                    b, "attn_paged_gate_had_quant",
                    RAD_PARAMS(RAD_RANGE("q_len", 1, qhi),
                               RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                               RAD_INT("causal", 1),
                               RAD_INT("window", glob ? 0 : m.window),
                               RAD_INT("n_head", g.n_head),
                               RAD_INT("block_size", kv_bs),
                               RAD_INT("max_seqs", g.max_seqs),
                               RAD_INT("max_ctx", g.max_ctx),
                               RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype),
                               RAD_INT("group", RAD_SCALE_GROUP),
                               RAD_STR("act", "sigmoid")),
                    RAD_NOWEIGHTS);
                if (hghq && rad_op_resolved(b, hghq)) {
                    const rad_buf rd[2] = { m.b_q, m.b_gate };
                    const rad_buf wr[3] = { m.b_attn, m.a_attn.q8, m.a_attn.s8 };
                    rad_op_reads(b, hghq, rd, 2);
                    rad_op_writes(b, hghq, wr, 3);
                    lay.op_attn_ghq = hghq;
                }
            }
        }
        if (has_qsa) {
            if (m.qsacfg.kv_tail == 0) {
                RadKVGroupDecl td{};
                td.kind         = RAD_KV_LINEAR;
                td.dtype        = g.act_dtype;
                td.n_head_kv    = 1;
                td.state_dim[0] = m.qsacfg.ring;
                td.state_dim[1] = m.qsacfg.head_dim;
                m.qsacfg.kv_tail = rad_decl_kv_group(b, nm.f("kv_qsa_tail"), &td);
                if (!m.qsacfg.kv_tail) return RAD_E_INVAL;
            }
            QsaIndexer::Wire qw_l = m.qsaw;
            if (m.qsacfg.hier_mode > 0) {
                const int64_t max_sb = (m.qsacfg.max_blocks + m.qsacfg.hier_group - 1) / m.qsacfg.hier_group;
                lay.b_l2_mid = decl_b(b, nm.f("blk.%d.qsa_l2_mid", l), g.act_dtype,
                                      {max_sb, m.qsacfg.head_dim}, RAD_BUF_PERSIST);
                lay.b_l2_rad = decl_b(b, nm.f("blk.%d.qsa_l2_rad", l), g.act_dtype,
                                      {max_sb, m.qsacfg.head_dim}, RAD_BUF_PERSIST);
                lay.b_l2_tag = decl_b(b, nm.f("blk.%d.qsa_l2_tag", l), RAD_I64,
                                      {max_sb}, RAD_BUF_PERSIST);
                qw_l.l2_mid = lay.b_l2_mid;
                qw_l.l2_rad = lay.b_l2_rad;
                qw_l.l2_tag = lay.b_l2_tag;
            }
            QsaIndexer::Config qc = m.qsacfg;
            qc.qk_proj  = nm.ckpt("%s.%lld.self_attn.indexer.index_qk_proj.weight", pre, (long long)l);
            qc.q_norm   = nm.ckpt("%s.%lld.self_attn.indexer.q_layernorm.weight", pre, (long long)l);
            qc.k_norm   = nm.ckpt("%s.%lld.self_attn.indexer.k_layernorm.weight", pre, (long long)l);
            qc.kv_attn  = m.kv_full;
            qc.emit_sel = true;
            ActQ qsa_in{};
            qsa_in.x = rec_l ? m.b_h : m.b_qsa_in;
            RAD_ARCH_TRY(lay.qsa.declare(b, nm, m.g_qsa, (int)l, qc, qw_l, qsa_in, &m.kv_qsa_bkey));

            const char* ghq_env = std::getenv("RADIANCE_MUSE_ATTN_GHQ");
            const bool want_ghq = !ghq_env || std::strcmp(ghq_env, "0") != 0;
            if (want_ghq && !rec_l && lay.op_gq && m.rotated_i8 && m.rot_group == RAD_SCALE_GROUP &&
                g.head_dim == 128 && g.gqa() == 16 &&
                rad_op_declared(b, "attn_paged_gate_had_quant")) {
                const int64_t qsa_sparse_ctx = (m.qsacfg.topk + 1) * kv_bs;
                const rad_op hqghq = RAD_OP_OPT(
                    b, "attn_paged_gate_had_quant",
                    RAD_PARAMS(RAD_INT("q_len", 1),
                               RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                               RAD_INT("causal", 1),
                               RAD_INT("window", 0),
                               RAD_INT("n_head", g.n_head),
                               RAD_INT("block_size", kv_bs),
                               RAD_INT("max_seqs", m.qsa_gq_rows()),
                               RAD_INT("max_ctx", qsa_sparse_ctx),
                               RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype),
                               RAD_INT("group", RAD_SCALE_GROUP),
                               RAD_STR("act", "sigmoid")),
                    RAD_NOWEIGHTS);
                if (hqghq && rad_op_resolved(b, hqghq)) {
                    const rad_buf rd[4] = { m.b_q, m.qsaw.sel, m.qsaw.sequ, m.b_gate };
                    const rad_buf wr[3] = { m.b_attn, m.a_attn.q8, m.a_attn.s8 };
                    rad_op_reads(b, hqghq, rd, 4);
                    rad_op_writes(b, hqghq, wr, 3);
                    lay.op_attn_qsa_ghq = hqghq;
                }
                if (lay.qsa.op_tree_prep && m.qsaw.tree_kv &&
                    rad_op_declared(b, "attn_paged_qsa_gate_had_quant")) {
                    const int64_t thi = g.max_tok < 64 ? g.max_tok : 64;
                    const rad_op hqt = RAD_OP_OPT(
                        b, "attn_paged_qsa_gate_had_quant",
                        RAD_PARAMS(RAD_INT("q_len", 1),
                                   RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                   RAD_INT("causal", 1),
                                   RAD_INT("window", 0),
                                   RAD_INT("n_head", g.n_head),
                                   RAD_INT("block_size", kv_bs),
                                   RAD_INT("max_seqs", thi),
                                   RAD_INT("max_ctx", qsa_sparse_ctx),
                                   RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype),
                                   RAD_INT("group", RAD_SCALE_GROUP),
                                   RAD_STR("act", "sigmoid")),
                        RAD_NOWEIGHTS);
                    if (hqt && rad_op_resolved(b, hqt)) {
                        const rad_buf rd[5] = { m.b_q, m.qsaw.sel, m.qsaw.sequ, m.b_gate, m.qsaw.tree_kv };
                        const rad_buf wr[3] = { m.b_attn, m.a_attn.q8, m.a_attn.s8 };
                        rad_op_reads(b, hqt, rd, 5);
                        rad_op_writes(b, hqt, wr, 3);
                        lay.op_attn_qsa_tghq = hqt;
                    }
                }
            }
        }
        const char* tree_env = std::getenv("RADIANCE_MUSE_TREE");
        const bool want_tree = (!tree_env || std::strcmp(tree_env, "0") != 0) &&
                               ctx->draft_tree != 0 && m.taps.n > 0 &&
                               muse_draft_is_dflash2(meta) && !rec_l &&
                               (!has_qsa || (lay.qsa.op_tree_prep != 0 && lay.op_attn_qsa_tghq != 0)) &&
                               rad_op_declared(b, "attn_paged_tree") != 0;
        if (want_tree) {
            const int64_t qhi = g.max_tok < 64 ? g.max_tok : 64;
            const rad_op htr = RAD_OP_OPT(
                b, "attn_paged_tree",
                RAD_PARAMS(RAD_RANGE("q_len", 1, qhi),
                           RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                           RAD_INT("causal", 1),
                           RAD_INT("window", glob ? 0 : m.window),
                           RAD_INT("n_head", g.n_head),
                           RAD_INT("block_size", kv_bs),
                           RAD_INT("max_seqs", g.max_seqs),
                           RAD_INT("max_ctx", g.max_ctx),
                           RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                RAD_NOWEIGHTS);
            if (htr && rad_op_resolved(b, htr)) {
                lay.op_attn_tree = rw(b, htr, {m.b_q}, {m.b_attn});
                const char* ghq_env = std::getenv("RADIANCE_MUSE_ATTN_GHQ");
                const bool want_ghq = !ghq_env || std::strcmp(ghq_env, "0") != 0;
                if (want_ghq && lay.op_gq && m.rotated_i8 && m.rot_group == RAD_SCALE_GROUP &&
                    g.head_dim == 128 && g.gqa() == 16 &&
                    rad_op_declared(b, "attn_paged_tree_gate_had_quant")) {
                    const rad_op htghq = RAD_OP_OPT(
                        b, "attn_paged_tree_gate_had_quant",
                        RAD_PARAMS(RAD_RANGE("q_len", 1, qhi),
                                   RAD_INT("head_dim", g.head_dim), RAD_INT("gqa", g.gqa()),
                                   RAD_INT("causal", 1),
                                   RAD_INT("window", glob ? 0 : m.window),
                                   RAD_INT("n_head", g.n_head),
                                   RAD_INT("block_size", kv_bs),
                                   RAD_INT("max_seqs", g.max_seqs),
                                   RAD_INT("max_ctx", g.max_ctx),
                                   RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype),
                                   RAD_INT("group", RAD_SCALE_GROUP),
                                   RAD_STR("act", "sigmoid")),
                        RAD_NOWEIGHTS);
                    if (htghq && rad_op_resolved(b, htghq)) {
                        const rad_buf rd[2] = { m.b_q, m.b_gate };
                        const rad_buf wr[3] = { m.b_attn, m.a_attn.q8, m.a_attn.s8 };
                        rad_op_reads(b, htghq, rd, 2);
                        rad_op_writes(b, htghq, wr, 3);
                        lay.op_attn_tree_ghq = htghq;
                    }
                }
            }
        }
        if (!lay.op_gq) {
            lay.op_sig = rw(b, RAD_OP(b, "sigmoid",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * g.n_head),
                                           RAD_INT("n", g.head_dim), RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {m.b_gate}, {m.b_gate});
            lay.op_mul = rw(b, RAD_OP(b, "mul",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {m.b_attn, m.b_gate}, {m.b_attn});
        }
        const char* const src_o = nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l);
        if (m.rotated_i8) {
            ActQ attn_in = m.a_attn;
            if (!lay.op_gq) attn_in.q8_fed = attn_in.q8_rot = false;
            RAD_ARCH_TRY(rot_linear(l, lay.ro, nm.f("blk.%d.attn_output", (int)l), {src_o},
                                    g.n_embd, q_dim, RAD_SHARD_COL, attn_in, m.b_h, {}));
            if (is_iqr_tiles(nm.f("blk.%d.attn_output.weight", (int)l)) && !rec_l && attn_in.q8_fed && !lay.ro.op_q && !lay.ro.viewed &&
                !rad_lora_source_targeted(b, src_o) && (lay.ro.N % 16) == 0 && (lay.ro.K % 256) == 0 &&
                g.max_tok > 64 && rad_op_declared(b, "gemm_nt_q_multi")) {
                const int64_t ohi = g.max_tok < 256 ? g.max_tok : 256;
                const rad_op ho = RAD_OP_OPT(
                    b, "gemm_nt_q_multi",
                    RAD_PARAMS(RAD_RANGE("M", 1, ohi), RAD_INT("K", lay.ro.K),
                               RAD_INT("group", m.rot_group), RAD_STR("dtype", "i8a8h"),
                               RAD_INT("N0", lay.ro.N), RAD_INT("src0", 0)),
                    RAD_WEIGHTS(lay.ro.w, lay.ro.ws));
                if (ho && rad_op_resolved(b, ho))
                    lay.op_o_wide = rw(b, ho, {m.a_attn.q8, m.a_attn.s8}, {m.b_h});
            }
        } else {
            RAD_ARCH_TRY(lay.lo.declare(b, nm, g, nm.f("blk.%d.attn_output", l), {src_o},
                              g.n_embd, q_dim, RAD_SHARD_COL, grp_layer(l), m.b_attn, m.b_h));
        }

        /* Fuse TP=2 exact all-reduce + post-attention RMSNorm (ar_rmsnorm, residual absent). */
        if (g.world == 2 && rad_op_declared(b, "ar_rmsnorm")) {
            const rad_op h = RAD_OP_OPT(
                b, "ar_rmsnorm",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", m.post_eps), RAD_INT("world_size", g.world),
                           RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0)),
                RAD_WEIGHTS(lay.w_post));
            if (h && rad_op_resolved(b, h))
                lay.op_ar_post = rw(b, h, {m.b_h}, {m.b_h});
        }
        if (!lay.op_ar_post || !g.wire_exact) {
            if (g.world > 1)
                lay.op_ar = decl_all_reduce(b, g, m.b_h);
            lay.op_post = rw(b, RAD_OP(b, "rmsnorm",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                            RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                            RAD_STR("dtype", g.dtype)),
                                 RAD_WEIGHTS(lay.w_post)),
                             {m.b_h}, {m.b_h});
        }

        /* ---- the feed-forward: fold residual add + pre-FFN centered norm + Hadamard quantiser
         * into one rmsnorm_had_quant_i8g pass (byte-identical to add + rmsnorm + had_quant). */
        if (m.rotated_i8 && m.a_h.q8_fed) {
            const rad_op h = RAD_OP_OPT(
                b, "rmsnorm_had_quant_i8g",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", g.eps), RAD_INT("group", m.rot_group),
                           RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0)),
                RAD_WEIGHTS(lay.w_fnorm));
            if (h && rad_op_resolved(b, h)) {
                const rad_buf rd[2] = { m.b_h, m.b_x };
                const rad_buf wr[4] = { m.a_h.q8, m.a_h.s8, m.b_x, m.b_h };
                rad_op_reads(b, h, rd, 2);
                rad_op_writes(b, h, wr, rec_l ? 4 : 3);
                lay.op_fnorm_q8 = h;
            }
        }
        if (g.world == 2 && m.rotated_i8 && m.a_h.q8_fed &&
            rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")) {
            const rad_op ha = RAD_OP_OPT(
                b, "ar_rmsnorm_had_quant_i8g",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                           RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                           RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0)),
                RAD_WEIGHTS(lay.w_fnorm, lay.w_post));
            if (ha && rad_op_resolved(b, ha)) {
                const rad_buf rd[2] = { m.b_h, m.b_x };
                const rad_buf wr[4] = { m.a_h.q8, m.a_h.s8, m.b_x, m.b_h };
                rad_op_reads(b, ha, rd, 2);
                rad_op_writes(b, ha, wr, 4);
                lay.op_ar_fnorm_q8 = ha;
            }
            const int rs_ag_mid = (l + 1 == g.n_layer) ? 2 : 1;
            const char* srs_env = std::getenv("RADIANCE_MUSE_SERIAL_RSAG");
            const bool want_srs = (!srs_env || std::strcmp(srs_env, "0") != 0) &&
                                  want_far && cvec_simple_ok && !m.calib.on && g.max_tok >= 256;
            if (want_srs) {
                const rad_op hrs = RAD_OP_OPT(
                    b, "ar_rmsnorm_had_quant_i8g",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                               RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                               RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0),
                               RAD_INT("rs_ag", rs_ag_mid)),
                    RAD_WEIGHTS(lay.w_fnorm, lay.w_post));
                if (hrs && rad_op_resolved(b, hrs)) {
                    const rad_buf rd[2] = { m.b_h, m.b_x };
                    const rad_buf wr[4] = { m.a_h.q8, m.a_h.s8, m.b_x, m.b_h };
                    rad_op_reads(b, hrs, rd, 2);
                    rad_op_writes(b, hrs, wr, 4);
                    lay.op_ar_fnorm_q8_rs = hrs;
                }
            }
            if (m.pipe_on) {
                const rad_op hp = RAD_OP_OPT(
                    b, "ar_rmsnorm_had_quant_i8g",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                               RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                               RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                               RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0),
                               RAD_INT("rs_ag", rs_ag_mid), RAD_INT("overlap", 1)),
                    RAD_WEIGHTS(lay.w_fnorm, lay.w_post));
                if (hp && rad_op_resolved(b, hp)) {
                    const rad_buf rd[2] = { m.b_h, m.b_x };
                    const rad_buf wr[4] = { m.a_h.q8, m.a_h.s8, m.b_x, m.b_h };
                    rad_op_reads(b, hp, rd, 2);
                    rad_op_writes(b, hp, wr, 4);
                    lay.op_ar_fnorm_q8_pipe = hp;
                }
            }
        }
        if (!lay.op_fnorm_q8) {
            lay.op_add = rw(b, RAD_OP(b, "add",
                                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_NOWEIGHTS),
                            {m.b_x, m.b_h}, {m.b_x});
            if (m.rotated_i8 && m.a_h.q8_fed)
                RAD_ARCH_TRY(lay.nq_ffn.declare(b, gn, lay.w_fnorm, m.b_x, m.a_h, g.n_embd));
            else
                lay.op_fnorm = rw(b, RAD_OP(b, "rmsnorm",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                                 RAD_F64("eps", g.eps), RAD_F64("wadd", 1.0),
                                                 RAD_STR("dtype", g.dtype)),
                                  RAD_WEIGHTS(lay.w_fnorm)),
                              {m.b_x}, {m.b_h});
        }
        const char* const src_gate_ff = nm.ckpt("%s.%lld.mlp.gate_proj.weight", pre, (long long)l);
        const char* const src_up = nm.ckpt("%s.%lld.mlp.up_proj.weight", pre, (long long)l);
        const char* const src_down = nm.ckpt("%s.%lld.mlp.down_proj.weight", pre, (long long)l);
        if (m.rotated_i8) {
            /* gate|up in the checkpoint's row order, two row parts; then silu(gate) * up. Where
             * `a_ffn` is fed, gated_had_quant_i8g writes down_proj's int8 pair, and the bf16
             * product only when the calibration taps read it (down_proj reads codes alone).
             * Where it is not, silu_mul writes the product and down_proj quantises it. */
            RAD_ARCH_TRY(rot_linear(l, lay.rgu, nm.f("blk.%d.ffn_gate_up", (int)l),
                                    {src_gate_ff, src_up}, 2 * g.n_ff, g.n_embd, RAD_SHARD_ROW,
                                    m.a_h, m.b_gu, {g.n_ff, g.n_ff}));
            if (m.a_ffn.q8_fed) {
                RAD_ARCH_TRY(lay.gq_ffn.declare(b, g, m.b_gu, m.a_ffn, g.n_ff, "silu", 0,
                                                m.calib.records(l)));
                const char* gi_env = std::getenv("RADIANCE_MUSE_GATED_I8");
                const bool want_gi = m.iqr_v4 || m.iq8r_v4 || (m.iq8r && (!gi_env || std::strcmp(gi_env, "0") != 0));
                if (want_gi && !rec_l && !lay.rgu.op_q && !lay.rgu.viewed &&
                    !rad_lora_source_targeted(b, src_gate_ff) &&
                    !rad_lora_source_targeted(b, src_up) &&
                    (2 * g.n_ff) % (2 * m.rot_group) == 0 && g.n_embd % 256 == 0 &&
                    rad_op_declared(b, "gemm_nt_q_gated")) {
                    const int64_t m_cap = is_iqr_tiles(nm.f("blk.%d.ffn_gate_up.weight", (int)l)) ? 256 : 64;
                    const int64_t hi = g.max_tok < m_cap ? g.max_tok : m_cap;
                    const rad_op hg = RAD_OP_OPT(
                        b, "gemm_nt_q_gated",
                        RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", 2 * g.n_ff),
                                   RAD_INT("K", g.n_embd), RAD_INT("group", m.rot_group),
                                   RAD_STR("dtype", "i8a8h"), RAD_STR("act", "silu")),
                        RAD_WEIGHTS(lay.rgu.w, lay.rgu.ws));
                    if (hg && rad_op_resolved(b, hg)) {
                        lay.op_gug = rw(b, hg, {m.a_h.q8, m.a_h.s8}, {m.a_ffn.q8, m.a_ffn.s8});
                        lay.gated_rows = hi;
                    }
                }
            } else
                lay.op_act = rw(b, RAD_OP(b, "silu_mul",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_NOWEIGHTS),
                              {m.b_gu}, {m.b_ffn});
            RAD_ARCH_TRY(rot_linear(l, lay.rdown, nm.f("blk.%d.ffn_down", (int)l), {src_down},
                                    g.n_embd, g.n_ff, RAD_SHARD_COL, m.a_ffn, m.b_h, {}));
            if (is_iqr_tiles(nm.f("blk.%d.ffn_down.weight", (int)l)) && !rec_l && m.a_ffn.q8_fed && !lay.rdown.op_q && !lay.rdown.viewed &&
                !rad_lora_source_targeted(b, src_down) && (lay.rdown.N % 16) == 0 && (lay.rdown.K % 256) == 0 &&
                g.max_tok > 64 && rad_op_declared(b, "gemm_nt_q_multi")) {
                const int64_t dhi = g.max_tok < 256 ? g.max_tok : 256;
                const rad_op hd = RAD_OP_OPT(
                    b, "gemm_nt_q_multi",
                    RAD_PARAMS(RAD_RANGE("M", 1, dhi), RAD_INT("K", lay.rdown.K),
                               RAD_INT("group", m.rot_group), RAD_STR("dtype", "i8a8h"),
                               RAD_INT("N0", lay.rdown.N), RAD_INT("src0", 0)),
                    RAD_WEIGHTS(lay.rdown.w, lay.rdown.ws));
                if (hd && rad_op_resolved(b, hd))
                    lay.op_down_wide = rw(b, hd, {m.a_ffn.q8, m.a_ffn.s8}, {m.b_h});
            }
        } else {
            RAD_ARCH_TRY(lay.lgu.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up", l),
                              {src_gate_ff, src_up},
                              2 * g.n_ff, g.n_embd, RAD_SHARD_ROW, grp_layer(l), m.b_h, m.b_gu,
                              {g.n_ff, g.n_ff}));
            lay.op_act = rw(b, RAD_OP(b, "silu_mul",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_ff),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.b_gu}, {m.b_ffn});
            RAD_ARCH_TRY(lay.ldown.declare(b, nm, g, nm.f("blk.%d.ffn_down", l), {src_down},
                              g.n_embd, g.n_ff, RAD_SHARD_COL, grp_layer(l), m.b_ffn, m.b_h));
        }
        if (g.world == 2 && rad_op_declared(b, "ar_rmsnorm")) {
            const rad_op h = RAD_OP_OPT(
                b, "ar_rmsnorm",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", m.post_eps), RAD_INT("world_size", g.world),
                           RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0)),
                RAD_WEIGHTS(lay.w_fpost));
            if (h && rad_op_resolved(b, h))
                lay.op_far_post = rw(b, h, {m.b_h}, {m.b_h});
        }
        if (g.world == 2 && rad_op_declared(b, "ar_rmsnorm")) {
            const rad_op hp = RAD_OP_OPT(
                b, "ar_rmsnorm",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_F64("eps", m.post_eps), RAD_INT("world_size", g.world),
                           RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0),
                           RAD_INT("post_add", 1)),
                RAD_WEIGHTS(lay.w_fpost));
            if (hp && rad_op_resolved(b, hp))
                lay.op_far_post_add = rw(b, hp, {m.b_h, m.b_x}, {m.b_h, m.b_x});
        }
        if (!lay.op_far_post || !g.wire_exact || (m.pipe_on && l + 1 == g.n_layer)) {
            if (g.world > 1 && (!lay.op_far_post || !g.wire_exact))
                lay.op_far = decl_all_reduce(b, g, m.b_h);
            lay.op_fpost = rw(b, RAD_OP(b, "rmsnorm",
                                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                             RAD_F64("eps", m.post_eps), RAD_F64("wadd", 1.0),
                                             RAD_STR("dtype", g.dtype)),
                                  RAD_WEIGHTS(lay.w_fpost)),
                              {m.b_h}, {m.b_h});
        }
        lay.op_fadd = rw(b, RAD_OP(b, "add",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_NOWEIGHTS),
                          {m.b_x, m.b_h}, {m.b_x});
        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%d.proj", l), g, l, ctx->cvec, m.b_proj_on,
                                      m.b_x, 1, 0, row_gates));

        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, kg));

        /* -- calibration taps, the same four a dense family records. */
        if (m.calib.records(l)) {
            const std::string L = std::string(pre) + "." + std::to_string(l);
            lay.cs_in = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".input",
                                      L + ".self_attn.q_proj," + L + ".self_attn.k_proj," +
                                      L + ".self_attn.v_proj," + L + ".self_attn.gate_proj",
                                      m.b_h, g.n_embd, g.n_embd));
            lay.cs_o = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".self_attn.o_proj.input", L + ".self_attn.o_proj",
                                      m.b_attn, q_dim, q_dim * g.world));
            lay.cs_mlp = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".pre_feedforward.input",
                                      L + ".mlp.gate_proj," + L + ".mlp.up_proj",
                                      m.b_h, g.n_embd, g.n_embd));
            lay.cs_down = (int)m.calib.sites.size();
            RAD_ARCH_TRY(m.calib.site(b, g, l, L + ".mlp.down_proj.input", L + ".mlp.down_proj",
                                      m.b_ffn, g.n_ff, g.n_ff * g.world));
        }
    }

    /* Fuse end-of-layer l (0..L-2): TP=2 exact All-Reduce + post-FFN RMSNorm + residual add +
     * optional rank-1 refusal control-vector projection + layer (l+1)'s centered attention
     * pre-norm + FWHT-128 INT8 quantisation into one kernel (and its 2-shot rs_ag overlap twin). */
    if (want_far && cvec_simple_ok) {
        for (int l = 0; l + 1 < g.n_layer; ++l) {
            Layer& lay = m.layers[(size_t)l];
            const Layer& nx = m.layers[(size_t)(l + 1)];
            if (m.calib.records(l) || m.calib.records(l + 1)) continue;
            if (!nx.op_anorm_q8) continue;
            bool is_tap_chk = false;
            for (int t = 0; t < m.taps.n; ++t)
                if (m.taps.layer[t] == l) is_tap_chk = true;
            if (is_tap_chk && nx.qsa.on()) continue;
            const bool has_proj = lay.proj.steered();
            if (has_proj && (!lay.proj.op || lay.proj.ps != 0 ||
                             lay.proj.cast_route.op || lay.proj.tgate_eval.op ||
                             lay.proj.tgate_pid.op || lay.proj.cast_tgate_add.op ||
                             lay.proj.cast_add.op || lay.proj.tgate_add.op))
                continue;
            const double cv_sc = (has_proj && ctx->cvec && ctx->cvec->scales && l < ctx->cvec->n_layers)
                                     ? (double)ctx->cvec->scales[(size_t)l]
                                     : 1.0;
            const bool custom_sc = has_proj && cv_sc != 1.0;
            const rad_op hf = custom_sc
                ? RAD_OP_OPT(
                      b, "ar_rmsnorm_had_quant_i8g",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                 RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                                 RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                                 RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0),
                                 RAD_F64("cvec_scale", cv_sc)),
                      RAD_WEIGHTS(nx.w_norm, lay.w_fpost))
                : RAD_OP_OPT(
                      b, "ar_rmsnorm_had_quant_i8g",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                 RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                                 RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                                 RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0)),
                      RAD_WEIGHTS(nx.w_norm, lay.w_fpost));
            const rad_buf y_nx = nx.qsa.on() ? m.b_qsa_in : m.b_h;
            if (hf && rad_op_resolved(b, hf)) {
                const rad_buf rd[3] = { m.b_h, m.b_x, m.b_proj_on };
                const rad_buf wr[4] = { m.a_h.q8, m.a_h.s8, m.b_x, y_nx };
                rad_op_reads(b, hf, rd, has_proj ? 3 : 2);
                rad_op_writes(b, hf, wr, 4);
                lay.op_far_anorm_q8 = hf;
            }
            bool is_tap = false;
            for (int t = 0; t < m.taps.n; ++t)
                if (m.taps.layer[t] == l) is_tap = true;
            const int rs_ag_end = is_tap ? 2 : 1;
            const char* srs_env = std::getenv("RADIANCE_MUSE_SERIAL_RSAG");
            const bool want_srs = (!srs_env || std::strcmp(srs_env, "0") != 0) &&
                                  !m.calib.on && g.max_tok >= 256;
            if (want_srs) {
                const rad_op hfrs = custom_sc
                    ? RAD_OP_OPT(
                          b, "ar_rmsnorm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                                     RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0),
                                     RAD_F64("cvec_scale", cv_sc), RAD_INT("rs_ag", rs_ag_end)),
                          RAD_WEIGHTS(nx.w_norm, lay.w_fpost))
                    : RAD_OP_OPT(
                          b, "ar_rmsnorm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                                     RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0),
                                     RAD_INT("rs_ag", rs_ag_end)),
                          RAD_WEIGHTS(nx.w_norm, lay.w_fpost));
                if (hfrs && rad_op_resolved(b, hfrs)) {
                    const rad_buf rd[3] = { m.b_h, m.b_x, m.b_proj_on };
                    const rad_buf wr[4] = { m.a_h.q8, m.a_h.s8, m.b_x, y_nx };
                    rad_op_reads(b, hfrs, rd, has_proj ? 3 : 2);
                    rad_op_writes(b, hfrs, wr, 4);
                    lay.op_far_anorm_q8_rs = hfrs;
                }
            }
            if (m.pipe_on) {
                const rad_op hfp = custom_sc
                    ? RAD_OP_OPT(
                          b, "ar_rmsnorm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                                     RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0),
                                     RAD_F64("cvec_scale", cv_sc),
                                     RAD_INT("rs_ag", rs_ag_end), RAD_INT("overlap", 1)),
                          RAD_WEIGHTS(nx.w_norm, lay.w_fpost))
                    : RAD_OP_OPT(
                          b, "ar_rmsnorm_had_quant_i8g",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_F64("post_eps", m.post_eps),
                                     RAD_INT("group", m.rot_group), RAD_INT("world_size", g.world),
                                     RAD_STR("dtype", g.dtype), RAD_F64("wadd", 1.0), RAD_INT("wire", 0),
                                     RAD_INT("rs_ag", rs_ag_end), RAD_INT("overlap", 1)),
                          RAD_WEIGHTS(nx.w_norm, lay.w_fpost));
                if (hfp && rad_op_resolved(b, hfp)) {
                    const rad_buf rd[3] = { m.b_h, m.b_x, m.b_proj_on };
                    const rad_buf wr[4] = { m.a_h.q8, m.a_h.s8, m.b_x, y_nx };
                    rad_op_reads(b, hfp, rd, has_proj ? 3 : 2);
                    rad_op_writes(b, hfp, wr, 4);
                    lay.op_far_anorm_q8_pipe = hfp;
                }
            }
        }
    }

    /* ---- the head. The final norm is a plain RMSNorm (wadd 0) that also carries the logits'
     * pre-scale: its output feeds only the head, so mult here is logits * output_multiplier
     * exactly. */
    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_F64("mult", (double)m.out_mult), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.b_h});
    if (m.pipe_on) {
        RAD_ARCH_TRY(rad_lane1_window_end(b));
        for (int l = 0; l < g.n_layer; ++l) {
            if (!m.layers[(size_t)l].op_ar_fnorm_q8_pipe ||
                (l + 1 < g.n_layer && !m.layers[(size_t)l].op_far_anorm_q8_pipe) ||
                !m.layers[0].op_anorm_q8 || !m.layers[(size_t)(g.n_layer - 1)].op_fpost ||
                !m.op_ar_ov) {
                m.pipe_on = false;
                break;
            }
        }
    }
    if (m.calib.on && m.calib.hi == g.n_layer) {
        m.cs_head = (int)m.calib.sites.size();
        RAD_ARCH_TRY(m.calib.site(b, g, -1, "lm_head.input", "lm_head", m.b_h, g.n_embd, g.n_embd));
    }

    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.b_h}, {m.b_hout});
    m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(m.w_lm_head)),
                     {m.b_hout}, {m.b_logits});
    /* cap * tanh(x / cap) over the f32 logits, after the pre-scale. */
    if (m.softcap > 0.0f) {
        m.op_cap = rw(b, RAD_OP(b, "logit_softcap",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                     RAD_INT("n", g.n_vocab), RAD_F64("cap", (double)m.softcap),
                                     RAD_STR("dtype", "f32")),
                          RAD_NOWEIGHTS),
                      {m.b_logits}, {m.b_logits});
        if (!m.op_cap)
            rad_note(b, "warning: no kernel serves `logit_softcap` (load libr4d or libavx), so "
                        "the logits skip %g * tanh(x / %g): greedy output is unchanged, sampled "
                        "output draws from a sharper distribution", (double)m.softcap,
                    (double)m.softcap);
    }

    /* ---- media: the vision tower, declared last so its activations share the arena with every
     * buffer above (the trunk's weights were mapped and declared first). A tower linear is BF16
     * or int8 with a bf16 scale per (row, 128 of K); block FP8 is retired. The stem, norms and
     * biases stay BF16, which the tower refuses by name if a recipe quantised them. */
    if (m.media) {
        const char* tower_srcs[] = {
            nm.ckpt("model.vision_tower.patch_embedder.patch_embedding.weight"),
            nm.ckpt("model.vision_tower.layers.0.attn.q_proj.weight"),
            nm.ckpt("model.vision_tower.layers.0.mlp.fc1.weight"),
            nm.ckpt("model.vision_adapter.fc1.weight"),
            nm.ckpt("model.vision_projection.weight"),
        };
        for (const char* src : tower_srcs) {
            RadEncoding te{};
            if (!weight_enc(b, src, &te)) continue;
            const bool plain = rad_enc_is(&te, "plain") && te.n_planes == 1 &&
                               te.plane[0].dtype == RAD_BF16;
            if (plain || linear_is_w8(te)) continue;
            if (const char* gone = linear_retired(te))
                return linear_refuse_retired(src, gone);
            char ten[256];
            rad_enc_format(&te, ten, sizeof ten);
            fprintf(stderr, "radiance: '%s' is %s; a vision linear is BF16 or int8 with a bf16 "
                            "scale per (row, 128 of K)\n", src, ten);
            return RAD_E_DTYPE;
        }
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer));
    }

    /* ---- the drafter is declared last so its buffers cannot overlap trunk temporaries. */
    if (m.taps.n > 0) {
        if (muse_draft_is_dflash2(meta)) {
            Dflash2MetaOpts o{};
            o.log_prefix   = "radiance: museglimmer";
            o.base_layer   = (int)g.n_layer;
            o.n_taps       = m.taps.n;
            const char* pf_env = std::getenv("RADIANCE_MUSE_DFLASH_PREFETCH");
            o.prefetch     = (pf_env && std::atoll(pf_env) > 0) ? (int64_t)std::atoll(pf_env) : 0;
            const char* rp_env = std::getenv("RADIANCE_MUSE_REPL_DFLASH");
            if (!rp_env) rp_env = std::getenv("RADIANCE_MUSE_DF2_REPL");
            /* Default OFF (TP-sharded) on 2.33B-param Muse DFlash-2: halves per-GPU weight reads
             * using fused 0.2ms ar_dflash_conv_add_rmsnorm; opt in to full replication via =1. */
            o.repl_layers  = g.world > 1 && (rp_env && std::strcmp(rp_env, "1") == 0);
            o.src_buf      = m.taps.src;
            o.tok_embd     = m.w_tok;
            o.head_w       = m.w_lm_head;
            const char* rb_env = std::getenv("RADIANCE_MUSE_DF2_RERANK_BF16");
            o.rerank_bf16  = !rb_env || std::strcmp(rb_env, "0") != 0;
            const uint32_t hd = weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16);
            const char* th_env = std::getenv("RADIANCE_MUSE_DF2_THEAD");
            /* Default OFF: 2-bit u2 coarse screen + 32-row exact i8 logit_rerank is 1.2 ms/step
             * faster and higher-acceptance on TP=2 than unreranked w_thead; opt in via =1. */
            o.share_head   = (th_env && std::strcmp(th_env, "1") == 0) &&
                             (hd == RAD_I8 || hd == RAD_F8E4M3);
            const char* ls_env = std::getenv("RADIANCE_MUSE_DF2_LOGIT_SCALE");
            if (ls_env && std::strcmp(ls_env, "1") == 0) {
                o.dflt_omul = (double)m.out_mult;
                o.dflt_scap = (double)m.softcap;
            } else if (const char* sc_env = std::getenv("RADIANCE_MUSE_DF2_SCAP_ONLY");
                       sc_env && std::strcmp(sc_env, "1") == 0) {
                o.dflt_scap = (double)m.softcap;
            }
            const char* pe_env = std::getenv("RADIANCE_MUSE_DF2_POST_EMBED");
            if (pe_env && std::strcmp(pe_env, "1") == 0) {
                o.on_wire_ctx = const_cast<Geom*>(&g);
                o.on_wire = [](RadBuilder* wb, const Geom&, int64_t qr, int64_t,
                               Dflash2& wdf, Dflash2::Wire& wdw, void* uctx) -> int {
                    const Geom* tg = static_cast<const Geom*>(uctx);
                    wdf.op_post_embed = rw(wb, RAD_OP(wb, "rmsnorm",
                                               RAD_PARAMS(RAD_RANGE("M", 1, qr),
                                                          RAD_INT("n", tg->n_embd),
                                                          RAD_F64("eps", tg->eps),
                                                          RAD_STR("dtype", tg->dtype)),
                                               RAD_NOWEIGHTS),
                                           {wdw.x}, {wdw.x});
                    return wdf.op_post_embed ? RAD_OK : RAD_E_INVAL;
                };
            }
            o.kv_repl_ok   = true;
            o.check_embd   = true;
            o.short_block  = true;
            const char* sh_env = std::getenv("RADIANCE_MUSE_SHORT_HALF");
            o.short_half_on_tree16 = !sh_env || std::strcmp(sh_env, "0") != 0;
            o.allow_escale = true;
            bool tree_all = ctx->draft_tree != 0 && !m.layers.empty();
            for (const Layer& tl : m.layers)
                if (!tl.op_attn_tree) tree_all = false;
            m.tree         = tree_all;
            o.tree         = &m.tree;
            o.allow_logits = true;
            o.allow_couple = true;
            RAD_ARCH_TRY(declare_dflash2_from_meta(b, nm, meta, ctx, g, o,
                                                   &m.df2, &m.df2w, &m.kv_draft));
            m.have_df2 = true;
        } else {
            RAD_ARCH_TRY(declare_muse_dflash(&m.df, &m.dfw, &m.kv_draft, b, nm, meta, ctx, g,
                                             m.taps, (int)g.n_layer, m.w_tok, m.w_lm_head));
            m.have_df = true;
        }
    }

    /* ---- notes for --debug-graph. */
    int64_t nfull = 0, nrope = 0;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        nfull += full[(size_t)l];
        nrope += theta[(size_t)l] > 0.0f;
    }
    rad_note(b, "rank %d/%d: %lld layers (%lld full attention, %lld sliding over a %lld-token "
                "window; %lld with rotary at theta %g), n_head=%lld n_head_kv=%lld head_dim=%lld "
                "n_ff=%lld vocab=[%lld,%lld)",
             g.rank, g.world, (long long)g.n_layer, (long long)nfull,
             (long long)(g.n_layer - nfull), (long long)m.window, (long long)nrope,
             theta_rope, (long long)g.n_head, (long long)g.n_head_kv, (long long)g.head_dim,
             (long long)g.n_ff, (long long)g.vocab_off, (long long)(g.vocab_off + g.n_vocab));
    rad_note(b, "centered norms (1 + w): input/pre at eps %g, post at eps %g; the final norm is a "
                "plain gain; the embedding and the q/k norms are weightless", (double)g.eps,
            (double)m.post_eps);
    rad_note(b, "attention scale 1/sqrt(%lld) with the query pre-scaled by qk_scale_factor %g; "
                "logits pre-scaled by output_multiplier %g%s%g",
             (long long)g.head_dim, (double)m.qk_mult, (double)m.out_mult,
             m.softcap > 0.0f ? " and soft-capped at " : "", (double)m.softcap);
    if (m.g_rope.theta != g.theta)
        rad_note(b, "rotary runs on the sliding layers only (theta %g); the full-attention layers "
                    "are NoPE", (double)m.g_rope.theta);
    if (m.rotated_i8)
        rad_note(b, "%s trunk: gemm_nt_q i8a8h over 128-wide Hadamard codes, one activation scale "
                    "per %lld K columns; the pre-norms %s, the gated product %s, o_proj quantises "
                    "its own input; q, gate, k and v read one pair",
                 m.iq8r ? "IQ8R" : (m.iq8r_v4 ? "IQ8R-V4" : "computed-trellis IQR"), (long long)m.rot_group,
                 m.a_h.q8_fed ? "write the codes (rmsnorm_had_quant_i8g)"
                              : "are plain (q and gate/up quantise)",
                 m.a_ffn.q8_fed ? "writes down_proj's codes (gated_had_quant_i8g)"
                                : "is plain (down_proj quantises)");
    rad_note(b, "logits for at most %lld sampled rows a step (of %lld tokens): gather_rows "
                "selects RadBatch::out_ids before the lm_head", (long long)g.max_logit_rows,
            (long long)g.max_tok);

    return RAD_OK;
}

static constexpr int64_t kMusePipeMinRows = 1024;
static constexpr uint32_t kMusePipeRing = 256;
static int64_t muse_pipe_rows(int64_t T) {
    int64_t r = (((T + 1) / 2 + 127) / 128) * 128;
    if (r >= T) r = (T / 2) & ~(int64_t)1;
    return r;
}

template <class F>
static void muse_pipe_on1(RadCtx* c, const F& issue) {
    rad_lane(c, 1);
    rad_lane_join(c, 0, 1);
    issue();
    rad_lane(c, 0);
}
static void muse_pipe_wait1(RadCtx* c) { rad_lane_join(c, 1, 0); }

static const int32_t* muse_cvec_mask(RadCtx* c, const RadBatch* batch, const Model& m,
                                     const Layer& l, int64_t r0, bool* two_slot) {
    *two_slot = false;
    if (!batch || !l.proj.op || !m.b_proj_on) return nullptr;
    const int bits = batch->control_vector & 3;
    if (bits == 0) return nullptr;
    if (bits == 3) { *two_slot = true; return nullptr; }
    const int32_t* base = (const int32_t*)rad_buf_ptr(c, m.b_proj_on);
    if (!base) return nullptr;
    return base + (bits == 2 ? m.g.max_tok : 0) + r0;
}

static void muse_pipe_taps(RadCtx* c, const Model& m, int64_t li, int64_t r0, int64_t n) {
    if (!m.taps.op) return;
    for (int t = 0; t < m.taps.n; ++t) {
        if (m.taps.layer[t] != (int)li) continue;
        RAD_ISSUE_N(c, m.taps.op, n, brow_slice(m.b_x, r0, n, m.g.n_embd),
                    bcol_at(m.taps.src, r0, (int64_t)m.taps.n * m.g.n_embd,
                            (int64_t)t * m.g.n_embd, m.g.n_embd, n));
    }
}

static const int32_t* muse_pipe_ready(RadCtx* c, const RadBatch* batch, Model& m, bool* failed) {
    const int64_t T = batch->n_tok;
    const int64_t min_rows = kMusePipeMinRows;
    if (!m.pipe_on || !m.b_pipe_cu || T < min_rows || T > m.g.max_tok ||
        batch->phase != RAD_PHASE_PREFILL)
        return nullptr;
    auto serial = [&](const char* why) -> const int32_t* {
        if (!m.pipe_serial_noted && m.g.rank == 0)
            fprintf(stderr, "radiance: museglimmer: a %lld-row prefill step runs serially: %s\n",
                    (long long)T, why);
        m.pipe_serial_noted = true;
        return nullptr;
    };
    if (batch->n_seq != 1 || batch->n_seq_decode != 0) return serial("more than one sequence");
    if (batch->ckpt_cut > 0) return serial("checkpoint inside step");
    if (!batch->positions) return serial("no positions");
    if (batch->rope_mixed || batch->n_mm_rows > 0) return serial("media rows in the step");
    if ((batch->control_vector & 3) == 3) return serial("two-slot control-vector stack");
    if (!m.g.wire_exact && !ar_wire_is_exact(m.g, T)) return serial("non-exact wire");
    const int64_t R = muse_pipe_rows(T);
    if (R <= 64 || (T - R) <= 64) return serial("piece below prefill GEMM band");

    const RadKVGroupBatch* kvf = kv_batch(batch, m.kv_full);
    const RadKVGroupBatch* kvw = kv_batch(batch, m.kv_win);
    if (!kvf || !kvw || kvf->stream || kvw->stream ||
        !kvf->slot_mapping || !kvf->block_table || !kvf->seqused || !kvf->seqused_h ||
        !kvw->slot_mapping || !kvw->block_table || !kvw->seqused || !kvw->seqused_h)
        return serial("missing KV batch or host seqused mirror");

    if (m.qsa_on) {
        const RadKVGroupBatch* bkb = kv_batch(batch, m.kv_qsa_bkey);
        const RadKVGroupBatch* tlb = kv_batch(batch, m.qsacfg.kv_tail);
        if (!bkb || !tlb || bkb->stream || !bkb->block_table || !tlb->state_index)
            return serial("missing QSA KV batch");
    }
    for (const Layer& l : m.layers)
        if (!l.op_gq) return serial("unfused gate quantiser");

    int32_t* d = (int32_t*)rad_buf_ptr(c, m.b_pipe_cu);
    if (!d) {
        rad_step_fail(c, "museglimmer: pipelined prefill bounds buffer has no storage");
        *failed = true;
        return nullptr;
    }
    if (!m.pipe_ring) {
        m.pipe_ring = (int32_t*)rad_dev_alloc(
            (int64_t)kMusePipeRing * 7 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED);
    }
    if (!m.pipe_ring) {
        rad_step_fail(c, "museglimmer: could not allocate pinned ring for pipelined prefill");
        *failed = true;
        return nullptr;
    }
    int32_t* h7 = m.pipe_ring + 7 * (m.pipe_ring_idx++ & (kMusePipeRing - 1u));
    h7[0] = 0;
    h7[1] = (int32_t)R;
    h7[2] = (int32_t)T;
    h7[3] = kvf->seqused_h[0] - (int32_t)(T - R);
    h7[4] = kvw->seqused_h[0] - (int32_t)(T - R);
    h7[5] = 0;
    h7[6] = (int32_t)(T - R);
    if (rad_memcpy_async(d, h7, 7 * (int64_t)sizeof(int32_t), rad_stream(c)) != RAD_OK) {
        rad_step_fail(c, "museglimmer: async upload of pipelined prefill bounds failed");
        *failed = true;
        return nullptr;
    }
    return d;
}

static const int32_t* muse_qsa_win_bounds(RadCtx* c, const RadBatch* batch, Model& m, bool upload);
static int32_t* muse_qsa_wmeta_host(Model& m, bool advance = false);

static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m, const int32_t* pcu) {
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, R = muse_pipe_rows(T);
    const int64_t L = (int64_t)m.layers.size();
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    if (!m.pipe_noted) {
        m.pipe_noted = true;
        if (g.rank == 0)
            fprintf(stderr, "radiance: museglimmer: prefill steps from %lld rows are 2-lane "
                            "pipelined with 2-shot INT8+scale All-Gather\n",
                    (long long)kMusePipeMinRows);
    }

    RAD_ISSUE(c, m.op_embed,
              praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    muse_pipe_on1(c, [&] {
        if (m.op_embed_ar)
            RAD_ISSUE_N(c, m.op_embed_ar, T * g.n_embd, brows(m.b_x, T), RAD_NONE);
        RAD_ISSUE(c, m.op_embed_norm, brows(m.b_x, T), RAD_NONE, brows(m.b_x, T));
        RAD_ISSUE_N(c, m.layers[0].op_anorm_q8, T, brows(m.b_x, T), RAD_NONE,
                    RAD_W(m.layers[0].w_norm), brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                    m.layers[0].qsa.on() ? brows(m.b_qsa_in, T) : RAD_NONE);
    });
    muse_pipe_wait1(c);
    if (m.op_qsa_cs && T <= m.qsacfg.qprep_rows)
        RAD_ISSUE_N(c, m.op_qsa_cs, T, rope_pos1(batch, T), RAD_B(m.b_qsa_cs));

    auto issue_attn_piece = [&](int64_t li, const Layer& l, int64_t p) {
        const int64_t r0 = p == 0 ? 0 : R;
        const int64_t n  = p == 0 ? R : T - R;
        const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb->slot_mapping;
        const int32_t* table = kvb->block_table;
        const int32_t* used  = p == 0 ? (pcu + (l.full ? 3 : 4)) : kvb->seqused;
        const int32_t* pos   = (batch->rope_pos ? batch->rope_pos : batch->positions) + r0;

        if (l.op_qkvg_multi && n <= l.multi_rows && !l.rq.op_q && !l.rq.viewed) {
            RAD_ISSUE_N(c, l.op_qkvg_multi, n,
                        brow_slice(m.a_h.q8, r0, n, g.n_embd),
                        brow_slice(m.a_h.s8, r0, n, g.n_embd / m.rot_group),
                        RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                        RAD_W(l.rq.w), RAD_W(l.rq.ws),
                        RAD_W(l.rgate.w), RAD_W(l.rgate.ws),
                        RAD_W(l.rk.w), RAD_W(l.rk.ws),
                        RAD_W(l.rv.w), RAD_W(l.rv.ws),
                        RAD_NONE, RAD_NONE,
                        brow_slice(m.b_q, r0, n, q_dim),
                        brow_slice(m.b_gate, r0, n, q_dim),
                        brow_slice(m.b_k, r0, n, kv_dim),
                        brow_slice(m.b_v, r0, n, kv_dim),
                        RAD_NONE);
        } else {
            if (l.op_qg_multi && n <= l.qg_multi_rows && !l.rq.op_q && !l.rq.viewed) {
                RAD_ISSUE_N(c, l.op_qg_multi, n,
                            brow_slice(m.a_h.q8, r0, n, g.n_embd),
                            brow_slice(m.a_h.s8, r0, n, g.n_embd / m.rot_group),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(l.rq.w), RAD_W(l.rq.ws),
                            RAD_W(l.rgate.w), RAD_W(l.rgate.ws),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brow_slice(m.b_q, r0, n, q_dim),
                            brow_slice(m.b_gate, r0, n, q_dim),
                            RAD_NONE, RAD_NONE, RAD_NONE);
            } else {
                l.rq.step(c, m.a_h, m.b_q, T, r0, n);
                l.rgate.step(c, m.a_h, m.b_gate, T, r0, n);
            }
            if (l.op_kv_multi && n <= l.kv_multi_rows && !l.rk.op_q && !l.rk.viewed) {
                RAD_ISSUE_N(c, l.op_kv_multi, n,
                            brow_slice(m.a_h.q8, r0, n, g.n_embd),
                            brow_slice(m.a_h.s8, r0, n, g.n_embd / m.rot_group),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(l.rk.w), RAD_W(l.rk.ws),
                            RAD_W(l.rv.w), RAD_W(l.rv.ws),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brow_slice(m.b_k, r0, n, kv_dim),
                            brow_slice(m.b_v, r0, n, kv_dim),
                            RAD_NONE, RAD_NONE, RAD_NONE);
            } else {
                l.rk.step(c, m.a_h, m.b_k, T, r0, n);
                l.rv.step(c, m.a_h, m.b_v, T, r0, n);
            }
        }
        if (l.op_qkr_kv) {
            RAD_ISSUE_N(c, l.op_qkr_kv, n,
                        brow_slice(m.b_q, r0, n, q_dim),
                        brow_slice(m.b_k, r0, n, kv_dim),
                        brow_slice(m.b_v, r0, n, kv_dim),
                        praw(pos, RAD_I32, n),
                        RAD_NONE, RAD_NONE,
                        praw(slot + r0, RAD_I32, n),
                        kv_cache(kg, (int)li));
        } else {
            RAD_ISSUE_N(c, l.op_qn, n * g.n_head,
                        brow_slice(m.b_q, r0, n, q_dim), RAD_NONE, brow_slice(m.b_q, r0, n, q_dim));
            RAD_ISSUE_N(c, l.op_kn, n * g.n_head_kv,
                        brow_slice(m.b_k, r0, n, kv_dim), RAD_NONE, brow_slice(m.b_k, r0, n, kv_dim));
            if (l.rope) {
                RAD_ISSUE_N(c, l.op_rq, n, brow_slice(m.b_q, r0, n, q_dim), praw(pos, RAD_I32, n));
                RAD_ISSUE_N(c, l.op_rk, n, brow_slice(m.b_k, r0, n, kv_dim), praw(pos, RAD_I32, n));
            }
            RAD_ISSUE_N(c, l.op_kv, n,
                        brow_slice(m.b_k, r0, n, kv_dim), brow_slice(m.b_v, r0, n, kv_dim),
                        praw(slot + r0, RAD_I32, n), kv_cache(kg, (int)li));
        }
        bool ran_qsa_sparse = false;
        if (l.qsa.on()) {
            const int64_t piece_end = (p == 0) ? (kvb->seqused_h[0] - (T - R)) : kvb->seqused_h[0];
            const bool sparse_piece = (m.qsa_exact_to <= 0 || piece_end > m.qsa_exact_to);
            RadBatch pb = *batch;
            pb.n_tok        = n;
            pb.max_q_len    = (int32_t)n;
            pb.max_ctx_len  = (int32_t)(piece_end > n ? (piece_end - n) : 0);
            pb.positions    = batch->positions + r0;
            pb.rope_pos     = batch->rope_pos ? (batch->rope_pos + r0) : nullptr;
            pb.cu_seqlens   = (p == 0) ? (pcu + 0) : (pcu + 5);
            pb.num_accepted = nullptr;
            pb.spec_parent  = nullptr;
            pb.ckpt_cut     = 0;
            /* Project Piece p slice [r0 .. r0+n) of b_qsa_in directly into qsaw.qk[0..n). */
            l.qsa.proj.step(c, ActQ{m.b_qsa_in}, m.qsaw.qk, T, r0, n, /*dst_r0=*/0);
            if (sparse_piece) {
                if (l.qsa.op_qprep && n <= l.qsa.qprep_rows) {
                    RAD_ISSUE_N(c, l.qsa.op_qprep, n,
                                RAD_NONE, brows(m.qsaw.qk, n), RAD_B(m.b_qsa_cs), rope_pos1(&pb, n),
                                RAD_NONE, RAD_W(l.qsa.w_qn),
                                RAD_NONE, brows(m.qsaw.q, n), RAD_NONE);
                } else {
                    const int64_t qsa_qw = m.qsacfg.heads * m.qsacfg.head_dim;
                    const int64_t qsa_nw = (m.qsacfg.heads + 1) * m.qsacfg.head_dim;
                    for (int64_t h = 0; h < m.qsacfg.heads; ++h)
                        RAD_ISSUE_N(c, l.qsa.op_norm, n,
                                    bcol_at(m.qsaw.qk, 0, qsa_nw, h * m.qsacfg.head_dim, m.qsacfg.head_dim, n),
                                    RAD_W(l.qsa.w_qn),
                                    bcol_at(m.qsaw.q,  0, qsa_qw, h * m.qsacfg.head_dim, m.qsacfg.head_dim, n));
                    RAD_ISSUE_N(c, l.qsa.op_rope, n, brows(m.qsaw.q, n), rope_posmc(m.g_qsa, &pb, n));
                }
            }
            (void)l.qsa.store_keys(c, &pb);
            if (sparse_piece) {
                const RadKVGroupBatch* bkb = kv_batch(batch, m.kv_qsa_bkey);
                int64_t live = (piece_end + m.qsacfg.ratio) / m.qsacfg.ratio + 1;
                if (live > m.qsacfg.max_blocks) live = m.qsacfg.max_blocks;
                if (live < 1) live = 1;
                if (l.qsa.op_l2_build && live > m.qsacfg.hier_min_blocks) {
                    const int64_t max_sb = (m.qsacfg.max_blocks + m.qsacfg.hier_group - 1) / m.qsacfg.hier_group;
                    const int64_t live2  = (live + m.qsacfg.hier_group - 1) / m.qsacfg.hier_group;
                    const rad_buf ub_buf = m.qsaw.l2_ub ? m.qsaw.l2_ub : m.qsaw.score;
                    const int64_t ub_pitch = m.qsaw.l2_ub ? max_sb : m.qsacfg.max_blocks;
                    const int64_t L2R    = m.qsaw.l2_ub ? m.qsacfg.l2_rows : (m.qsacfg.plane_rows > 0 ? m.qsacfg.plane_rows : n);
                    RAD_ISSUE_N(c, l.qsa.op_l2_build, live2,
                                kv_cache(m.kv_qsa_bkey, (int)li),
                                praw2(bkb->block_table, RAD_I32, 1, bkb->block_table_pitch),
                                brows(m.qsaw.nc, 1), brows(l.b_l2_mid, live2), brows(l.b_l2_rad, live2),
                                l.b_l2_tag ? brows(l.b_l2_tag, live2) : RAD_NONE);
                    for (int64_t w0 = 0; w0 < n; w0 += L2R) {
                        const int64_t win = (w0 + L2R <= n) ? L2R : (n - w0);
                        RAD_ISSUE_N(c, l.qsa.op_l2_score, win,
                                    brow_slice(m.qsaw.q, w0, win, m.qsacfg.heads * m.qsacfg.head_dim),
                                    brows(l.b_l2_mid, live2), brows(l.b_l2_rad, live2), brows(m.qsaw.nc, 1),
                                    bcol_at(ub_buf, 0, ub_pitch, 0, live2, win));
                        RAD_ISSUE_N(c, l.qsa.op_l2_refine, win,
                                    brow_slice(m.qsaw.q, w0, win, m.qsacfg.heads * m.qsacfg.head_dim),
                                    kv_cache(m.kv_qsa_bkey, (int)li),
                                    praw2(bkb->block_table, RAD_I32, 1, bkb->block_table_pitch),
                                    praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                                    brows(m.qsaw.nc, 1), praw(pb.positions + w0, RAD_I32, win),
                                    bcol_at(ub_buf, 0, ub_pitch, 0, live2, win),
                                    brow_slice(m.qsaw.sel, w0, win, m.qsacfg.topk + 1),
                                    brow_slice(m.qsaw.nsel, w0, win, 1),
                                    brow_slice(m.qsaw.sequ, w0, win, 1), RAD_NONE);
                    }
                } else if (l.qsa.tp_split_on()) {
                    const int64_t PR      = m.qsacfg.plane_rows > 0 ? m.qsacfg.plane_rows : n;
                    const int64_t sc_cols = m.qsacfg.score_cols > 0 ? m.qsacfg.score_cols : m.qsacfg.max_blocks;
                    const int64_t nb_half = l.qsa.half_blocks(live);
                    const int64_t tp_rw   = 2 * m.qsacfg.topk + 4;
                    const int32_t* wcu_p  = muse_qsa_win_bounds(c, &pb, m, /*upload=*/true);
                    if (n > PR && wcu_p) {
                        for (int64_t w0 = 0;;) {
                            RAD_ISSUE_N(c, l.qsa.op_score, PR,
                                        brow_slice(m.qsaw.q, w0, PR, m.qsacfg.heads * m.qsacfg.head_dim),
                                        kv_cache(m.kv_qsa_bkey, (int)li),
                                        praw2(bkb->block_table, RAD_I32, 1, bkb->block_table_pitch),
                                        praw(wcu_p, RAD_I32, 2), brows(m.qsaw.nc, 1),
                                        bcol_at(m.qsaw.score, 0, sc_cols, 0, nb_half, PR));
                            RAD_ISSUE_N(c, l.qsa.op_tp_local, PR,
                                        bcol_at(m.qsaw.score, 0, sc_cols, 0, nb_half, PR),
                                        praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                                        brows(m.qsaw.nc, 1), praw(pb.positions + w0, RAD_I32, PR),
                                        praw(wcu_p, RAD_I32, 2),
                                        brow_slice(m.qsaw.tp_loc, w0, PR, tp_rw));
                            if (w0 + PR >= n) break;
                            w0 = (w0 + PR + PR <= n) ? (w0 + PR) : (n - PR);
                        }
                    } else {
                        RAD_ISSUE_N(c, l.qsa.op_score, n,
                                    brows(m.qsaw.q, n), kv_cache(m.kv_qsa_bkey, (int)li),
                                    praw2(bkb->block_table, RAD_I32, 1, bkb->block_table_pitch),
                                    praw(pb.cu_seqlens, RAD_I32, 2), brows(m.qsaw.nc, 1),
                                    bcol_at(m.qsaw.score, 0, sc_cols, 0, nb_half, n));
                        RAD_ISSUE_N(c, l.qsa.op_tp_local, n,
                                    bcol_at(m.qsaw.score, 0, sc_cols, 0, nb_half, n),
                                    praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                                    brows(m.qsaw.nc, 1), praw(pb.positions, RAD_I32, n),
                                    praw(pb.cu_seqlens, RAD_I32, 2),
                                    brows(m.qsaw.tp_loc, n));
                    }
                    RAD_ISSUE(c, l.qsa.op_tp_ag, brows(m.qsaw.tp_loc, n), brows(m.qsaw.tp_gath, n));
                    RAD_ISSUE_N(c, l.qsa.op_tp_merge, n,
                                brows(m.qsaw.tp_gath, n),
                                praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                                brows(m.qsaw.nc, 1), praw(pb.positions, RAD_I32, n),
                                praw(pb.cu_seqlens, RAD_I32, 2),
                                brows(m.qsaw.sel, n), brows(m.qsaw.nsel, n), brows(m.qsaw.sequ, n));
                } else {
                    const int64_t PR = m.qsacfg.plane_rows > 0 ? m.qsacfg.plane_rows : n;
                    const int32_t* wcu_p = muse_qsa_win_bounds(c, &pb, m, /*upload=*/true);
                    if (n > PR && wcu_p) {
                        for (int64_t w0 = 0;;) {
                            RAD_ISSUE_N(c, l.qsa.op_score, PR,
                                        brow_slice(m.qsaw.q, w0, PR, m.qsacfg.heads * m.qsacfg.head_dim),
                                        kv_cache(m.kv_qsa_bkey, (int)li),
                                        praw2(bkb->block_table, RAD_I32, 1, bkb->block_table_pitch),
                                        praw(wcu_p, RAD_I32, 2), brows(m.qsaw.nc, 1),
                                        bcol_at(m.qsaw.score, 0, m.qsacfg.max_blocks, 0, live, PR));
                            RAD_ISSUE_N(c, l.qsa.op_select, PR,
                                        bcol_at(m.qsaw.score, 0, m.qsacfg.max_blocks, 0, live, PR),
                                        praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                                        brows(m.qsaw.nc, 1), praw(pb.positions + w0, RAD_I32, PR),
                                        praw(wcu_p, RAD_I32, 2),
                                        brow_slice(m.qsaw.sel, w0, PR, m.qsacfg.topk + 1),
                                        brow_slice(m.qsaw.nsel, w0, PR, 1),
                                        brow_slice(m.qsaw.sequ, w0, PR, 1));
                            if (w0 + PR >= n) break;
                            w0 = (w0 + PR + PR <= n) ? (w0 + PR) : (n - PR);
                        }
                    } else {
                        RAD_ISSUE_N(c, l.qsa.op_score, n,
                                    brows(m.qsaw.q, n), kv_cache(m.kv_qsa_bkey, (int)li),
                                    praw2(bkb->block_table, RAD_I32, 1, bkb->block_table_pitch),
                                    praw(pb.cu_seqlens, RAD_I32, 2), brows(m.qsaw.nc, 1),
                                    bcol_at(m.qsaw.score, 0, m.qsacfg.max_blocks, 0, live, n));
                        RAD_ISSUE_N(c, l.qsa.op_select, n,
                                    bcol_at(m.qsaw.score, 0, m.qsacfg.max_blocks, 0, live, n),
                                    praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                                    brows(m.qsaw.nc, 1), praw(pb.positions, RAD_I32, n),
                                    praw(pb.cu_seqlens, RAD_I32, 2),
                                    brows(m.qsaw.sel, n), brows(m.qsaw.nsel, n), brows(m.qsaw.sequ, n));
                    }
                }
                if (l.op_attn_qsa_ghq && l.cs_o < 0) {
                    RAD_ISSUE_N(c, l.op_attn_qsa_ghq, 1,
                                brow_slice(m.b_q, r0, n, q_dim),
                                kv_cache(kg, (int)li),
                                brow_slice(m.qsaw.sel, 0, n, m.qsacfg.topk + 1),
                                brow_slice(m.qsaw.sequ, 0, n, 1),
                                RAD_NONE, RAD_NONE, RAD_NONE,
                                brow_slice(m.b_attn, r0, n, q_dim),
                                brow_slice(m.b_gate, r0, n, q_dim),
                                brow_slice(m.a_attn.q8, r0, n, q_dim),
                                brow_slice(m.a_attn.s8, r0, n, q_dim / m.rot_group));
                } else {
                    const int64_t chunk = m.qsa_rows();
                    for (int64_t off = 0; off < n; off += chunk) {
                        const int64_t rows = (n - off) < chunk ? (n - off) : chunk;
                        RAD_ISSUE_N(c, l.op_attn, 1,
                                    brow_slice(m.b_q, r0 + off, rows, q_dim),
                                    kv_cache(kg, (int)li),
                                    brow_slice(m.qsaw.sel, off, rows, m.qsacfg.topk + 1),
                                    brow_slice(m.qsaw.sequ, off, rows, 1),
                                    RAD_NONE, RAD_NONE, RAD_NONE,
                                    brow_slice(m.b_attn, r0 + off, rows, q_dim));
                    }
                    RAD_ISSUE_N(c, l.op_gq, n,
                                brow_slice(m.b_gate, r0, n, q_dim),
                                brow_slice(m.b_attn, r0, n, q_dim),
                                brow_slice(m.a_attn.q8, r0, n, q_dim),
                                brow_slice(m.a_attn.s8, r0, n, q_dim / m.rot_group),
                                RAD_NONE);
                }
                ran_qsa_sparse = true;
            }
        }
        if (!ran_qsa_sparse) {
            if (l.op_attn_ghq && l.cs_o < 0) {
                RAD_ISSUE_N(c, l.op_attn_ghq, n,
                            brows(m.b_q, T), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                            praw(used, RAD_I32, 1),
                            RAD_NONE, RAD_NONE,
                            praw(pcu + p, RAD_I32, 2),
                            brows(m.b_attn, T),
                            brows(m.b_gate, T),
                            brows(m.a_attn.q8, T),
                            brows(m.a_attn.s8, T));
            } else {
                RAD_ISSUE_N(c, l.op_attn, n,
                            brows(m.b_q, T), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, 1, kvb->block_table_pitch),
                            praw(used, RAD_I32, 1),
                            RAD_NONE, RAD_NONE,
                            praw(pcu + p, RAD_I32, 2),
                            brows(m.b_attn, T));
                RAD_ISSUE_N(c, l.op_gq, n,
                            brow_slice(m.b_gate, r0, n, q_dim),
                            brow_slice(m.b_attn, r0, n, q_dim),
                            brow_slice(m.a_attn.q8, r0, n, q_dim),
                            brow_slice(m.a_attn.s8, r0, n, q_dim / m.rot_group),
                            RAD_NONE);
            }
        }
        l.ro.step(c, m.a_attn, m.b_h, T, r0, n);
    };

    auto issue_ffn_piece = [&](const Layer& l, int64_t p) {
        const int64_t r0 = p == 0 ? 0 : R;
        const int64_t n  = p == 0 ? R : T - R;
        l.rgu.step(c, m.a_h, m.b_gu, T, r0, n);
        l.gq_ffn.step(c, m.b_gu, T, r0, n);
        l.rdown.step(c, m.a_ffn, m.b_h, T, r0, n);
    };

    auto issue_mid_boundary = [&](const Layer& l, int64_t r0, int64_t n) {
        RAD_ISSUE_N(c, l.op_ar_fnorm_q8_pipe, n,
                    brow_slice(m.b_h, r0, n, g.n_embd),
                    brow_slice(m.b_x, r0, n, g.n_embd),
                    RAD_W(l.w_fnorm),
                    brow_slice(m.a_h.q8, r0, n, g.n_embd),
                    brow_slice(m.a_h.s8, r0, n, g.n_embd / m.rot_group),
                    RAD_NONE, RAD_W(l.w_post));
    };

    auto issue_end_boundary = [&](int64_t li, const Layer& l, int64_t r0, int64_t n) {
        if (li + 1 < L) {
            const Layer& nx = m.layers[(size_t)(li + 1)];
            bool two_slot = false;
            const int32_t* cvm = muse_cvec_mask(c, batch, m, l, r0, &two_slot);
            RAD_ISSUE_N(c, l.op_far_anorm_q8_pipe, n,
                        brow_slice(m.b_h, r0, n, g.n_embd),
                        brow_slice(m.b_x, r0, n, g.n_embd),
                        RAD_W(nx.w_norm),
                        brow_slice(m.a_h.q8, r0, n, g.n_embd),
                        brow_slice(m.a_h.s8, r0, n, g.n_embd / m.rot_group),
                        nx.qsa.on() ? brow_slice(m.b_qsa_in, r0, n, g.n_embd) : RAD_NONE,
                        RAD_W(l.w_fpost),
                        cvm ? praw(l.proj.dir, RAD_F32, g.n_embd) : RAD_NONE,
                        cvm ? praw(cvm, RAD_I32, n) : RAD_NONE);
        } else {
            RAD_ISSUE_N(c, m.op_ar_ov, n * g.n_embd,
                        brow_slice(m.b_h, r0, n, g.n_embd), RAD_NONE);
            RAD_ISSUE_N(c, l.op_fpost, n,
                        brow_slice(m.b_h, r0, n, g.n_embd), RAD_W(l.w_fpost),
                        brow_slice(m.b_h, r0, n, g.n_embd));
            RAD_ISSUE_N(c, l.op_fadd, n,
                        brow_slice(m.b_x, r0, n, g.n_embd),
                        brow_slice(m.b_h, r0, n, g.n_embd),
                        brow_slice(m.b_x, r0, n, g.n_embd));
            l.proj.step(c, batch, r0, n);
            RAD_ISSUE_N(c, m.op_final_norm, n,
                        brow_slice(m.b_x, r0, n, g.n_embd), RAD_W(m.w_out_norm),
                        brow_slice(m.b_h, r0, n, g.n_embd));
        }
    };

    for (int64_t li = 0; li < L; ++li) {
        const Layer& l = m.layers[(size_t)li];
        issue_attn_piece(li, l, 0);
        muse_pipe_wait1(c);
        if (li > 0) muse_pipe_taps(c, m, li - 1, R, T - R);
        muse_pipe_on1(c, [&] { issue_mid_boundary(l, 0, R); });

        issue_attn_piece(li, l, 1);
        muse_pipe_wait1(c);
        muse_pipe_on1(c, [&] { issue_mid_boundary(l, R, T - R); });

        issue_ffn_piece(l, 0);
        muse_pipe_wait1(c);
        muse_pipe_on1(c, [&] { issue_end_boundary(li, l, 0, R); });

        issue_ffn_piece(l, 1);
        muse_pipe_wait1(c);
        muse_pipe_taps(c, m, li, 0, R);
        muse_pipe_on1(c, [&] { issue_end_boundary(li, l, R, T - R); });
    }
    muse_pipe_wait1(c);
    muse_pipe_taps(c, m, L - 1, R, T - R);

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                    brows(m.b_hout, batch->n_out), RAD_W(m.w_lm_head),
                    brows(m.b_logits, batch->n_out));
        if (m.op_cap)
            RAD_ISSUE_N(c, m.op_cap, batch->n_out, brows(m.b_logits, batch->n_out),
                        brows(m.b_logits, batch->n_out));
    }
}

static const int32_t* muse_qsa_win_bounds(RadCtx* c, const RadBatch* batch, Model& m, bool upload) {
    if (m.qsacfg.plane_rows <= 0 || !m.b_qsa_win_cu) return nullptr;
    if (!m.qsa_win_cu_tried) {
        m.qsa_win_cu_tried = true;
        m.qsa_win_cu_h = (int32_t*)rad_dev_alloc(2 * sizeof(int32_t), RAD_MEM_HOST_PINNED);
        if (m.qsa_win_cu_h) {
            m.qsa_win_cu_h[0] = 0;
            m.qsa_win_cu_h[1] = (int32_t)m.qsacfg.plane_rows;
        }
    }
    if (!m.qsa_win_cu_h) return nullptr;
    int32_t* d = (int32_t*)rad_buf_ptr(c, m.b_qsa_win_cu);
    if (upload && batch->n_tok > m.qsacfg.plane_rows && batch->n_seq == 1)
        rad_memcpy_async(d, m.qsa_win_cu_h, 2 * sizeof(int32_t), rad_stream(c));
    return d;
}

static int32_t* muse_qsa_wmeta_host(Model& m, bool advance) {
    if (m.qsacfg.plane_rows <= 0) return nullptr;
    const int64_t max_w = (m.g.max_tok + m.qsacfg.plane_rows - 1) / m.qsacfg.plane_rows + 4;
    if (!m.qsa_wmeta_tried) {
        m.qsa_wmeta_tried = true;
        m.qsa_wmeta_h = (int32_t*)rad_dev_alloc(16 * max_w * 2 * sizeof(int32_t), RAD_MEM_HOST_PINNED);
    }
    if (!m.qsa_wmeta_h) return nullptr;
    if (advance) m.qsa_wmeta_ring = (m.qsa_wmeta_ring + 1u) & 15u;
    return m.qsa_wmeta_h + (int64_t)m.qsa_wmeta_ring * max_w * 2;
}

static int muse_qsa_use(const Model& m, const RadBatch* batch, const RadKVGroupBatch* kvb) {
    if (!m.qsa_on || qsa_eager()) return kQsaSelect;
    if (!kvb || kvb->stream || !kvb->block_table || !kvb->seqused) return kQsaSelect;
    const int64_t reach = (batch->max_ctx_len > 0 ? batch->max_ctx_len : 0) + batch->max_q_len;
    if (m.qsa_exact_to <= 0 || reach > m.qsa_exact_to) return kQsaSelect;
    if (batch->n_tok == batch->n_seq)
        return batch->max_q_len == 1 ? kQsaUnread : kQsaOnce;
    return kQsaUnread;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];

    /* An encoder pass runs only the vision tower (RadBatch::enc). */
    if (batch->enc) {
        m.vit.step(c, batch);
        return;
    }

    /* A draft pass runs only the drafter: >0 the query pass on the staged block, <0 the context
     * pass that projects and stores K/V for the tokens the trunk just committed. */
    if (batch->draft_pass != 0) {
        if (m.have_df2) {
            if (batch->draft_pass > 0) m.df2.step(c, batch);
            else                       m.df2.context(c, batch);
            return;
        }
        if (!m.have_df) {
            rad_step_fail(c, "this serve stages a draft pass but the container carries no drafter");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }

    bool pipe_failed = false;
    if (const int32_t* pcu = muse_pipe_ready(c, batch, m, &pipe_failed)) {
        step_pipelined(c, batch, m, pcu);
        return;
    }
    if (pipe_failed) return;

    RAD_ISSUE(c, m.op_embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.w_tok),
              brows(m.b_x, batch->n_tok));
    /* The encoder's rows overwrite the lookup before the vocabulary shard's reduction, so the
     * reduction counts each row once. */
    if (m.op_media_rows && batch->n_mm_rows > 0)
        RAD_ISSUE_N(c, m.op_media_rows, batch->n_mm_rows,
                    praw2(batch->mm_embd, RAD_BF16, batch->n_mm_rows, m.g.n_embd),
                    praw(batch->mm_rows, RAD_I32, batch->n_mm_rows),
                    brows(m.b_x, batch->n_tok));
    /* The vocab shard's reduction; declared only when world > 1, so tp1 is unchanged. */
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.b_x, batch->n_tok), RAD_NONE);
    /* The embedding norm, after the reduction: it normalises whole rows. */
    RAD_ISSUE(c, m.op_embed_norm, brows(m.b_x, batch->n_tok), RAD_NONE, brows(m.b_x, batch->n_tok));

    const int64_t T = batch->n_tok;
    const int64_t qsa_cs_hi = m.qsacfg.qprep_rows > 0 ? m.qsacfg.qprep_rows : qk_fuse_rows(m.g_qsa);
    if (m.op_qsa_cs && T <= qsa_cs_hi && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_qsa_cs, T, rope_pos1(batch, T), RAD_B(m.b_qsa_cs));
    bool use_serial_rs = !m.calib.on && T >= 256 &&
                         ((batch->control_vector & 3) != 3) &&
                         (m.g.wire_exact || ar_wire_is_exact(m.g, T));
    if (use_serial_rs) {
        for (size_t k = 0; k < m.layers.size(); ++k) {
            if (!m.layers[k].op_ar_fnorm_q8_rs ||
                (k + 1 < m.layers.size() && !m.layers[k].op_far_anorm_q8_rs)) {
                use_serial_rs = false;
                break;
            }
        }
    }
    bool prev_fused_anorm = false;
    bool qsa_first = true;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table  : nullptr;
        const int32_t* used  = kvb ? kvb->seqused      : nullptr;

        /* -- attention. An IQ8R layer issues LinearQ's ops over the int8 pairs; a linear that
         * declared a quantiser (op_q) issues it first, over the pair's bf16 plane. */
        if (!prev_fused_anorm) {
            if (l.op_anorm_q8) {
                const rad_buf y_dst = l.cs_in >= 0 ? m.b_h : (l.qsa.on() ? m.b_qsa_in : 0);
                RAD_ISSUE_N(c, l.op_anorm_q8, T, brows(m.b_x, T), RAD_NONE, RAD_W(l.w_norm),
                            brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                            y_dst ? brows(y_dst, T) : RAD_NONE);
            } else if (l.nq_attn.op) {
                l.nq_attn.step(c, T);
            } else {
                RAD_ISSUE(c, l.op_norm, brows(m.b_x, T), RAD_W(l.w_norm),
                          brows((l.qsa.on() && l.cs_in < 0) ? m.b_qsa_in : m.b_h, T));
            }
        }
        prev_fused_anorm = false;
        if (l.cs_in >= 0) m.calib.tap(c, (size_t)l.cs_in, T);
        if (m.rotated_i8) {
            if (l.op_qkvg_multi && T <= l.multi_rows && !l.rq.op_q && !l.rq.viewed) {
                RAD_ISSUE_N(c, l.op_qkvg_multi, T,
                            brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(l.rq.w), RAD_W(l.rq.ws),
                            RAD_W(l.rgate.w), RAD_W(l.rgate.ws),
                            RAD_W(l.rk.w), RAD_W(l.rk.ws),
                            RAD_W(l.rv.w), RAD_W(l.rv.ws),
                            RAD_NONE, RAD_NONE,
                            brows(m.b_q, T), brows(m.b_gate, T),
                            brows(m.b_k, T), brows(m.b_v, T), RAD_NONE);
            } else {
                if (l.op_qg_multi && T <= l.qg_multi_rows && !l.rq.op_q && !l.rq.viewed) {
                    RAD_ISSUE_N(c, l.op_qg_multi, T,
                                brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                RAD_W(l.rq.w), RAD_W(l.rq.ws),
                                RAD_W(l.rgate.w), RAD_W(l.rgate.ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brows(m.b_q, T), brows(m.b_gate, T),
                                RAD_NONE, RAD_NONE, RAD_NONE);
                } else {
                    l.rq.step(c, m.a_h, m.b_q, T);
                    l.rgate.step(c, m.a_h, m.b_gate, T);
                }
                if (l.op_kv_multi && T <= l.kv_multi_rows && !l.rk.op_q && !l.rk.viewed) {
                    RAD_ISSUE_N(c, l.op_kv_multi, T,
                                brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                RAD_W(l.rk.w), RAD_W(l.rk.ws),
                                RAD_W(l.rv.w), RAD_W(l.rv.ws),
                                RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                                brows(m.b_k, T), brows(m.b_v, T),
                                RAD_NONE, RAD_NONE, RAD_NONE);
                } else {
                    l.rk.step(c, m.a_h, m.b_k, T);
                    l.rv.step(c, m.a_h, m.b_v, T);
                }
            }
        } else {
            const rad_buf bh_in = (l.qsa.on() && l.cs_in < 0) ? m.b_qsa_in : m.b_h;
            l.lq.step(c, bh_in, m.b_q, T);
            l.lgate.step(c, bh_in, m.b_gate, T);
            l.lk.step(c, bh_in, m.b_k, T);
            l.lv.step(c, bh_in, m.b_v, T);
        }
        if (l.op_qkr_kv && !batch->rope_mixed) {
            RAD_ISSUE_N(c, l.op_qkr_kv, T,
                        brows(m.b_q, T), brows(m.b_k, T), brows(m.b_v, T),
                        rope_pos1(batch, T),
                        RAD_NONE, RAD_NONE,
                        praw(slot, RAD_I32, T), kv_cache(kg, (int)li));
        } else {
            RAD_ISSUE_N(c, l.op_qn, T * m.g.n_head,      brows(m.b_q, T), RAD_NONE, brows(m.b_q, T));
            RAD_ISSUE_N(c, l.op_kn, T * m.g.n_head_kv,   brows(m.b_k, T), RAD_NONE, brows(m.b_k, T));
            if (l.rope) {
                RAD_ISSUE(c, l.op_rq, brows(m.b_q, T), rope_posmc(m.g, batch, T));
                RAD_ISSUE(c, l.op_rk, brows(m.b_k, T), rope_posmc(m.g, batch, T));
            }
            RAD_ISSUE(c, l.op_kv,
                      brows(m.b_k, T), brows(m.b_v, T), praw(slot, RAD_I32, T),
                      kv_cache(kg, (int)li));
        }
        /* The longest query length, not the token count, selects the attention band. */
        int64_t D_dec = 0, DT_dec = 0;
        batch_split(batch, &D_dec, &DT_dec);
        const bool tree_step = l.op_attn_tree && batch->spec_parent &&
                               (batch->draft_pass == 0 || batch->draft_pass > 1) && D_dec > 0;
        const int32_t qd_dec = (batch->phase == RAD_PHASE_MIXED && batch->max_q_len_decode > 0)
                                   ? batch->max_q_len_decode
                                   : batch->max_q_len;
        const int64_t bt_pitch = kvb ? kvb->block_table_pitch : 0;
        bool fused_ghq_ran = false;
        const int64_t qsa_reach = (batch->max_ctx_len > 0 ? batch->max_ctx_len : 0) + batch->max_q_len;
        const bool qsa_sparse_tree = l.qsa.on() && tree_step && D_dec == batch->n_seq && T <= 64 &&
                                     (m.qsa_exact_to <= 0 || qsa_reach > m.qsa_exact_to) &&
                                     l.qsa.op_tree_prep && l.op_attn_qsa_tghq && l.cs_o < 0;
        const bool qsa_sparse_tree_mix = l.qsa.on() && tree_step && D_dec > 0 && D_dec < batch->n_seq &&
                                         DT_dec > 0 && DT_dec <= 64 &&
                                         (m.qsa_exact_to <= 0 || qsa_reach > m.qsa_exact_to) &&
                                         l.qsa.op_tree_prep && l.op_attn_qsa_tghq &&
                                         l.op_attn_qsa_ghq && l.cs_o < 0;
        const int qsa_u = l.qsa.on() ? muse_qsa_use(m, batch, kvb) : kQsaUnread;
        if (l.qsa.on()) {
            ActQ qsa_in{};
            qsa_in.x = (l.cs_in >= 0 || !m.rotated_i8)
                           ? (l.cs_in >= 0 ? m.b_h : m.b_qsa_in)
                           : m.b_qsa_in;
            l.qsa.step(c, qsa_in, batch, muse_qsa_win_bounds(c, batch, m, qsa_first),
                       qsa_u, qsa_first, muse_qsa_wmeta_host(m, qsa_first), qsa_sparse_tree,
                       qsa_sparse_tree_mix ? D_dec : 0, qsa_sparse_tree_mix ? DT_dec : 0);
            qsa_first = false;
        }
        const bool qsa_sparse = l.qsa.on() &&
                                ((!tree_step && T == batch->n_seq && batch->max_q_len == 1) ||
                                 m.qsa_exact_to <= 0 || qsa_reach > m.qsa_exact_to);
        if (qsa_sparse_tree) {
            const int64_t qw = m.g.q_dim();
            RAD_ISSUE_N(c, l.op_attn_qsa_tghq, 1,
                        brow_slice(m.b_q, 0, T, qw),
                        kv_cache(kg, (int)li),
                        brow_slice(m.qsaw.sel, 0, T, m.qsacfg.topk + 1),
                        brow_slice(m.qsaw.sequ, 0, T, 1),
                        RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(m.b_attn, 0, T, qw),
                        brow_slice(m.b_gate, 0, T, qw),
                        brow_slice(m.a_attn.q8, 0, T, qw),
                        brow_slice(m.a_attn.s8, 0, T, qw / m.rot_group),
                        brows(m.qsaw.tree_kv, T * 18));
            fused_ghq_ran = true;
        } else if (qsa_sparse_tree_mix) {
            const int64_t qw = m.g.q_dim();
            RAD_ISSUE_N(c, l.op_attn_qsa_tghq, 1,
                        brow_slice(m.b_q, 0, DT_dec, qw),
                        kv_cache(kg, (int)li),
                        brow_slice(m.qsaw.sel, 0, DT_dec, m.qsacfg.topk + 1),
                        brow_slice(m.qsaw.sequ, 0, DT_dec, 1),
                        RAD_NONE, RAD_NONE, RAD_NONE,
                        brow_slice(m.b_attn, 0, DT_dec, qw),
                        brow_slice(m.b_gate, 0, DT_dec, qw),
                        brow_slice(m.a_attn.q8, 0, DT_dec, qw),
                        brow_slice(m.a_attn.s8, 0, DT_dec, qw / m.rot_group),
                        brows(m.qsaw.tree_kv, DT_dec * 18));
            const int64_t chunk = m.qsa_gq_rows();
            for (int64_t off = DT_dec; off < T; off += chunk) {
                const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
                RAD_ISSUE_N(c, l.op_attn_qsa_ghq, 1,
                            brow_slice(m.b_q, off, rows, qw),
                            kv_cache(kg, (int)li),
                            brow_slice(m.qsaw.sel, off, rows, m.qsacfg.topk + 1),
                            brow_slice(m.qsaw.sequ, off, rows, 1),
                            RAD_NONE, RAD_NONE, RAD_NONE,
                            brow_slice(m.b_attn, off, rows, qw),
                            brow_slice(m.b_gate, off, rows, qw),
                            brow_slice(m.a_attn.q8, off, rows, qw),
                            brow_slice(m.a_attn.s8, off, rows, qw / m.rot_group));
            }
            fused_ghq_ran = true;
        } else if (qsa_sparse) {
            const bool by_table = (!tree_step && T == batch->n_seq && batch->max_q_len == 1) && qsa_u == kQsaUnread;
            const int64_t qw = m.g.q_dim();
            auto sel_rows = [&](int64_t off, int64_t rows) {
                return by_table ? praw2(table + off * bt_pitch, RAD_I32, rows, bt_pitch)
                                : brow_slice(m.qsaw.sel, off, rows, m.qsacfg.topk + 1);
            };
            auto sequ_rows = [&](int64_t off, int64_t rows) {
                return by_table ? praw(used + off, RAD_I32, rows)
                                : brow_slice(m.qsaw.sequ, off, rows, 1);
            };
            if (l.op_attn_qsa_ghq && l.cs_o < 0) {
                const int64_t chunk = m.qsa_gq_rows();
                for (int64_t off = 0; off < T; off += chunk) {
                    const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
                    RAD_ISSUE_N(c, l.op_attn_qsa_ghq, 1,
                                brow_slice(m.b_q, off, rows, qw),
                                kv_cache(kg, (int)li),
                                sel_rows(off, rows), sequ_rows(off, rows),
                                RAD_NONE, RAD_NONE, RAD_NONE,
                                brow_slice(m.b_attn, off, rows, qw),
                                brow_slice(m.b_gate, off, rows, qw),
                                brow_slice(m.a_attn.q8, off, rows, qw),
                                brow_slice(m.a_attn.s8, off, rows, qw / m.rot_group));
                }
                fused_ghq_ran = true;
            } else {
                const int64_t chunk = m.qsa_rows();
                for (int64_t off = 0; off < T; off += chunk) {
                    const int64_t rows = (T - off) < chunk ? (T - off) : chunk;
                    RAD_ISSUE_N(c, l.op_attn, 1,
                                brow_slice(m.b_q, off, rows, qw),
                                kv_cache(kg, (int)li),
                                sel_rows(off, rows), sequ_rows(off, rows),
                                RAD_NONE, RAD_NONE, RAD_NONE,
                                brow_slice(m.b_attn, off, rows, qw));
                }
            }
        } else if (tree_step && D_dec == batch->n_seq) {
            if (l.op_attn_tree_ghq && qd_dec <= 64 && l.cs_o < 0) {
                RAD_ISSUE_N(c, l.op_attn_tree_ghq, qd_dec,
                            brows(m.b_q, DT_dec), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, D_dec, bt_pitch),
                            praw(used, RAD_I32, D_dec),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, D_dec + 1),
                            brows(m.b_attn, DT_dec),
                            brows(m.b_gate, DT_dec),
                            brows(m.a_attn.q8, DT_dec), brows(m.a_attn.s8, DT_dec),
                            praw(batch->spec_parent, RAD_I32, DT_dec));
                fused_ghq_ran = true;
            } else {
                RAD_ISSUE_N(c, l.op_attn_tree, qd_dec,
                            brows(m.b_q, DT_dec), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, D_dec, bt_pitch),
                            praw(used, RAD_I32, D_dec),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, D_dec + 1),
                            brows(m.b_attn, DT_dec),
                            praw(batch->spec_parent, RAD_I32, DT_dec));
            }
        } else if (!tree_step && l.op_attn_ghq && l.cs_o < 0) {
            RAD_ISSUE_N(c, l.op_attn_ghq, batch->max_q_len,
                        brows(m.b_q, T), kv_cache(kg, (int)li),
                        praw2(table, RAD_I32, batch->n_seq, bt_pitch),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(m.b_attn, T),
                        brows(m.b_gate, T),
                        brows(m.a_attn.q8, T), brows(m.a_attn.s8, T));
            fused_ghq_ran = true;
        } else {
            RAD_ISSUE_N(c, l.op_attn, batch->max_q_len,
                        brows(m.b_q, T), kv_cache(kg, (int)li),
                        praw2(table, RAD_I32, batch->n_seq, bt_pitch),
                        praw(used, RAD_I32, batch->n_seq),
                        RAD_NONE, RAD_NONE,
                        praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                        brows(m.b_attn, T));
            if (tree_step) {
                RAD_ISSUE_N(c, l.op_attn_tree, qd_dec,
                            brows(m.b_q, DT_dec), kv_cache(kg, (int)li),
                            praw2(table, RAD_I32, D_dec, bt_pitch),
                            praw(used, RAD_I32, D_dec),
                            RAD_NONE, RAD_NONE,
                            praw(batch->cu_seqlens, RAD_I32, D_dec + 1),
                            brows(m.b_attn, DT_dec),
                            praw(batch->spec_parent, RAD_I32, DT_dec));
            }
        }
        if (!fused_ghq_ran) {
            if (l.op_gq) {
                RAD_ISSUE_N(c, l.op_gq, T, brows(m.b_gate, T), brows(m.b_attn, T),
                            brows(m.a_attn.q8, T), brows(m.a_attn.s8, T),
                            l.cs_o >= 0 ? brows(m.b_attn, T) : RAD_NONE);
            } else {
                RAD_ISSUE_N(c, l.op_sig, T * m.g.n_head, brows(m.b_gate, T), brows(m.b_gate, T));
                RAD_ISSUE(c, l.op_mul, brows(m.b_attn, T), brows(m.b_gate, T), brows(m.b_attn, T));
            }
        }
        if (l.cs_o >= 0) m.calib.tap(c, (size_t)l.cs_o, T);
        if (m.rotated_i8) {
            if (l.op_o_wide && T > 64 && T <= 256 && batch->max_q_len <= 16)
                RAD_ISSUE_N(c, l.op_o_wide, T, brows(m.a_attn.q8, T), brows(m.a_attn.s8, T),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(l.ro.w), RAD_W(l.ro.ws),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brows(m.b_h, T), RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE);
            else
                l.ro.step(c, m.a_attn, m.b_h, T);
        }
        else        l.lo.step(c, m.b_attn, m.b_h, T);
        const rad_op op_mid_ar = (use_serial_rs && l.cs_mlp < 0) ? l.op_ar_fnorm_q8_rs : l.op_ar_fnorm_q8;
        if (op_mid_ar && (m.g.wire_exact || ar_wire_is_exact(m.g, T))) {
            RAD_ISSUE_N(c, op_mid_ar, T, brows(m.b_h, T), brows(m.b_x, T),
                        RAD_W(l.w_fnorm), brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                        l.cs_mlp >= 0 ? brows(m.b_h, T) : RAD_NONE, RAD_W(l.w_post));
        } else {
            if (l.op_ar_post && (m.g.wire_exact || ar_wire_is_exact(m.g, T))) {
                RAD_ISSUE_N(c, l.op_ar_post, T, brows(m.b_h, T), RAD_NONE, RAD_W(l.w_post),
                            brows(m.b_h, T));
            } else {
                if (l.op_ar) RAD_ISSUE_N(c, l.op_ar, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
                RAD_ISSUE(c, l.op_post, brows(m.b_h, T), RAD_W(l.w_post), brows(m.b_h, T));
            }
            if (l.op_fnorm_q8) {
                RAD_ISSUE_N(c, l.op_fnorm_q8, T, brows(m.b_h, T), brows(m.b_x, T), RAD_W(l.w_fnorm),
                            brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                            l.cs_mlp >= 0 ? brows(m.b_h, T) : RAD_NONE);
            } else {
                RAD_ISSUE(c, l.op_add, brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
                if (l.nq_ffn.op) l.nq_ffn.step(c, T);
                else RAD_ISSUE(c, l.op_fnorm, brows(m.b_x, T), RAD_W(l.w_fnorm), brows(m.b_h, T));
            }
        }
        if (l.cs_mlp >= 0) m.calib.tap(c, (size_t)l.cs_mlp, T);
        if (m.rotated_i8) {
            if (l.op_gug && T <= l.gated_rows && (T <= 64 || batch->max_q_len <= 16)) {
                RAD_ISSUE_N(c, l.op_gug, T, brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                            RAD_W(l.rgu.w), RAD_W(l.rgu.ws),
                            brows(m.a_ffn.q8, T), brows(m.a_ffn.s8, T), RAD_NONE);
            } else {
                l.rgu.step(c, m.a_h, m.b_gu, T);
                if (l.gq_ffn.op) l.gq_ffn.step(c, m.b_gu, T);
                else RAD_ISSUE(c, l.op_act, brows(m.b_gu, T), brows(m.b_ffn, T));
            }
            if (l.op_down_wide && T > 64 && T <= 256 && batch->max_q_len <= 16)
                RAD_ISSUE_N(c, l.op_down_wide, T, brows(m.a_ffn.q8, T), brows(m.a_ffn.s8, T),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            RAD_W(l.rdown.w), RAD_W(l.rdown.ws),
                            RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE,
                            brows(m.b_h, T), RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE);
            else
                l.rdown.step(c, m.a_ffn, m.b_h, T);
        } else {
            l.lgu.step(c, m.b_h, m.b_gu, T);
            RAD_ISSUE(c, l.op_act,   brows(m.b_gu, T), brows(m.b_ffn, T));
            l.ldown.step(c, m.b_ffn, m.b_h, T);
        }
        if (l.cs_down >= 0) m.calib.tap(c, (size_t)l.cs_down, T);
        bool two_slot_cv = false;
        const int32_t* cvm = muse_cvec_mask(c, batch, m, l, 0, &two_slot_cv);
        const rad_op op_end_ar = use_serial_rs ? l.op_far_anorm_q8_rs : l.op_far_anorm_q8;
        if (op_end_ar && !two_slot_cv && (m.g.wire_exact || ar_wire_is_exact(m.g, T))) {
            const Layer& nx = m.layers[li + 1];
            RAD_ISSUE_N(c, op_end_ar, T,
                        brows(m.b_h, T), brows(m.b_x, T),
                        RAD_W(nx.w_norm),
                        brows(m.a_h.q8, T), brows(m.a_h.s8, T),
                        nx.qsa.on() ? brows(m.b_qsa_in, T) : RAD_NONE,
                        RAD_W(l.w_fpost),
                        cvm ? praw(l.proj.dir, RAD_F32, m.g.n_embd) : RAD_NONE,
                        cvm ? praw(cvm, RAD_I32, T) : RAD_NONE);
            prev_fused_anorm = true;
        } else {
            if (l.op_far_post_add && (m.g.wire_exact || ar_wire_is_exact(m.g, T))) {
                RAD_ISSUE_N(c, l.op_far_post_add, T, brows(m.b_h, T), brows(m.b_x, T),
                            RAD_W(l.w_fpost), brows(m.b_x, T));
            } else {
                if (l.op_far_post && (m.g.wire_exact || ar_wire_is_exact(m.g, T))) {
                    RAD_ISSUE_N(c, l.op_far_post, T, brows(m.b_h, T), RAD_NONE, RAD_W(l.w_fpost),
                                brows(m.b_h, T));
                } else {
                    if (l.op_far) RAD_ISSUE_N(c, l.op_far, T * m.g.n_embd, brows(m.b_h, T), RAD_NONE);
                    RAD_ISSUE(c, l.op_fpost, brows(m.b_h, T), RAD_W(l.w_fpost), brows(m.b_h, T));
                }
                RAD_ISSUE(c, l.op_fadd,  brows(m.b_x, T), brows(m.b_h, T), brows(m.b_x, T));
            }
            l.proj.step(c, batch, 0, T);
        }

        /* The drafter reads this layer's completed residual (after any control-vector projection). */
        m.taps.step(c, m.b_x, T, (int64_t)li, m.g.n_embd);
    }

    RAD_ISSUE(c, m.op_final_norm,
              brows(m.b_x, batch->n_tok), RAD_W(m.w_out_norm), brows(m.b_h, batch->n_tok));
    if (m.cs_head >= 0) m.calib.tap(c, (size_t)m.cs_head, T);
    m.calib.after_step(c, T);

    /* The lm_head runs only on the rows the sampler asked for; a mid-prompt prefill chunk has
     * n_out zero and skips it. */
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_h, batch->n_tok),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                    brows(m.b_hout, batch->n_out), RAD_W(m.w_lm_head),
                    brows(m.b_logits, batch->n_out));
        if (m.op_cap)
            RAD_ISSUE_N(c, m.op_cap, batch->n_out, brows(m.b_logits, batch->n_out),
                        brows(m.b_logits, batch->n_out));
    }
}

/* What the plugin says before it declares anything: this family's tower merges 4 patches into a
 * row, so an automatic --mm-max-patches rounds to whole merged rows. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->control_vector_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    if (MuseTower::present(meta)) out->enc_merge = 4;
    /* The drafter denoises `block_size` positions, the anchor row proposes nothing. */
    if (muse_draft_is_dflash2(meta)) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 16);
        const char* tree_env = std::getenv("RADIANCE_MUSE_TREE");
        out->tree_pays = (!tree_env || std::strcmp(tree_env, "0") != 0) ? 1 : 0;
        out->draft_depth = (out->tree_pays && bs == 16) ? 31 : (bs > 1 ? (int)(bs - 1) : 15);
        if (const char* tn_env = std::getenv("RADIANCE_MUSE_TREE_NODES"); tn_env && *tn_env) {
            const int tn = std::atoi(tn_env);
            if (tn > 0 && tn <= 63) out->draft_depth = tn;
        }
        out->draft_depth_fixed = 1;
        return RAD_OK;
    }
    const long long bs = rad_meta_geti(meta, "draft.block_size", 0);
    if (bs > 1) {
        out->draft_depth = (int)(bs - 1);
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

static const RadChatFormat* chat_format(const RadModelMeta*) {
    return museglimmer::muse_chat_format();
}

static uint64_t pass_key(RadCtx* c, const RadBatch* batch, const int32_t* /*used_max_h*/) {
    if (!c || !batch) return 0;
    /* Wide/prefill/mixed passes (and drafter context passes over prefill chunks) use ping-pong
     * P2P SDMA and pipe_ring slots and run once per chunk, so keep them uncaptured. */
    if (batch->enc || batch->phase == RAD_PHASE_PREFILL || batch->phase == RAD_PHASE_MIXED ||
        batch->n_tok >= 256)
        return 0;
    return 1;
}

}  /* namespace museglimmer */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(museglimmer)
extern "C" uint64_t rad_arch_pass_key(RadCtx* c, const RadBatch* batch,
                                      const int32_t* used_max_h) {
    return museglimmer::pass_key(c, batch, used_max_h);
}
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(museglimmer, "0.1.0",
                       "Meta Muse Glimmer 30B dense (bf16 or compressed-tensors): encoding-aware "
                       "trunk linears, gated attention alternating sliding-window (rotary) and "
                       "NoPE full-attention layers, Gemma-2 style double norms, bf16 vision "
                       "tower, and DFlash or DFlash2 drafter",
                       { "museglimmer", "",                   0, 0 },
                       { "museglimmer", "compressed-tensors", 0, 0 })
RAD_ARCH_CHAT_FORMAT(museglimmer)
#endif
