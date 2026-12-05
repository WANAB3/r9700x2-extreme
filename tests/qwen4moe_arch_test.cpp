/* Released Qwen4-35B-A3B geometry, reduced to one hybrid cycle. No weights or GPU
 * are allocated: the recording builder checks the tensor partitions and the
 * source/encoding contracts that the real converter and loader must satisfy. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/qwen4moe_fp8/qwen4moe_fp8.cpp"

namespace {
struct Env {
    const char* key;
    std::string old;
    bool had;
    Env(const char* k, const char* value) : key(k), had(std::getenv(k) != nullptr) {
        if (had) old = std::getenv(k);
        if (value) setenv(k, value, 1); else unsetenv(k);
    }
    ~Env() { if (had) setenv(key, old.c_str(), 1); else unsetenv(key); }
};

const char* keys[] = {
    "full_attention_interval", "hc_count", "hc_lowrank", "heads_per_ngram",
    "hidden_act", "indexer_budget", "indexer_compress_ratio", "indexer_head_dim",
    "indexer_n_heads", "layer_types", "linear_conv_kernel_dim", "linear_key_head_dim",
    "linear_num_key_heads", "linear_num_value_heads", "linear_value_head_dim",
    "make_ngram_vocab_size_divisible_by", "moe_intermediate_size", "mtp_num_hidden_layers",
    "ngram_size", "ngram_vocab_size_base", "num_experts", "num_experts_per_tok",
    "output_gate_type", "partial_rotary_factor", "ple_conv_kernel_size", "ple_embed_dim",
    "ple_layer_ids", "shared_expert_intermediate_size", "split_ngram_parts",
    "rope_parameters.partial_rotary_factor", "eos_token_id"
};
const char* values[] = {
    "4", "4", "256", "8", "silu", "2048", "4", "128", "4",
    "linear_attention linear_attention linear_attention full_attention",
    "4", "128", "16", "32", "128", "512", "512", "1", "3", "10000000",
    "256", "8", "sigmoid", "0.25", "4", "2048", "2", "512", "128", "0.25", "248044"
};
RadModelMeta metadata() {
    RadModelMeta m{};
    m.arch_id = "qwen4moe"; m.name = "qwen4-35b-a3b-fp8"; m.quant = "fp8_e4m3";
    m.n_layers = 4; m.n_embd = 2048; m.n_head = 16; m.n_head_kv = 2; m.head_dim = 256;
    m.n_ff = 512; m.n_vocab = 248320; m.n_ctx_train = 1048576;
    m.n_expert = 256; m.n_expert_used = 8; m.n_expert_shared = 1;
    m.rms_eps = 1e-6f; m.rope_theta = 1e7f; m.rope_scale = 1.0f;
    m.n_kv = sizeof(keys) / sizeof(keys[0]); m.kv_key = keys; m.kv_val = values;
    return m;
}
void checkpoint_encodings(RadBuilder& b) {
    const RadEncoding expert = rad_enc_affine(RAD_F8E4M3, RAD_F32, 128, 128);
    b.encs = {{"probe.", expert}, {"ffn_gate_up_exps", expert}, {"ffn_down_exps", expert},
              {"ple_ngram.weight", rad_enc_affine(RAD_F8E4M3, RAD_BF16, 0, 0)},
              {"", rad_enc_plain(RAD_BF16)}};
}
} // namespace

TEST(qwen4_moe_tp2_preserves_released_geometry_and_native_mtp) {
    Env tree("RADIANCE_MTP_TREE", "1");
    Env budget("RADIANCE_QSA_TOPK", nullptr);
    for (int rank = 0; rank < 2; ++rank) {
        RadBuilder b;
        checkpoint_encodings(b);
        RadModelMeta meta = metadata();
        RadBuildCtx ctx = spec_ctx(rank, 2, 3);
        ctx.max_tok = 64; ctx.max_seqs = 1; ctx.max_ctx = 4096;
        ctx.kv_dtype = RAD_BF16;
        REQUIRE_EQ(qwen4moe_fp8::declare(&b, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_fp8::g_model[rank];
        CHECK_EQ(m.g.n_head, (int64_t)8);
        CHECK_EQ(m.g.n_head_kv, (int64_t)1);
        CHECK_EQ(m.g.gqa(), (int64_t)8);
        CHECK_EQ(m.n_rot, (int64_t)64);
        CHECK_EQ(m.hccfg.hc, (int64_t)4);
        CHECK_EQ(m.hccfg.lowrank, (int64_t)256);
        CHECK_EQ(m.gcfg.n_head_k, (int64_t)8);
        CHECK_EQ(m.gcfg.n_head_v, (int64_t)16);
        CHECK_EQ(m.moecfg.n_expert_all, (int64_t)256);
        CHECK_EQ(m.moecfg.top_k, (int64_t)8);
        CHECK_EQ(m.moecfg.n_ff_exp, (int64_t)256);
        CHECK_EQ(m.moecfg.n_ff_shared, (int64_t)256);
        CHECK(m.moecfg.allow_block_fp8_f32);
        CHECK_EQ(m.ple_layer, (int64_t)1);
        CHECK_EQ(m.ple.c.rows, (int64_t)160003584);
        CHECK_EQ(m.ple.c.head_dim(), (int64_t)128);
        CHECK_EQ(m.qsacfg.ratio, (int64_t)4);
        CHECK_EQ(m.qsacfg.topk, (int64_t)512);
        CHECK(m.have_mtp && !m.mtp.q2);
        CHECK(m.mtp.mlp.c.allow_block_fp8_f32);
        CHECK_EQ(b.drafter.depth, 3);
        CHECK_EQ(b.drafter.proposal, (rad_buf)0); // exact BF16 head, no coarse candidate head
        CHECK(b.drafter_tree && !b.drafter_parents);
        CHECK_EQ(m.mtp.attn.g.gqa(), (int64_t)8);
        CHECK_EQ(m.mtp.attn.kv_block, (int64_t)4);
        REQUIRE_EQ(count_op(b, "attn_paged"), 2); // trunk plus MTP
        REQUIRE_EQ(count_op(b, "attn_paged_tree"), 2);
        for (const auto& op : b.ops) {
            if (op.op != "attn_paged" && op.op != "attn_paged_tree") continue;
            CHECK_EQ(pint(&op, "head_dim"), 256);
            CHECK_EQ(pint(&op, "gqa"), 8);
            CHECK_EQ(pint(&op, "block_size"), 4);
            CHECK_EQ(pstr(&op, "q_dtype"), std::string("bf16"));
            CHECK_EQ(pstr(&op, "kv_dtype"), std::string("bf16"));
        }
        for (const char* name : {"mtp.fc_hidden.weight", "mtp.fc_embedding.weight"}) {
            const auto* w = find_w(b, name);
            REQUIRE(w != nullptr);
            CHECK_EQ(w->d.dtype, (uint32_t)RAD_BF16);
            CHECK_EQ(w->d.shape[0], (int64_t)2048);
            CHECK_EQ(w->d.shape[1], (int64_t)2048);
        }
        const auto* table = find_w(b, "blk.1.ple_ngram.weight");
        const auto* scale = find_w(b, "blk.1.ple_ngram.scale");
        REQUIRE(table != nullptr && scale != nullptr);
        CHECK_EQ(table->d.dtype, (uint32_t)RAD_F8E4M3);
        CHECK_EQ(scale->d.dtype, (uint32_t)RAD_BF16);
        CHECK_EQ(scale->d.shape[0], (int64_t)1);
        for (int layer : {0, 4}) {
            const std::string target = "blk." + std::to_string(layer) + ".ffn_gate_up_exps.7.weight";
            const auto* map = find_map(b, target);
            REQUIRE(map != nullptr);
            REQUIRE_EQ(map->src.size(), (size_t)2);
            const std::string prefix = layer == 0 ? "model.language_model.layers.0" : "mtp.layers.0";
            CHECK_EQ(map->src[0], prefix + ".mlp.experts.7.gate_proj.weight");
            CHECK_EQ(map->src[1], prefix + ".mlp.experts.7.up_proj.weight");
        }
    }
}

TEST(qwen4_moe_couples_the_stock_head_over_both_vocabulary_shards) {
    Env tree("RADIANCE_MTP_TREE", "rheo:w=2,b=8,d=2");
    for (int world : {1, 2}) for (int rank = 0; rank < world; ++rank) {
        RadBuilder b;
        checkpoint_encodings(b);
        auto meta = metadata();
        auto ctx = spec_ctx(rank, world, 9);
        ctx.max_tok = 64; ctx.max_seqs = 1; ctx.max_ctx = 4096;
        ctx.kv_dtype = RAD_BF16; ctx.draft_coupling = 1;
        REQUIRE_EQ(qwen4moe_fp8::declare(&b, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_fp8::g_model[rank];
        REQUIRE(!m.mtp.q2 && m.mtp.dhead.topk.op_topk && !m.mtp.dhead.op_drerank);
        CHECK(m.b_mtp_dlog && m.b_mtp_dlog != m.b_logits);
        CHECK_EQ(b.drafter.proposal, m.b_mtp_didx);
        CHECK_EQ(b.drafter.proposal_pitch, 8);
        CHECK_EQ(bool(m.mtp.dhead.topk.op_merge), world > 1);
        CHECK_EQ(count_op(b, "mtp_couple_propose"), 9);
        REQUIRE(b.drafter_tree);
        const auto& top = b.ops[m.mtp.dhead.topk.op_topk - 1];
        CHECK_EQ(pstr(&top, "dtype"), std::string("f32"));
        CHECK_EQ(pint(&top, "N"), meta.n_vocab / world);
        if (world > 1) CHECK_EQ(pint(&top, "vocab_off"), rank * (meta.n_vocab / world));
    }
}

TEST(qwen4_moe_maps_the_released_bf16_vision_tower) {
    Env budget("RADIANCE_QSA_TOPK", nullptr);
    RadBuilder b;
    checkpoint_encodings(b);
    MetaKV meta(metadata());
    meta.set("vision_config.depth", "27").set("vision_config.hidden_size", "1152")
        .set("vision_config.num_heads", "16").set("vision_config.intermediate_size", "4304")
        .set("vision_config.patch_size", "16").set("vision_config.temporal_patch_size", "2")
        .set("vision_config.in_channels", "3").set("vision_config.spatial_merge_size", "2")
        .set("vision_config.out_hidden_size", "2048")
        .set("vision_config.num_position_embeddings", "2304")
        .set("vision_config.hidden_act", "gelu_pytorch_tanh")
        .set("vision_config.deepstack_visual_indexes", "")
        .set("num_mtp_layers", "1").drop("mtp_num_hidden_layers")
        .set("layer_types", "linear_attention linear_attention linear_attention indexed_attention");
    RadBuildCtx ctx = spec_ctx(0, 2, 1);
    ctx.max_tok = 16; ctx.max_seqs = 1; ctx.max_ctx = 4096; ctx.max_enc_patches = 16;
    ctx.kv_dtype = RAD_BF16;
    REQUIRE_EQ(qwen4moe_fp8::declare(&b, meta.meta(), &ctx), RAD_OK);
    const auto& m = qwen4moe_fp8::g_model[0];
    REQUIRE(m.media && m.vit.on && m.have_mtp);
    CHECK_EQ(m.vit.depth, (int64_t)27);
    CHECK_EQ(m.vit.width, (int64_t)1152);
    CHECK_EQ(m.vit.head_dim, (int64_t)72);
    CHECK_EQ(m.vit.n_embd, (int64_t)2048);
    CHECK_EQ(m.vit.patch_dim, (int64_t)1536);
    CHECK_EQ(m.vit.n_ds, 0);
    const auto* patch = find_w(b, "v.patch.weight");
    REQUIRE(patch != nullptr);
    CHECK_EQ(patch->d.dtype, (uint32_t)RAD_BF16);
    const auto* source = find_map(b, "v.patch.weight");
    REQUIRE(source != nullptr);
    REQUIRE_EQ(source->src.size(), (size_t)1);
    CHECK_EQ(source->src[0], std::string("model.visual.patch_embed.proj.weight"));
    RadArchProbe probe{};
    CHECK_EQ(qwen4moe_fp8::probe(meta.meta(), &probe), RAD_OK);
    CHECK(probe.draft_depth > 0);
}

TEST(qwen4_moe_accepts_bf16_and_requantized_experts) {
    Env tree("RADIANCE_MTP_TREE", "1");
    Env budget("RADIANCE_QSA_TOPK", nullptr);
    /* (a) Pure BF16 release weights (e.g. unquantized official release) */
    {
        RadBuilder b;
        b.encs = {{"", rad_enc_plain(RAD_BF16)}};
        RadModelMeta meta = metadata();
        meta.quant = "bf16";
        RadBuildCtx ctx = spec_ctx(0, 2, 3);
        ctx.max_tok = 64; ctx.max_seqs = 1; ctx.max_ctx = 4096;
        ctx.kv_dtype = RAD_BF16;
        ctx.embed_replicated = 1;
        REQUIRE_EQ(qwen4moe_fp8::declare(&b, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_fp8::g_model[0];
        CHECK(m.embed_rep);
        CHECK_EQ(m.op_embed_ar, (rad_op)0);
        CHECK(m.have_mtp && !m.mtp.q2);
    }
    /* (b) Requantized W4A8H experts + u2 proposal draft head (empty quant descriptor) */
    {
        RadBuilder b;
        RadEncoding w4 = rad_enc_affine(RAD_I4, RAD_BF16, 1, 128);
        rad_enc_copy_str(w4.transform, "fwht128");
        RadEncoding u2 = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
        rad_enc_add_plane(&u2, "zero", RAD_U8, 1, 128);
        b.encs = {{"probe.", w4}, {"ffn_gate_up_exps", w4}, {"ffn_down_exps", w4},
                  {"mtp.draft_head.weight", u2},
                  {"", rad_enc_plain(RAD_BF16)}};
        RadModelMeta meta = metadata();
        meta.quant = "";
        RadBuildCtx ctx = spec_ctx(0, 2, 3);
        ctx.max_tok = 64; ctx.max_seqs = 1; ctx.max_ctx = 4096;
        ctx.kv_dtype = RAD_BF16;
        ctx.embed_replicated = 1;
        REQUIRE_EQ(qwen4moe_fp8::declare(&b, &meta, &ctx), RAD_OK);
        const auto& m = qwen4moe_fp8::g_model[0];
        CHECK(m.embed_rep);
        CHECK(m.have_mtp && m.mtp.q2);
    }
}

RAD_TEST_MAIN()
