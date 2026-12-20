/* r4d_mistral5.inc -- Mistral 5 Nano (NemoChonk) ops in r4d_rows.cpp, included twice:
 * R4D_MISTRAL5_SPECS (constraints) and R4D_MISTRAL5_ROWS (kKernels entries). No include guard. */
#if defined(R4D_MISTRAL5_SPECS)

static const RadConstraint cM5WideReadNorm[] = {
    C_GE("M", 1), C_GE("n", 128), C_DIV("n", 128), C_LE("n", 16384),
    C_EQ("n_stream", 3), C_GE("dual", 0), C_LE("dual", 1),
    C_GE("rot_i8", 0), C_LE("rot_i8", 1), C_IN("group", "128 256"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5WideWrite[] = {
    C_GE("M", 1), C_GE("n", 8), C_DIV("n", 8),
    C_EQ("n_stream", 3), C_GE("init", 0), C_LE("init", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5WideWriteReadNorm[] = {
    C_GE("M", 1), C_GE("n", 128), C_DIV("n", 128), C_LE("n", 16384),
    C_EQ("n_stream", 3), C_GE("dual", 0), C_LE("dual", 1),
    C_GE("rot_i8", 0), C_LE("rot_i8", 1), C_IN("group", "128 256"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5ArWideWriteReadNorm[] = {
    C_P2P, C_GE("M", 1), C_GE("n", 128), C_DIV("n", 128), C_LE("n", 16384),
    C_EQ("world_size", 2), C_EQ("n_stream", 3), C_GE("dual", 0), C_LE("dual", 1),
    C_GE("rot_i8", 0), C_LE("rot_i8", 1), C_IN("group", "128 256"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5ReluSqrClamp[] = {
    C_GE("M", 1), C_GE("n", 32), C_DIV("n", 32),
    C_IN("out_mode", "bf16 mxfp8 i8g128 i8g256"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5GdpDecode[] = {
    C_GE("q_len", 1), C_LE("q_len", 14),
    C_GE("n_head", 1), C_LE("n_head", 256),
    C_EQ("head_k", 128), C_EQ("head_v", 64), C_EQ("r", 3), C_EQ("conv_width", 4),
    C_GE("rot_i8", 0), C_LE("rot_i8", 1), C_IN("group", "128"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5GdpPrefill[] = {
    C_GE("M", 1),
    C_GE("n_head", 1), C_LE("n_head", 256),
    C_EQ("head_k", 128), C_EQ("head_v", 64), C_EQ("r", 3), C_EQ("conv_width", 4),
    C_GE("rot_i8", 0), C_LE("rot_i8", 1), C_IN("group", "128"),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5KvStore[] = {
    C_GE("M", 1), C_GE("n_head_kv", 1), C_GE("head_dim", 8), C_DIV("head_dim", 8),
    C_GE("block_size", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cM5DsaIndexStore[] = {
    C_GE("M", 1), C_EQ("dim", 128), C_GE("block_size", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cM5DsaScoreTopk[] = {
    C_GE("M", 1), C_EQ("heads", 4), C_EQ("dim", 128),
    C_GE("topk", 1), C_LE("topk", 4096), C_GE("block_size", 1), C_GE("max_ctx", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cM5MqaSparseH256[] = {
    C_GE("M", 1), C_GE("n_head", 1), C_LE("n_head", 32),
    C_EQ("head_dim", 256), C_GE("block_size", 1), C_GE("topk", 1), C_LE("topk", 4096),
    C_GE("rot_i8", 0), C_LE("rot_i8", 1), C_IN("group", "128"),
    C_IN("dtype", "bf16"),
};

#elif defined(R4D_MISTRAL5_ROWS)

{ "mistral5_wide_read_norm_bf16", "mistral5_wide_read_norm", "norm",
  "Mistral 5 3-stream wide residual sigmoid read + RMSNorm, optional dual read (attn+moe) and fused FWHT128 int8 quant",
  "n multiple of 128 <= 16384, n_stream=3, dual 0..1, rot_i8 0..1, group 128 or 256",
  "bf16 streams, f32 read logits, f32/bf16 norm weights, bf16 out + optional rotated i8/f32 codes",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5WideReadNorm), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_wide_read_norm, nullptr, nullptr, nullptr,
  r4d_shape_mistral5_wide_read_norm },

{ "mistral5_wide_write_bf16", "mistral5_wide_write", "elem",
  "Mistral 5 3-stream wide residual init broadcast or retention+write update in-place",
  "n multiple of 8, n_stream=3, init 0..1",
  "bf16 streams & update, f32 write_logit & retention_logit",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5WideWrite), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_wide_write, nullptr, nullptr, nullptr,
  r4d_shape_mistral5_wide_write },

{ "mistral5_wide_write_read_norm_bf16", "mistral5_wide_write_read_norm", "norm",
  "Mistral 5 single-rank fused (+ optional add) + 3-stream wide write + next wide read + RMSNorm (+ optional dual & FWHT128 i8g)",
  "n multiple of 128 <= 16384, n_stream=3, dual 0..1, rot_i8 0..1, group 128 or 256",
  "bf16 streams & updates, f32 write/ret/read logits, f32/bf16 norm weights, bf16 out + optional rotated i8/f32 codes",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5WideWriteReadNorm), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_wide_write_read_norm, nullptr, nullptr, nullptr,
  r4d_shape_mistral5_wide_write_read_norm },

ROW_DEV("mistral5_ar_wide_write_read_norm_bf16", "mistral5_ar_wide_write_read_norm", "norm",
  "Mistral 5 fused 2-rank exact all-reduce (+ optional add) + 3-stream wide write + next wide read + RMSNorm (+ optional dual & FWHT128 i8g)",
  "world_size=2, n multiple of 128 <= 16384, n_stream=3, dual 0..1, rot_i8 0..1, group 128 or 256; register-cached 1-shot P2P for n=3072 decode/verify, exact fallback above",
  "byte-identical to add + all_reduce_exact + mistral5_wide_write + mistral5_wide_read_norm",
  R4D_PRIO_ONLY, cM5ArWideWriteReadNorm, ROW(tAr), nullptr,
  r4d_rad_ar_ln_init, r4d_rad_ar_fini, r4d_rad_mistral5_ar_wide_write_read_norm,
  nullptr, nullptr, nullptr, r4d_shape_mistral5_wide_write_read_norm),

{ "mistral5_relu_sqr_clamp_bf16", "mistral5_relu_sqr_clamp", "elem",
  "Mistral 5 clamped ReLU^2: (clamp*tanh(x/clamp))^2 for x>0 else 0, optional fused MXFP8 (g32 ue8m0) or FWHT128 i8g",
  "n multiple of 32 (128/256 for i8g), out_mode bf16/mxfp8/i8g128/i8g256",
  "bf16 in, bf16 or E4M3+f32(ue8m0) or i8+f32 out",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5ReluSqrClamp), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_relu_sqr_clamp, nullptr, nullptr, nullptr,
  r4d_shape_mistral5_relu_sqr_clamp },

{ "mistral5_gdp_decode_k128_v64_r3", "mistral5_gdp_decode", "ssm",
  "Mistral 5 fused Gated DeltaProduct decode/verify (chain & tree): conv1d(k=4)+SiLU+L2norm+anchor/replay+r=3 Householder+silu(z)+RMSNorm(64)+optional FWHT128 i8g",
  "q_len 1..14, head_k=128, head_v=64, r=3, conv_width=4, 1D flattened grid (gfx1201 safe)",
  "bf16 qkvz/ab/conv_state/out, f32 state/conv/a_log/dt_bias/o_norm, optional i8+f32 rotated codes",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5GdpDecode), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_gdp_decode, nullptr, nullptr, nullptr,
  r4d_shape_mistral5_gdp_decode },

{ "mistral5_gdp_prefill_k128_v64_r3", "mistral5_gdp_prefill", "ssm",
  "Mistral 5 varlen Gated DeltaProduct prefill (3-pass multi-WG barrier-free Infinity-Cache pipeline for M>=32)",
  "M >= 1, head_k=128, head_v=64, r=3, conv_width=4, optional fused FWHT128 i8g",
  "bf16 qkvz/ab/conv_state/out, f32 state/conv/a_log/dt_bias/o_norm, optional i8+f32 rotated codes",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5GdpPrefill), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_gdp_prefill, r4d_rad_mistral5_gdp_prefill_scratch, nullptr, nullptr,
  r4d_shape_mistral5_gdp_prefill },

{ "mistral5_kv_store_bf16", "mistral5_kv_store", "attn",
  "Mistral 5 NoPE BF16 KV scatter into paged RAD_KV_FULL cache",
  "head_dim multiple of 8, block_size >= 1",
  "bf16 k, v, kv_cache; i32 slot_mapping",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5KvStore), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_kv_store, nullptr, nullptr, nullptr,
  r4d_shape_mistral5_kv_store },

{ "mistral5_dsa_index_store_d128_bf16", "mistral5_dsa_index_store", "attn",
  "Mistral 5 DSA Lightning Indexer LayerNorm(eps=1e-6) + paged BF16 key scatter",
  "dim=128, block_size >= 1",
  "bf16 k_raw & kv_idx, f32/bf16 LayerNorm weight & bias, i32 slot_mapping",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5DsaIndexStore), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_dsa_index_store, nullptr, nullptr, nullptr,
  r4d_shape_mistral5_dsa_index_store },

{ "mistral5_dsa_score_topk_d128_bf16", "mistral5_dsa_score_topk", "attn",
  "Mistral 5 DSA 4-head ReLU Lightning Indexer score (16-query BF16 WMMA prefill) + deterministic 4-pass radix top-k",
  "heads=4, dim=128, topk <= 4096",
  "bf16 q_idx & kv_idx, f32/bf16 w_idx, i32 block_table/positions/cu_seqlens/sel/n_sel",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5DsaScoreTopk), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_dsa_score_topk, r4d_rad_mistral5_dsa_score_topk_scratch,
  nullptr, nullptr, r4d_shape_mistral5_dsa_score_topk },

{ "mistral5_mqa_sparse_h256_bf16", "mistral5_mqa_sparse_h256", "attn",
  "Mistral 5 NoPE Sparse/Dense MQA (n_kv_head=1, head_dim=256) with split-KV decode, BF16 WMMA prefill, and optional FWHT128 i8g",
  "n_head 1..32, head_dim=256, topk <= 4096",
  "bf16 q, kv_cache, out + optional i8/f32 rotated codes",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cM5MqaSparseH256), NOTUNE,
  nullptr, nullptr, r4d_rad_mistral5_mqa_sparse_h256, r4d_rad_mistral5_mqa_sparse_h256_scratch,
  nullptr, nullptr, r4d_shape_mistral5_mqa_sparse_h256 },

#endif
